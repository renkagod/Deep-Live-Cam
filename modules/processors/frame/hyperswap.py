"""FaceFusion HyperSwap face swapper (256 px).

Sharper than inswapper_128 and trained on a newer dataset. Fed the same way
FaceFusion 3.x feeds it:

- the target face is aligned to the ``arcface_128`` template (a looser crop
  than insightface's arcface_112 one: more forehead and chin), 256x256;
- pixels are RGB scaled to [-1, 1];
- the source is the plain normalised ArcFace embedding (no emap projection,
  unlike inswapper).

Besides the face the model returns a soft face mask that leaves out hands
and objects in front of the face; ``swap_aligned`` returns it too.
"""
from __future__ import annotations

from typing import Any, List, Tuple

import cv2
import numpy as np

from modules.typing import Face, Frame

MODELS = ("hyperswap_1a_256", "hyperswap_1b_256", "hyperswap_1c_256")

# FaceFusion face_helper.WARP_TEMPLATE_SET['arcface_128'], unit square.
ARCFACE_128 = np.array([
    [0.36167656, 0.40387734],
    [0.63696719, 0.40235469],
    [0.50019687, 0.56044219],
    [0.38710391, 0.72160547],
    [0.61507734, 0.72034453],
], dtype=np.float32)


def _graph_providers(providers: List[Any]) -> List[Any]:
    """The same providers with CUDA graph capture turned on for the first one
    (TensorRT or CUDA); others are left as they are."""
    first, *rest = providers
    name, opts = first if isinstance(first, tuple) else (first, {})
    flag = {"TensorrtExecutionProvider": ("trt_cuda_graph_enable", True),
            "CUDAExecutionProvider": ("enable_cuda_graph", "1")}[name]
    return [(name, {**opts, flag[0]: flag[1]}), *rest]


class _GraphRunner:
    """Runs the session through one fixed io binding, so ONNX Runtime can
    replay a captured CUDA graph instead of launching every kernel: 9.1 ->
    7.0 ms on CUDA, 3.9 -> 3.2 ms on TensorRT fp16 (RTX 4070), same output.
    The device buffers are shared, hence the lock."""

    def __init__(self, session: Any, size: Tuple[int, int]) -> None:
        import threading
        from onnxruntime import OrtValue

        h, w = size
        f32 = np.float32
        self._session = session
        self._source = OrtValue.ortvalue_from_numpy(np.zeros((1, 512), f32), "cuda", 0)
        self._target = OrtValue.ortvalue_from_numpy(np.zeros((1, 3, h, w), f32), "cuda", 0)
        self._output = OrtValue.ortvalue_from_shape_and_type([1, 3, h, w], f32, "cuda", 0)
        self._mask = OrtValue.ortvalue_from_shape_and_type([1, 1, h, w], f32, "cuda", 0)
        self._io = session.io_binding()
        self._io.bind_ortvalue_input("source", self._source)
        self._io.bind_ortvalue_input("target", self._target)
        self._io.bind_ortvalue_output("output", self._output)
        self._io.bind_ortvalue_output("mask", self._mask)
        self._lock = threading.Lock()

    def run(self, source: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        with self._lock:
            self._source.update_inplace(source)
            self._target.update_inplace(target)
            self._session.run_with_iobinding(self._io)
            return self._output.numpy(), self._mask.numpy()


class HyperSwap:
    def __init__(self, model_path: str, providers: List[Any]) -> None:
        import onnxruntime as ort

        self.model_file = model_path
        self.input_size = (256, 256)
        self._template = ARCFACE_128 * self.input_size[0]
        self._graph = None
        first = providers[0] if providers else None
        first = first[0] if isinstance(first, tuple) else first
        if first in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
            try:
                self.session = ort.InferenceSession(model_path, providers=_graph_providers(providers))
                self._graph = _GraphRunner(self.session, self.input_size)
                # The graph is captured on the first runs; fail here, not mid-Live.
                for _ in range(2):
                    self._graph.run(np.zeros((1, 512), np.float32),
                                    np.zeros((1, 3, *self.input_size), np.float32))
            except Exception as e:
                print(f"HyperSwap: CUDA graph unavailable ({e}), running without it")
                self._graph = None
        if self._graph is None:
            self.session = ort.InferenceSession(model_path, providers=providers)

    def align(self, img: Frame, kps: np.ndarray, boost: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Aligned crop (256 * boost square) and the frame -> crop affine matrix."""
        kps = np.asarray(kps, dtype=np.float32)
        # RANSAC with a huge threshold keeps every point: a plain least
        # squares similarity fit, as FaceFusion does.
        M = cv2.estimateAffinePartial2D(kps, self._template * boost, method=cv2.RANSAC,
                                        ransacReprojThreshold=100)[0]
        size = (self.input_size[0] * boost, self.input_size[1] * boost)
        aimg = cv2.warpAffine(img, M, size, borderMode=cv2.BORDER_REPLICATE,
                              flags=cv2.INTER_AREA)
        return aimg, M

    def swap_aligned(self, aimg: np.ndarray, source_face: Face) -> Tuple[np.ndarray, np.ndarray]:
        """Swapped BGR crop (uint8) and the model's face mask (float32, 0..1)."""
        blob = cv2.dnn.blobFromImage(aimg, 1.0 / 127.5, self.input_size,
                                     (127.5, 127.5, 127.5), swapRB=True)
        source = np.asarray(source_face.normed_embedding, dtype=np.float32).reshape(1, -1)
        if self._graph is not None:
            # A graph-capturing session only runs through its io binding.
            out, mask = self._graph.run(source, blob)
        else:
            out, mask = self.session.run(None, {"source": source, "target": blob})
        rgb = out[0].transpose(1, 2, 0) * 127.5 + 127.5
        bgr = np.clip(rgb[:, :, ::-1], 0, 255).astype(np.uint8)
        return np.ascontiguousarray(bgr), np.clip(mask[0, 0], 0.0, 1.0)

    def swap(self, img: Frame, target_face: Face, source_face: Face, boost: int = 1
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Swapped crop, its affine matrix and the model's mask.

        ``boost`` > 1 is FaceFusion's pixel boost: the crop is taken at
        256 * boost and split into boost^2 interleaved 256 px crops (every
        boost-th pixel, each a whole face), each is swapped, and the results
        are woven back together, so the face keeps more of the camera's
        resolution at boost^2 times the model's cost.
        """
        aimg, M = self.align(img, target_face.kps, boost)
        if boost == 1:
            bgr, mask = self.swap_aligned(aimg, source_face)
            return bgr, M, mask
        bgr = np.empty_like(aimg)
        mask = np.empty(aimg.shape[:2], np.float32)
        for i in range(boost):
            for j in range(boost):
                b, m = self.swap_aligned(np.ascontiguousarray(aimg[i::boost, j::boost]), source_face)
                bgr[i::boost, j::boost] = b
                mask[i::boost, j::boost] = m
        return bgr, M, mask
