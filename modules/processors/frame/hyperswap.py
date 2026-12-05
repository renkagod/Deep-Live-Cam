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


class HyperSwap:
    def __init__(self, model_path: str, providers: List[Any]) -> None:
        import onnxruntime as ort

        self.model_file = model_path
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_size = (256, 256)
        self._template = ARCFACE_128 * self.input_size[0]

    def align(self, img: Frame, kps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Aligned 256x256 crop and the frame -> crop affine matrix."""
        kps = np.asarray(kps, dtype=np.float32)
        # RANSAC with a huge threshold keeps every point: a plain least
        # squares similarity fit, as FaceFusion does.
        M = cv2.estimateAffinePartial2D(kps, self._template, method=cv2.RANSAC,
                                        ransacReprojThreshold=100)[0]
        aimg = cv2.warpAffine(img, M, self.input_size, borderMode=cv2.BORDER_REPLICATE,
                              flags=cv2.INTER_AREA)
        return aimg, M

    def swap_aligned(self, aimg: np.ndarray, source_face: Face, session: Any = None
                     ) -> Tuple[np.ndarray, np.ndarray]:
        """Swapped BGR crop (uint8) and the model's face mask (float32, 0..1)."""
        blob = cv2.dnn.blobFromImage(aimg, 1.0 / 127.5, self.input_size,
                                     (127.5, 127.5, 127.5), swapRB=True)
        source = np.asarray(source_face.normed_embedding, dtype=np.float32).reshape(1, -1)
        out, mask = (session or self.session).run(None, {"source": source, "target": blob})
        rgb = out[0].transpose(1, 2, 0) * 127.5 + 127.5
        bgr = np.clip(rgb[:, :, ::-1], 0, 255).astype(np.uint8)
        return np.ascontiguousarray(bgr), np.clip(mask[0, 0], 0.0, 1.0)

    def swap(self, img: Frame, target_face: Face, source_face: Face
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        aimg, M = self.align(img, target_face.kps)
        bgr, mask = self.swap_aligned(aimg, source_face)
        return bgr, M, mask
