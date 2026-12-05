"""Faster RetinaFace (insightface det_10g) for CUDA and TensorRT.

insightface's ``RetinaFace.detect`` spends more time around the model than in
it: ``cv2.dnn.blobFromImage`` turns the 640x640 frame into a normalised float
blob on the CPU (~2.3 ms), and the decoder builds boxes and keypoints for all
33 600 anchors before it drops those under the threshold (~1 ms). The model
itself runs in ~1.5 ms on TensorRT.

Here the channel swap, normalisation and layout change are added to the
front of the graph, so the padded uint8 frame goes in as it is (and a quarter
of the bytes cross to the GPU), and only the anchors that pass the threshold
are decoded. The result is the same as ``RetinaFace.detect`` (``max_num=0``).
"""
import os
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from modules.paths import MODELS_DIR


def _uint8_model_path(model_file: str, size: Tuple[int, int]) -> str:
    """Write (once) a copy of the detector that takes a [1, h, w, 3] uint8
    BGR frame and does what blobFromImage did inside the graph."""
    base = os.path.splitext(os.path.basename(model_file))[0]
    path = os.path.join(MODELS_DIR, f"{base}_uint8_{size[0]}x{size[1]}.onnx")
    if os.path.exists(path) and os.path.getmtime(path) >= os.path.getmtime(model_file):
        return path

    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(model_file)
    graph = model.graph
    old_input = graph.input[0].name
    w, h = size
    graph.input.remove(graph.input[0])
    graph.input.insert(0, helper.make_tensor_value_info("image", TensorProto.UINT8, [1, h, w, 3]))
    graph.initializer.extend([
        numpy_helper.from_array(np.array([2, 1, 0], np.int64), "pre_bgr2rgb"),
        numpy_helper.from_array(np.array(127.5, np.float32), "pre_mean"),
        numpy_helper.from_array(np.array(1.0 / 128.0, np.float32), "pre_scale"),
    ])
    pre = [
        helper.make_node("Cast", ["image"], ["pre_f"], to=TensorProto.FLOAT),
        helper.make_node("Gather", ["pre_f", "pre_bgr2rgb"], ["pre_rgb"], axis=3),
        helper.make_node("Sub", ["pre_rgb", "pre_mean"], ["pre_c"]),
        helper.make_node("Mul", ["pre_c", "pre_scale"], ["pre_n"]),
        helper.make_node("Transpose", ["pre_n"], [old_input], perm=[0, 3, 1, 2]),
    ]
    for i, node in enumerate(pre):
        graph.node.insert(i, node)
    onnx.checker.check_model(model)
    os.makedirs(MODELS_DIR, exist_ok=True)
    tmp = path + ".tmp"
    onnx.save(model, tmp)
    os.replace(tmp, path)
    return path


class FastRetinaFace:
    def __init__(self, det: Any, providers: List[Any], session: Any = None) -> None:
        """``det`` is insightface's RetinaFace (prepared, so its input size is
        set); ``session`` replaces the uint8 model's session in tests."""
        if not (det.use_kps and det.fmc == 3 and det._num_anchors == 2):
            raise ValueError("not the 3-stride, 2-anchor RetinaFace with keypoints")
        self.size = tuple(det.input_size)
        if session is None:
            import onnxruntime
            session = onnxruntime.InferenceSession(
                _uint8_model_path(det.model_file, self.size), providers=providers)
        self.session = session
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.strides = list(det._feat_stride_fpn)
        self.nms = det.nms
        w, h = self.size
        self.centres = []
        for stride in self.strides:
            gy, gx = np.mgrid[:h // stride, :w // stride]
            c = np.stack([gx, gy], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            self.centres.append(np.repeat(c, 2, axis=0))  # 2 anchors per cell

    def detect(self, img: np.ndarray, threshold: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        w, h = self.size
        im_ratio = float(img.shape[0]) / img.shape[1]
        if im_ratio > float(h) / w:
            new_h, new_w = h, int(h / im_ratio)
        else:
            new_w, new_h = w, int(w * im_ratio)
        det_scale = float(new_h) / img.shape[0]
        frame = np.zeros((1, h, w, 3), np.uint8)
        frame[0, :new_h, :new_w] = cv2.resize(img, (new_w, new_h))
        outs = self.session.run(self.output_names, {"image": frame})

        scores, boxes, kpss = [], [], []
        for i, stride in enumerate(self.strides):
            s = outs[i].reshape(-1)
            pos = np.flatnonzero(s >= threshold)
            if pos.size == 0:
                continue
            c = self.centres[i][pos]
            d = outs[i + 3][pos] * stride
            boxes.append(np.hstack([c - d[:, :2], c + d[:, 2:]]))
            kpss.append(outs[i + 6][pos].reshape(-1, 5, 2) * stride + c[:, None, :])
            scores.append(s[pos])
        if not scores:
            return np.zeros((0, 5), np.float32), np.zeros((0, 5, 2), np.float32)

        scores = np.concatenate(scores)
        order = scores.argsort()[::-1]
        pre_det = np.hstack([np.vstack(boxes) / det_scale, scores[:, None]]).astype(np.float32)[order]
        keep = self.nms(pre_det)
        kps = (np.vstack(kpss) / det_scale)[order][keep]
        return pre_det[keep], kps
