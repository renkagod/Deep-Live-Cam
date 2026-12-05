"""FastRetinaFace decodes the detector's outputs exactly like insightface."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from insightface.model_zoo.retinaface import RetinaFace  # noqa: E402

from modules.fast_detect import FastRetinaFace  # noqa: E402

SIZE = (640, 640)
STRIDES = [8, 16, 32]


class _Session:
    """Returns fixed outputs whatever the input."""

    def __init__(self, outs):
        self.outs = outs

    def run(self, _names, _feed):
        return self.outs

    def get_outputs(self):
        return [type("O", (), {"name": f"o{i}"})() for i in range(len(self.outs))]


def _outputs(rng):
    scores, boxes, kps = [], [], []
    for s in STRIDES:
        k = (SIZE[0] // s) * (SIZE[1] // s) * 2
        sc = rng.random((k, 1), dtype=np.float32) * 0.52  # a few anchors over 0.5
        sc[rng.integers(0, k, 3)] = 0.9
        scores.append(sc)
        boxes.append(rng.random((k, 4), dtype=np.float32) * 4)
        kps.append(rng.normal(size=(k, 10)).astype(np.float32))
    return scores + boxes + kps


def _insightface(outs):
    det = RetinaFace.__new__(RetinaFace)
    det.session = _Session(outs)
    det.input_size = SIZE
    det.input_mean, det.input_std = 127.5, 128.0
    det.input_name, det.output_names = "x", [f"o{i}" for i in range(9)]
    det.use_kps, det.fmc, det._num_anchors = True, 3, 2
    det._feat_stride_fpn = STRIDES
    det.center_cache = {}
    det.nms_thresh, det.det_thresh = 0.4, 0.5
    return det


class FastRetinaFaceTest(unittest.TestCase):
    def test_same_boxes_and_keypoints_as_insightface(self):
        rng = np.random.default_rng(0)
        frame = np.zeros((720, 1280, 3), np.uint8)  # wide: padded at the bottom
        for _ in range(5):
            outs = _outputs(rng)
            ref = _insightface(outs)
            fast = FastRetinaFace(ref, [], session=_Session(outs))
            for th in (0.5, 0.3):
                ref.det_thresh = th
                b0, k0 = ref.detect(frame, max_num=0, metric="default")
                b1, k1 = fast.detect(frame, th)
                self.assertGreater(b0.shape[0], 0)
                np.testing.assert_allclose(b1, b0, rtol=0, atol=1e-3)
                np.testing.assert_allclose(k1, k0, rtol=0, atol=1e-3)

    def test_no_face(self):
        rng = np.random.default_rng(1)
        outs = _outputs(rng)
        for o in outs[:3]:
            o[:] = 0.1
        fast = FastRetinaFace(_insightface(outs), [], session=_Session(outs))
        boxes, kps = fast.detect(np.zeros((480, 640, 3), np.uint8), 0.5)
        self.assertEqual(boxes.shape, (0, 5))
        self.assertEqual(kps.shape, (0, 5, 2))


if __name__ == "__main__":
    unittest.main()
