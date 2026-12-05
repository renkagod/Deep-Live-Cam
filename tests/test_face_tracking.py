"""detect_one_face_fast with a previous face: weak detections count only near it."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from insightface.app.common import Face  # noqa: E402

import modules.face_analyser as fa  # noqa: E402

KPS = np.zeros((5, 2), np.float32)


class _FakeDet:
    """Returns the boxes whose score passes the det_thresh read at call time."""

    def __init__(self, boxes):
        self.det_thresh = 0.5
        self.boxes = np.asarray(boxes, np.float32)

    def detect(self, _frame, max_num=0, metric="default"):
        keep = self.boxes[:, 4] >= self.det_thresh
        return self.boxes[keep], np.repeat(KPS[None], keep.sum(), axis=0)


def _run(boxes, previous):
    det = _FakeDet(boxes)
    with patch.object(fa, "get_face_analyser", return_value=SimpleNamespace(det_model=det)):
        face = fa.detect_one_face_fast(np.zeros((10, 10, 3), np.uint8), previous)
    return face, det


PREV = Face(bbox=np.float32([100, 100, 200, 200]))


class DetectWithPreviousTest(unittest.TestCase):
    def test_without_previous_weak_face_is_dropped(self):
        face, _ = _run([[105, 100, 205, 200, 0.4]], None)
        self.assertIsNone(face)

    def test_weak_face_near_previous_is_kept(self):
        face, det = _run([[105, 100, 205, 200, 0.4]], PREV)
        self.assertIsNotNone(face)
        self.assertAlmostEqual(float(face.det_score), 0.4, places=5)
        self.assertEqual(det.det_thresh, 0.5)  # restored

    def test_weak_face_far_from_previous_is_dropped(self):
        face, _ = _run([[400, 100, 500, 200, 0.4]], PREV)
        self.assertIsNone(face)

    def test_strong_face_wins_over_weak_near_one(self):
        face, _ = _run([[105, 100, 205, 200, 0.4], [400, 100, 500, 200, 0.9]], PREV)
        self.assertAlmostEqual(float(face.det_score), 0.9, places=5)

    def test_below_track_threshold_is_dropped(self):
        face, _ = _run([[105, 100, 205, 200, 0.2]], PREV)
        self.assertIsNone(face)


if __name__ == "__main__":
    unittest.main()
