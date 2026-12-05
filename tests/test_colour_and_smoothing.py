"""Tests for colour matching (_match_colour) and the Live keypoint smoother."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from insightface.app.common import Face  # noqa: E402

import modules.processors.frame.face_swapper as face_swapper  # noqa: E402
from modules.face_analyser import KeypointSmoother  # noqa: E402

SIZE = 256


def _alpha():
    return face_swapper._get_soft_alpha(SIZE)


class MatchColourTest(unittest.TestCase):
    def test_same_crop_is_unchanged(self):
        rng = np.random.default_rng(0)
        crop = rng.integers(40, 200, (SIZE, SIZE, 3), dtype=np.uint8)
        out = face_swapper._match_colour(crop, crop, _alpha())
        self.assertLessEqual(int(np.abs(out.astype(int) - crop).max()), 1)

    def test_takes_the_frame_tone_and_keeps_detail(self):
        rng = np.random.default_rng(1)
        detail = rng.integers(-20, 20, (SIZE, SIZE, 3))
        orig = np.clip(120 + detail, 0, 255).astype(np.uint8)
        fake = np.clip(orig.astype(int) + (30, -10, 15), 0, 255).astype(np.uint8)
        out = face_swapper._match_colour(fake, orig, _alpha())
        inside = _alpha() > 200
        # the colour offset is gone in the face...
        shift = (out.astype(int) - orig)[inside].mean(0)
        self.assertTrue(np.all(np.abs(shift) < 1.5), shift)
        # ...and the fine detail of the swapped crop is still there
        self.assertLess(np.abs(out.astype(int) - orig)[inside].mean(), 1.5)


def _face(kps, width=200.0):
    kps = np.asarray(kps, dtype=np.float32)
    x0, y0 = kps.min(0) - 40
    return Face(bbox=np.array([x0, y0, x0 + width, y0 + width], np.float32), kps=kps)


BASE = np.float32([[130, 110], [190, 110], [160, 140], [135, 170], [185, 170]])


class KeypointSmootherTest(unittest.TestCase):
    def test_still_head_jitter_is_reduced(self):
        rng = np.random.default_rng(2)
        sm = KeypointSmoother(min_cutoff=2.0, beta=3.0)
        raw, out = [], []
        for i in range(120):
            kps = BASE + rng.normal(0, 2.0, BASE.shape)
            raw.append(kps)
            out.append(sm(_face(kps.copy()), i / 30).kps.copy())
        raw_step = np.abs(np.diff(raw[30:], axis=0)).mean()
        out_step = np.abs(np.diff(out[30:], axis=0)).mean()
        self.assertLess(out_step, raw_step * 0.6)

    def test_follows_a_move(self):
        sm = KeypointSmoother(min_cutoff=2.0, beta=3.0)
        for i in range(10):
            sm(_face(BASE.copy()), i / 30)
        moved = BASE + (40, 0)
        for i in range(10, 25):
            got = sm(_face(moved.copy()), i / 30).kps
        self.assertLess(np.abs(got - moved).max(), 1.0)

    def test_jump_restarts(self):
        sm = KeypointSmoother()
        sm(_face(BASE.copy()), 0.0)
        far = BASE + (500, 0)
        got = sm(_face(far.copy()), 1 / 30).kps
        np.testing.assert_allclose(got, far)

    def test_no_face_resets(self):
        sm = KeypointSmoother()
        sm(_face(BASE.copy()), 0.0)
        self.assertIsNone(sm(None, 1 / 30))
        moved = BASE + (30, 0)
        np.testing.assert_allclose(sm(_face(moved.copy()), 2 / 30).kps, moved)


if __name__ == "__main__":
    unittest.main()
