"""Pixel boost splits the 512 px crop into four interleaved 256 px crops and
weaves the swapped ones back pixel for pixel."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from modules.processors.frame.hyperswap import ARCFACE_128, HyperSwap  # noqa: E402


class _Identity(HyperSwap):
    """HyperSwap whose model returns its input crop and a mask of its mean."""

    def __init__(self):  # no model
        self.input_size = (256, 256)
        self._template = ARCFACE_128 * 256
        self.calls = []

    def swap_aligned(self, aimg, source_face):
        self.calls.append(aimg.shape)
        return aimg.copy(), np.full(aimg.shape[:2], aimg.mean() / 255.0, np.float32)


class PixelBoostTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        face = type("F", (), {})()
        face.kps = (ARCFACE_128 * 300 + [400, 150]).astype(np.float32)
        self.face = face

    def test_boost_weaves_tiles_back_exactly(self):
        sw = _Identity()
        aimg, M = sw.align(self.frame, self.face.kps, 2)
        bgr, M2, mask = sw.swap(self.frame, self.face, None, boost=2)
        self.assertEqual(sw.calls, [(256, 256, 3)] * 4)
        np.testing.assert_array_equal(bgr, aimg)
        np.testing.assert_allclose(M2, M)
        self.assertEqual(mask.shape, (512, 512))

    def test_boost_crop_is_the_same_face_at_twice_the_size(self):
        sw = _Identity()
        _a1, m1 = sw.align(self.frame, self.face.kps, 1)
        _a2, m2 = sw.align(self.frame, self.face.kps, 2)
        np.testing.assert_allclose(m2, m1 * 2, rtol=1e-4, atol=1e-3)

    def test_no_boost_is_one_pass(self):
        sw = _Identity()
        bgr, _M, _mask = sw.swap(self.frame, self.face, None)
        self.assertEqual(sw.calls, [(256, 256, 3)])
        self.assertEqual(bgr.shape, (256, 256, 3))


if __name__ == "__main__":
    unittest.main()
