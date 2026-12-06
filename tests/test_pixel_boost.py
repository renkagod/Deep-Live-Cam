"""Pixel boost splits the 512 px crop into four interleaved 256 px crops and
weaves the swapped ones back pixel for pixel, whether the tiles go through
the model one by one or as one batch."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from modules.processors.frame.facefusion_swapper import (  # noqa: E402
    ARCFACE_128, SPECS, FaceFusionSwapper, batch_model_path)


class _Identity(FaceFusionSwapper):
    """A HyperSwap-like swapper whose model returns its input and a mask of
    each tile's mean; ``batched`` says whether the batch model is ready."""

    def __init__(self, batched=False):  # no model
        self.name = "hyperswap_1a_256"
        self.spec = SPECS[self.name]
        self.input_size = (256, 256)
        self._template = ARCFACE_128 * 256
        self._mean = np.array(self.spec["mean"], np.float32)
        self._std = np.array(self.spec["std"], np.float32)
        self._runner = type("R", (), {"mask_name": "mask"})()
        self.batched = batched
        self.calls = []

    def prepare_boost(self, boost, wait=False):
        return self.batched

    def source_input(self, source_face):
        return np.zeros((1, 512), np.float32)

    def run_model(self, source, target):
        self.calls.append(target.shape)
        mask = target.mean(axis=(1, 2, 3), keepdims=True) * np.ones((1, 1, 256, 256), np.float32)
        return target.copy(), mask[:, :1]


class PixelBoostTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        face = type("F", (), {})()
        face.kps = (ARCFACE_128 * 300 + [400, 150]).astype(np.float32)
        self.face = face

    def _check_weave(self, sw):
        aimg, M = sw.align(self.frame, self.face.kps, 2)
        bgr, M2, mask = sw.swap(self.frame, self.face, None, boost=2)
        # [-1, 1] and back loses at most one level to float rounding.
        self.assertLessEqual(int(np.abs(bgr.astype(int) - aimg).max()), 1)
        np.testing.assert_allclose(M2, M)
        self.assertEqual(mask.shape, (512, 512))
        return bgr, mask

    def test_boost_weaves_tiles_back_exactly(self):
        sw = _Identity()
        self._check_weave(sw)
        self.assertEqual(sw.calls, [(1, 3, 256, 256)] * 4)

    def test_batched_boost_matches_one_by_one(self):
        one, batched = _Identity(), _Identity(batched=True)
        b1, m1 = self._check_weave(one)
        b4, m4 = self._check_weave(batched)
        self.assertEqual(batched.calls, [(4, 3, 256, 256)])
        np.testing.assert_array_equal(b1, b4)
        np.testing.assert_allclose(m1, m4, atol=1e-6)

    def test_boost_crop_is_the_same_face_at_twice_the_size(self):
        sw = _Identity()
        _a1, m1 = sw.align(self.frame, self.face.kps, 1)
        _a2, m2 = sw.align(self.frame, self.face.kps, 2)
        np.testing.assert_allclose(m2, m1 * 2, rtol=1e-4, atol=1e-3)

    def test_no_boost_is_one_pass(self):
        sw = _Identity()
        bgr, _M, _mask = sw.swap(self.frame, self.face, None)
        self.assertEqual(sw.calls, [(1, 3, 256, 256)])
        self.assertEqual(bgr.shape, (256, 256, 3))


class BatchModelTest(unittest.TestCase):
    def test_batch_dim_set_on_target_and_outputs_only(self):
        import onnx
        from onnx import TensorProto, helper

        src = helper.make_tensor_value_info("source", TensorProto.FLOAT, [1, 4])
        tgt = helper.make_tensor_value_info("target", TensorProto.FLOAT, [1, 4])
        out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])
        graph = helper.make_graph([helper.make_node("Add", ["target", "source"], ["output"])],
                                  "g", [src, tgt], [out])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.onnx")
            onnx.save(helper.make_model(graph), path)
            m = onnx.load(batch_model_path(path, 4))
            dims = {v.name: v.type.tensor_type.shape.dim[0].dim_value
                    for v in list(m.graph.input) + list(m.graph.output)}
            self.assertEqual(dims, {"source": 1, "target": 4, "output": 4})
            self.assertTrue(path.replace(".onnx", "_b4.onnx").endswith("m_b4.onnx"))


if __name__ == "__main__":
    unittest.main()
