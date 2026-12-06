"""fp16_safe_model_path rewrites x*x -> ReduceMean -> +eps -> Sqrt so the
squares stay in the fp16 range, without changing what the model computes."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from modules.processors.frame.facefusion_swapper import fp16_safe_model_path  # noqa: E402


def _instance_norm_model(path):
    """(x - mean) / sqrt(mean((x - mean)^2) + eps), as the AlphaFace export
    spells it, with eps as a Constant node."""
    from onnx import TensorProto, helper, numpy_helper

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4, 4])
    eps = numpy_helper.from_array(np.array(1e-5, np.float32), "eps_value")
    nodes = [
        helper.make_node("ReduceMean", ["x"], ["mean"], axes=[2, 3], keepdims=1),
        helper.make_node("Sub", ["x", "mean"], ["d"]),
        helper.make_node("Mul", ["d", "d"], ["sq"], name="square"),
        helper.make_node("ReduceMean", ["sq"], ["var"], axes=[2, 3], keepdims=1),
        helper.make_node("Constant", [], ["eps"], value=eps),
        helper.make_node("Add", ["var", "eps"], ["var_eps"]),
        helper.make_node("Sqrt", ["var_eps"], ["std"]),
        helper.make_node("Div", ["d", "std"], ["y"]),
    ]
    # An unused initializer last, as the emap of inswapper-type exports.
    last = numpy_helper.from_array(np.zeros(2, np.float32), "last")
    model = helper.make_model(helper.make_graph(nodes, "g", [x], [y], [last]),
                              opset_imports=[helper.make_opsetid("", 13)])
    import onnx

    onnx.save(model, path)


class Fp16SafeModelTest(unittest.TestCase):
    def test_same_output_and_squares_scaled(self):
        import onnx
        import onnxruntime as ort

        rng = np.random.default_rng(0)
        x = (rng.standard_normal((1, 2, 4, 4)) * 1000).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.onnx")
            _instance_norm_model(path)
            safe = fp16_safe_model_path(path)
            self.assertTrue(safe.endswith("m_f16safe.onnx"))
            run = lambda p: ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
            np.testing.assert_allclose(run(safe), run(path), rtol=1e-4, atol=1e-5)

            m = onnx.load(safe)
            square = next(n for n in m.graph.node if n.name == "square")
            pre = next(n for n in m.graph.node if n.output[0] == square.input[0])
            self.assertEqual(pre.op_type, "Mul")  # x / 64 before the square
            self.assertEqual(square.input[0], square.input[1])
            # The model's own initializers stay last (emap readers take the last).
            self.assertEqual(m.graph.initializer[-1].name, "last")

    def test_model_without_the_pattern_is_copied_unchanged(self):
        import onnx
        from onnx import TensorProto, helper

        a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2])
        b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [2])
        graph = helper.make_graph([helper.make_node("Mul", ["a", "a"], ["b"])], "g", [a], [b])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.onnx")
            onnx.save(helper.make_model(graph), path)
            m = onnx.load(fp16_safe_model_path(path))
            self.assertEqual([n.op_type for n in m.graph.node], ["Mul"])


if __name__ == "__main__":
    unittest.main()
