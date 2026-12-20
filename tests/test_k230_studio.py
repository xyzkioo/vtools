"""Tests for K230 Edge-Studio ONNX DFL rewrite and kmodel v7 header parsing."""

import struct
import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from transform.k230_studio import audit_and_optimize_onnx, inspect_kmodel_v7


def _build_synthetic_kmodel_v7(kpu_payload_size: int = 256, stackvm_payload_size: int = 128) -> bytes:
    def make_module(kind: str, payload_size: int) -> bytes:
        tag = kind.encode("ascii").ljust(16, b"\x00")
        fn_desc = struct.pack("<2I3Q", 1, 0, 0, payload_size, 32)
        sec_desc = struct.pack("<16s2I4Q", b".text".ljust(16, b"\x00"), 0, 0, 56 + payload_size, 0, payload_size, payload_size)
        mod_size = 40 + len(fn_desc) + len(sec_desc) + payload_size
        mod_hdr = struct.pack("<16s4IQ", tag, 1, 1, 1, 0, mod_size)
        return mod_hdr + fn_desc + sec_desc + (b"\x00" * payload_size)

    m_kpu = make_module("k230", kpu_payload_size)
    m_vm = make_module("stackvm", stackvm_payload_size)
    file_hdr = struct.pack("<8I", 0x4B4D444C, 7, 0, 128, 2, 0, 0, 0)
    return file_hdr + m_kpu + m_vm


class K230StudioTests(unittest.TestCase):
    def test_inspect_kmodel_v7_parses_modules_and_ratio(self):
        with tempfile.TemporaryDirectory() as tmp:
            km = Path(tmp) / "test.kmodel"
            km.write_bytes(_build_synthetic_kmodel_v7(256, 128))
            report = inspect_kmodel_v7(km)
            self.assertEqual(report["version"], 7)
            self.assertEqual(report["module_count"], 2)
            self.assertEqual([m["module"] for m in report["modules"]], ["k230", "stackvm"])
            self.assertGreater(report["kpu_bytes"], report["stackvm_bytes"])
            self.assertGreater(report["kpu_bytes_ratio"], 0.5)

    def test_dfl_last_axis_rewrite_and_parity(self):
        try:
            import numpy as np
            import onnx
            from onnx import TensorProto, helper, numpy_helper
        except ImportError:
            self.skipTest("onnx/numpy not installed in this Python interpreter")

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "dfl_sample.onnx"
            dst = Path(tmp) / "dfl_opt.onnx"
            shape_in = numpy_helper.from_array(np.array([1, 4, 16, 16], dtype=np.int64), "shape_in")
            shape_out = numpy_helper.from_array(np.array([1, 4, 16], dtype=np.int64), "shape_out")
            dfl_w = numpy_helper.from_array(np.arange(16, dtype=np.float32).reshape(1, 16, 1, 1), "model.23.dfl.conv.weight")

            nodes = [
                helper.make_node("Reshape", ["x", "shape_in"], ["rs1"], name="/model.23/dfl/Reshape"),
                helper.make_node("Transpose", ["rs1"], ["tp1"], name="/model.23/dfl/Transpose", perm=[0, 2, 1, 3]),
                helper.make_node("Softmax", ["tp1"], ["sm1"], name="/model.23/dfl/Softmax", axis=1),
                helper.make_node("Conv", ["sm1", "model.23.dfl.conv.weight"], ["cv1"], name="/model.23/dfl/conv/Conv"),
                helper.make_node("Reshape", ["cv1", "shape_out"], ["y"], name="/model.23/dfl/Reshape_1"),
            ]
            graph = helper.make_graph(
                nodes,
                "dfl_test",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64, 16])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 16])],
                initializer=[shape_in, shape_out, dfl_w],
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
            onnx.checker.check_model(model)
            onnx.save(model, str(src))

            report = audit_and_optimize_onnx(src, output_onnx=dst, optimize_dfl=True)
            self.assertTrue(report["dfl_detected"])
            self.assertTrue(report["dfl_rewritten"])
            self.assertTrue(dst.is_file())
            if report.get("parity", {}).get("status") != "skipped":
                self.assertEqual(report["parity"]["status"], "passed")
                self.assertLess(report["parity"]["max_abs_error"], 1e-4)


if __name__ == "__main__":
    unittest.main()
