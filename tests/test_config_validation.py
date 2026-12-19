"""Falsey YAML scalars/lists must not become default model configurations."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model_diagnostics.core.vision_benchmark_common import resolve_device as diagnostic_device
from model_visualization.core.common import load_config as load_visualization
from model_visualization.core.common import resolve_device as visualization_device
from speed_test.core.vision_benchmark_config import load_config as load_benchmark
from speed_test.core.vision_benchmark_config import get_model_entries
import yaml
from vtools_runtime.module_selection import resolve_module_selection


class ConfigShapeTests(unittest.TestCase):
    def test_blank_model_keeps_project_relative_adapter_for_cli_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text("project: {root: project}\nmodels:\n  - adapter: adapters/demo.py\n", encoding="utf-8")
            loaded = load_benchmark(config)
            with self.assertRaisesRegex(ValueError, "没有启用的模型"):
                get_model_entries(loaded)
            entry, = get_model_entries(loaded, cli_models=["new.pt"])
            self.assertEqual(Path(entry["adapter"]), config.parent / "project/adapters/demo.py")

    def test_quoted_false_does_not_enable_model(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text('models:\n  - enabled: "false"\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "enabled"):
                load_benchmark(config)

    def test_module_switches_require_yaml_booleans(self):
        with self.assertRaisesRegex(ValueError, "modules"):
            resolve_module_selection({"speed.pytorch_call": True}, yaml.safe_load("modules: null"))
        for value in ('"false"', '0', 'null'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "speed.pytorch_call"):
                resolve_module_selection({"speed.pytorch_call": True}, yaml.safe_load(f"modules:\n  speed.pytorch_call: {value}"))

    def test_device_zero_is_an_explicit_cuda_request(self):
        with patch("torch.cuda.is_available", return_value=False):
            for name, resolve in (("diagnostics", diagnostic_device), ("visualization", visualization_device)):
                with self.subTest(tool=name), self.assertRaisesRegex(RuntimeError, "CUDA"):
                    resolve(0)
                self.assertEqual(str(resolve("auto")), "cpu")

    def test_model_readers_reject_falsey_non_mapping_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            for value in ("[]", "false", "0", "''"):
                config.write_text(value, encoding="utf-8")
                for reader in (load_visualization, load_benchmark):
                    with self.subTest(value=value, reader=reader.__module__), self.assertRaisesRegex((ValueError, TypeError), "顶层"):
                        reader(config)
