"""Tests for Ultralytics pure-mode runtime guard."""

import os
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from runtime.ultralytics_pure import (
    DEFAULT_OFFLINE_ENV,
    activate_pure_ultralytics,
    patch_matplotlib_module,
    patch_ultralytics_checks,
)


class UltralyticsPureTests(unittest.TestCase):
    def test_runtime_shield_sets_offline_env_and_blocks_autoinstall(self):
        activate_pure_ultralytics()
        for key in DEFAULT_OFFLINE_ENV:
            self.assertIn(key, os.environ)

        seen = {}
        fake_checks = types.ModuleType("ultralytics.utils.checks")

        def fake_req(reqs, install=True):
            seen["install"] = install
            return True

        fake_checks.check_requirements = fake_req
        fake_checks.check_version = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not call"))
        patch_ultralytics_checks(fake_checks)
        fake_checks.check_requirements(["onnx"], install=True)
        self.assertFalse(seen["install"])
        self.assertTrue(fake_checks.check_version("8.0.0", "9.0.0"))

        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.rcParams = {"font.sans-serif": ["DejaVu Sans"], "axes.unicode_minus": True}
        patch_matplotlib_module(fake_mpl)
        self.assertIn("Microsoft YaHei", fake_mpl.rcParams["font.sans-serif"])
        self.assertFalse(fake_mpl.rcParams["axes.unicode_minus"])


if __name__ == "__main__":
    unittest.main()
