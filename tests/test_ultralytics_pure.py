"""Tests for Ultralytics pure-mode runtime guard and Fork purifier."""

import os
import sys
import tempfile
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
from transform.slim_ultralytics import audit_or_slim_repo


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

    def test_slim_ultralytics_dry_run_and_apply_with_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "ultralytics-fork"
            (repo / "ultralytics" / "utils" / "callbacks").mkdir(parents=True)
            (repo / "ultralytics" / "__init__.py").write_text("", encoding="utf-8")
            checks = repo / "ultralytics" / "utils" / "checks.py"
            checks.write_text(
                "import os\n"
                "AUTOINSTALL = str(os.getenv('YOLO_AUTOINSTALL', 'true')).lower() == 'true'\n"
                "def check_requirements(reqs, install: bool = True):\n"
                "    return install\n",
                encoding="utf-8",
            )
            plotting = repo / "ultralytics" / "utils" / "plotting.py"
            plotting.write_text("import matplotlib\n", encoding="utf-8")

            dry = audit_or_slim_repo(repo, apply=False)
            self.assertEqual(len(dry["findings"]), 2)
            self.assertIn("install: bool = True", checks.read_text(encoding="utf-8"))

            applied = audit_or_slim_repo(repo, apply=True)
            self.assertEqual(len(applied["applied_files"]), 2)
            self.assertIn("install: bool = False", checks.read_text(encoding="utf-8"))
            self.assertTrue((repo / ".vtools-slim-backup" / "ultralytics" / "utils" / "checks.py").is_file())

            # Idempotent re-scan
            rescan = audit_or_slim_repo(repo, apply=False)
            self.assertEqual(len(rescan["findings"]), 0)


if __name__ == "__main__":
    unittest.main()
