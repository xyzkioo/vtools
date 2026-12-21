import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cli


class UnifiedCliTests(unittest.TestCase):
    def test_unknown_tool_is_rejected(self):
        self.assertEqual(cli.main(["typo"]), 2)
        self.assertEqual(cli.main(["--tool", "compression"]), 2)

    def test_default_config_is_injected_for_model_tools(self):
        captured = []

        def child_main():
            captured.extend(sys.argv)
            return 0

        module = SimpleNamespace(main=child_main)
        with patch.object(cli.importlib, "import_module", return_value=module):
            self.assertEqual(cli.main(["diagnostics"]), 0)
        child_config = captured[captured.index("--config") + 1]
        self.assertEqual(Path(child_config), cli.PYTHON_ROOT / "diagnostics" / "config" / "config.yaml")

    def test_run_directory_is_forwarded_to_child(self):
        captured = []

        def child_main():
            captured.extend(sys.argv)
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run1"
            with patch.object(cli.importlib, "import_module", return_value=SimpleNamespace(main=child_main)):
                self.assertEqual(cli.main(["--tool", "diagnostics", "--run-dir", str(run_dir)]), 0)
            self.assertEqual(Path(captured[captured.index("--run-dir") + 1]), run_dir)


if __name__ == "__main__":
    unittest.main()
