"""Unified python/cli.py entrypoints must start cleanly without PYTHONPATH."""

import os
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "python" / "cli.py"


class DirectEntrypointTests(unittest.TestCase):
    def test_unified_cli_tools_start_without_pythonpath(self):
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        cases = (
            ("diagnostics", "--list-modules"),
            ("visualization", "--list-modules"),
            ("pytorch", "--list-modules"),
            ("tensorrt", "--list-modules"),
            ("benchmark-all", "--list-modules"),
            ("ndjson-to-yolo", "--help"),
            ("k230-studio", "--help"),
            ("slim-ultralytics", "--help"),
            ("env-check", "--help"),
            ("video-extract", "--help"),
        )
        for tool, option in cases:
            with self.subTest(tool=tool):
                result = subprocess.run(
                    [sys.executable, str(CLI), tool, option],
                    cwd=ROOT,
                    env=environment,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
