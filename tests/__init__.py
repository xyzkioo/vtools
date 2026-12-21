"""Ensure `<repo>/python` is importable when running `unittest` from repo root."""

import sys
from pathlib import Path

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)
