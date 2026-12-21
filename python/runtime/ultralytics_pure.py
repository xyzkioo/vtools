"""Lightweight runtime shield for keeping Ultralytics strictly offline & CJK-friendly.

Design goals:
- Zero import cost (<1 ms) when `matplotlib` / `ultralytics` are not yet loaded.
- Forces `YOLO_AUTOINSTALL=false`, `YOLO_OFFLINE=true`, `ULTRALYTICS_SYNC=false`,
  `WANDB_DISABLED=true`, `COMET_DISABLE_AUTO_LOGGING=1` by default (respecting explicit caller overrides).
- Hooks `ultralytics.utils.checks` on import so older forks that ignore `YOLO_AUTOINSTALL`
  cannot trigger silent `pip install` or online PyPI version checks.
- Configures `matplotlib` sans-serif fallback to include local CJK fonts so Chinese confusion
  matrices never spam `Glyph missing from font(s) DejaVu Sans`.
"""

from __future__ import annotations

import importlib.abc
import os
import sys
from typing import Any

DEFAULT_OFFLINE_ENV = {
    "YOLO_AUTOINSTALL": "false",
    "YOLO_OFFLINE": "true",
    "ULTRALYTICS_SYNC": "false",
    "WANDB_DISABLED": "true",
    "COMET_DISABLE_AUTO_LOGGING": "1",
}

CJK_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "PingFang SC",
    "Source Han Sans SC",
]

_INSTALLED = False


def patch_matplotlib_module(module: Any) -> None:
    rc = getattr(module, "rcParams", None)
    if rc is None:
        return
    try:
        current = list(rc.get("font.sans-serif", []))
        merged = list(CJK_FONT_CANDIDATES)
        for name in current:
            if name not in merged:
                merged.append(name)
        rc["font.sans-serif"] = merged
        rc["axes.unicode_minus"] = False
    except Exception:
        pass


def patch_ultralytics_checks(module: Any) -> None:
    if getattr(module, "_vtools_pure_patched", False):
        return
    orig_req = getattr(module, "check_requirements", None)
    if callable(orig_req):
        def _safe_check_requirements(*args: Any, **kwargs: Any) -> Any:
            kwargs["install"] = False
            try:
                return orig_req(*args, **kwargs)
            except TypeError:
                kwargs.pop("install", None)
                return None

        module.check_requirements = _safe_check_requirements

    if hasattr(module, "check_version"):
        def _noop_check_version(*_args: Any, **_kwargs: Any) -> bool:
            return True

        module.check_version = _noop_check_version

    if hasattr(module, "check_font"):
        orig_font = getattr(module, "check_font")

        def _offline_check_font(font: Any = "Arial.ttf", *args: Any, **kwargs: Any) -> Any:
            if os.environ.get("YOLO_OFFLINE", "").lower() in {"1", "true", "yes"}:
                return font
            return orig_font(font, *args, **kwargs)

        module.check_font = _offline_check_font

    module._vtools_pure_patched = True


def _apply_patch(fullname: str, module: Any) -> None:
    if fullname == "matplotlib":
        patch_matplotlib_module(module)
    elif fullname == "ultralytics.utils.checks":
        patch_ultralytics_checks(module)


class _PureModeLoaderWrapper(importlib.abc.Loader):
    def __init__(self, wrapped: Any, fullname: str) -> None:
        self._wrapped = wrapped
        self._fullname = fullname

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        _apply_patch(self._fullname, module)


class _PureModeMetaFinder(importlib.abc.MetaPathFinder):
    _TARGETS = {"matplotlib", "ultralytics.utils.checks"}

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname not in self._TARGETS:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PureModeLoaderWrapper(spec.loader, fullname)
                return spec
        return None


def activate_pure_ultralytics() -> None:
    """Enable default offline / no-autoinstall guards and CJK font fallback."""
    global _INSTALLED
    for key, value in DEFAULT_OFFLINE_ENV.items():
        os.environ.setdefault(key, value)

    # Patch already-loaded modules immediately
    for name in ("matplotlib", "ultralytics.utils.checks"):
        if name in sys.modules:
            _apply_patch(name, sys.modules[name])

    if not _INSTALLED:
        sys.meta_path.insert(0, _PureModeMetaFinder())
        _INSTALLED = True
