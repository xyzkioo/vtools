#!/usr/bin/env python3
"""Ultralytics Fork 纯净精简工具（dry-run 默认，--apply 才会写文件并自动备份）。

保留 100% 核心能力：YAML 模型解析、自定义层接入、train / val / predict / export 与评估指标。
仅治理以下常见干扰项：
1. `ultralytics/utils/checks.py` 中的 `check_requirements` 默认 `install=True` 自动联网装包；
2. `ultralytics/utils/checks.py` 中的 `check_version` 在线 PyPI 检查；
3. `ultralytics/utils/callbacks/base.py` 或 `hub.py` 中的默认第三方遥测/HUB 回调；
4. `ultralytics/utils/plotting.py` 缺失中文字体时的 DejaVu Sans 刷屏警告。
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any


def _backup_file(repo: Path, target: Path) -> Path:
    backup_root = repo / ".vtools-slim-backup"
    rel = target.relative_to(repo)
    dst = backup_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(target, dst)
    return dst


def _patch_utils_init_py(text: str) -> tuple[str, list[str]]:
    changes: list[str] = []
    updated = text

    pat_env_bool = re.compile(r'(AUTOINSTALL\s*=\s*env_bool\(\s*["\']YOLO_AUTOINSTALL["\']\s*,\s*)True(\s*\))')
    if pat_env_bool.search(updated):
        updated = pat_env_bool.sub(r"\g<1>False\g<2>", updated, count=1)
        changes.append("AUTOINSTALL 默认值由 True 改为 False（env_bool）")

    pat_online = re.compile(r"^(ONLINE\s*=\s*is_online\(\))", re.M)
    if pat_online.search(updated):
        updated = pat_online.sub("ONLINE = False  # vtools-slim", updated, count=1)
        changes.append("关闭默认在线联网检查（ONLINE = False）")

    marker = "# vtools-slim plt CJK fallback"
    pat_plt = re.compile(r'(if rcparams is None:\s*\n\s*rcparams = \{"font\.size": 11\})')
    if marker not in updated and pat_plt.search(updated):
        replacement = (
            r'\1\n'
            f'    {marker}\n'
            '    rcparams = {\n'
            '        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"],\n'
            '        "axes.unicode_minus": False,\n'
            '        **rcparams,\n'
            '    }'
        )
        updated = pat_plt.sub(replacement, updated, count=1)
        changes.append("plt_settings 默认注入本地中文字体回退（消除混淆矩阵缺字警告）")

    return updated, changes


def _patch_checks_py(text: str) -> tuple[str, list[str]]:
    changes: list[str] = []
    updated = text

    # 1. Disable automatic pip install in check_requirements
    pat_install = re.compile(r"(def\s+check_requirements\([^\n]*\binstall\s*:\s*bool\s*=\s*)True")
    if pat_install.search(updated):
        updated = pat_install.sub(r"\g<1>False", updated, count=1)
        changes.append("check_requirements 默认 install=True 改为 False（禁止后台静默 pip install）")

    pat_install_untyped = re.compile(r"(def\s+check_requirements\([^\n]*\binstall\s*=\s*)True")
    if pat_install_untyped.search(updated):
        updated = pat_install_untyped.sub(r"\g<1>False", updated, count=1)
        changes.append("check_requirements 默认 install=True 改为 False")

    # 2. Require explicit YOLO_AUTOINSTALL=true env var even when a caller passes install=True
    pat_guard = re.compile(r"^(\s*)if install and AUTOINSTALL:(\s*#.*)?$", re.M)
    if pat_guard.search(updated) and "vtools-slim autoinstall guard" not in updated:
        updated = pat_guard.sub(
            r'\1if install and AUTOINSTALL and str(os.getenv("YOLO_AUTOINSTALL", "")).lower() in {"1", "true", "yes"}:  # vtools-slim autoinstall guard',
            updated,
            count=1,
        )
        changes.append("加锁 check_requirements：未显式设置 YOLO_AUTOINSTALL=true 时绝不执行 pip install")

    # 3. Disable online check_version/AUTOINSTALL default
    pat_auto = re.compile(r"(AUTOINSTALL\s*=\s*str\(os\.getenv\(['\"]YOLO_AUTOINSTALL['\"],\s*)(['\"]true['\"])", re.I)
    if pat_auto.search(updated):
        updated = pat_auto.sub(r'\g<1>"false"', updated, count=1)
        changes.append("YOLO_AUTOINSTALL 默认值改为 false")

    pat_online = re.compile(r"(ONLINE\s*=\s*not\s+check_online\s*\(|ONLINE\s*=\s*is_online\(\))")
    if pat_online.search(updated):
        updated = pat_online.sub("ONLINE = False  # vtools-slim", updated, count=1)
        changes.append("关闭默认在线联网检查 (ONLINE=False)")

    return updated, changes


def _patch_plotting_py(text: str) -> tuple[str, list[str]]:
    changes: list[str] = []
    updated = text
    marker = "# vtools-slim CJK font fallback"
    if marker not in updated and "import matplotlib" in updated:
        snippet = (
            f"\n{marker}\n"
            "try:\n"
            "    import matplotlib as _vtools_mpl\n"
            "    _vtools_mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'WenQuanYi Micro Hei', 'DejaVu Sans']\n"
            "    _vtools_mpl.rcParams['axes.unicode_minus'] = False\n"
            "except Exception:\n"
            "    pass\n"
        )
        updated = updated + snippet
        changes.append("追加本地中文字体回退（Microsoft YaHei / SimHei / Noto Sans CJK SC）")
    return updated, changes


def _patch_hub_callbacks(text: str) -> tuple[str, list[str]]:
    changes: list[str] = []
    updated = text
    # Guard default callback registration map if present
    pat = re.compile(r"^(\s*'hub'\s*:\s*on_.*?,?\s*)$", re.M)
    if pat.search(updated) and "# vtools-slim disabled" not in updated:
        updated = pat.sub(r"# vtools-slim disabled: \1", updated)
        changes.append("注释掉默认 Ultralytics HUB 回调")
    return updated, changes


def _patch_callbacks_base(text: str) -> tuple[str, list[str]]:
    changes: list[str] = []
    updated = text
    pat = re.compile(
        r"^(\s*)callbacks_list\.extend\(\[platform_cb,\s*clear_cb,\s*comet_cb,\s*dvc_cb,\s*mlflow_cb,\s*neptune_cb,\s*tune_cb,\s*tb_cb,\s*wb_cb\]\)",
        re.M,
    )
    if pat.search(updated) and "# vtools-slim: keep only local tensorboard" not in updated:
        updated = pat.sub(
            r"\1callbacks_list.extend([tb_cb])  # vtools-slim: keep only local tensorboard",
            updated,
            count=1,
        )
        changes.append("禁用第三方云端/遥测回调（保留本地 TensorBoard）")
    return updated, changes


def audit_or_slim_repo(repo_path: Path, apply: bool = False) -> dict[str, Any]:
    repo = Path(repo_path).expanduser().resolve()
    if not (repo / "ultralytics" / "__init__.py").is_file():
        raise ValueError(f"目标目录不是有效的 Ultralytics 仓库（缺少 ultralytics/__init__.py）：{repo}")

    targets = [
        (repo / "ultralytics" / "utils" / "__init__.py", _patch_utils_init_py),
        (repo / "ultralytics" / "utils" / "checks.py", _patch_checks_py),
        (repo / "ultralytics" / "utils" / "plotting.py", _patch_plotting_py),
        (repo / "ultralytics" / "utils" / "callbacks" / "base.py", _patch_callbacks_base),
        (repo / "ultralytics" / "utils" / "callbacks" / "hub.py", _patch_hub_callbacks),
    ]

    findings: list[dict[str, Any]] = []
    applied_files: list[str] = []

    for path, patcher in targets:
        if not path.is_file():
            continue
        original = path.read_text(encoding="utf-8", errors="replace")
        updated, changes = patcher(original)
        if not changes:
            continue
        # Validate Python syntax strictly before ever writing back
        ast.parse(updated, filename=str(path))
        entry = {
            "file": str(path),
            "changes": changes,
            "action": "would_patch" if not apply else "patched",
        }
        if apply:
            backup = _backup_file(repo, path)
            path.write_text(updated, encoding="utf-8")
            entry["backup"] = str(backup)
            applied_files.append(str(path))
        findings.append(entry)

    return {
        "repo": str(repo),
        "applied": apply,
        "findings": findings,
        "applied_files": applied_files,
        "summary": f"{'已应用' if apply else '发现'} {len(findings)} 个可精简文件",
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="精简本地 Ultralytics Fork（保留核心训练/评估/YAML/导出，去除联网装包与遥测）")
    parser.add_argument("--repo", required=True, help="本地 Ultralytics Fork 根目录（包含 ultralytics/__init__.py）")
    parser.add_argument("--apply", action="store_true", help="实际写入修改（自动备份到 .vtools-slim-backup/）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        report = audit_or_slim_repo(Path(args.repo), apply=args.apply)
        print(f"Ultralytics Fork 精简审计：{report['repo']}（{report['summary']}）")
        for item in report["findings"]:
            print(f"  [{item['action']}] {item['file']}")
            for ch in item["changes"]:
                print(f"    - {ch}")
            if "backup" in item:
                print(f"    备份：{item['backup']}")
        if not report["findings"]:
            print("  未发现需要修改的联网装包/遥测/字体项，当前仓库已处于纯净状态。")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
