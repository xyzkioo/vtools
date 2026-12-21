#!/usr/bin/env python3
"""vtools 统一 Python 工具调度入口。

所有需要外部 Python / PyTorch / Ultralytics / TensorRT / K230 / OpenCV 的工具均通过此入口启动：

    python python/cli.py <tool> [args...]

可用子命令：
  diagnostics     目标检测诊断（模型推理 / HTML 与差图报告）
  visualization   特征图 / Grad-CAM / LayerCAM / 检测阶段追踪
  pytorch         PyTorch 推理测速与显存统计
  tensorrt        ONNX 导出 / TensorRT 构建与测速
  consistency     PyTorch vs TensorRT 输出一致性检查
  benchmark-all   一键串行测速与一致性汇总（别名: all）
  checkpoint      模型权重结构与恢复检查
  env-check       Python / PyTorch / Ultralytics / CUDA 环境检查
  video-extract   视频按间隔抽帧
  ndjson-to-yolo  Ultralytics NDJSON 数据集转 YOLO
  py2kmodel       PyTorch 权重转 ONNX 与 K230 .kmodel
  k230-studio     K230 ONNX KPU 预检、DFL 尾轴改写、kmodel 审计与串口真机测速
  kmodel-validate ONNX 与 K230 .kmodel 输出数值校验
  slim-ultralytics Ultralytics Fork 纯净精简（去除自动联网装包与遥测）
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Callable

PYTHON_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PYTHON_ROOT.parent
for _p in (str(PYTHON_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.ultralytics_pure import activate_pure_ultralytics

activate_pure_ultralytics()


TOOLS: dict[str, tuple[str, Path | None, bool]] = {
    # command: (module_name, default_config_or_None, needs_conda_lib_path)
    "diagnostics": ("diagnostics.runner", PYTHON_ROOT / "diagnostics" / "config" / "config.yaml", False),
    "visualization": ("visualization.runner", PYTHON_ROOT / "visualization" / "config" / "config.yaml", False),
    "pytorch": ("benchmark.backends.pytorch_vision_speed_benchmark_v2", PYTHON_ROOT / "benchmark" / "config.yaml", True),
    "tensorrt": ("benchmark.backends.pytorch_vision_tensorrt_benchmark_v2", PYTHON_ROOT / "benchmark" / "config.yaml", True),
    "consistency": ("benchmark.checks.vision_consistency", PYTHON_ROOT / "benchmark" / "config.yaml", True),
    "benchmark-all": ("benchmark.run_all", PYTHON_ROOT / "benchmark" / "config.yaml", True),
    "all": ("benchmark.run_all", PYTHON_ROOT / "benchmark" / "config.yaml", True),
    "checkpoint": ("benchmark.core.vision_checkpoint_inspector", PYTHON_ROOT / "benchmark" / "config.yaml", True),
    "env-check": ("env_check", None, False),
    "video-extract": ("video.frame_extractor", None, False),
    "ndjson-to-yolo": ("transform.ndjson_to_yolo", None, False),
    "py2kmodel": ("transform.py2kmodel", None, False),
    "k230-studio": ("transform.k230_studio", None, False),
    "kmodel-validate": ("transform.PY2KM_validate", None, False),
    "slim-ultralytics": ("transform.slim_ultralytics", None, False),
}


def _print_help() -> None:
    print("用法: python python/cli.py <tool> [工具参数...]\n")
    print("可用工具:")
    for name in (
        "diagnostics",
        "visualization",
        "pytorch",
        "tensorrt",
        "consistency",
        "benchmark-all",
        "checkpoint",
        "env-check",
        "video-extract",
        "ndjson-to-yolo",
        "py2kmodel",
        "k230-studio",
        "kmodel-validate",
        "slim-ultralytics",
    ):
        print(f"  {name}")
    print("\n查看具体工具参数: python python/cli.py <tool> --help")


def _normalize_exit_code(tool: str, result: object) -> int:
    if isinstance(result, int):
        return result
    if isinstance(result, dict):
        status = str(result.get("status", "succeeded")).lower()
        return 0 if status in {"succeeded", "passed", "ok"} else 1
    if isinstance(result, list):
        accepted = {"succeeded", "passed", "ok", "skipped"}
        failed = any(
            isinstance(row, dict)
            and "status" in row
            and str(row.get("status", "")).lower() not in accepted
            for row in result
        )
        return 1 if failed else 0
    return 0


def dispatch(tool: str, forwarded_args: list[str]) -> int:
    spec = TOOLS.get(tool)
    if spec is None:
        print(f"错误：未知工具 '{tool}'，请运行 python python/cli.py --help 查看可用工具", file=sys.stderr)
        return 2
    module_name, default_config, needs_conda = spec

    args = list(forwarded_args)
    if tool in {"pytorch", "tensorrt", "consistency", "benchmark-all", "all", "checkpoint"}:
        # Normalize --weights alias to --model for benchmark backends
        args = ["--model" if item == "--weights" else item for item in args]

    if default_config is not None and "--config" not in args and not any(a in {"-h", "--help", "--list-modules"} for a in args):
        args = ["--config", str(default_config), *args]

    if needs_conda:
        from benchmark.core.vision_runtime import ensure_conda_library_path

        ensure_conda_library_path()

    old_argv = sys.argv[:]
    sys.argv = [f"vtools-{tool}", *args]
    try:
        module = importlib.import_module(module_name)
        entry: Callable[[], object] = module.main
        return _normalize_exit_code(tool, entry())
    except (ValueError, RuntimeError, TypeError, OSError, ImportError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    finally:
        sys.argv = old_argv


def _ensure_utf8_stdio() -> None:
    """Force UTF-8 console streams so Chinese --help/errors never crash on CP1252 Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in {"-h", "--help"}:
        _print_help()
        return 0
    # Support legacy `--tool <name> ...` style as well as clean `<tool> ...` subcommand
    if raw[0] == "--tool":
        if len(raw) < 2:
            print("错误：--tool 缺少工具名称", file=sys.stderr)
            return 2
        tool = raw[1]
        rest = raw[2:]
    else:
        tool = raw[0]
        rest = raw[1:]
    return dispatch(tool, rest)


if __name__ == "__main__":
    raise SystemExit(main())
