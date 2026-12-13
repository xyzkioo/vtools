"""Compatibility types used by vtools-style model adapters.

The names intentionally match ``vtools/speed_test/core/vision_benchmark_common``
so an adapter can be copied between the two projects without changing its
function signatures.  The diagnostics tool only needs the input bundle and the
basic inference configuration; runtime benchmarking remains in vtools.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vtools_runtime import resolve_device as resolve_device
from vtools_runtime.input_bundle import InputBundle as InputBundle


@dataclass
class BenchmarkConfig:
    """Inference settings with the same attributes used by vtools adapters."""

    device: Any
    batch_size: int
    height: int
    width: int
    precision: str = "fp32"
    warmup: int = 30
    repeats: int = 100
    fuse: bool = False
    conf: float = 0.001
    iou: float = 0.70
    max_det: int = 3000

    @property
    def image_size(self) -> tuple[int, int]:
        return self.height, self.width


def dtype_for_precision(precision: str, device: Any) -> Any:
    """Return the torch dtype expected by the adapter template."""
    import torch

    aliases = {
        "32": "fp32",
        "float32": "fp32",
        "fp32": "fp32",
        "16": "fp16",
        "float16": "fp16",
        "half": "fp16",
        "fp16": "fp16",
        "bf16": "bf16",
        "bfloat16": "bf16",
    }
    key = str(precision).lower().strip()
    if key not in aliases:
        raise ValueError(f"不支持的精度：{precision}，可选 fp32、fp16、bf16")
    precision = aliases[key]
    if precision == "fp16":
        if getattr(device, "type", str(device).split(":", 1)[0]) != "cuda":
            raise ValueError("FP16 诊断推理需要 CUDA；CPU 请使用 fp32")
        return torch.float16
    if precision == "bf16":
        if getattr(device, "type", str(device).split(":", 1)[0]) == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("当前 CUDA 设备不支持 BF16")
        return torch.bfloat16
    return torch.float32


def normalize_precision(value: Any) -> str:
    """Normalize precision aliases accepted by the vtools config."""
    text = str(value or "fp32").strip().lower()
    aliases = {
        "32": "fp32", "float32": "fp32", "fp32": "fp32",
        "16": "fp16", "float16": "fp16", "half": "fp16", "fp16": "fp16",
        "bf16": "bf16", "bfloat16": "bf16",
    }
    if text not in aliases:
        raise ValueError(f"不支持的精度：{value}，可选 fp32、fp16、bf16")
    return aliases[text]
