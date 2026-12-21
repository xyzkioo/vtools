"""Shared optional runtime discovery helpers for vtools."""

from typing import Any


def resolve_device(value: Any) -> Any:
    """Resolve PyTorch devices without importing torch for non-model tools."""
    import torch

    text = "" if value is None else str(value).strip().lower()
    if text in {"", "auto"}:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(f"cuda:{text}" if text.isdigit() else text)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请求了 CUDA，但当前 PyTorch 没有可用的 CUDA 设备")
        count = torch.cuda.device_count()
        if device.index is not None and device.index >= count:
            raise RuntimeError(f"CUDA 设备 {device.index} 不存在；当前设备数为 {count}")
    return device
