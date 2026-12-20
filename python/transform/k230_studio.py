#!/usr/bin/env python3
"""K230 Edge-Studio: ONNX KPU 预检、DFL 尾轴自动改写、静态 kmodel v7 审计与串口真机测速闭环。

所有重依赖（onnx / onnxruntime / nncase / numpy / PIL / serial / mpremote）均采用延迟导入，
确保裸 Python 环境中 `--help` 与离线 `.kmodel` 头部审计可零依赖运行。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# KPU 友好度静态预警算子
_KPU_UNFRIENDLY_OPS = {
    "NonMaxSuppression": "NMS 在 K230 上无法由 KPU 加速，建议导出时设 nms=False 并使用板端 aidemo 原生后处理",
    "GridSample": "GridSample 可能导致 nncase 回退到 StackVM CPU 执行，影响帧率",
    "TopK": "TopK 属于 CPU 侧排序算子，建议放到后处理阶段执行",
}

# 嵌入板端执行的 CanMV K230 分阶段测速脚本
_BOARD_PROFILER_SCRIPT = r'''
import gc, json, time

def summarize(values):
    ordered = sorted(values)
    count = len(ordered)
    mid = count // 2
    median = ordered[mid] if count % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    return {
        "p50_ms": median / 1000.0,
        "p95_ms": ordered[(95 * count + 99) // 100 - 1] / 1000.0,
        "mean_ms": sum(ordered) / count / 1000.0,
    }

def profile_result(samples, total, clocks):
    return {
        "frames": len(total),
        "fps": 1000000.0 * len(total) / max(clocks, 1),
        "wall_ms": clocks / 1000.0,
        "phases": {k: summarize(v) for k, v in samples.items()},
    }

def release(obj):
    fn = getattr(obj, "release", None)
    if fn:
        fn()

def make_ai2d(nn, np, width, height, size):
    ratio = min(size / width, size / height)
    nw, nh = int(width * ratio), int(height * ratio)
    left = (size - nw) // 2
    top = (size - nh) // 2
    ai2d = nn.ai2d()
    ai2d.set_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)
    ai2d.set_pad_param(True, [0, 0, 0, 0, top, size - nh - top, left, size - nw - left], 0, [128, 128, 128])
    ai2d.set_resize_param(True, nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
    return ai2d, ai2d.build([1, 3, height, width], [1, 3, size, size])

def run_bench(cfg):
    import nncase_runtime as nn
    import ulab.numpy as np
    path = cfg["model"]
    size = int(cfg["size"])
    classes = int(cfg["classes"])
    warmup = int(cfg["warmup"])
    frames = int(cfg["frames"])
    shape = (1, 3, size, size)
    kpu = nn.kpu()
    try:
        kpu.load_kmodel(path)
        fixed = nn.from_numpy(np.zeros(shape, dtype=np.uint8))
        kpu.set_input_tensor(0, fixed)
        for _ in range(warmup):
            kpu.run()
        samples = [0] * frames
        t0 = time.ticks_us()
        for i in range(frames):
            s = time.ticks_us()
            kpu.run()
            samples[i] = time.ticks_diff(time.ticks_us(), s)
        elapsed = time.ticks_diff(time.ticks_us(), t0)
        isolated = profile_result({"model_run": samples}, samples, elapsed)
        out_shape = list(kpu.get_output_tensor(0).to_numpy().shape)
        isolated["output_shape"] = out_shape
        report = {"model": path, "input": list(shape), "warmup": warmup, "model_run_fixed_tensor": isolated}
        print("K230_MODEL_RUN " + json.dumps(report))

        if cfg.get("camera", True):
            import aidemo
            from media.media import MediaManager
            from media.sensor import CAM_CHN_ID_1, Sensor
            cw = int(cfg.get("camera_width", 640))
            ch = int(cfg.get("camera_height", 360))
            conf = float(cfg.get("confidence", 0.25))
            iou = float(cfg.get("nms_iou", 0.70))
            max_boxes = int(cfg.get("max_boxes", 100))
            gc_every = int(cfg.get("gc_every", 120))
            size_hw = [size, size]
            model_input = kpu.get_input_tensor(0)
            phases = ("capture", "tensor_wrap", "ai2d", "model_run", "output_read",
                      "output_layout_copy", "native_nms", "gc", "capture_to_boxes", "loop")
            ps = {p: [0] * frames for p in phases}
            counts = [0] * frames
            ai2d = builder = sensor = None
            started = inited = False
            try:
                ai2d, builder = make_ai2d(nn, np, cw, ch, size)
                sensor = Sensor()
                sensor.reset()
                sensor.set_framesize(width=cw, height=ch, chn=CAM_CHN_ID_1)
                sensor.set_pixformat(Sensor.RGBP888, chn=CAM_CHN_ID_1)
                MediaManager.init()
                inited = True
                sensor.run()
                started = True
                gc.collect()
                l0 = 0
                for i in range(-warmup, frames):
                    a = time.ticks_us()
                    if i == 0:
                        l0 = a
                    frame = sensor.snapshot(chn=CAM_CHN_ID_1)
                    b = time.ticks_us()
                    tin = nn.from_numpy(frame.to_numpy_ref())
                    c = time.ticks_us()
                    builder.run(tin, model_input)
                    d = time.ticks_us()
                    kpu.run()
                    e = time.ticks_us()
                    out = kpu.get_output_tensor(0).to_numpy()
                    f = time.ticks_us()
                    cand = out[0].transpose().copy()
                    g = time.ticks_us()
                    dets = aidemo.yolov8_det_postprocess(cand, size_hw, size_hw, size_hw, classes, conf, iou, max_boxes)
                    h = time.ticks_us()
                    cnt = len(dets[0]) if len(dets) else 0
                    dets = cand = out = tin = frame = None
                    if gc_every and (i + 1) % gc_every == 0:
                        gs = time.ticks_us()
                        gc.collect()
                        j = time.ticks_us()
                        gd = time.ticks_diff(j, gs)
                    else:
                        j = time.ticks_us()
                        gd = 0
                    if i >= 0:
                        vals = (time.ticks_diff(b, a), time.ticks_diff(c, b), time.ticks_diff(d, c),
                                time.ticks_diff(e, d), time.ticks_diff(f, e), time.ticks_diff(g, f),
                                time.ticks_diff(h, g), gd, time.ticks_diff(h, a), time.ticks_diff(j, a))
                        for k, v in zip(phases, vals):
                            ps[k][i] = v
                        counts[i] = cnt
                le = time.ticks_diff(time.ticks_us(), l0)
            finally:
                if started:
                    sensor.stop()
                release(builder)
                release(ai2d)
                if inited:
                    time.sleep_ms(50)
                    MediaManager.deinit()
            live = profile_result(ps, ps["loop"], le)
            live["camera_input"] = [cw, ch]
            live["frames_with_detections"] = sum(1 for x in counts if x)
            live["boxes"] = sum(counts)
            report["live"] = live
        print("K230_BENCH " + json.dumps(report))
    finally:
        release(kpu)
        gc.collect()
        shrink = getattr(nn, "shrink_memory_pool", None)
        if shrink:
            shrink()

run_bench(K230_CONFIG)
'''


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _next_run_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    max_n = 0
    for entry in root.iterdir():
        if entry.is_dir() and entry.name.startswith("run"):
            tail = entry.name[3:]
            if tail.isdigit():
                max_n = max(max_n, int(tail))
    run_dir = root / f"run{max_n + 1}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _tensor_shape_list(value_info: Any) -> list[int | str]:
    dims: list[int | str] = []
    if not value_info.type.HasField("tensor_type"):
        return dims
    for d in value_info.type.tensor_type.shape.dim:
        if d.HasField("dim_value"):
            dims.append(int(d.dim_value))
        elif d.HasField("dim_param"):
            dims.append(str(d.dim_param))
        else:
            dims.append("?")
    return dims


def _get_attr(node: Any, name: str, default: Any = None) -> Any:
    for attr in node.attribute:
        if attr.name == name:
            if attr.type == 2:  # INT
                return int(attr.i)
            if attr.type == 7:  # INTS
                return [int(x) for x in attr.ints]
            if attr.type == 1:  # FLOAT
                return float(attr.f)
    return default


def _find_dfl_subgraph(model: Any, np: Any, numpy_helper: Any) -> dict[str, Any] | None:
    """结构化匹配 YOLO DFL `Reshape -> Transpose -> Softmax(非尾轴) -> Conv(1x1, 0..15) -> Reshape`。"""
    nodes = list(model.graph.node)
    producer: dict[str, Any] = {}
    for n in nodes:
        for out in n.output:
            if out:
                producer[out] = n
    initializers = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    expected_bins = np.arange(16, dtype=np.float32)

    for conv in nodes:
        if conv.op_type != "Conv" or len(conv.input) < 2:
            continue
        weight_name = conv.input[1]
        if weight_name not in initializers:
            continue
        w_arr = np.asarray(initializers[weight_name], dtype=np.float32)
        if w_arr.size != 16 or not np.allclose(w_arr.reshape(-1), expected_bins):
            continue
        sm = producer.get(conv.input[0])
        if sm is None or sm.op_type != "Softmax":
            continue
        axis = _get_attr(sm, "axis", -1)
        if axis in (-1, 3):
            continue
        # Look for optional Transpose + Reshape upstream and Reshape downstream
        tp = producer.get(sm.input[0])
        if tp is None or tp.op_type != "Transpose":
            continue
        rs_in = producer.get(tp.input[0])
        if rs_in is None or rs_in.op_type != "Reshape":
            continue
        # Find direct consumer Reshape
        rs_out = next(
            (n for n in nodes if n.op_type == "Reshape" and len(n.input) >= 2 and n.input[0] == conv.output[0]),
            None,
        )
        if rs_out is None:
            continue
        return {
            "reshape_in": rs_in,
            "transpose": tp,
            "softmax": sm,
            "conv": conv,
            "reshape_out": rs_out,
            "weight_name": weight_name,
            "weight_array": w_arr,
            "softmax_axis": axis,
            "transpose_perm": _get_attr(tp, "perm", []),
        }
    return None


def _letterbox_rgb(img: Any, target_size: int, color: tuple[int, int, int] = (128, 128, 128)) -> Any:
    from PIL import Image

    w, h = img.size
    scale = min(target_size / w, target_size / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), color)
    canvas.paste(resized, ((target_size - nw) // 2, (target_size - nh) // 2))
    return canvas


def audit_and_optimize_onnx(
    onnx_path: Path,
    output_onnx: Path | None = None,
    optimize_dfl: bool = True,
    verify_images: list[Path] | None = None,
    input_size: int = 320,
) -> dict[str, Any]:
    """静态审计 ONNX 图的 K230 KPU 亲和度，可选将 DFL Softmax 改写至尾轴并校验数值一致性。"""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    src = Path(onnx_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"未找到 ONNX 文件：{src}")

    model = onnx.load(str(src))
    inputs = [{"name": i.name, "shape": _tensor_shape_list(i)} for i in model.graph.input]
    outputs = [{"name": o.name, "shape": _tensor_shape_list(o)} for o in model.graph.output]

    inferred_classes: int | None = None
    if outputs and len(outputs[0]["shape"]) == 3 and isinstance(outputs[0]["shape"][1], int) and outputs[0]["shape"][1] > 4:
        inferred_classes = outputs[0]["shape"][1] - 4

    op_counts: dict[str, int] = {}
    warnings: list[str] = []
    for n in model.graph.node:
        op_counts[n.op_type] = op_counts.get(n.op_type, 0) + 1
        if n.op_type in _KPU_UNFRIENDLY_OPS:
            msg = f"算子 {n.op_type} ({n.name}): {_KPU_UNFRIENDLY_OPS[n.op_type]}"
            if msg not in warnings:
                warnings.append(msg)

    for inp in inputs:
        if any(not isinstance(d, int) or d <= 0 for d in inp["shape"]):
            warnings.append(f"输入 {inp['name']} 含动态维度 {inp['shape']}；K230 编译器要求固定静态输入形状")

    non_last_softmax = []
    for n in model.graph.node:
        if n.op_type == "Softmax":
            axis = _get_attr(n, "axis", -1)
            if axis != -1:
                non_last_softmax.append({"name": n.name, "axis": axis})

    dfl = _find_dfl_subgraph(model, np, numpy_helper)
    report: dict[str, Any] = {
        "source_onnx": str(src),
        "source_sha256": _sha256_file(src),
        "node_count": len(model.graph.node),
        "inputs": inputs,
        "outputs": outputs,
        "inferred_classes": inferred_classes,
        "non_last_axis_softmax": non_last_softmax,
        "warnings": warnings,
        "dfl_detected": dfl is not None,
        "dfl_rewritten": False,
        "output_onnx": str(src),
    }

    if dfl is None:
        if non_last_softmax:
            warnings.append(f"发现 {len(non_last_softmax)} 个非尾轴 Softmax，但未匹配到标准 DFL 结构")
        return report

    if not optimize_dfl:
        warnings.append(
            f"检测到可优化的 DFL 非尾轴 Softmax (axis={dfl['softmax_axis']}, node={dfl['softmax'].name})，但当前已禁用自动改写"
        )
        return report

    old_nodes = list(model.graph.node)
    removal_names = {
        dfl["reshape_in"].name,
        dfl["transpose"].name,
        dfl["softmax"].name,
        dfl["conv"].name,
        dfl["reshape_out"].name,
    }
    removal_ids = {id(dfl[k]) for k in ("reshape_in", "transpose", "softmax", "conv", "reshape_out")}
    prefix = "vtools_dfl_"
    new_dfl_nodes = [
        helper.make_node("Reshape", list(dfl["reshape_in"].input), [prefix + "shaped"], name=prefix + "reshape"),
        helper.make_node(
            "Transpose",
            [prefix + "shaped"],
            [prefix + "bins_last"],
            name=prefix + "transpose",
            perm=[0, 1, 3, 2],
        ),
        helper.make_node(
            "Softmax",
            [prefix + "bins_last"],
            [prefix + "probs"],
            name=prefix + "softmax",
            axis=-1,
        ),
        helper.make_node(
            "MatMul",
            [prefix + "probs", prefix + "weights"],
            [prefix + "integral"],
            name=prefix + "matmul",
        ),
        helper.make_node(
            "Reshape",
            [prefix + "integral", dfl["reshape_out"].input[1]],
            list(dfl["reshape_out"].output),
            name=prefix + "boxes",
        ),
    ]

    delta = []
    inserted = False
    for node in old_nodes:
        if id(node) == id(dfl["reshape_out"]) and not inserted:
            delta.extend(new_dfl_nodes)
            inserted = True
        if id(node) not in removal_ids and (not node.name or node.name not in removal_names):
            delta.append(node)
    if not inserted:
        delta.extend(new_dfl_nodes)

    del model.graph.node[:]
    model.graph.node.extend(delta)

    used_inputs = {item for node in delta for item in node.input}
    new_inits = [init for init in model.graph.initializer if init.name in used_inputs]
    new_inits.append(
        numpy_helper.from_array(
            np.asarray(dfl["weight_array"], dtype=np.float32).reshape(16, 1),
            prefix + "weights",
        )
    )
    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    del model.graph.value_info[:]

    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)

    dst = Path(output_onnx).expanduser().resolve() if output_onnx else src.with_name(f"{src.stem}-dfl-lastaxis.onnx")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        onnx.save(model, str(tmp))
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)

    report["dfl_rewritten"] = True
    report["dfl_original_softmax_axis"] = dfl["softmax_axis"]
    report["output_onnx"] = str(dst)
    report["output_sha256"] = _sha256_file(dst)
    report["output_node_count"] = len(model.graph.node)

    # Optional ONNXRuntime numerical parity check
    try:
        import onnxruntime as ort
    except ImportError:
        report["parity"] = {"status": "skipped", "reason": "未安装 onnxruntime"}
        return report

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    s_old = ort.InferenceSession(str(src), sess_options=opts, providers=["CPUExecutionProvider"])
    s_new = ort.InferenceSession(str(dst), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name_old = s_old.get_inputs()[0].name
    in_name_new = s_new.get_inputs()[0].name

    batches: list[Any] = []
    if verify_images:
        from PIL import Image

        for img_path in verify_images[:8]:
            try:
                with Image.open(img_path) as raw:
                    lb = _letterbox_rgb(raw.convert("RGB"), input_size)
                batches.append(np.ascontiguousarray(np.asarray(lb, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0))
            except OSError:
                continue
    if not batches:
        shape = [d if isinstance(d, int) and d > 0 else input_size for d in inputs[0]["shape"]]
        if len(shape) == 4:
            rng = np.random.default_rng(0)
            batches.append(rng.random(shape, dtype=np.float32))

    max_box_err = 0.0
    max_score_err = 0.0
    max_abs_err = 0.0
    for batch in batches:
        old_out = s_old.run(None, {in_name_old: batch})[0]
        new_out = s_new.run(None, {in_name_new: batch})[0]
        if old_out.shape != new_out.shape:
            raise RuntimeError(f"DFL 改写后输出形状不一致：{old_out.shape} != {new_out.shape}")
        diff = np.abs(old_out - new_out)
        max_abs_err = max(max_abs_err, float(diff.max()))
        if old_out.ndim == 3 and old_out.shape[1] > 4:
            max_box_err = max(max_box_err, float(np.abs(old_out[:, :4] - new_out[:, :4]).max()))
            max_score_err = max(max_score_err, float(np.abs(old_out[:, 4:] - new_out[:, 4:]).max()))
    passed = max_abs_err < 1e-2 and max_score_err < 1e-5
    report["parity"] = {
        "status": "passed" if passed else "warning",
        "samples": len(batches),
        "max_abs_error": max_abs_err,
        "max_box_error": max_box_err,
        "max_score_error": max_score_err,
    }
    return report


def inspect_kmodel_v7(kmodel_path: Path) -> dict[str, Any]:
    """解析 .kmodel 二进制头与模块表（重点支持 nncase v7 的 k230 KPU / stackvm 字节占比统计）。"""
    path = Path(kmodel_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"未找到 kmodel 文件：{path}")
    data = path.read_bytes()
    file_size = len(data)
    if file_size < 32:
        raise ValueError(f"kmodel 文件过小（{file_size} 字节）：{path}")

    magic, version, flags, alignment, module_count, entry_module, entry_function, _reserved = struct.unpack_from("<8I", data, 0)
    if magic != 0x4B4D444C:
        raise ValueError(f"非有效 kmodel 文件（magic=0x{magic:08X}）：{path}")

    result: dict[str, Any] = {
        "kmodel_path": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "file_bytes": file_size,
        "version": version,
        "flags": flags,
        "alignment": alignment,
        "module_count": module_count,
        "entry_module": entry_module,
        "entry_function": entry_function,
        "modules": [],
        "kpu_bytes": 0,
        "stackvm_bytes": 0,
        "kpu_bytes_ratio": 0.0,
    }

    if version != 7:
        result["note"] = f"当前仅深度解析 kmodel v7，本文件版本为 v{version}"
        return result

    cursor = 32
    kpu_bytes = 0
    stackvm_bytes = 0
    modules_info: list[dict[str, Any]] = []
    for _ in range(module_count):
        if cursor + 40 > file_size:
            raise ValueError(f"kmodel v7 模块头越界（offset={cursor}）")
        tag, runtime_rev, ns, nf, _mod_reserved, mod_size = struct.unpack_from("<16s4IQ", data, cursor)
        kind = tag.split(b"\x00", 1)[0].decode("ascii", errors="replace")
        if cursor + mod_size > file_size or mod_size < 40:
            raise ValueError(f"kmodel v7 模块 '{kind}' 长度异常（size={mod_size}）")

        pos = cursor + 40
        for _fn in range(nf):
            if pos + 32 > cursor + mod_size:
                raise ValueError(f"kmodel v7 函数头越界（module={kind}）")
            _params, _secs, _pc, _width, total = struct.unpack_from("<2I3Q", data, pos)
            if total < 32 or pos + total > cursor + mod_size:
                raise ValueError(f"kmodel v7 函数描述长度异常（total={total}）")
            pos += total

        sections: dict[str, int] = {}
        for _sc in range(ns):
            if pos + 56 > cursor + mod_size:
                raise ValueError(f"kmodel v7 段头越界（module={kind}）")
            sec_name, _sflags, _sres, declared, _start, width, _memory = struct.unpack_from("<16s2I4Q", data, pos)
            label = sec_name.split(b"\x00", 1)[0].decode("ascii", errors="replace")
            sections[label] = int(width)
            if declared < 56 or pos + declared > cursor + mod_size:
                raise ValueError(f"kmodel v7 段描述长度异常（section={label}, declared={declared}）")
            pos += declared

        if kind == "k230" or "kpu" in kind.lower():
            kpu_bytes += int(mod_size)
        elif kind == "stackvm":
            stackvm_bytes += int(mod_size)

        modules_info.append(
            {
                "module": kind,
                "runtime_version": int(runtime_rev),
                "function_count": int(nf),
                "module_bytes": int(mod_size),
                "sections": sections,
            }
        )
        cursor += int(mod_size)

    denom = max(kpu_bytes + stackvm_bytes, 1)
    result["modules"] = modules_info
    result["kpu_bytes"] = kpu_bytes
    result["stackvm_bytes"] = stackvm_bytes
    result["kpu_bytes_ratio"] = round(kpu_bytes / denom, 4)
    return result


def _resolve_serial_port(port: str) -> str:
    if port.lower() != "auto":
        return port
    try:
        from serial.tools import list_ports
    except ImportError as exc:
        raise RuntimeError("自动探测串口需要 pyserial；请安装 pyserial 或显式指定 --port COM7") from exc
    ports = list(list_ports.comports())
    preferred = [
        p.device
        for p in ports
        if any(
            kw in f"{p.description} {p.manufacturer} {p.hwid}".lower()
            for kw in ("k230", "kendryte", "canaan", "canmv", "usb serial", "cdc")
        )
    ]
    if len(preferred) == 1:
        return preferred[0]
    if len(preferred) > 1:
        raise RuntimeError(f"发现多个疑似 K230 串口：{', '.join(preferred)}；请通过 --port 明确指定")
    if len(ports) == 1:
        return ports[0].device
    raise RuntimeError(f"未自动识别到 K230 串口（当前串口：{', '.join(p.device for p in ports) or '无'}）")


def _read_ack(transport: Any, prefix: bytes, timeout: float = 15.0) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        byte = transport.serial.read(1)
        if not byte:
            continue
        buf.extend(byte)
        if byte != b"\n":
            continue
        line = bytes(buf).strip()
        if line.startswith(prefix):
            return line
        buf.clear()
    raise RuntimeError(f"等待板端响应 {prefix!r} 超时，残留数据：{bytes(buf)!r}")


def board_serial_benchmark(
    kmodel_path: Path,
    port: str,
    size: int,
    classes: int,
    board_dir: str = "/sdcard/vtools_bench",
    camera: bool = True,
    camera_width: int = 640,
    camera_height: int = 360,
    warmup: int = 12,
    frames: int = 100,
    timeout: int = 90,
) -> dict[str, Any]:
    """通过串口向 CanMV K230 上传 kmodel 并运行分阶段测速探针（不修改 /sdcard/main.py）。"""
    try:
        from mpremote.transport_serial import SerialTransport
    except ImportError as exc:
        raise RuntimeError(
            "真机串口上传与测速需要 mpremote（以及 pyserial）。"
            f"请执行: {sys.executable} -m pip install mpremote pyserial"
        ) from exc

    resolved_port = _resolve_serial_port(port)
    src = Path(kmodel_path).expanduser().resolve()
    payload = src.read_bytes()
    local_sha = hashlib.sha256(payload).hexdigest()
    remote_path = f"{board_dir.rstrip('/')}/{src.name}"

    transport = SerialTransport(resolved_port, timeout=0.5)
    block_size = 4096
    try:
        transport.enter_raw_repl(soft_reset=False)
        transport.use_raw_paste = False
        transport.exec(
            f"import os\n"
            f"parts = {board_dir!r}.strip('/').split('/')\n"
            f"cur = ''\n"
            f"for p in parts:\n"
            f"    cur = cur + '/' + p\n"
            f"    try: os.mkdir(cur)\n"
            f"    except OSError: pass\n"
        )
        upload_code = (
            "import sys, micropython, hashlib\n"
            "micropython.kbd_intr(-1)\n"
            "try:\n"
            f"    chunk = bytearray({block_size})\n"
            f"    count = {len(payload)}\n"
            "    h = hashlib.sha256()\n"
            f"    with open({remote_path!r}, 'wb') as out:\n"
            "        print('TRANSFER_READY')\n"
            "        for start in range(0, count, len(chunk)):\n"
            "            expected = min(count - start, len(chunk))\n"
            "            view = memoryview(chunk)\n"
            "            got = 0\n"
            "            while got < expected:\n"
            "                n = sys.stdin.buffer.readinto(view[got:expected])\n"
            "                if n: got += n\n"
            "            out.write(view[:expected])\n"
            "            h.update(view[:expected])\n"
            "            print('TRANSFER_ACK', start + expected)\n"
            "    print('TRANSFER_SHA', h.digest().hex())\n"
            "finally:\n"
            "    micropython.kbd_intr(3)\n"
        )
        transport.exec_raw_no_follow(upload_code)
        _read_ack(transport, b"TRANSFER_READY")
        t0 = time.monotonic()
        for off in range(0, len(payload), block_size):
            block = payload[off : off + block_size]
            transport.serial.write(block)
            ack = _read_ack(transport, b"TRANSFER_ACK")
            if int(ack.split()[1]) != off + len(block):
                raise RuntimeError(f"串口分片校验异常：{ack!r}")
        sha_line = _read_ack(transport, b"TRANSFER_SHA", timeout=20.0).decode("ascii", errors="replace")
        remote_sha = sha_line.split()[-1].strip().lower()
        _, errs = transport.follow(10)
        if errs:
            raise RuntimeError(errs.decode("utf-8", errors="replace"))
        if remote_sha != local_sha:
            raise RuntimeError(f"板端 SHA-256 不一致：本地 {local_sha} != 板端 {remote_sha}")
        upload_seconds = round(time.monotonic() - t0, 2)

        cfg = {
            "model": remote_path,
            "size": size,
            "classes": classes,
            "camera": camera,
            "camera_width": camera_width,
            "camera_height": camera_height,
            "warmup": warmup,
            "frames": frames,
        }
        probe = f"K230_CONFIG = {json.dumps(cfg)}\n" + _BOARD_PROFILER_SCRIPT
        transport.exec_raw_no_follow(probe)
        lines: list[str] = []
        buf = bytearray()

        def on_byte(b: bytes) -> None:
            if b != b"\x04":
                buf.extend(b)
            if b == b"\n":
                line = buf.decode("utf-8", errors="replace").rstrip()
                print(line, flush=True)
                lines.append(line)
                buf.clear()

        _, errs = transport.follow(timeout, on_byte)
        if errs:
            raise RuntimeError(errs.decode("utf-8", errors="replace"))

        bench: dict[str, Any] | None = None
        for line in lines:
            if line.startswith("K230_BENCH "):
                bench = json.loads(line[len("K230_BENCH ") :])
        if bench is None:
            raise RuntimeError("板端未返回 K230_BENCH 结果行")

        bench["port"] = resolved_port
        bench["upload_seconds"] = upload_seconds
        bench["remote_sha256"] = remote_sha

        # 瓶颈诊断建议
        hints: list[str] = []
        live_phases = bench.get("live", {}).get("phases", {})
        loop_mean = live_phases.get("loop", {}).get("mean_ms", 0.0)
        if loop_mean > 0:
            layout_ms = live_phases.get("output_layout_copy", {}).get("mean_ms", 0.0)
            model_ms = live_phases.get("model_run", {}).get("mean_ms", 0.0)
            if layout_ms / loop_mean > 0.08:
                hints.append(f"output_layout_copy 占单帧 {layout_ms / loop_mean * 100:.1f}%（{layout_ms:.2f} ms），建议减少输出 anchor 数或使用单 stride 检头")
            if model_ms / loop_mean > 0.70:
                hints.append(f"model_run 占单帧 {model_ms / loop_mean * 100:.1f}%（{model_ms:.2f} ms），建议降低输入分辨率或剪枝/蒸馏")
        bench["diagnosis"] = hints
        return bench
    finally:
        if getattr(transport, "in_raw_repl", False):
            try:
                transport.exit_raw_repl()
            except Exception:
                pass
        transport.close()


def _write_markdown_report(path: Path, summary: dict[str, Any]) -> None:
    lines = ["# K230 Edge-Studio 报告", ""]
    lines.append(f"- 输入文件：`{summary.get('input')}`")
    lines.append(f"- 目标尺寸：`{summary.get('size')}`")
    lines.append("")

    if "onnx_audit" in summary:
        oa = summary["onnx_audit"]
        lines.extend(["## ONNX 预检与 DFL 改写", ""])
        lines.append(f"- 节点数：{oa.get('node_count')} → {oa.get('output_node_count', oa.get('node_count'))}")
        lines.append(f"- 推断类别数：{oa.get('inferred_classes')}")
        lines.append(f"- 检测到 DFL 非尾轴 Softmax：{oa.get('dfl_detected')}；已改写：{oa.get('dfl_rewritten')}")
        if oa.get("parity"):
            lines.append(f"- 数值一致性：{json.dumps(oa['parity'], ensure_ascii=False)}")
        for w in oa.get("warnings", []):
            lines.append(f"- 警告：{w}")
        lines.append("")

    if "kmodel_audit" in summary:
        ka = summary["kmodel_audit"]
        lines.extend(["## kmodel 静态审计", ""])
        lines.append(f"- 文件：`{ka.get('kmodel_path')}`（{ka.get('file_bytes', 0) / (1024 * 1024):.2f} MB，v{ka.get('version')}）")
        lines.append(f"- KPU 字节占比：{ka.get('kpu_bytes_ratio', 0) * 100:.2f}%（kpu={ka.get('kpu_bytes', 0)}, stackvm={ka.get('stackvm_bytes', 0)}）")
        for m in ka.get("modules", []):
            lines.append(f"  - 模块 `{m['module']}`：{m['module_bytes']} B，函数 {m['function_count']} 个，段 {m['sections']}")
        lines.append("")

    if "board_benchmark" in summary:
        bb = summary["board_benchmark"]
        lines.extend(["## K230 真机串口测速", ""])
        lines.append(f"- 串口：`{bb.get('port')}`（上传耗时 {bb.get('upload_seconds')} s）")
        iso = bb.get("model_run_fixed_tensor", {})
        if iso:
            lines.append(f"- 纯模型 KPU：{iso.get('fps', 0):.2f} FPS（p50={iso.get('phases', {}).get('model_run', {}).get('p50_ms', 0):.2f} ms）")
        live = bb.get("live", {})
        if live:
            lines.append(f"- 实时相机管线：{live.get('fps', 0):.2f} FPS")
        for h in bb.get("diagnosis", []):
            lines.append(f"- 瓶颈建议：{h}")
        lines.append("")

    _atomic_write_text(path, "\n".join(lines))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="K230 Edge-Studio：ONNX KPU 预检、DFL 尾轴自动改写、kmodel v7 静态审计与串口真机测速"
    )
    parser.add_argument("--input", "-i", required=True, help="输入文件：.pt、.onnx 或 .kmodel")
    parser.add_argument("--output-dir", "-o", help="输出目录；默认写入 runs/k230_studio/runN")
    parser.add_argument("--calib-dir", help="nncase INT8 量化校准图片目录（编译 .pt/.onnx 为 .kmodel 时必填）")
    parser.add_argument("--size", type=int, default=320, help="输入边长（默认 320）")
    parser.add_argument("--samples", type=int, default=64, help="校准图片数量（默认 64）")
    parser.add_argument("--no-optimize-dfl", action="store_true", help="禁用 DFL Softmax 尾轴自动改写")
    parser.add_argument("--audit-only", action="store_true", help="仅做 ONNX 审计/改写或 kmodel 静态审计，不执行 nncase 量化")
    parser.add_argument("--port", help="CanMV K230 串口（如 COM7 或 auto）；留空仅离线运行")
    parser.add_argument("--classes", type=int, help="检测类别数（留空时尝试从 ONNX 输出形状自动推断）")
    parser.add_argument("--no-camera", action="store_true", help="真机测速仅跑固定张量 KPU，不打开摄像头")
    parser.add_argument("--frames", type=int, default=100, help="真机测速帧数（默认 100）")
    parser.add_argument("--warmup", type=int, default=12, help="真机预热帧数（默认 12）")
    parser.add_argument("--rebuild", action="store_true", help="覆盖已有 ONNX / kmodel")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    src = Path(args.input).expanduser().resolve()
    if not src.is_file():
        print(f"错误：输入文件不存在：{src}", file=sys.stderr)
        return 1

    run_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else _next_run_dir(Path.cwd() / "runs" / "k230_studio")
    run_dir.mkdir(parents=True, exist_ok=True)
    suffix = src.suffix.lower()
    summary: dict[str, Any] = {
        "input": str(src),
        "size": args.size,
        "output_dir": str(run_dir),
    }

    verify_images: list[Path] = []
    if args.calib_dir and Path(args.calib_dir).is_dir():
        verify_images = sorted(
            p for p in Path(args.calib_dir).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )[:8]

    kmodel_path: Path | None = None
    inferred_classes: int | None = args.classes

    try:
        if suffix in {".pt", ".pth"}:
            from transform import py2kmodel

            onnx_path = run_dir / f"{src.stem}.onnx"
            py2kmodel.export_onnx(str(src), str(onnx_path), target_size=args.size, rebuild=args.rebuild, optimize_dfl=False)
            opt_onnx = run_dir / f"{src.stem}-dfl-lastaxis.onnx"
            audit = audit_and_optimize_onnx(
                onnx_path,
                output_onnx=opt_onnx,
                optimize_dfl=not args.no_optimize_dfl,
                verify_images=verify_images,
                input_size=args.size,
            )
            summary["onnx_audit"] = audit
            if inferred_classes is None:
                inferred_classes = audit.get("inferred_classes")
            if not args.audit_only:
                if not args.calib_dir:
                    raise ValueError("编译 .kmodel 需要提供 --calib-dir 校准图片目录（或加 --audit-only 仅做预检）")
                kmodel_path = run_dir / f"{src.stem}.kmodel"
                py2kmodel.quantize(
                    audit["output_onnx"],
                    str(kmodel_path),
                    calib_dir=args.calib_dir,
                    target_size=args.size,
                    calib_samples=args.samples,
                    rebuild=args.rebuild,
                )
        elif suffix == ".onnx":
            opt_onnx = run_dir / f"{src.stem}-dfl-lastaxis.onnx"
            audit = audit_and_optimize_onnx(
                src,
                output_onnx=opt_onnx,
                optimize_dfl=not args.no_optimize_dfl,
                verify_images=verify_images,
                input_size=args.size,
            )
            summary["onnx_audit"] = audit
            if inferred_classes is None:
                inferred_classes = audit.get("inferred_classes")
            if not args.audit_only:
                if not args.calib_dir:
                    raise ValueError("量化 .onnx 到 .kmodel 需要提供 --calib-dir 校准图片目录（或加 --audit-only 仅做预检）")
                from transform import py2kmodel

                kmodel_path = run_dir / f"{src.stem}.kmodel"
                py2kmodel.quantize(
                    audit["output_onnx"],
                    str(kmodel_path),
                    calib_dir=args.calib_dir,
                    target_size=args.size,
                    calib_samples=args.samples,
                    rebuild=args.rebuild,
                )
        elif suffix == ".kmodel":
            kmodel_path = src
        else:
            raise ValueError(f"不支持的输入格式：{suffix}（支持 .pt / .pth / .onnx / .kmodel）")

        if kmodel_path is not None and kmodel_path.is_file():
            kmodel_audit = inspect_kmodel_v7(kmodel_path)
            summary["kmodel_audit"] = kmodel_audit
            print(
                f"[kmodel 审计] v{kmodel_audit['version']} | 大小 {kmodel_audit['file_bytes'] / (1024 * 1024):.2f} MB | "
                f"KPU 占比 {kmodel_audit['kpu_bytes_ratio'] * 100:.1f}%"
            )

            if args.port:
                cls_count = inferred_classes if inferred_classes is not None else 80
                bench = board_serial_benchmark(
                    kmodel_path,
                    port=args.port,
                    size=args.size,
                    classes=cls_count,
                    camera=not args.no_camera,
                    warmup=args.warmup,
                    frames=args.frames,
                )
                summary["board_benchmark"] = bench

        _atomic_write_text(run_dir / "k230_report.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        _write_markdown_report(run_dir / "k230_report.md", summary)
        print(f"本次运行目录：{run_dir}")
        return 0
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
