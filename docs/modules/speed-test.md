# 性能测速与一致性

[返回模块导航](../README.md)

比较固定输入下的 PyTorch 模型调用和 TensorRT engine 调用，检查权重恢复、显存和跨后端输出。

## 入口

从仓库根目录执行，`python` 指向已准备好的目标环境；系统仅提供 `python3` 时可替换命令名。

```bash
python python/cli.py benchmark-all --help
python python/cli.py benchmark-all --config python/benchmark/config.yaml
```

## 输入与功能

配置见 [config.yaml](../../python/benchmark/config.yaml)。填写模型、adapter、设备、输入尺寸、batch、预热次数和重复次数。

| 统一子命令 | 功能与模块 |
| --- | --- |
| `python python/cli.py pytorch` | `speed.pytorch_call`、`speed.pytorch_pipeline`、`memory.pytorch_peak` |
| `python python/cli.py tensorrt` | `export.onnx`、`build.tensorrt`、`speed.tensorrt_call` |
| `python python/cli.py consistency` | `consistency.tensor`、`consistency.detection` |
| `python python/cli.py checkpoint` | `checkpoint.inspect`、`checkpoint.load_check` |

`model.parameters`、`model.flops` 用于模型规模统计。内置 adapter 支持 Ultralytics 和完整 Module checkpoint，自定义模型使用 adapter 模板。相对输入路径按 `project.root` 解析。

需要真实图片的 `speed.pytorch_pipeline` 必须提供 `benchmark.image` 或 `--source`。checkpoint 检查由 `modules.checkpoint.inspect/load_check` 控制；失败行写入结果，`benchmark.fail_on_checkpoint_inspection: true` 会停止后续阶段。

## 输出

保存后端 CSV、汇总 CSV、`run_info.json` 和按需生成的 `consistency.csv/json`。一键入口共用一个 run；ONNX/engine 使用配置指定的公共缓存。指标见 [CSV 指南](../../python/benchmark/CSV_METRICS_GUIDE.md)。

## 使用边界

`model_call`、`adapter_pipeline`、`engine_call` 的计时边界不同，比较时须对齐尺寸、batch、精度和边界。一致性通过不替代数据集精度评估。TensorRT 需要 CUDA GPU；修改模型或环境后应显式重建 engine。`--help` / `--list-modules` 支持裸标准库 Python 运行，实际执行测速时需安装 PyTorch 等对应依赖。

详细说明：[模块 README](../../python/benchmark/README.md)。
