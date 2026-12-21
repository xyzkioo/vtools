# vtools 模块介绍

本目录汇总各功能模块的用途、入口、输入输出与使用边界；完整参数以各工具 `--help` 及对应配置文档为准。

## 模块导航

| 模块 | 用途 |
| --- | --- |
| [桌面工作台](modules/workbench.md) | 原生 Rust (`tao` + `wry` + `axum`) 桌面工作台，内嵌 React 前端与 `vtools-core` 加速引擎。 |
| [统一命令行与配置](modules/entrypoints.md) | `vtools-core` 离线加速 CLI 与 `python/cli.py` 统一 ML 命令行调度入口。 |
| [数据集质量检查](modules/dataset-quality.md) | 训练前只读扫描本地 YOLO 检测数据集，检查坏图、标签、重复图与划分泄漏（Rust 多线程内置）。 |
| [检测诊断](modules/diagnostics.md) | 基于真实标注和预测定位漏检、错分类、重复框与定位偏差。 |
| [模型可视化](modules/visualization.md) | 观察指定层特征图、Grad-CAM / LayerCAM 及检测头阶段追踪。 |
| [性能测速与一致性](modules/speed-test.md) | 比较固定输入下的 PyTorch 与 TensorRT 延迟、显存、权重恢复与跨后端输出一致性。 |
| [数据与 K230 转换](modules/conversion.md) | NDJSON 转 YOLO，以及 PyTorch / ONNX / K230 `.kmodel` 转换校验。 |
| [图片、视频与文件名工具](modules/file-tools.md) | 批量缩放与安全改名（Rust 多线程内置）及视频抽帧。 |
| [环境检验](modules/environment.md) | 核对实际 Python、PyTorch、CUDA 与 Ultralytics Fork 导入路径（详见 [环境检验向导](modules/environment_guide.md)）。 |

## 其他资料

- [项目首页](../README.md)：三层架构、快速开始与构建方式。
- [Rust 工作空间说明](../rust/README.md)：`vtools-core` 与 `vtools-desktop` 详细用法。
- [模型勘误方法](模型勘误方法.md)：定位视觉模型误差的分析思路。
- [版本记录](../VERSION.md)：历史版本变更。
