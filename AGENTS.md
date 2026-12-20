# AGENTS.md

本文件是 `vtools` 仓库的 AI coding agent 和协作者编辑指南。

## 项目架构

`vtools` 采用三层结构，职责边界清晰：

- **`frontend/`**：React + TypeScript + Vite 前端，构建产物 `frontend/dist/` 由 `vtools-desktop` 通过 `rust-embed` 直接编入二进制。
- **`rust/`**：Cargo workspace，包含：
  - `crates/vtools-core`：多线程 SIMD 离线加速核心（`dataset-check`、`image-resize`、`filename-convert`、`diagnose-eval`）。
  - `crates/vtools-desktop`：原生桌面工作台（`tao` + `wry` WebView2/WebKitGTK + `axum` 本地 API + 内置 `vtools-core` + `tracing` 按日滚动日志）。
- **`python/`**：所有依赖 PyTorch / Ultralytics / TensorRT / K230 / OpenCV 的 ML 工具，通过唯一入口 `python/cli.py` 调度：
  - `python/runtime/`：公共运行时（`ultralytics` Fork 发现、设备解析、`InputBundle`、`module_selection`、`benchmark_common`、Adapter 模板）。
  - `python/diagnostics/`：模型推理检测诊断、差图和 HTML 报告（配置 `python/diagnostics/config/config.yaml`）。
  - `python/visualization/`：特征图、CAM 与阶段追踪（配置 `python/visualization/config/config.yaml`）。
  - `python/benchmark/`：PyTorch/TensorRT 测速、checkpoint 检查与一致性（配置 `python/benchmark/config.yaml`）。
  - `python/transform/`：NDJSON 转 YOLO、K230 `.kmodel` 转换与校验。
  - `python/video/`：视频抽帧。
  - `python/env_check.py`：环境检查。

Ultralytics Fork 是同级独立仓库，不属于 `vtools` 的源码提交范围。

## 核心原则

1. **先搜索再修改**：复用现有 `python/cli.py`、`python/runtime/` 与 `vtools-core`，不要创建重复的薄包装入口。
2. **在行为 owner 处修复**：桌面/本地 API/内置加速问题改 `rust/`，前端改 `frontend/`，ML 推理/可视化/测速改 `python/`。
3. **配置、代码与文档同步**：改动模块 ID、配置路径或 CLI 参数时同步更新 YAML、Rust `catalog.rs`/`tasks.rs` 和文档。
4. **失败必须可见**：禁止把导入错误、配置错误、写入失败或子任务失败静默吞掉。
5. **原子写与不改用户输入**：生成物写入 `runs/` 或用户指定目录；不提交真实数据集、私有权重、运行报告、IDE 配置或构建缓存。

## 真实入口速查

| 功能 | 入口 | 默认配置 |
| --- | --- | --- |
| 桌面工作台 | `rust/target/release/vtools-desktop.exe`（支持 `--browser` / `--headless` / `--install-check`） | 内嵌前端与 `vtools-core` |
| Rust 离线加速 CLI | `rust/target/release/vtools-core.exe <dataset-check\|image-resize\|filename-convert\|diagnose-eval\|video-extract\|pt-inspect\|workspace-clean>` | — |
| 统一打包工具 | `cd rust && cargo xtask <sync-version\|bundle\|installer\|deb>` | `dist/` |
| 统一 Python ML 入口 | `python python/cli.py <tool> [args...]` | 各工具默认配置 |
| 检测诊断 | `python python/cli.py diagnostics` | `python/diagnostics/config/config.yaml` |
| 模型可视化 | `python python/cli.py visualization` | `python/visualization/config/config.yaml` |
| 性能测速与一致性 | `python python/cli.py <pytorch\|tensorrt\|consistency\|benchmark-all\|checkpoint>` | `python/benchmark/config.yaml` |
| 数据与 K230 转换 | `python python/cli.py <ndjson-to-yolo\|py2kmodel\|k230-studio\|kmodel-validate\|video-extract>` | — |
| Ultralytics 纯净精简 | `python python/cli.py slim-ultralytics` | 默认只读预演 |
| 环境检验 | `python python/cli.py env-check` | — |

## 验证命令

```bash
# Rust 单元测试与 Release 构建
cd rust && cargo test --workspace && cargo build --release --workspace

# 前端类型检查与构建
cd frontend && npm run build

# 全仓 Python 单元测试
python -m unittest discover -s tests -t . -v
```
