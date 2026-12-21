# vtools Rust Workspace (`vtools-core` + `vtools-desktop`)

`rust/` 目录包含 `vtools` 的原生 Rust 加速核心与轻量级桌面工作台：

- **`crates/vtools-core` (`vtools-core.exe`)**：无外部依赖、多线程（`rayon` + SIMD）离线加速核心，覆盖 4 个高频 CPU/磁盘密集型工具：
  - `dataset-check`：Ultralytics YOLO 检测数据集只读质量检查（单次读取完成 SHA-256 去重、图像解码、纯色检测、YOLO 标注校验、抽样图渲染）
  - `image-resize`：多线程 SIMD Lanczos3 批量缩放（支持 EXIF 方向校正、`fit`/`stretch`/`crop`、透明图白底合成、原子写入）
  - `filename-convert`：自然排序、模板重命名、两阶段防环原子改名与回滚、YOLO 标签与 COCO JSON 同步备份
  - `diagnose-eval`：框架无关目标检测诊断引擎（支持 Canonical / COCO / Ultralytics YAML，O(N) 互斥误差归因、阈值扫描、重叠对分析）
- **`crates/vtools-desktop` (`vtools-desktop.exe`)**：原生轻量级桌面工作台，完全替代 `PySide6`（379 MB Qt WebEngine）+ `PyInstaller`：
  - `tao` + `wry`：复用系统自带 Edge WebView2（Windows）或 WebKitGTK（Linux）
  - `axum` + `rust-embed`：本地 `127.0.0.1` 随机端口 + 会话 Token 鉴权，直接内存内嵌已构建的 React 前端 `frontend/dist`
  - **内置 `vtools-core` 执行**：`dataset_quality`、`data/resize`、`data/filename` 与纯预测文件 `diagnostics` 直接由内置 Rust 引擎通过 `--run-core` 子进程执行，无需外部 Python；PyTorch / Ultralytics / Grad-CAM / TensorRT / K230 / NDJSON / 视频抽帧统一通过 `python/cli.py` 调用用户选择的外部 Python / `uv` / Conda 环境
  - **双通道日志系统**：终端 + `<state_dir>/logs/vtools.log.YYYY-MM-DD` 按日滚动日志（`tracing` + `tracing-appender`），每次任务独立落盘 `<state_dir>/logs/<run_id>.log`

## 构建方式

使用 `rust_build` 环境构建：

```powershell
cd d:\Tools\Vtools\repo\rust
conda run --no-capture-output -n rust_build cargo test --workspace
conda run --no-capture-output -n rust_build cargo build --release --workspace
```

产物位于：
- `rust/target/release/vtools-desktop.exe`（约 12.5 MB，桌面工作台，内嵌 React 前端与 `vtools-core`）
- `rust/target/release/WebView2Loader.dll`（约 162 KB，Windows GNU 构建由 `build.rs` 自动复制到同目录，需与 `vtools-desktop.exe` 放在一起；若用 MSVC 构建则静态链接无需此 DLL）
- `rust/target/release/vtools-core.exe`（约 7.3 MB，独立无头命令行工具，零第三方 DLL 依赖）

## 运行方式

```powershell
# 启动原生 WebView2 桌面窗口
.\target\release\vtools-desktop.exe

# 在系统默认浏览器中打开
.\target\release\vtools-desktop.exe --browser

# 无头模式（仅启动本地 API 并打印 URL）
.\target\release\vtools-desktop.exe --headless

# 离屏启动自检（校验 WebView2 渲染与桌面桥接）
.\target\release\vtools-desktop.exe --install-check

# 直接运行内置 Rust 离线工具
.\target\release\vtools-core.exe dataset-check --data path\to\data.yaml
.\target\release\vtools-core.exe image-resize --input imgs\ --width 640 --height 640 --mode fit
.\target\release\vtools-core.exe filename-convert --dir dataset\ --dataset-format auto --dry-run
.\target\release\vtools-core.exe diagnose-eval --gt gt.json --pred pred.json --output out\
```
