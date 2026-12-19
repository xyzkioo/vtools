# 桌面工作台

[返回模块导航](../README.md)

桌面工作台现由原生 Rust（`tao` + `wry` + `axum` + `rust-embed`）实现，位于 `rust/crates/vtools-desktop/`，直接复用系统自带的 Edge WebView2（Windows）或 WebKitGTK（Linux），不再依赖 `PySide6`（Qt WebEngine）和 `PyInstaller`。

## 入口

```powershell
# 启动原生桌面窗口
.\rust\target\release\vtools-desktop.exe

# 在系统默认浏览器中预览
.\rust\target\release\vtools-desktop.exe --browser

# 无头 HTTP API 模式（适合自动化测试）
.\rust\target\release\vtools-desktop.exe --headless

# 离屏自检 WebView 渲染与桌面桥接
.\rust\target\release\vtools-desktop.exe --install-check
```

## 引擎路由

- **内置 Rust 高速引擎（无需外部 Python）**：数据集质量检查、图片批量缩放、文件名转换、以及不生成差图/HTML 的已有预测文件检测诊断，由 `vtools-desktop --run-core ...` 直接多线程执行。
- **外部 Python ML 环境**：模型推理诊断、特征/CAM 可视化、PyTorch/TensorRT 测速与一致性、NDJSON/K230 转换、视频抽帧和环境检查，统一调用 `python/cli.py <subcommand>`，自动使用用户在顶部或设置中选择的 Conda / `uv` / venv Python 解释器。

## 日志与状态

- 状态目录：开发模式默认写入仓库 `.vtools_ui/`，打包模式写入程序旁的 `user-data/`（可通过 `VTOOLS_USER_DATA` 覆盖）。
- 应用日志：`<state_dir>/logs/vtools.log.YYYY-MM-DD`（按日滚动）。
- 单次任务日志：`<state_dir>/logs/<run_id>.log`，可在“任务记录”中查看、复制或系统打开。
