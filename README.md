# vtools

> 面向视觉模型开发者的实验、诊断、测速与部署工具箱（Rust 原生工作台 & 加速核心 + Python ML 后端）。

`vtools` 把视觉模型开发中常见的“数据集干不干净、模型错在哪里、哪一层出问题、到底快不快、能不能部署”组织成一套可复查的工作流，采用清晰的三层结构：

```text
vtools/
├── frontend/               # React + Vite 前端界面（构建后直接内嵌进 vtools-desktop）
├── rust/
│   └── crates/
│       ├── vtools-core/        # 多线程 SIMD 离线加速核心（dataset-check / image-resize / filename-convert / diagnose-eval）
│       └── vtools-desktop/     # 原生 WebView2 轻量级桌面工作台（~12.6 MB，内置 frontend 与 vtools-core）
├── python/                 # 所有需要 PyTorch / Ultralytics / TensorRT / K230 / OpenCV 的 ML 工具
│   ├── cli.py                  # 唯一统一 Python 调度入口
│   ├── runtime/                # 共享运行时（Ultralytics Fork 发现、设备解析、模块选择、Adapter 模板）
│   ├── diagnostics/            # 模型推理诊断、HTML 报告与差图渲染
│   ├── visualization/          # 特征图、Grad-CAM / LayerCAM、检测阶段追踪
│   ├── benchmark/              # PyTorch / TensorRT 测速、显存、权重检查、跨后端一致性
│   ├── transform/              # NDJSON → YOLO、PyTorch → K230 .kmodel 与校验
│   ├── video/                  # 视频按间隔抽帧
│   └── env_check.py            # Python / PyTorch / Ultralytics / CUDA 环境检查
├── tests/                  # 全仓 Python 单元测试
└── docs/                   # 模块文档与方法说明
```

<p align="center">
  <img src="docs/images/vtools-main.png" width="920" alt="vtools 桌面工作台主界面">
</p>

## 功能与运行引擎分工

| 模块 | 执行引擎 | 说明 |
| --- | --- | --- |
| 桌面工作台 | **Rust (`vtools-desktop`)** | 原生系统 WebView2 / WebKitGTK + `axum` 本地 API + 内存内嵌前端 + 按日滚动 `tracing` 日志 |
| 数据集质量检查 | **Rust (`vtools-core`)** | 多线程单次读取完成坏图、标签、尺寸、SHA-256 去重、dHash 感知相似帧泄漏与模糊审计 |
| 视频智能抽帧 | **Rust (`vtools-core`) / Python** | FFmpeg（有则直走内置 Rust）或 OpenCV 窗口去糊、dHash 相似帧去重与防撞名合并 |
| 图片批量缩放 | **Rust (`vtools-core`)** | 多线程 SIMD Lanczos3（`fit` / `stretch` / `crop`）、EXIF 校正、原子写入 |
| 文件名转换 | **Rust (`vtools-core`)** | 自然排序、两阶段防环原子改名、YOLO 标签与 COCO JSON 同步备份 |
| 检测诊断（已有预测） | **Rust (`vtools-core`)** | O(N) 互斥误差归因与阈值扫描（启用差图/HTML 或加载权重时自动切至 Python） |
| 空间与权重管家 | **Rust (`vtools-core`)** | `workspace-clean` 开发垃圾审计与相同权重硬链接消重；`pt-inspect` 秒级预检 `.pt` 自定义模块 |
| 模型可视化 | **Python (`python/cli.py visualization`)** | 指定层特征图、Grad-CAM / LayerCAM、检测头阶段追踪 |
| 性能测速与一致性 | **Python (`python/cli.py pytorch / tensorrt / consistency / benchmark-all / checkpoint`)** | PyTorch / TensorRT 固定输入计时、显存、权重检查与输出一致性 |
| 数据与 K230 转换 | **Python (`python/cli.py ndjson-to-yolo / py2kmodel / k230-studio / kmodel-validate / video-extract`)** | NDJSON 转 YOLO、K230 `.kmodel` DFL 尾轴优化编译、kmodel v7 静态审计与串口真机测速 |
| Ultralytics 纯净护盾 | **Rust + Python (`slim-ultralytics`)** | 默认关闭 `YOLO_AUTOINSTALL`/遥测并挂载中文字体；支持对本地 Fork 执行可逆纯净精简 |
| 环境检查 | **Python (`python/cli.py env-check`)** | 验证所选 Python 的 PyTorch、Ultralytics Fork 实际导入路径与 CUDA |

## 快速开始

### 1. 构建与启动 Rust 桌面工作台

```powershell
# 可选：修改前端后重新构建（产物自动内嵌进 vtools-desktop）
cd frontend
npm install
npm run build

# 构建 Rust 离线核心与桌面工作台
cd ../rust
cargo test --workspace
cargo build --release --workspace

# 启动原生桌面窗口
.\target\release\vtools-desktop.exe

# 或在系统浏览器中预览 / 无头模式
.\target\release\vtools-desktop.exe --browser
.\target\release\vtools-desktop.exe --headless
```

### 2. 直接使用命令行入口

- **Rust 离线加速 CLI**（无需 Python）：
  ```powershell
  .\rust\target\release\vtools-core.exe dataset-check --data path\to\data.yaml
  .\rust\target\release\vtools-core.exe image-resize --input imgs\ --width 640 --height 640 --mode fit
  .\rust\target\release\vtools-core.exe filename-convert --dir dataset\ --dataset-format auto --dry-run
  .\rust\target\release\vtools-core.exe diagnose-eval --gt gt.json --pred pred.json --output runs\diag
  ```
- **统一 Python ML CLI**（在你的 PyTorch / `uv` / Conda 环境中执行）：
  ```bash
  python python/cli.py --help
  python python/cli.py env-check --source /path/to/ultralytics-ezcn
  python python/cli.py diagnostics --config python/diagnostics/config/config.yaml
  python python/cli.py visualization --config python/visualization/config/config.yaml
  python python/cli.py benchmark-all --config python/benchmark/config.yaml
  ```

## 接入独立 Ultralytics Fork

`vtools` 支持在外部独立维护 Ultralytics Fork，通过以下任一方式发现（按优先级）：
1. 在 YAML 的 `project.ultralytics_repo` 中指定路径；
2. 设置环境变量 `VTOOLS_ULTRALYTICS_REPO=/path/to/ultralytics-fork`；
3. 将 Fork 放在与 `vtools` 同级的目录中自动探测。

## 验证测试

```bash
# Rust 工作空间测试
cd rust && cargo test --workspace

# 全仓 Python 回归测试
python -m unittest discover -s tests -t . -v
```

更多模块详细说明见 [docs/README.md](docs/README.md) 与 [rust/README.md](rust/README.md)。
