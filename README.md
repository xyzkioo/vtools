# vtools

[![Release](https://img.shields.io/github/v/release/xyzkioo/vtools?label=release)](https://github.com/xyzkioo/vtools/releases/latest)
[![CI & Dual-Platform Release](https://github.com/xyzkioo/vtools/actions/workflows/ci-and-release.yml/badge.svg)](https://github.com/xyzkioo/vtools/actions/workflows/ci-and-release.yml)
![Platform](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Ubuntu%20amd64-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> 把视觉模型开发里最耗时间的「数据体检 → 误差拆解 → 速度对比 → 端侧落地」串成一套清爽、可复查的工作台。

训练一个 YOLO 模型本身只需要一行 `train.py`，真正拖慢进度的往往是训练之外的脏活累活：

- **数据集看起来很大，其实藏着雷**：视频抽帧混进大量运动模糊帧，或者同一段视频的相邻帧被拆进 `train` 和 `val`，导致验证集 `mAP` 虚高、一上实机就掉链子。
- **指标掉了，但不知道错在哪**：只有一个冷冰冰的总分，分不清到底是漏检、错分类、框偏了、NMS 没压住重复框，还是好框在检测头某一步被提前筛掉了。
- **魔改模型和环境容易打架**：带自定义层（比如 `extra_modules`）的 `.pt` 权重换个目录就 `ModuleNotFoundError`；旧版 Ultralytics 还会悄悄联网 `pip install`，一不小心就把本地 CUDA 版 PyTorch 给冲掉了。
- **测速口径对不上**：不同脚本有的测纯前向、有的含预处理和 NMS，FPS 差出一大截；转完 ONNX / TensorRT 后精度有没有悄悄漂移也没底。
- **端侧部署踩算子黑盒**：往 CanMV K230 编 `.kmodel` 时，YOLO DFL 头的非末维 `Softmax` 会退回 CPU（StackVM），帧率暴跌却找不到卡在哪一段。

**`vtools`** 就是为了专治这些问题做的：它用 **Rust 原生桌面壳 + 多线程加速核心**（复用系统 Edge WebView2 / WebKitGTK，安装包仅 **~7 MB**）把高频离线工具做到装完即跑，深度学习推理和转换则直接挂载你现有的 Conda / `uv` 环境与自定义 Ultralytics Fork——**不重复造训练轮子，也不折腾你的环境**。

<p align="center">
  <img src="docs/images/vtools-main.png" width="920" alt="vtools 桌面工作台主界面">
</p>

## 界面一览

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/diagnostics.png" alt="检测误差诊断界面"><br>
      <strong>检测误差诊断</strong>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/visualization.png" alt="特征与 CAM 可视化界面"><br>
      <strong>特征 / CAM / 检测头追踪</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/pytorch-benchmark.png" alt="PyTorch 与 TensorRT 测速界面"><br>
      <strong>固定口径性能测速</strong>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/results-preview.png" alt="运行结果预览界面"><br>
      <strong>运行记录与报告预览</strong>
    </td>
  </tr>
</table>

## 工作流闭环

```mermaid
flowchart LR
    A["原始视频与标注"] --> B["1. 数据入库与防泄漏\n(video-extract / dataset-check)"]
    B --> C["模型训练\n(Ultralytics / 自定义 Fork)"]
    C --> D["2. 误差拆解与网络透视\n(diagnostics / visualization)"]
    D --> E["3. 同口径测速与一致性\n(pytorch / tensorrt / consistency)"]
    E --> F["4. K230 编译与真机测速\n(k230-studio)"]
    G["5. 权重预检 / 纯净护盾 / 空间消重\n(pt-inspect / slim-ultralytics / workspace-clean)"] -.-> C
    G -.-> D
    G -.-> E
```

---

## 30 秒快速上手

### 方式一：直接装桌面版（推荐）

前往 [GitHub Releases](https://github.com/xyzkioo/vtools/releases/latest) 下载对应系统的安装包：

- **Windows x64**：双击 `vtools-*-windows-x64-setup.exe`（约 7.1 MB）安装。支持应用内检查更新与断点续传，覆盖升级会自动保留 `user-data/` 中的配置与运行记录。
- **Ubuntu / Debian amd64**：下载 `.deb` 后执行：
  ```bash
  sudo apt install ./vtools_*_amd64.deb
  ```

### 开箱能跑什么？什么时候才需要 Python？

| 运行方式 | 涵盖工具 | 依赖要求 |
| --- | --- | --- |
| **内置直跑（Rust 多线程核心）** | 数据集质量与相似帧泄漏体检、图片 SIMD 批量缩放、防环安全改名（同步 YOLO / COCO）、已有预测文件的误差评估、`.pt` 权重自定义模块秒级预检、工作区清理与重复权重硬链接消重、智能视频抽帧（需本机有 FFmpeg） | **零 Python 依赖**，装完即用 |
| **挂载外部 Python 环境** | 加载权重推理诊断与差图渲染、特征图 / Grad-CAM / 检测头追踪、PyTorch / TensorRT 测速与一致性对比、NDJSON 数据集转换、nncase 编译 `.kmodel` 与串口测速 | 在工作台顶部或「设置」里选中你现有的 Conda / `uv` / venv `python` 即可，**只调用、不改动你的环境** |

---

## 它具体能帮你做什么？

### 1. 数据准备与训练前体检：把模糊帧和“假高分”拦在训练前
- **智能视频抽帧（`video-extract --smart`）**：按时间窗口用拉普拉斯方差挑最清晰的一帧，自动过滤运动模糊画面，并用 64 位 `dHash` 跳过静止重复帧；多视频合并时自动防撞名，并生成 `ingest_manifest.json` 方便溯源。
- **数据集质量与跨划分泄漏检查（`dataset-check`）**：多线程单次扫完坏图、纯色图、越界/非法 YOLO 标签和 SHA-256 字节重复，同时用感知哈希抓出“同一段视频前后两帧分别进了 `train` 和 `val`/`test`”的视觉近似泄漏（`split_leak_near_duplicate`）。
- **SIMD 批量缩放与防环改名（`image-resize` / `filename-convert`）**：支持 `fit` / `stretch` / `crop` 与 EXIF 方向校正；两阶段原子改名自动同步 YOLO 标签和 COCO JSON，并支持 `--dry-run` 预演。

### 2. 误差诊断与网络透视：不只看 mAP，看清“错在哪、死在哪一层”
- **互斥误差归因（`diagnostics` / `diagnose-eval`）**：把所有错误严格拆成 **漏检、错分类、定位偏差、重复框、背景误检** 五类，附带置信度工作点扫描、重叠框分析、逐图差图渲染和可交互 HTML 报告。既能直接跑权重，也能喂已有预测 JSON 或自定义 Adapter。
- **层级激活与检测头追踪（`visualization`）**：看任意指定层的特征图、针对具体候选框或最终框生成 Grad-CAM / LayerCAM，并追踪检测头 **raw candidates → top-k → NMS final** 的留存过程。

### 3. 同口径测速与跨后端一致性：选型和写论文有据可查
- **严格区分计时边界（`pytorch` / `tensorrt` / `benchmark-all`）**：分开记录 `model_call`（纯张量前向）与 `adapter_pipeline`（含读图、预处理、推理与 NMS 的完整流程），输出中位数、P90、FPS、参数量和峰值显存增量 CSV。
- **跨后端输出对比（`consistency`）**：用同一组输入校验 PyTorch 与 ONNX / TensorRT 的张量误差和检测框匹配度，避免半精度或引擎重建后精度悄悄漂移。

### 4. CanMV K230 端侧部署闭环（`k230-studio`）：专治算子退回 CPU 掉帧
- **ONNX KPU 亲和度预检与 DFL 自动改写**：自动定位 YOLO DFL 头在非末维做 `Softmax` 导致的 KPU 不亲和问题，等价改写为 **`Softmax(axis=-1) + MatMul`** 并跑 ONNX Runtime 数值一致性校验（`py2kmodel` 默认开启）。
- **`.kmodel` v7 静态段审计**：不用上板就能拆开 `.kmodel` 二进制结构，直接算出 **KPU 硬件加速与 StackVM（CPU 软回退）的字节占比**。
- **串口分块直传与真机测速**：传入 `--port COMx` 自动推送模型到 CanMV K230，分开测出固定张量纯 KPU 极限帧率和实时摄像头全链路分阶段耗时（P50 / P90），并给出瓶颈建议。

### 5. 魔改 YOLO 环境护盾与工作区减负
- **独立 Ultralytics Fork 发现与纯净护盾（`slim-ultralytics`）**：支持通过 YAML `project.ultralytics_repo`、环境变量 `VTOOLS_ULTRALYTICS_REPO` 或同级目录自动发现自定义 Fork（如 [`ultralytics-ezcn`](https://github.com/xyzkioo/ultralytics-ezcn)）。运行时自动关闭静默 `pip install`、屏蔽第三方云端遥测回调并补齐本地中文字体回退（告别混淆矩阵缺字刷屏）；也能对本地 Fork 执行带自动备份的一键源码精简。
- **`.pt` 权重自定义模块秒级预检（`pt-inspect`）**：纯 Rust 静态扫描 Pickle 依赖模块，在拉起 Python 前自动定位并挂载自定义模块路径（如 `extra_modules`），缺失依赖直接拦截报错，省得等半天再 `ModuleNotFoundError`。
- **工作区清理与权重硬链接消重（`workspace-clean`）**：默认只读扫描孤立临时目录、误塞进 `runs/` 的虚拟环境和重复 `.pt` 权重；加 `--apply` 后用同卷硬链接把多份相同权重合并成一份物理存储，不影响任何实验路径读取。

---

## 命令行速查

桌面端背后的所有能力都可以直接脚本化调用。

### Rust 离线核心（`vtools-core`，无需 Python）

```powershell
# 数据集体检（含坏图、标签、SHA-256 去重、跨划分相似帧泄漏与模糊预警）
vtools-core dataset-check --data path\to\data.yaml --min-sharpness 60

# 智能视频抽帧（需本机安装 FFmpeg：窗口挑最清晰帧 + dHash 去重 + 防撞名）
vtools-core video-extract --input raw_videos\ --output-dir frames\ --smart --every-n 8 --dedup-hamming 6

# SIMD 批量缩放 & 防环原子改名预览
vtools-core image-resize --input imgs\ --width 640 --height 640 --mode fit
vtools-core filename-convert --dir dataset\ --dataset-format auto --dry-run

# 已有预测文件的检测误差归因
vtools-core diagnose-eval --gt gt.json --pred pred.json --output runs\diag

# 秒级预检 .pt 权重的自定义模块依赖
vtools-core pt-inspect --weights weights\best.pt

# 工作区垃圾与重复权重体检（默认只读预演，确认无误再加 --apply）
vtools-core workspace-clean --root .
```

### 统一 Python ML 入口（`python python/cli.py`）

```bash
# 检查实际导入的 Python、PyTorch、CUDA 与 Ultralytics Fork 路径
python python/cli.py env-check --source /path/to/ultralytics-ezcn

# 检测诊断 / 特征与 CAM 可视化 / 一键测速与一致性
python python/cli.py diagnostics --config python/diagnostics/config/config.yaml
python python/cli.py visualization --config python/visualization/config/config.yaml
python python/cli.py benchmark-all --config python/benchmark/config.yaml

# K230 预检、DFL 尾轴改写、kmodel 审计与串口真机测速
python python/cli.py k230-studio --input best.pt --audit-only
python python/cli.py k230-studio --input best.kmodel --port COM7

# NDJSON 数据集转 YOLO / 本地 Ultralytics Fork 纯净精简预演
python python/cli.py ndjson-to-yolo --input dataset.ndjson --output out_dataset
python python/cli.py slim-ultralytics --repo /path/to/ultralytics-ezcn
```

---

## 配套生态与定位边界

| 项目 | 分工 |
| --- | --- |
| [Ultralytics](https://github.com/ultralytics/ultralytics) / [`ultralytics-ezcn`](https://github.com/xyzkioo/ultralytics-ezcn) | 常规训练、模型 YAML 定义、基础验证与标准导出 |
| **`vtools`（本仓库）** | 数据入库与防泄漏、误差归因、网络可视化、同口径测速、K230 部署闭环与环境/空间治理 |
| [`v_compression`](https://github.com/xyzkioo/v_compression) | 独立的模型压缩工具（结构化剪枝、量化、知识蒸馏实验） |

---

## 项目结构与从源码构建

```text
vtools/
├── frontend/               # React + Vite 界面（构建后直接内嵌进桌面端二进制）
├── rust/
│   └── crates/
│       ├── vtools-core/    # 多线程 SIMD 离线核心
│       ├── vtools-desktop/ # 原生 WebView2 / WebKitGTK 桌面工作台
│       └── vtools-xtask/   # 版本同步、目录包组装、Windows 安装包与 Linux .deb 打包
├── python/                 # 统一调度入口 cli.py 及各 ML 工具模块
├── packaging/              # Inno Setup 6 脚本与 Linux .desktop 描述
├── tests/                  # Python 回归测试
└── docs/                   # 模块说明、勘误方法与界面截图
```

```powershell
# 1. 构建前端（产物自动嵌入 vtools-desktop）
cd frontend && npm ci && npm run build

# 2. 运行测试并构建 Rust 发布产物
cd ../rust
cargo test --workspace
cargo build --release -p vtools-core -p vtools-desktop

# 3. 打包分发（Windows 需安装 Inno Setup 6；Linux 需安装 dpkg-dev）
cargo xtask sync-version --version 0.6.0
cargo xtask bundle
cargo xtask installer        # Windows：生成 dist/vtools-*-windows-x64-setup.exe + .sha256
# cargo xtask deb --arch amd64  # Linux：生成 dist/vtools_*_amd64.deb + .sha256
```

运行 Python 回归测试：

```bash
python -m unittest discover -s tests -t . -v
```

> 推送 `v*` 标签后，[CI & Dual-Platform Release](.github/workflows/ci-and-release.yml) 会自动完成 Ubuntu / Windows 双平台校验、安装包构建与 GitHub Release 发布。

## 延伸阅读

- [模块文档导航](docs/README.md) — 各工具的输入输出、参数说明与使用边界
- [Rust 工作空间说明](rust/README.md) — `vtools-core` 与 `vtools-desktop` 架构细节
- [模型勘误方法](docs/模型勘误方法.md) — 系统化定位视觉模型误差的分析思路
- [版本记录](VERSION.md) · [MIT 许可证](LICENSE)
