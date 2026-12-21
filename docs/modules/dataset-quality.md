# 数据集质量检查

[返回模块导航](../README.md)

训练前只读扫描本地 YOLO 检测数据集，检查图片、标签、重复图、视觉近似帧泄漏与模糊问题，无需加载模型或 Python。

## 入口

```bash
# 内置 Rust 多线程核心（推荐，无需 Python）
vtools-core dataset-check --help
vtools-core dataset-check --data /path/to/dataset/data.yaml

# 调整相似帧泄漏阈值（默认 4，设为 0 关闭）和模糊预警阈值（默认 0 关闭）
vtools-core dataset-check --data /path/to/dataset/data.yaml --near-dup-hamming 4 --min-sharpness 60
```

## 输入与功能

输入为含 `train`、`val`、`test`、`names` 的数据集 YAML。检查损坏或单色图片、缺失或空标签、非法类别和框、SHA-256 字节重复图片、跨划分精确重复与 64 位 `dHash` 感知相似帧泄漏（`split_leak_near_duplicate`），并统计类别、尺寸、框宽高比、重叠与清晰度（`blurry_image`）。

当前支持五列 YOLO 检测框标签。`--sample-count 0` 可关闭标注抽样图。CLI 的相对路径按当前工作目录解析；YAML 的 `path` 优先相对 YAML 所在目录解析，划分路径再相对数据集根目录解析。

## 输出

默认输出到数据集或 `--output-root` 指定目录，包含 `summary.json`、`issues.csv`、`report.md` 和 `samples/*.png`。error 级问题退出码为 1，扫描失败为 2；warning/info 进入报告但不使命令失败。

## 使用边界

缺失标签可能是背景图，重叠框只能作为遮挡线索，相似帧预警也需结合场景复核（如连续动作微变场景），不可直接盲删。
