# 模型可视化与检测阶段追踪

## 入口

```bash
python model_visualization/run_visualization.py --config model_visualization/config/config.yaml
python model_visualization/run_visualization.py --list-modules
python run_tools.py --tool visualization --config model_visualization/config/config.yaml
```

默认读取 `model_visualization/config/config.yaml`。

这个目录只负责“看模型内部发生了什么”，不重复 Ultralytics 已有的训练曲线、验证指标和普通预测保存。
首版适配本仓库的 Ultralytics/YOLO26 检测模型，其他 PyTorch 模型可按 `adapters/ultralytics.py` 的边界扩展。

普通预测热图直接使用 Ultralytics 的 `visualize=True`：

```bash
yolo predict model=/absolute/path/to/best.pt source=/absolute/path/to/image.jpg visualize=True
```

本工具的 CAM 仅用于指定层、指定 raw candidate 或 final detection 的解释，或与阶段追踪结果对齐；普通 LayerCAM 不需要再跑一遍这里的 CAM 流程。

## 快速运行

在仓库根目录执行：

```bash
python -m pip install -r model_visualization/requirements.txt
# 二选一：
python -m pip install -r requirements-ultralytics.txt
# python -m pip install -e ./ultralytics-cn
python model_visualization/run_visualization.py --config model_visualization/config/config.yaml
```

配置中至少替换：

```yaml
model:
  weights: /absolute/path/to/best.pt
input:
  source: /absolute/path/to/image-or-directory
```

每次运行创建一个新的 `model_visualization/runs/runN/`，打开其中的 `index.html` 查看图片和链接。

特征图、CAM 和检测阶段追踪统一由配置中的 `modules` 控制：

```bash
python model_visualization/run_visualization.py --only visualization.features
python model_visualization/run_visualization.py --enable visualization.cam --disable visualization.stage_trace
python model_visualization/run_visualization.py --list-modules
```

显式传入 `--only ''` 表示关闭全部可视化模块，不能与 `--enable/--disable` 混用。在 `visualize` 模式下，全部关闭时无需填写 `input.source`，程序会记录跳过状态。层检查、特征图、CAM 和阶段追踪都需要可加载的 PyTorch 模型。

`mode: visualize` 下全部模块关闭时，不加载权重或执行前向传播；`run_metadata.json` 记录 `status: skipped`、`reason: no_modules` 和空图片列表。`mode: list_layers` 是独立的模型层检查，仍需要加载模型。

## 三类输出

1. **层与特征图**：`mode: list_layers` 只输出 `layers.csv`，先用它确认实际模块名；`layers.modules` 填模块名后，`features/` 保存通道图，`activations/` 保存聚合图和叠加图。
2. **CAM**：设置 `modules.visualization.cam: true`，`cam.method` 可选 `gradcam` 或 `layercam`。CAM 前向固定用 FP32；它需要梯度，运行会明显慢于普通特征图。
3. **阶段追踪**：设置 `modules.visualization.stage_trace: true`，保存 `raw_candidates.json`、`head_topk.json`、`candidates.jsonl`、`stage_summary.csv`、`stage_events.jsonl`、`final_detections.json` 和可选 `raw_arrays.npz`。每个 raw 候选都带有 `raw_index`、`source_level`、stride、网格坐标、`in_head_topk`、`in_final` 和 `filter_reason`。

YOLO26 默认选择 `one2one` 分支。选择 `one2many` 时，final 阶段调用 Ultralytics 的 NMS 并使用其 `return_idxs=True` 索引；不会通过 IoU 反推候选来源。`canonical/` 下按图片保存的 `raw_<短ID>.json` 和 `final_<短ID>.json` 可以直接作为 `model_diagnostics` 的预测输入；不再生成 `raw_predictions.json` 或 `final_predictions.json` 全量汇总文件。

所有图片相关输出都使用短 ID（如 `img_a1b2c3d4e5f6`）命名。完整逻辑 `image_id`、原始图片路径和短 ID 会写入单图 JSON、`run_metadata.json` 和 `index.html`，因此短路径仍可追溯。

## 配置边界

- 日常只修改 `modules.visualization.features`、`modules.visualization.cam` 和
  `modules.visualization.stage_trace`。
- `input.size` 当前使用固定尺寸 letterbox；记录了原图尺寸、缩放比例和 padding，叠加图会还原到原图坐标。
- `features.channels` 支持 `first`、`variance`、`explicit`；默认每层保存前 16 个通道和一个 `mean_abs` 聚合图。
- `cam.target.kind` 支持 `raw_candidate`、`final_detection`；`index` 是检测头的精确 anchor 索引，不是绘图排序后的序号。
- TensorRT 缓存仍只由 `rebuild_engine` 控制。engine 旁边的 `.build.json` 只是记录构建来源和参数，不参与自动重建，也不引入全量哈希策略。


### 与诊断工具交换预测

图片 `image_id` 使用数据集根目录下的相对路径，始终保留扩展名，例如 `images/val/a.jpg`。单图、目录和 `max_images` 子集使用同一规则。旧版不带扩展名或带 `#jpg` 的预测文件需要重新生成后再与新版诊断匹配。

标准 `images` 目录可自动识别根目录；其他布局请设置 `input.dataset_root`，或传入 `--dataset-root /path/to/dataset`。该值必须与诊断 data.yaml 解析后的 `path` 一致。YAML 中相对路径按 `project.root` 解析。自定义布局缺少根目录时会明确报错，避免生成无法匹配的结果。
