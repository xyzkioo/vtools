# 检测诊断

[返回模块导航](../README.md)

基于真实标注和预测结果定位错误原因，保留逐图、逐目标和差图证据。

## 入口

```bash
# 已有预测文件（内置 Rust 核心，无需 Python）
vtools-core diagnose-eval --help
vtools-core diagnose-eval --gt gt.json --pred pred.json --output runs/diag

# 加载权重推理、渲染差图与 HTML 报告（统一 Python 入口）
python python/cli.py diagnostics --help
python python/cli.py diagnostics --config python/diagnostics/config/config.yaml
```

## 输入与功能

默认配置见 [config.yaml](../../python/diagnostics/config/config.yaml)。三种互斥模式为 `predictions_file`（已有预测）、`ultralytics_model`（加载权重生成预测）、`custom_adapter`（自定义模型），共用 `dataset.data` 和 `dataset.split`。

| 模块 ID | 用途 |
| --- | --- |
| `diagnostics.missed` | 漏检分析 |
| `diagnostics.classification` | 错分类分析 |
| `diagnostics.background` | 背景误检分析 |
| `diagnostics.duplicate` | 重复框分析 |
| `diagnostics.localization` | 定位偏差分析 |
| `diagnostics.overlap` | GT 与预测框重叠分析 |
| `diagnostics.groups` | 分组诊断统计 |
| `diagnostics.threshold_sweep` | 工作点与 FP/图预算分析 |
| `diagnostics.bootstrap` | 重采样统计分析 |
| `diagnostics.stage_comparison` | raw 与 final 预测阶段对比 |
| `output.bad_cases` / `output.images` / `output.html` | 差图清单、渲染与 HTML 报告 |

预测使用原图像素坐标 `[x1, y1, x2, y2]`、`score`、`class_id`。详细格式和指标见 [诊断文档](../../python/diagnostics/docs/README.md)。

诊断入口只接受本节及 `predict.generate`、`validation.ultralytics` 的模块 ID；测速、导出和可视化模块需在各自入口运行。

## 输出

`run_info.json` 保存配置和运行信息，`summary.json` 保存汇总及 `findings` 中的漏检分组和错分类类对，`raw_data/` 保存详细 CSV 与预测，启用渲染时差图按错误类别保存。

## 使用边界

常规 mAP/AP 和标准验证使用 Ultralytics 原生 `val`。`validation.ultralytics` 是未实现的预留开关，启用会报错。已有预测路径不加载模型；模型路径需要相应运行库，NDJSON GT 转换仍需要 Ultralytics。

详细说明：[模块 README](../../python/diagnostics/README.md)。
