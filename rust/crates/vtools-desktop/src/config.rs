use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use serde::Serialize;
use serde_json::{Map, Number, Value};

use vtools_core::util::atomic_write_text;

pub const SIZE_FIELDS: &[&str] = &["dataset.input_size", "benchmark.input_size", "input.size"];
pub const STRING_LIST_FIELDS: &[&str] = &[
    "project.python_paths",
    "layers.modules",
    "pytorch.precisions",
    "consistency.input_names",
];

#[derive(Debug, Clone, Serialize)]
pub struct ConfigField {
    pub path: String,
    pub value: Value,
    pub kind: String,
    pub hint: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConfigDocument {
    pub path: String,
    pub text: String,
    pub data: Value,
    pub fields: Vec<ConfigField>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PatchedConfig {
    pub text: String,
    pub data: Value,
    pub fields: Vec<ConfigField>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SavedConfig {
    pub path: String,
    pub data: Value,
}

fn lookup_hint(normalized: &str) -> Option<&'static str> {
    match normalized {
        "schema_version" => Some("配置格式版本，通常无需修改。"),
        "mode" => Some("运行模式；具体可选值见当前工具说明。"),
        "project.root" => Some("项目根目录；相对路径按此 YAML 所在目录解析。"),
        "project.python_paths" => Some("额外 Python 模块目录，多个目录用逗号分隔。"),
        "project.ultralytics_repo" => Some("Ultralytics Fork 源码目录；留空自动查找。"),
        "run.enabled" => Some("是否为本次运行创建独立结果目录。"),
        "run.root" => Some("结果目录的父目录，相对 project.root 解析。"),
        "run.name" => Some("运行目录名；auto 自动分配，避免覆盖已有结果。"),
        "model.name" => Some("报告中显示的模型名称。"),
        "model.adapter" => Some("模型加载方式，如 torch、ultralytics 或自定义 adapter。"),
        "model.weights" => Some("模型权重路径，相对 project.root 或填写绝对路径。"),
        "model.factory" => Some("自定义模型构造函数入口；普通权重可留空。"),
        "model.task" => Some("模型任务，如 detect（检测）、classify（分类）。"),
        "model.device" => Some("运行设备：auto 自动选择，也可填 cpu 或 cuda:0。"),
        "model.precision" => Some("推理精度：fp32 或 fp16；CAM 使用 FP32。"),
        "model.fuse" => Some("是否融合卷积和归一化层。"),
        "model.enabled" => Some("是否处理这个模型。"),
        "dataset.data" => Some("数据集 data.yaml 路径，相对 project.root 解析。"),
        "dataset.split" => Some("数据集划分：train、val 或 test。"),
        "dataset.input_size" => Some("评估和测速输入尺寸，按高、宽填写，如 640,640；数字越大越占显存。"),
        "predictions_file.name" => Some("报告中显示的预测来源名称。"),
        "predictions_file.predictions" => Some("已有预测文件路径，相对 project.root 解析。"),
        "predictions_file.pred_format" => Some("预测格式；auto 自动识别。"),
        "custom_adapter.adapter" => Some("自定义检测 adapter 的 Python 文件路径。"),
        "benchmark.device" => Some("运行设备：auto、cpu 或 cuda:0。"),
        "benchmark.input_size" => Some("模型输入尺寸，按高、宽填写，如 640,640。"),
        "benchmark.batch_size" => Some("每次推理的图片数；增大会增加显存占用。"),
        "benchmark.precision" => Some("推理精度，如 fp32 或 fp16。"),
        "benchmark.warmup" => Some("正式计时前的预热次数。"),
        "benchmark.repeats" => Some("正式计时次数；越多越稳定，也越耗时。"),
        "benchmark.fuse" => Some("是否融合卷积和归一化层。"),
        "benchmark.fuse_model" => Some("测速前是否融合模型中的卷积和归一化层。"),
        "benchmark.image" => Some("测速输入图片、视频或图片目录；纯模型调用可留空。"),
        "benchmark.conf" => Some("推理置信度阈值；越低保留的候选框越多。"),
        "benchmark.iou" => Some("NMS 的 IoU 阈值，用于过滤重复检测框。"),
        "benchmark.max_det" => Some("每张图片最多保留的检测框数量。"),
        "benchmark.fail_on_checkpoint_inspection" => Some("权重检查失败时是否立即终止。"),
        "export.path" => Some("模型导出路径；留空使用当前运行目录。"),
        "input.source" => Some("可视化输入图片或图片目录，相对 project.root 解析。"),
        "input.dataset_root" => Some("非标准图片目录布局的数据集根目录；通常可留空。"),
        "input.size" => Some("可视化输入尺寸，按高、宽填写，如 640,640；尺寸越大越占显存。"),
        "input.max_images" => Some("最多处理的图片数；留空处理全部。"),
        "layers.preset" => Some("选层预设；detect_inputs 自动选检测头输入特征。"),
        "layers.modules" => Some("指定模型内部层名，用逗号分隔。"),
        "features.channels.mode" => Some("通道选择方式：first、variance 或 explicit。"),
        "features.channels.count" => Some("每层输出的特征通道数量。"),
        "features.channels.indices" => Some("explicit 模式的通道编号，用逗号分隔。"),
        "features.aggregation" => Some("特征聚合方式：mean_abs、mean 或 max。"),
        "features.overlay" => Some("是否把特征热图叠加到原图。"),
        "features.save_arrays" => Some("是否保存原始特征数组，可能占用较多磁盘。"),
        "features.statistics" => Some("是否输出特征统计信息。"),
        "cam.method" => Some("CAM 方法：gradcam 或 layercam。"),
        "cam.max_targets" => Some("每张图片最多解释的目标数量。"),
        "cam.target.kind" => Some("解释目标：raw_candidate 原始候选或 final_detection 最终检测。"),
        "cam.target.selection" => Some("目标选择方式，如 highest_score（最高分）。"),
        "cam.target.index" => Some("指定候选编号；留空按选择方式自动挑选。"),
        "cam.target.class_id" => Some("指定类别编号；留空使用自动选择的类别。"),
        "detection.conf" => Some("推理置信度阈值。"),
        "detection.iou" => Some("NMS 的 IoU 阈值。"),
        "detection.max_det" => Some("每张图片最多保留的检测框数。"),
        "stage_trace.branch" => Some("检测分支：auto、one2one 或 one2many。"),
        "stage_trace.save_raw" => Some("是否保存检测阶段的原始数据。"),
        "stage_trace.export_canonical" => Some("是否输出统一格式的检测阶段记录。"),
        "stage_trace.display_conf" => Some("差图显示阈值，只影响显示，保留原始记录。"),
        "diagnostics.score_threshold" => Some("诊断置信度阈值；越低保留的预测框越多。"),
        "diagnostics.candidate_threshold" => Some("追踪低分候选的最低置信度。"),
        "diagnostics.match_iou" => Some("预测框与真实框匹配所需的最低 IoU。"),
        "diagnostics.candidate_iou_thresholds" => Some("候选定位分析的 IoU 阈值列表，用逗号分隔。"),
        "diagnostics.score_sweep" => Some("诊断置信度扫描列表，用逗号分隔。"),
        "diagnostics.fp_budgets_per_image" => Some("每张图片的误检预算列表，用逗号分隔。"),
        "diagnostics.localization_iou_floor" => Some("判定定位偏差的最低 IoU。"),
        "diagnostics.short_side_bins" => Some("真实框短边的分组边界，用逗号分隔；inf 表示无上限。"),
        "diagnostics.density_bins" => Some("每张图片目标数的分组边界，用逗号分隔。"),
        "diagnostics.bootstrap_images" => Some("Bootstrap 重采样次数；0 表示关闭。"),
        "diagnostics.seed" => Some("诊断随机种子，便于复现抽样结果。"),
        "diagnostics.overlap.iou_threshold" => Some("重叠分析的 IoU 阈值。"),
        "diagnostics.overlap.smaller_area_threshold" => Some("较小框被遮盖的面积比例阈值。"),
        "diagnostics.overlap.criterion" => Some("重叠判定规则，如 either 表示任一条件满足。"),
        "diagnostics.overlap.class_scope" => Some("重叠分析的类别范围，如 all 表示所有类别。"),
        "diagnostics.bad_cases.top_k" => Some("最多输出的差图数量。"),
        "pytorch.precisions" => Some("PyTorch 测速精度列表，如 fp32,fp16。"),
        "pytorch.output" => Some("PyTorch 测速明细 CSV 路径。"),
        "tensorrt.builder" => Some("构建方式：python、trtexec 或 auto。"),
        "tensorrt.precision" => Some("TensorRT 精度，如 fp16、fp32 或 bf16。"),
        "tensorrt.rebuild_engine" => Some("是否重新导出 ONNX 并构建 engine。"),
        "tensorrt.onnx_opset" => Some("ONNX 算子集版本。"),
        "tensorrt.workspace_mb" => Some("trtexec 构建工作空间上限，单位 MB。"),
        "tensorrt.trtexec" => Some("trtexec 命令名或可执行文件路径。"),
        "tensorrt.engine_dir" => Some("TensorRT engine 缓存目录。"),
        "tensorrt.onnx_dir" => Some("ONNX 缓存目录。"),
        "tensorrt.output" => Some("TensorRT 测速明细 CSV 路径。"),
        "consistency.input_mode" => Some("一致性输入：image 使用真实图片，adapter 使用示例输入。"),
        "consistency.source" => Some("图片或图片目录；留空沿用 benchmark.image。"),
        "consistency.max_images" => Some("一致性检查最多读取的不同图片数。"),
        "consistency.seed" => Some("示例输入的随机种子。"),
        "consistency.reference_precision" => Some("参考精度：same 与 TensorRT 相同，fp32 使用 PyTorch FP32。"),
        "consistency.atol" => Some("张量比较允许的绝对误差。"),
        "consistency.rtol" => Some("张量比较允许的相对误差。"),
        "consistency.acceptance_mode" => Some("验收依据：auto、detection_only 或 all。"),
        "consistency.detection_mode" => Some("框匹配模式：auto、none 或 xyxy6。"),
        "consistency.detection_output" => Some("检测输出的 ONNX 节点名；留空使用第一个输出。"),
        "consistency.detection_conf" => Some("参与一致性框匹配的最低置信度。"),
        "consistency.detection_iou" => Some("同类别框匹配的最低 IoU，区别于 NMS 阈值。"),
        "consistency.score_atol" => Some("匹配框置信度的最大绝对差。"),
        "consistency.input_names" => Some("按 adapter 输入顺序填写 ONNX 输入名，用逗号分隔。"),
        "consistency.output" => Some("一致性检查 CSV 报告路径。"),
        "consistency.json_output" => Some("一致性检查 JSON 报告路径。"),
        "run_all.summary_output" => Some("各测速后端的汇总 CSV 路径。"),
        "modules.model.parameters" => Some("统计模型参数量。"),
        "modules.model.flops" => Some("估算模型计算量。"),
        "modules.predict.generate" => Some("运行模型生成预测；已有预测文件模式无需启用。"),
        "modules.validation.ultralytics" => Some("预留模块，启用会报错；标准验证请使用 Ultralytics val。"),
        "modules.diagnostics.missed" => Some("分析漏检和误检。"),
        "modules.diagnostics.classification" => Some("分析检测框类别错误。"),
        "modules.diagnostics.background" => Some("分析背景误检。"),
        "modules.diagnostics.duplicate" => Some("分析同一目标的重复检测。"),
        "modules.diagnostics.localization" => Some("分析检测框的定位偏差。"),
        "modules.diagnostics.overlap" => Some("分析目标之间的重叠和遮挡。"),
        "modules.diagnostics.groups" => Some("按目标大小、密度等条件分组统计。"),
        "modules.diagnostics.threshold_sweep" => Some("扫描误检预算对应的阈值。"),
        "modules.diagnostics.bootstrap" => Some("重采样估计诊断指标的置信区间。"),
        "modules.diagnostics.stage_comparison" => Some("对比原始候选与最终检测阶段。"),
        "modules.output.bad_cases" => Some("输出错误案例列表。"),
        "modules.output.images" => Some("生成带标注的诊断差图。"),
        "modules.output.html" => Some("生成诊断 HTML 报告。"),
        "modules.visualization.features" => Some("输出选定层的特征图。"),
        "modules.visualization.cam" => Some("解释指定目标的 CAM 热图。"),
        "modules.visualization.stage_trace" => Some("记录检测阶段的候选和最终结果。"),
        "modules.checkpoint.inspect" => Some("检查模型权重的外层结构。"),
        "modules.checkpoint.load_check" => Some("实际加载模型，验证权重可恢复。"),
        "modules.speed.pytorch_call" => Some("测量 PyTorch 纯模型调用耗时。"),
        "modules.speed.pytorch_pipeline" => Some("测量 adapter 的完整推理流程耗时。"),
        "modules.speed.tensorrt_call" => Some("测量 TensorRT 模型调用耗时。"),
        "modules.memory.pytorch_peak" => Some("统计 PyTorch 推理峰值显存。"),
        "modules.export.onnx" => Some("导出供测速和一致性检查使用的 ONNX。"),
        "modules.build.tensorrt" => Some("从 ONNX 构建 TensorRT engine。"),
        "modules.consistency.tensor" => Some("逐元素比较 PyTorch 与 TensorRT 张量。"),
        "modules.consistency.detection" => Some("按类别、位置和置信度匹配检测框。"),
        _ => None,
    }
}

pub fn field_hint(path: &str, kind: &str) -> String {
    let normalized = if let Some(rest) = path.strip_prefix("models.") {
        if let Some((idx, tail)) = rest.split_once('.') {
            if !idx.is_empty() && idx.chars().all(|c| c.is_ascii_digit()) {
                format!("model.{tail}")
            } else {
                path.to_string()
            }
        } else {
            path.to_string()
        }
    } else if let Some(rest) = path
        .strip_prefix("ultralytics_model.")
        .or_else(|| path.strip_prefix("custom_adapter."))
    {
        if matches!(rest, "name" | "weights" | "task") {
            format!("model.{rest}")
        } else {
            path.to_string()
        }
    } else {
        path.to_string()
    };

    if let Some(hint) = lookup_hint(&normalized) {
        return hint.to_string();
    }
    if path.starts_with("modules.") {
        return "勾选启用此模块，取消勾选关闭；具体功能见当前工具说明。".to_string();
    }
    match kind {
        "bool" => "勾选启用，取消勾选关闭。",
        "number" => "填写数字，保持原字段的数值类型。",
        "list" => "多个值用逗号分隔，也可填写 YAML 列表；留空表示空列表。",
        _ => "填写文本或路径；自定义字段含义见对应工具说明。",
    }
    .to_string()
}

/// Convert serde_yaml::Value into JSON-compatible serde_json::Value.
/// Note: YAML `inf` / `-inf` / `nan` floats are represented as strings (`"inf"` etc.) in JSON,
/// and restored cleanly by downstream YAML consumers.
fn yaml_to_json(v: &serde_yaml::Value) -> Result<Value> {
    match v {
        serde_yaml::Value::Null => Ok(Value::Null),
        serde_yaml::Value::Bool(b) => Ok(Value::Bool(*b)),
        serde_yaml::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(Value::Number(Number::from(i)))
            } else if let Some(u) = n.as_u64() {
                Ok(Value::Number(Number::from(u)))
            } else if let Some(f) = n.as_f64() {
                if let Some(num) = Number::from_f64(f) {
                    Ok(Value::Number(num))
                } else if f.is_infinite() {
                    Ok(Value::String(if f.is_sign_positive() {
                        "inf".to_string()
                    } else {
                        "-inf".to_string()
                    }))
                } else {
                    Ok(Value::Null)
                }
            } else {
                Ok(Value::Null)
            }
        }
        serde_yaml::Value::String(s) => Ok(Value::String(s.clone())),
        serde_yaml::Value::Sequence(seq) => {
            let mut out = Vec::with_capacity(seq.len());
            for item in seq {
                out.push(yaml_to_json(item)?);
            }
            Ok(Value::Array(out))
        }
        serde_yaml::Value::Mapping(map) => {
            let mut obj = Map::new();
            for (k, val) in map {
                let key = match k {
                    serde_yaml::Value::String(s) => s.clone(),
                    serde_yaml::Value::Number(n) => n.to_string(),
                    serde_yaml::Value::Bool(b) => b.to_string(),
                    serde_yaml::Value::Null => "null".to_string(),
                    other => serde_yaml::to_string(other)?.trim().to_string(),
                };
                obj.insert(key, yaml_to_json(val)?);
            }
            Ok(Value::Object(obj))
        }
        serde_yaml::Value::Tagged(tagged) => yaml_to_json(&tagged.value),
    }
}

pub fn parse_yaml(text: &str) -> Result<Value> {
    let raw: serde_yaml::Value =
        serde_yaml::from_str(text).map_err(|e| anyhow!("YAML 解析失败：{e}"))?;
    if matches!(raw, serde_yaml::Value::Null) {
        return Ok(Value::Object(Map::new()));
    }
    let json_val = yaml_to_json(&raw)?;
    if !json_val.is_object() {
        return Err(anyhow!("YAML 顶层必须是对象"));
    }
    Ok(json_val)
}

#[derive(Debug, Clone)]
enum Segment {
    Key(String),
    Index(usize),
}

fn segments(path: &str) -> Vec<Segment> {
    let parts: Vec<&str> = path.split('.').collect();
    if parts.first() == Some(&"modules") && parts.len() > 2 {
        return vec![
            Segment::Key("modules".to_string()),
            Segment::Key(parts[1..].join(".")),
        ];
    }
    parts
        .into_iter()
        .map(|p| {
            if !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(idx) = p.parse::<usize>() {
                    return Segment::Index(idx);
                }
            }
            Segment::Key(p.to_string())
        })
        .collect()
}

pub fn config_get<'a>(data: &'a Value, path: &str) -> Option<&'a Value> {
    let mut current = data;
    for part in segments(path) {
        current = match part {
            Segment::Key(k) => current.as_object()?.get(&k)?,
            Segment::Index(i) => current.as_array()?.get(i)?,
        };
    }
    Some(current)
}

pub fn config_set(data: &mut Value, path: &str, value: Value) -> Result<()> {
    let parts = segments(path);
    if parts.is_empty() {
        return Err(anyhow!("无效的配置字段：{path}"));
    }
    let mut current = data;
    for idx in 0..(parts.len() - 1) {
        let next_is_index = matches!(parts[idx + 1], Segment::Index(_));
        match &parts[idx] {
            Segment::Index(i) => {
                let arr = current
                    .as_array_mut()
                    .ok_or_else(|| anyhow!("无效的列表字段：{path}"))?;
                while arr.len() <= *i {
                    arr.push(Value::Null);
                }
                if !arr[*i].is_object() && !arr[*i].is_array() {
                    arr[*i] = if next_is_index {
                        Value::Array(Vec::new())
                    } else {
                        Value::Object(Map::new())
                    };
                }
                current = &mut arr[*i];
            }
            Segment::Key(k) => {
                let obj = current
                    .as_object_mut()
                    .ok_or_else(|| anyhow!("无效的配置字段：{path}"))?;
                let needs_init = match obj.get(k) {
                    Some(v) => !v.is_object() && !v.is_array(),
                    None => true,
                };
                if needs_init {
                    obj.insert(
                        k.clone(),
                        if next_is_index {
                            Value::Array(Vec::new())
                        } else {
                            Value::Object(Map::new())
                        },
                    );
                }
                current = obj.get_mut(k).unwrap();
            }
        }
    }
    match parts.last().unwrap() {
        Segment::Index(i) => {
            let arr = current
                .as_array_mut()
                .ok_or_else(|| anyhow!("无效的列表字段：{path}"))?;
            while arr.len() <= *i {
                arr.push(Value::Null);
            }
            arr[*i] = value;
        }
        Segment::Key(k) => {
            let obj = current
                .as_object_mut()
                .ok_or_else(|| anyhow!("无效的配置字段：{path}"))?;
            obj.insert(k.clone(), value);
        }
    }
    Ok(())
}

fn make_field(path: String, value: Value, kind: &str) -> ConfigField {
    let actual_kind = if SIZE_FIELDS.contains(&path.as_str()) {
        "size"
    } else {
        kind
    };
    let hint = field_hint(&path, actual_kind);
    ConfigField {
        path,
        value,
        kind: actual_kind.to_string(),
        hint,
    }
}

pub fn flatten_config(value: &Value, prefix: &str) -> Vec<ConfigField> {
    let mut out = Vec::new();
    match value {
        Value::Object(map) => {
            for (k, child) in map {
                let path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                out.extend(flatten_config(child, &path));
            }
        }
        Value::Array(arr) => {
            if arr.iter().all(|item| !item.is_object() && !item.is_array()) {
                out.push(make_field(prefix.to_string(), value.clone(), "list"));
            } else {
                for (idx, child) in arr.iter().enumerate() {
                    let path = if prefix.is_empty() {
                        idx.to_string()
                    } else {
                        format!("{prefix}.{idx}")
                    };
                    out.extend(flatten_config(child, &path));
                }
            }
        }
        Value::Bool(_) => out.push(make_field(prefix.to_string(), value.clone(), "bool")),
        Value::Number(_) => out.push(make_field(prefix.to_string(), value.clone(), "number")),
        _ => out.push(make_field(prefix.to_string(), value.clone(), "text")),
    }
    out
}

fn parse_form_list(raw: &str, strings_only: bool) -> Result<Vec<Value>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if strings_only {
        // Parse comma-separated or bracketed list while keeping every scalar as a string
        let inner = trimmed
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(trimmed);
        if inner.trim().is_empty() {
            return Ok(Vec::new());
        }
        let mut items = Vec::new();
        for part in inner.split(',') {
            let token = part.trim();
            if token.is_empty() {
                continue;
            }
            // Strip matching single or double quotes if present
            let unquoted = if (token.starts_with('"') && token.ends_with('"') && token.len() >= 2)
                || (token.starts_with('\'') && token.ends_with('\'') && token.len() >= 2)
            {
                &token[1..token.len() - 1]
            } else {
                token
            };
            items.push(Value::String(unquoted.to_string()));
        }
        return Ok(items);
    }

    let wrapped = if trimmed.starts_with('[') {
        trimmed.to_string()
    } else {
        format!("[{trimmed}]")
    };
    let parsed: serde_yaml::Value =
        serde_yaml::from_str(&wrapped).map_err(|e| anyhow!("列表格式无效：{e}"))?;
    let json_val = yaml_to_json(&parsed)?;
    let arr = json_val
        .as_array()
        .ok_or_else(|| anyhow!("请填写由数字或文本组成的一维列表"))?;
    if arr.iter().any(|x| x.is_object() || x.is_array()) {
        return Err(anyhow!("请填写由数字或文本组成的一维列表"));
    }
    Ok(arr.clone())
}

fn parse_form_number(path: &str, raw: &Value, integer: bool) -> Result<Value> {
    let text = raw
        .as_str()
        .ok_or_else(|| anyhow!("{path} 需要有效数字"))?;
    if text.trim().is_empty() {
        return Ok(Value::Null);
    }
    let val: f64 = text
        .trim()
        .parse()
        .map_err(|_| anyhow!("{path} 需要有效数字"))?;
    if !val.is_finite() || (integer && val.fract() != 0.0) {
        return Err(anyhow!(
            "{path} 需要{}",
            if integer { "整数" } else { "有限数字" }
        ));
    }
    if integer {
        Ok(Value::Number(Number::from(val as i64)))
    } else {
        Number::from_f64(val)
            .map(Value::Number)
            .ok_or_else(|| anyhow!("{path} 需要有限数字"))
    }
}

fn convert_form_value(path: &str, raw: Value, original: Option<&Value>) -> Result<Value> {
    if SIZE_FIELDS.contains(&path) {
        let raw_str = match &raw {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let mut values = parse_form_list(&raw_str, false)?;
        if values.len() == 1 && !raw_str.trim().starts_with('[') {
            values.push(values[0].clone());
        }
        let valid = values.len() == 2
            && values
                .iter()
                .all(|v| v.as_i64().map(|n| n > 0).unwrap_or(false));
        if !valid {
            return Err(anyhow!(
                "{path} 需要正整数尺寸，填写 高,宽（如 640,640）或单个尺寸（如 640）"
            ));
        }
        return Ok(Value::Array(values));
    }

    if let Some(orig) = original {
        match orig {
            Value::Bool(_) => {
                if !raw.is_boolean() {
                    return Err(anyhow!("{path} 需要布尔值"));
                }
                return Ok(raw);
            }
            Value::Number(n) => {
                return parse_form_number(path, &raw, n.is_i64() || n.is_u64());
            }
            Value::Array(orig_arr) => {
                let raw_str = match &raw {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                let strings_only = STRING_LIST_FIELDS.contains(&path)
                    || (!orig_arr.is_empty() && orig_arr.iter().all(|item| item.is_string()));
                let values = parse_form_list(&raw_str, strings_only)?;
                if !orig_arr.is_empty() && orig_arr.iter().all(|item| item.is_number()) {
                    let all_num_or_inf = values.iter().all(|v| {
                        v.is_number()
                            || matches!(v.as_str(), Some("inf") | Some("-inf"))
                    });
                    if !all_num_or_inf {
                        return Err(anyhow!("{path} 需要数字列表，如 0.1,0.5"));
                    }
                }
                return Ok(Value::Array(values));
            }
            _ => {}
        }
    }
    Ok(raw)
}

pub fn editable_config_path(target: &Path, root_dir: &Path, state_dir: &Path, is_packaged: bool) -> Result<PathBuf> {
    if !is_packaged {
        return Ok(target.to_path_buf());
    }
    let rel = match target.strip_prefix(root_dir) {
        Ok(r) => r,
        Err(_) => return Ok(target.to_path_buf()),
    };
    let user_target = state_dir.join("configs").join(rel);
    if !user_target.exists() {
        if !target.is_file() {
            return Ok(target.to_path_buf());
        }
        let mut text = fs::read_to_string(target)?;
        let mut data = parse_yaml(&text)?;
        if let Some(project) = data.get_mut("project").and_then(|v| v.as_object_mut()) {
            if let Some(root_str) = project.get("root").and_then(|v| v.as_str()) {
                let root_p = Path::new(root_str);
                if !root_p.is_absolute() {
                    if let Some(parent) = target.parent() {
                        let resolved = vtools_core::util::clean_abs_path(&parent.join(root_p));
                        project.insert("root".to_string(), Value::String(resolved));
                        text = if target
                            .extension()
                            .and_then(|e| e.to_str())
                            .map(|e| e.eq_ignore_ascii_case("json"))
                            .unwrap_or(false)
                        {
                            serde_json::to_string_pretty(&data)?
                        } else {
                            serde_yaml::to_string(&data)?
                        };
                    }
                }
            }
        }
        atomic_write_text(&user_target, &text)?;
    }
    Ok(user_target)
}

pub fn load_config(path: &Path, root_dir: &Path, state_dir: &Path, is_packaged: bool) -> Result<ConfigDocument> {
    let target = editable_config_path(path, root_dir, state_dir, is_packaged)?;
    let text = fs::read_to_string(&target).map_err(|e| anyhow!("无法读取配置：{e}"))?;
    let data = parse_yaml(&text)?;
    let fields = flatten_config(&data, "");
    Ok(ConfigDocument {
        path: target.to_string_lossy().to_string(),
        text,
        data,
        fields,
    })
}

pub fn patch_config(text: &str, path: &str, value: Value, from_form: bool) -> Result<PatchedConfig> {
    let mut data = parse_yaml(text)?;
    let new_val = if from_form {
        let orig = config_get(&data, path).cloned();
        convert_form_value(path, value, orig.as_ref())?
    } else {
        value
    };
    config_set(&mut data, path, new_val)?;
    let updated = serde_yaml::to_string(&data)?;
    let fields = flatten_config(&data, "");
    Ok(PatchedConfig {
        text: updated,
        data,
        fields,
    })
}

pub fn save_config(
    path: &Path,
    text: &str,
    root_dir: &Path,
    state_dir: &Path,
    is_packaged: bool,
) -> Result<SavedConfig> {
    let data = parse_yaml(text)?;
    let target = editable_config_path(path, root_dir, state_dir, is_packaged)?;
    if target.exists() && !target.is_file() {
        return Err(anyhow!("配置路径不是文件"));
    }
    let out_text = if target
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("json"))
        .unwrap_or(false)
    {
        serde_json::to_string_pretty(&data)?
    } else {
        text.to_string()
    };
    atomic_write_text(&target, &out_text)?;
    Ok(SavedConfig {
        path: target.to_string_lossy().to_string(),
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dotted_modules_and_form_size_patch_match_python() {
        let yaml = r#"
mode: predictions_file
dataset:
  input_size: [640, 640]
pytorch:
  precisions: ["fp32", "fp16"]
modules:
  diagnostics.missed: true
  output.images: false
"#;
        let data = parse_yaml(yaml).unwrap();
        assert_eq!(config_get(&data, "modules.diagnostics.missed"), Some(&json!(true)));

        let fields = flatten_config(&data, "");
        let size_field = fields.iter().find(|f| f.path == "dataset.input_size").unwrap();
        assert_eq!(size_field.kind, "size");

        let p1 = patch_config(yaml, "dataset.input_size", json!("832"), true).unwrap();
        assert_eq!(config_get(&p1.data, "dataset.input_size"), Some(&json!([832, 832])));

        let p2 = patch_config(&p1.text, "modules.output.images", json!(true), true).unwrap();
        assert_eq!(config_get(&p2.data, "modules.output.images"), Some(&json!(true)));

        let p3 = patch_config(&p2.text, "pytorch.precisions", json!("001, true"), true).unwrap();
        assert_eq!(config_get(&p3.data, "pytorch.precisions"), Some(&json!(["001", "true"])));
    }
}
