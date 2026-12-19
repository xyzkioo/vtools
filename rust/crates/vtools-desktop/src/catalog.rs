use serde_json::{json, Value};

pub const MODEL_SUFFIXES: &[&str] = &[".pt", ".pth", ".onnx", ".engine", ".kmodel"];

#[derive(Debug, Clone)]
pub struct VariantFieldSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub kind: &'static str,
    pub flag: &'static str,
    pub required: bool,
}

#[derive(Debug, Clone)]
pub struct VariantSpec {
    pub id: &'static str,
    pub title: &'static str,
    pub script: &'static str,
    pub fields: &'static [VariantFieldSpec],
}

pub const TRANSFORM_VARIANTS: &[VariantSpec] = &[
    VariantSpec {
        id: "ndjson",
        title: "NDJSON → YOLO",
        script: "transform_tools/ndjson_to_yolo.py",
        fields: &[
            VariantFieldSpec { key: "input", label: "NDJSON 文件", kind: "file", flag: "--input", required: true },
            VariantFieldSpec { key: "output", label: "输出目录", kind: "dir", flag: "--output", required: true },
        ],
    },
    VariantSpec {
        id: "kmodel",
        title: "PyTorch → K230",
        script: "transform_tools/py2kmodel.py",
        fields: &[
            VariantFieldSpec { key: "pt", label: "PyTorch 权重", kind: "file", flag: "--pt", required: true },
            VariantFieldSpec { key: "output", label: "输出目录", kind: "dir", flag: "--output-dir", required: false },
            VariantFieldSpec { key: "calib", label: "校准图片目录", kind: "dir", flag: "--calib-dir", required: true },
            VariantFieldSpec { key: "size", label: "输入尺寸", kind: "number", flag: "--size", required: false },
            VariantFieldSpec { key: "samples", label: "校准样本数", kind: "number", flag: "--samples", required: false },
            VariantFieldSpec { key: "rebuild", label: "覆盖已有产物", kind: "bool", flag: "--rebuild", required: false },
        ],
    },
    VariantSpec {
        id: "validate",
        title: "ONNX / kmodel 校验",
        script: "transform_tools/PY2KM_validate.py",
        fields: &[
            VariantFieldSpec { key: "onnx", label: "ONNX 模型", kind: "file", flag: "--onnx", required: true },
            VariantFieldSpec { key: "kmodel", label: "kmodel 模型", kind: "file", flag: "--kmodel", required: true },
            VariantFieldSpec { key: "image", label: "校验图片或目录", kind: "file_or_dir", flag: "--image", required: true },
            VariantFieldSpec { key: "size", label: "输入尺寸", kind: "number", flag: "--size", required: true },
            VariantFieldSpec { key: "normalize", label: "输入除以 255", kind: "bool", flag: "--normalize", required: false },
        ],
    },
];

pub const DATA_VARIANTS: &[VariantSpec] = &[
    VariantSpec {
        id: "video",
        title: "视频抽帧",
        script: "others/video_frame_extractor/video_frame_extractor.py",
        fields: &[
            VariantFieldSpec { key: "input", label: "视频文件或目录", kind: "file_or_dir", flag: "--input", required: true },
            VariantFieldSpec { key: "output", label: "输出目录", kind: "dir", flag: "--output-dir", required: false },
            VariantFieldSpec { key: "every_n", label: "每隔 N 帧", kind: "number", flag: "--every-n", required: true },
            VariantFieldSpec { key: "start", label: "起始帧", kind: "number", flag: "--start-frame", required: false },
            VariantFieldSpec { key: "end", label: "结束帧", kind: "number", flag: "--end-frame", required: false },
            VariantFieldSpec { key: "extension", label: "输出格式", kind: "select:.jpg|.png", flag: "--extension", required: false },
            VariantFieldSpec { key: "recursive", label: "递归目录", kind: "bool", flag: "--recursive", required: false },
            VariantFieldSpec { key: "overwrite", label: "覆盖已有帧", kind: "bool", flag: "--overwrite", required: false },
        ],
    },
    VariantSpec {
        id: "resize",
        title: "图片批量缩放",
        script: "others/image_resize/image_resize.py",
        fields: &[
            VariantFieldSpec { key: "input", label: "图片文件或目录", kind: "file_or_dir", flag: "--input", required: true },
            VariantFieldSpec { key: "output", label: "输出目录", kind: "dir", flag: "--output-dir", required: false },
            VariantFieldSpec { key: "width", label: "目标宽度", kind: "number", flag: "--width", required: true },
            VariantFieldSpec { key: "height", label: "目标高度", kind: "number", flag: "--height", required: true },
            VariantFieldSpec { key: "mode", label: "缩放方式", kind: "select:fit|stretch|crop", flag: "--mode", required: false },
            VariantFieldSpec { key: "format", label: "输出格式", kind: "select:same|jpg|png|webp", flag: "--output-format", required: false },
            VariantFieldSpec { key: "recursive", label: "递归目录", kind: "bool", flag: "--recursive", required: false },
            VariantFieldSpec { key: "overwrite", label: "覆盖已有图片", kind: "bool", flag: "--overwrite", required: false },
        ],
    },
    VariantSpec {
        id: "filename",
        title: "文件名转换",
        script: "others/filename_transform/image_filename_converter.py",
        fields: &[
            VariantFieldSpec { key: "dir", label: "数据集目录", kind: "dir", flag: "--dir", required: true },
            VariantFieldSpec { key: "dataset", label: "数据集格式", kind: "select:auto|images|yolo|coco", flag: "--dataset-format", required: true },
            VariantFieldSpec { key: "labels", label: "YOLO 标签目录", kind: "dir", flag: "--labels-dir", required: false },
            VariantFieldSpec { key: "coco", label: "COCO JSON", kind: "file", flag: "--coco-json", required: false },
            VariantFieldSpec { key: "template", label: "命名模板", kind: "text", flag: "--template", required: false },
            VariantFieldSpec { key: "prefix", label: "前缀", kind: "text", flag: "--prefix", required: false },
            VariantFieldSpec { key: "suffix", label: "后缀", kind: "text", flag: "--suffix", required: false },
            VariantFieldSpec { key: "start", label: "编号起始值", kind: "number", flag: "--start", required: false },
            VariantFieldSpec { key: "digits", label: "编号位数", kind: "number", flag: "--digits", required: false },
            VariantFieldSpec { key: "plan", label: "计划 CSV", kind: "save_file", flag: "--plan", required: false },
            VariantFieldSpec { key: "recursive", label: "递归子目录", kind: "bool", flag: "--recursive", required: false },
            VariantFieldSpec { key: "apply", label: "实际执行改名", kind: "bool", flag: "--apply", required: false },
        ],
    },
];

pub fn find_variant(tool_id: &str, variant_id: &str) -> Option<&'static VariantSpec> {
    let list = match tool_id {
        "transform" => TRANSFORM_VARIANTS,
        "data" => DATA_VARIANTS,
        _ => return None,
    };
    list.iter().find(|v| v.id == variant_id)
}

pub fn default_config_for_tool(tool_id: &str) -> Option<&'static str> {
    match tool_id {
        "diagnostics" => Some("model_diagnostics/config/config.yaml"),
        "visualization" => Some("model_visualization/config/config.yaml"),
        "benchmark" => Some("speed_test/benchmark_config.yaml"),
        _ => None,
    }
}

pub fn default_entry_for_tool(tool_id: &str) -> Option<&'static str> {
    match tool_id {
        "diagnostics" => Some("diagnostics"),
        "visualization" => Some("visualization"),
        "benchmark" => Some("pytorch"),
        _ => None,
    }
}

pub fn tool_modules(tool_id: &str) -> &'static [(&'static str, &'static str)] {
    match tool_id {
        "diagnostics" => &[
            ("diagnostics.missed", "漏检与误检"),
            ("diagnostics.classification", "分类错误"),
            ("diagnostics.overlap", "重叠分析"),
            ("output.images", "差图输出"),
        ],
        "visualization" => &[
            ("visualization.features", "特征图"),
            ("visualization.cam", "CAM"),
            ("visualization.stage_trace", "阶段追踪"),
        ],
        "benchmark" => &[
            ("speed.pytorch_call", "PyTorch 调用"),
            ("speed.tensorrt_call", "TensorRT"),
            ("memory.pytorch_peak", "显存统计"),
            ("consistency.detection", "一致性检查"),
        ],
        _ => &[],
    }
}

fn variant_json(v: &VariantSpec, defaults: Value) -> Value {
    let fields: Vec<Value> = v
        .fields
        .iter()
        .map(|f| {
            json!({
                "key": f.key,
                "label": f.label,
                "kind": f.kind,
                "required": f.required,
            })
        })
        .collect();
    json!({
        "title": v.title,
        "defaults": defaults,
        "fields": fields,
    })
}

/// JSON-safe tool catalog matching `vtools_ui/webapp/catalog.py:public_catalog()`.
pub fn public_catalog() -> Value {
    json!({
        "diagnostics": {
            "title": "检测诊断",
            "group": "model",
            "description": "定位漏检、错分类、重复框和定位偏差。",
            "config": "model_diagnostics/config/config.yaml",
            "fields": [
                {
                    "key": "resource",
                    "label": "模型权重或预测文件",
                    "kind": "file",
                    "hint": "支持 .pt、.pth、.onnx 或预测文件"
                },
                {
                    "key": "data",
                    "label": "数据集 YAML",
                    "kind": "file",
                    "hint": "使用已有预测文件时由内置 Rust 引擎直接高速评估，无需外部 Python；使用模型权重时需要模型环境。只检查图片和标签请选“数据集质量检查”。"
                },
                {
                    "key": "device",
                    "label": "运行设备",
                    "kind": "select",
                    "options": ["auto", "cpu", "cuda:0"],
                    "default": "auto"
                }
            ],
            "modules": [
                ["diagnostics.missed", "漏检与误检"],
                ["diagnostics.classification", "分类错误"],
                ["diagnostics.overlap", "重叠分析"],
                ["output.images", "差图输出"]
            ]
        },
        "visualization": {
            "title": "模型可视化",
            "group": "model",
            "description": "查看特征图、CAM 和检测阶段追踪。",
            "config": "model_visualization/config/config.yaml",
            "fields": [
                {
                    "key": "resource",
                    "label": "模型权重",
                    "kind": "file",
                    "hint": "选择可加载的 PyTorch 权重（.pt 或 .pth）；特征图和 CAM 需要模型内部层，不支持 ONNX。"
                },
                {
                    "key": "source",
                    "label": "输入图片或目录",
                    "kind": "file_or_dir",
                    "hint": "可选单张图片或图片目录（.jpg、.jpeg、.png、.bmp、.webp、.tif、.tiff）；只放图片即可，不需要 YOLO 标签或 data.yaml。"
                },
                {
                    "key": "device",
                    "label": "运行设备",
                    "kind": "select",
                    "options": ["auto", "cpu", "cuda:0"],
                    "default": "auto"
                }
            ],
            "modules": [
                ["visualization.features", "特征图"],
                ["visualization.cam", "CAM"],
                ["visualization.stage_trace", "阶段追踪"]
            ]
        },
        "benchmark": {
            "title": "性能测速",
            "group": "model",
            "description": "比较 PyTorch、TensorRT 和模型输出一致性。",
            "config": "speed_test/benchmark_config.yaml",
            "fields": [
                {
                    "key": "backend",
                    "label": "测速类型",
                    "kind": "select",
                    "options": ["pytorch", "tensorrt", "consistency", "all", "checkpoint"],
                    "default": "pytorch"
                },
                {
                    "key": "resource",
                    "label": "模型权重",
                    "kind": "file",
                    "hint": "选择要测速的模型文件（通常为 .pt、.pth 或 .onnx）。"
                },
                {
                    "key": "source",
                    "label": "测速输入",
                    "kind": "file_or_dir",
                    "hint": "可选单张图片、视频或图片目录；目录只需放 .jpg/.jpeg/.png/.bmp/.webp 等图片，不是完整数据集，不需要标签或 data.yaml。"
                },
                {
                    "key": "device",
                    "label": "运行设备",
                    "kind": "select",
                    "options": ["auto", "cpu", "cuda:0"],
                    "default": "auto"
                }
            ],
            "modules": [
                ["speed.pytorch_call", "PyTorch 调用"],
                ["speed.tensorrt_call", "TensorRT"],
                ["memory.pytorch_peak", "显存统计"],
                ["consistency.detection", "一致性检查"]
            ]
        },
        "transform": {
            "title": "格式转换",
            "group": "utility",
            "description": "数据和模型格式转换。",
            "variants": {
                "ndjson": variant_json(&TRANSFORM_VARIANTS[0], json!({})),
                "kmodel": variant_json(&TRANSFORM_VARIANTS[1], json!({"size": "320", "samples": "200"})),
                "validate": variant_json(&TRANSFORM_VARIANTS[2], json!({"size": "320", "normalize": true}))
            }
        },
        "data": {
            "title": "数据工具",
            "group": "utility",
            "description": "图片批量缩放和文件名转换由内置 Rust 引擎多线程高速执行；视频抽帧调用外部 Python。",
            "variants": {
                "video": variant_json(&DATA_VARIANTS[0], json!({"every_n": "8", "start": "0", "extension": ".jpg"})),
                "resize": variant_json(&DATA_VARIANTS[1], json!({"width": "1024", "height": "1024", "mode": "fit", "format": "same"})),
                "filename": variant_json(&DATA_VARIANTS[2], json!({"dataset": "auto", "template": "{index:04d}_{stem}", "start": "0"}))
            }
        },
        "dataset_quality": {
            "title": "数据集质量检查",
            "group": "utility",
            "description": "训练前检查坏图、标签、尺寸、重复图片和数据划分泄漏；由内置 Rust 引擎多线程执行，无需外部 Python。",
            "fields": [
                {
                    "key": "data",
                    "label": "数据集 YAML",
                    "kind": "file",
                    "required": true,
                    "hint": "选择包含 train、val、test 和 names 的 Ultralytics data.yaml。"
                },
                {
                    "key": "output_root",
                    "label": "报告输出目录",
                    "kind": "dir",
                    "hint": "留空时写入默认结果目录的 dataset_quality 子目录。"
                },
                {
                    "key": "sample_count",
                    "label": "每个划分抽样图数量",
                    "kind": "number",
                    "default": 8,
                    "hint": "设为 0 可关闭抽样图；问题明细仍会写入 CSV。"
                }
            ]
        },
        "environment": {
            "title": "环境检查",
            "group": "system",
            "description": "检查所选 Python 的依赖和运行能力，不固定版本或要求本地源码。",
            "fields": [
                {
                    "key": "source",
                    "label": "源码目录（可选）",
                    "kind": "dir",
                    "default": "",
                    "hint": "留空时检查所选环境中已安装的包，无需克隆源码。"
                },
                {
                    "key": "weights",
                    "label": "模型权重",
                    "kind": "file"
                },
                {
                    "key": "yaml",
                    "label": "模型结构 YAML（可选）",
                    "kind": "file",
                    "hint": "可选：已有 .pt 权重时留空；只有从模型结构创建网络时才选择包含 backbone 和 head 的 YAML。数据集 data.yaml 请不要填在这里。"
                },
                {
                    "key": "device",
                    "label": "运行设备",
                    "kind": "select",
                    "options": ["auto", "cpu", "cuda:0"],
                    "default": "auto"
                },
                {
                    "key": "size",
                    "label": "合成输入尺寸",
                    "kind": "number",
                    "default": "64"
                },
                {
                    "key": "export",
                    "label": "检查 ONNX / TensorRT 导入",
                    "kind": "bool"
                },
                {
                    "key": "skip_model",
                    "label": "跳过模型构建和前向传播",
                    "kind": "bool"
                }
            ]
        }
    })
}
