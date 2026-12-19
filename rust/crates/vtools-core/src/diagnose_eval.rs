use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::dataset_check::{
    expand_ultralytics_source, parse_dataset_names, resolve_dataset_root, ultralytics_label_path,
};
use crate::util::{atomic_write_bytes, atomic_write_text, clean_abs_path};

pub type BBox = [f64; 4]; // [x1, y1, x2, y2]

#[derive(Debug, Clone)]
pub struct ImageInfo {
    pub image_id: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub file_name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Instance {
    pub image_id: String,
    pub bbox: BBox,
    pub class_id: i64,
    pub score: Option<f64>,
    pub instance_id: String,
    pub ignore: bool,
    pub iscrowd: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Dataset {
    pub images: BTreeMap<String, ImageInfo>,
    pub gt: BTreeMap<String, Vec<Instance>>,
    pub predictions: BTreeMap<String, Vec<Instance>>,
    pub warnings: Vec<String>,
    pub class_names: BTreeMap<i64, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalConfig {
    pub score_threshold: f64,
    pub candidate_threshold: f64,
    pub match_iou: f64,
    pub candidate_iou_thresholds: Vec<f64>,
    pub score_sweep: Vec<f64>,
    pub fp_budgets_per_image: Vec<f64>,
    pub localization_iou_floor: f64,
    pub short_side_bins: Vec<f64>,
    pub density_bins: Vec<f64>,
    pub bootstrap_images: usize,
    pub seed: u64,
    pub overlap_iou_threshold: f64,
    pub overlap_smaller_area_threshold: f64,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            score_threshold: 0.25,
            candidate_threshold: 0.001,
            match_iou: 0.50,
            candidate_iou_thresholds: vec![0.30, 0.50, 0.75],
            score_sweep: vec![0.001, 0.01, 0.03, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90],
            fp_budgets_per_image: vec![0.1, 0.5, 1.0, 2.0, 5.0],
            localization_iou_floor: 0.10,
            short_side_bins: vec![0.0, 8.0, 16.0, 32.0, 64.0, f64::INFINITY],
            density_bins: vec![0.0, 1.0, 4.0, 8.0, f64::INFINITY],
            bootstrap_images: 0,
            seed: 0,
            overlap_iou_threshold: 0.30,
            overlap_smaller_area_threshold: 0.50,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiagnoseEvalArgs {
    pub gt: PathBuf,
    pub pred: PathBuf,
    pub output: PathBuf,
    pub gt_format: String,
    pub pred_format: String,
    pub split: String,
    pub config: Option<PathBuf>,
    pub base_dir: Option<PathBuf>,
}

#[inline]
pub fn box_area(b: BBox) -> f64 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

#[inline]
pub fn intersection_area(a: BBox, b: BBox) -> f64 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0)
}

#[inline]
pub fn box_iou(a: BBox, b: BBox) -> f64 {
    let inter = intersection_area(a, b);
    if inter <= 0.0 {
        return 0.0;
    }
    let union = box_area(a) + box_area(b) - inter;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

#[inline]
fn pred_score(p: &Instance) -> f64 {
    p.score.unwrap_or(0.0)
}

fn safe_div(num: f64, den: f64) -> Option<f64> {
    if den != 0.0 {
        Some(num / den)
    } else {
        None
    }
}

/// Class-aware one-to-one greedy matching for one image.
pub fn greedy_match(
    predictions: &[Instance],
    active_gts: &[&Instance],
    score_threshold: f64,
    iou_threshold: f64,
) -> (Vec<(usize, usize, f64)>, Vec<usize>, Vec<usize>) {
    let mut ordered: Vec<(usize, f64)> = predictions
        .iter()
        .enumerate()
        .filter_map(|(idx, p)| {
            let s = pred_score(p);
            (s >= score_threshold).then_some((idx, s))
        })
        .collect();
    ordered.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut used = vec![false; active_gts.len()];
    let mut matches = Vec::new();
    let mut unmatched_pred = Vec::new();

    for (pred_idx, _) in ordered {
        let pred = &predictions[pred_idx];
        let mut best_iou = 0.0;
        let mut best_gt: Option<usize> = None;
        for (gt_idx, gt) in active_gts.iter().enumerate() {
            if used[gt_idx] || gt.class_id != pred.class_id {
                continue;
            }
            let iou = box_iou(pred.bbox, gt.bbox);
            if iou > best_iou {
                best_iou = iou;
                best_gt = Some(gt_idx);
            }
        }
        if let Some(gt_idx) = best_gt {
            if best_iou >= iou_threshold {
                used[gt_idx] = true;
                matches.push((pred_idx, gt_idx, best_iou));
                continue;
            }
        }
        unmatched_pred.push(pred_idx);
    }

    let unmatched_gt = used
        .iter()
        .enumerate()
        .filter_map(|(idx, &u)| (!u).then_some(idx))
        .collect();
    (matches, unmatched_pred, unmatched_gt)
}

fn ignored_match<'a>(
    pred: &Instance,
    ignored: &[&'a Instance],
    threshold: f64,
) -> Option<(f64, &'a Instance)> {
    let mut best: Option<(f64, &'a Instance)> = None;
    for &gt in ignored {
        if pred.class_id != gt.class_id {
            continue;
        }
        let overlap = if gt.iscrowd {
            let area = box_area(pred.bbox);
            if area > 0.0 {
                intersection_area(pred.bbox, gt.bbox) / area
            } else {
                0.0
            }
        } else {
            box_iou(pred.bbox, gt.bbox)
        };
        if overlap >= threshold && best.map(|(b, _)| overlap > b).unwrap_or(true) {
            best = Some((overlap, gt));
        }
    }
    best
}

fn max_iou<'a>(
    predictions: &'a [Instance],
    gt: &Instance,
    score_threshold: f64,
    same_class: bool,
) -> (f64, Option<&'a Instance>) {
    let mut best_iou = 0.0;
    let mut best_pred: Option<&'a Instance> = None;
    for p in predictions {
        if pred_score(p) < score_threshold {
            continue;
        }
        if same_class && p.class_id != gt.class_id {
            continue;
        }
        let iou = box_iou(p.bbox, gt.bbox);
        if best_pred.is_none() || iou > best_iou {
            best_iou = iou;
            best_pred = Some(p);
        }
    }
    (best_iou, best_pred)
}

fn quantile(values: &[f64], q: f64) -> Option<f64> {
    let mut vals: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    if vals.len() == 1 {
        return Some(vals[0]);
    }
    let pos = (vals.len() - 1) as f64 * q;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        Some(vals[lo])
    } else {
        Some(vals[lo] + (vals[hi] - vals[lo]) * (pos - lo as f64))
    }
}

fn label_bin(value: f64, edges: &[f64], prefix: &str) -> String {
    if edges.is_empty() {
        return format!("{prefix}_unknown");
    }
    for i in 0..edges.len().saturating_sub(1) {
        let lo = edges[i];
        let hi = edges[i + 1];
        if value >= lo && value < hi {
            return format!("{prefix}_{}_{}", fmt_edge(lo), fmt_edge(hi));
        }
    }
    if value >= *edges.last().unwrap() {
        format!("{prefix}_{}_plus", fmt_edge(*edges.last().unwrap()))
    } else {
        format!("{prefix}_below_{}", fmt_edge(edges[0]))
    }
}

fn fmt_edge(v: f64) -> String {
    if v.is_infinite() {
        "inf".to_owned()
    } else if v.fract() == 0.0 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

pub fn load_config(path: Option<&Path>) -> Result<EvalConfig> {
    let mut cfg = EvalConfig::default();
    let Some(p) = path else {
        return Ok(cfg);
    };
    let text = fs::read_to_string(p)
        .with_context(|| format!("无法读取配置文件: {}", p.display()))?;
    let val: Value = if p
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| matches!(e.to_ascii_lowercase().as_str(), "yaml" | "yml"))
        .unwrap_or(false)
    {
        serde_yaml::from_str(&text)?
    } else {
        serde_json::from_str(&text)?
    };
    let root = val.as_object().ok_or_else(|| anyhow!("配置文件必须是对象"))?;
    let diag = root.get("diagnostics").and_then(Value::as_object).unwrap_or(root);

    if let Some(v) = diag.get("score_threshold").and_then(Value::as_f64) {
        cfg.score_threshold = v;
    }
    if let Some(v) = diag.get("candidate_threshold").and_then(Value::as_f64) {
        cfg.candidate_threshold = v;
    }
    if let Some(v) = diag.get("match_iou").and_then(Value::as_f64) {
        cfg.match_iou = v;
    }
    if let Some(v) = diag.get("localization_iou_floor").and_then(Value::as_f64) {
        cfg.localization_iou_floor = v;
    }
    if let Some(arr) = diag.get("candidate_iou_thresholds").and_then(Value::as_array) {
        cfg.candidate_iou_thresholds = arr.iter().filter_map(Value::as_f64).collect();
    }
    if let Some(arr) = diag.get("score_sweep").and_then(Value::as_array) {
        cfg.score_sweep = arr.iter().filter_map(Value::as_f64).collect();
    }
    if let Some(arr) = diag.get("fp_budgets_per_image").and_then(Value::as_array) {
        cfg.fp_budgets_per_image = arr.iter().filter_map(Value::as_f64).collect();
    }
    if let Some(v) = diag.get("bootstrap_images").and_then(Value::as_u64) {
        cfg.bootstrap_images = v as usize;
    }
    if let Some(v) = diag.get("seed").and_then(Value::as_u64) {
        cfg.seed = v;
    }
    if let Some(ov) = diag.get("overlap").and_then(Value::as_object) {
        if let Some(v) = ov.get("iou_threshold").and_then(Value::as_f64) {
            cfg.overlap_iou_threshold = v;
        }
        if let Some(v) = ov.get("smaller_area_threshold").and_then(Value::as_f64) {
            cfg.overlap_smaller_area_threshold = v;
        }
    }
    Ok(cfg)
}

fn read_jsonish(path: &Path) -> Result<Value> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("无法读取文件: {}", path.display()))?;
    let stripped = text.trim_start_matches('\u{feff}');
    if path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| matches!(e.to_ascii_lowercase().as_str(), "jsonl" | "ndjson"))
        .unwrap_or(false)
    {
        let mut rows = Vec::new();
        for (idx, line) in stripped.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(l)
                .with_context(|| format!("无法解析 {} 第 {} 行", path.display(), idx + 1))?;
            rows.push(v);
        }
        return Ok(Value::Array(rows));
    }
    Ok(serde_json::from_str(stripped)?)
}

fn parse_bbox(val: &Value, fmt: &str) -> Result<BBox> {
    let arr = val
        .as_array()
        .filter(|a| a.len() == 4)
        .ok_or_else(|| anyhow!("bbox 必须是长度为 4 的数组"))?;
    let a = arr[0].as_f64().ok_or_else(|| anyhow!("bbox 含非数字"))?;
    let b = arr[1].as_f64().ok_or_else(|| anyhow!("bbox 含非数字"))?;
    let c = arr[2].as_f64().ok_or_else(|| anyhow!("bbox 含非数字"))?;
    let d = arr[3].as_f64().ok_or_else(|| anyhow!("bbox 含非数字"))?;
    if matches!(fmt.to_ascii_lowercase().as_str(), "xywh" | "coco") {
        Ok([a, b, a + c, b + d])
    } else {
        Ok([a.min(c), b.min(d), a.max(c), b.max(d)])
    }
}

fn val_as_id(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

fn parse_instance(
    obj: &serde_json::Map<String, Value>,
    image_id: &str,
    default_fmt: &str,
    idx: usize,
    is_pred: bool,
) -> Result<Instance> {
    let raw_box = obj
        .get("bbox")
        .or_else(|| obj.get("box"))
        .ok_or_else(|| anyhow!("实例缺少 bbox/box"))?;
    let fmt = obj
        .get("bbox_format")
        .and_then(Value::as_str)
        .unwrap_or(default_fmt);
    let class_id = obj
        .get("class_id")
        .or_else(|| obj.get("category_id"))
        .or_else(|| obj.get("class"))
        .or_else(|| obj.get("label"))
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
        .unwrap_or(0);
    let score = if is_pred {
        Some(
            obj.get("score")
                .or_else(|| obj.get("confidence"))
                .or_else(|| obj.get("conf"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
        )
    } else {
        None
    };
    let instance_id = obj
        .get("instance_id")
        .or_else(|| obj.get("id"))
        .map(val_as_id)
        .unwrap_or_else(|| format!("{image_id}:{idx}"));
    let iscrowd = obj
        .get("iscrowd")
        .map(|v| v.as_bool().unwrap_or(v.as_i64().unwrap_or(0) != 0))
        .unwrap_or(false);
    let ignore = obj
        .get("ignore")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || iscrowd;
    Ok(Instance {
        image_id: image_id.to_owned(),
        bbox: parse_bbox(raw_box, fmt)?,
        class_id,
        score,
        instance_id,
        ignore,
        iscrowd,
    })
}

pub fn load_ground_truth(
    gt_path: &Path,
    gt_format: &str,
    split: &str,
    base_dir: Option<&Path>,
) -> Result<Dataset> {
    let mut ds = Dataset::default();
    let ext = gt_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let fmt = if gt_format == "auto" {
        if matches!(ext.as_str(), "yaml" | "yml") {
            "ultralytics"
        } else {
            "json"
        }
    } else {
        gt_format
    };

    if fmt == "ultralytics" {
        let yaml_text = fs::read_to_string(gt_path)?;
        let yaml_val: serde_yaml::Value = serde_yaml::from_str(&yaml_text)?;
        let map = yaml_val
            .as_mapping()
            .ok_or_else(|| anyhow!("data.yaml 必须是对象"))?;
        let nc = map
            .get(serde_yaml::Value::String("nc".into()))
            .and_then(|v| v.as_i64());
        ds.class_names = parse_dataset_names(map.get(serde_yaml::Value::String("names".into())), nc);
        let raw_path = map
            .get(serde_yaml::Value::String("path".into()))
            .and_then(|v| v.as_str());
        let root = resolve_dataset_root(gt_path, raw_path, base_dir);
        let src = map
            .get(serde_yaml::Value::String(split.into()))
            .or_else(|| {
                if split == "val" {
                    map.get(serde_yaml::Value::String("validation".into()))
                } else {
                    None
                }
            })
            .ok_or_else(|| anyhow!("data.yaml 缺少 {split} 路径"))?;
        let img_paths = expand_ultralytics_source(src, &root, gt_path)?;

        // Read image dimensions and YOLO labels in parallel!
        let loaded: Result<Vec<(ImageInfo, Vec<Instance>)>> = img_paths
            .par_iter()
            .map(|img_path| {
                let image_id = img_path
                    .strip_prefix(&root)
                    .map(|p| p.to_string_lossy().replace('\\', "/"))
                    .unwrap_or_else(|_| clean_abs_path(img_path));
                let (w, h) = image::image_dimensions(img_path)
                    .with_context(|| format!("无法读取图片尺寸: {}", img_path.display()))?;
                let info = ImageInfo {
                    image_id: image_id.clone(),
                    width: Some(w),
                    height: Some(h),
                    file_name: Some(clean_abs_path(img_path)),
                };
                let label_path = ultralytics_label_path(img_path, &root);
                let mut gts = Vec::new();
                if label_path.is_file() {
                    let content = fs::read_to_string(&label_path)
                        .with_context(|| format!("无法按 UTF-8 读取标签: {}", label_path.display()))?;
                    for (idx, line) in content.lines().enumerate() {
                        let parts: Vec<&str> = line.split_whitespace().collect();
                        if parts.len() < 5 {
                            continue;
                        }
                        let cid: i64 = parts[0].parse::<f64>().unwrap_or(0.0) as i64;
                        let xc: f64 = parts[1].parse()?;
                        let yc: f64 = parts[2].parse()?;
                        let bw: f64 = parts[3].parse()?;
                        let bh: f64 = parts[4].parse()?;
                        let wf = w as f64;
                        let hf = h as f64;
                        let x1 = (xc - bw / 2.0) * wf;
                        let y1 = (yc - bh / 2.0) * hf;
                        let x2 = (xc + bw / 2.0) * wf;
                        let y2 = (yc + bh / 2.0) * hf;
                        gts.push(Instance {
                            image_id: image_id.clone(),
                            bbox: [x1, y1, x2, y2],
                            class_id: cid,
                            score: None,
                            instance_id: format!("{image_id}:gt:{idx}"),
                            ignore: false,
                            iscrowd: false,
                        });
                    }
                }
                Ok((info, gts))
            })
            .collect();

        for (info, gts) in loaded? {
            let id = info.image_id.clone();
            ds.images.insert(id.clone(), info);
            ds.gt.insert(id, gts);
        }
        return Ok(ds);
    }

    let data = read_jsonish(gt_path)?;
    let is_coco = fmt == "coco"
        || (gt_format == "auto"
            && data.is_object()
            && data.get("images").is_some()
            && data.get("annotations").is_some());

    if is_coco {
        if let Some(images) = data.get("images").and_then(Value::as_array) {
            for img in images {
                if let Some(obj) = img.as_object() {
                    let id = obj.get("id").or_else(|| obj.get("image_id")).map(val_as_id).unwrap_or_default();
                    if id.is_empty() {
                        continue;
                    }
                    ds.images.insert(
                        id.clone(),
                        ImageInfo {
                            image_id: id,
                            width: obj.get("width").and_then(Value::as_u64).map(|v| v as u32),
                            height: obj.get("height").and_then(Value::as_u64).map(|v| v as u32),
                            file_name: obj.get("file_name").and_then(Value::as_str).map(ToOwned::to_owned),
                        },
                    );
                }
            }
        }
        if let Some(cats) = data.get("categories").and_then(Value::as_array) {
            for cat in cats {
                if let Some(obj) = cat.as_object() {
                    if let Some(id) = obj.get("id").and_then(Value::as_i64) {
                        let name = obj
                            .get("name")
                            .and_then(Value::as_str)
                            .map(ToOwned::to_owned)
                            .unwrap_or_else(|| id.to_string());
                        ds.class_names.insert(id, name);
                    }
                }
            }
        }
        if let Some(anns) = data.get("annotations").and_then(Value::as_array) {
            for (idx, ann) in anns.iter().enumerate() {
                if let Some(obj) = ann.as_object() {
                    let img_id = obj.get("image_id").map(val_as_id).unwrap_or_default();
                    if img_id.is_empty() {
                        continue;
                    }
                    ds.images.entry(img_id.clone()).or_insert_with(|| ImageInfo {
                        image_id: img_id.clone(),
                        width: None,
                        height: None,
                        file_name: None,
                    });
                    ds.gt
                        .entry(img_id.clone())
                        .or_default()
                        .push(parse_instance(obj, &img_id, "xywh", idx, false)?);
                }
            }
        }
        return Ok(ds);
    }

    // Canonical JSON / JSONL
    if let Some(obj) = data.as_object() {
        if let Some(cnames) = obj.get("class_names").and_then(Value::as_object) {
            for (k, v) in cnames {
                if let Ok(cid) = k.parse::<i64>() {
                    ds.class_names
                        .insert(cid, v.as_str().unwrap_or("").to_owned());
                }
            }
        }
        if let Some(images) = obj.get("images").and_then(Value::as_array) {
            for img in images {
                if let Some(m) = img.as_object() {
                    let id = m.get("image_id").or_else(|| m.get("id")).map(val_as_id).unwrap_or_default();
                    if !id.is_empty() {
                        ds.images.insert(
                            id.clone(),
                            ImageInfo {
                                image_id: id,
                                width: m.get("width").and_then(Value::as_u64).map(|v| v as u32),
                                height: m.get("height").and_then(Value::as_u64).map(|v| v as u32),
                                file_name: m.get("file_name").or_else(|| m.get("path")).and_then(Value::as_str).map(ToOwned::to_owned),
                            },
                        );
                    }
                }
            }
        }
        if let Some(anns) = obj.get("annotations").and_then(Value::as_array) {
            for (idx, ann) in anns.iter().enumerate() {
                if let Some(m) = ann.as_object() {
                    let id = m.get("image_id").map(val_as_id).unwrap_or_default();
                    if !id.is_empty() {
                        ds.images.entry(id.clone()).or_insert_with(|| ImageInfo {
                            image_id: id.clone(),
                            width: None,
                            height: None,
                            file_name: None,
                        });
                        ds.gt
                            .entry(id.clone())
                            .or_default()
                            .push(parse_instance(m, &id, "xyxy", idx, false)?);
                    }
                }
            }
        }
    }

    let records = extract_records(&data);
    for (rec_idx, rec) in records.iter().enumerate() {
        let Some(m) = rec.as_object() else { continue };
        if !m.contains_key("ground_truth") && !m.contains_key("gt") && !m.contains_key("annotations") {
            continue;
        }
        let id = m
            .get("image_id")
            .or_else(|| m.get("id"))
            .map(val_as_id)
            .unwrap_or_else(|| rec_idx.to_string());
        ds.images.insert(
            id.clone(),
            ImageInfo {
                image_id: id.clone(),
                width: m.get("width").and_then(Value::as_u64).map(|v| v as u32),
                height: m.get("height").and_then(Value::as_u64).map(|v| v as u32),
                file_name: m.get("file_name").or_else(|| m.get("path")).and_then(Value::as_str).map(ToOwned::to_owned),
            },
        );
        let raw_objs = m
            .get("ground_truth")
            .or_else(|| m.get("gt"))
            .or_else(|| m.get("annotations"));
        let list = match raw_objs {
            Some(Value::Array(a)) => a.as_slice(),
            Some(Value::Object(o)) => o
                .get("objects")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            _ => &[],
        };
        for (idx, item) in list.iter().enumerate() {
            if let Some(im) = item.as_object() {
                ds.gt
                    .entry(id.clone())
                    .or_default()
                    .push(parse_instance(im, &id, "xyxy", idx, false)?);
            }
        }
    }

    Ok(ds)
}

fn extract_records(data: &Value) -> Vec<&Value> {
    if let Some(arr) = data.as_array() {
        return arr.iter().collect();
    }
    if let Some(obj) = data.as_object() {
        for key in ["predictions", "records", "samples", "items", "data"] {
            if let Some(arr) = obj.get(key).and_then(Value::as_array) {
                return arr.iter().collect();
            }
        }
    }
    Vec::new()
}

pub fn load_predictions(
    pred_path: &Path,
    pred_format: &str,
    ds: &mut Dataset,
) -> Result<()> {
    let data = read_jsonish(pred_path)?;
    let normalized = pred_format.to_ascii_lowercase();
    let is_coco = if normalized == "coco" {
        true
    } else if normalized == "auto" {
        if let Some(obj) = data.as_object() {
            obj.contains_key("annotations") && !obj.contains_key("images")
        } else if let Some(arr) = data.as_array() {
            !arr.is_empty()
                && arr.iter().all(|row| {
                    row.as_object().map_or(false, |m| {
                        m.contains_key("bbox")
                            && m.contains_key("image_id")
                            && (m.contains_key("category_id") || !m.contains_key("class_id"))
                    })
                })
        } else {
            false
        }
    } else {
        false
    };
    let default_fmt = if is_coco { "xywh" } else { "xyxy" };
    let records = if is_coco {
        if let Some(obj) = data.as_object() {
            obj.get("predictions")
                .or_else(|| obj.get("annotations"))
                .and_then(Value::as_array)
                .map(|a| a.iter().collect())
                .unwrap_or_default()
        } else {
            extract_records(&data)
        }
    } else {
        extract_records(&data)
    };

    for (rec_idx, rec) in records.iter().enumerate() {
        let Some(m) = rec.as_object() else { continue };
        let Some(raw_id) = m.get("image_id").or_else(|| m.get("id")) else {
            continue;
        };
        let image_id = val_as_id(raw_id);
        if m.contains_key("bbox") || m.contains_key("box") {
            ds.images.entry(image_id.clone()).or_insert_with(|| ImageInfo {
                image_id: image_id.clone(),
                width: None,
                height: None,
                file_name: None,
            });
            let inst = parse_instance(m, &image_id, default_fmt, rec_idx, true)?;
            ds.predictions.entry(image_id).or_default().push(inst);
            continue;
        }
        ds.images.entry(image_id.clone()).or_insert_with(|| ImageInfo {
            image_id: image_id.clone(),
            width: m.get("width").and_then(Value::as_u64).map(|v| v as u32),
            height: m.get("height").and_then(Value::as_u64).map(|v| v as u32),
            file_name: m.get("file_name").or_else(|| m.get("path")).and_then(Value::as_str).map(ToOwned::to_owned),
        });
        let objs = m
            .get("predictions")
            .or_else(|| m.get("detections"))
            .or_else(|| m.get("objects"))
            .and_then(Value::as_array);
        if let Some(arr) = objs {
            for (idx, item) in arr.iter().enumerate() {
                if let Some(im) = item.as_object() {
                    let inst = parse_instance(im, &image_id, default_fmt, idx, true)?;
                    ds.predictions.entry(image_id.clone()).or_default().push(inst);
                }
            }
        }
    }
    Ok(())
}

struct ImageEvalOut {
    tp: usize,
    fp: usize,
    fn_count: usize,
    gt_count: usize,
    pred_count_at_thr: usize,
    per_image_row: Value,
    per_gt_rows: Vec<Value>,
    per_pred_rows: Vec<Value>,
    error_events: Vec<Value>,
    matched_scores: Vec<f64>,
    low_conf_recoverable: usize,
    below_thr_preds: usize,
    best_same_ious: Vec<Option<f64>>,
    best_any_ious: Vec<Option<f64>>,
    cand_recall_matches: Vec<usize>,
    overlap_gt_pairs: Vec<Value>,
    overlap_pred_pairs: Vec<Value>,
}

pub fn run_diagnose_eval(args: &DiagnoseEvalArgs) -> Result<Value> {
    let cfg = load_config(args.config.as_deref())?;
    let mut ds = load_ground_truth(
        &args.gt,
        &args.gt_format,
        &args.split,
        args.base_dir.as_deref(),
    )?;
    load_predictions(&args.pred, &args.pred_format, &mut ds)?;

    fs::create_dir_all(&args.output)?;
    let raw_dir = args.output.join("raw_data");
    fs::create_dir_all(&raw_dir)?;

    let all_image_ids: Vec<String> = {
        let mut set = BTreeSet::new();
        set.extend(ds.images.keys().cloned());
        set.extend(ds.gt.keys().cloned());
        set.extend(ds.predictions.keys().cloned());
        set.into_iter().collect()
    };

    let all_areas: Vec<f64> = ds
        .gt
        .values()
        .flat_map(|v| v.iter())
        .filter(|g| !g.ignore)
        .map(|g| box_area(g.bbox))
        .collect();
    let area_quantiles = (
        quantile(&all_areas, 0.25),
        quantile(&all_areas, 0.50),
        quantile(&all_areas, 0.75),
    );

    // Parallel per-image evaluation (matching + error attribution + overlap — zero O(Images*Objects) scans!)
    let per_image_outs: Vec<ImageEvalOut> = all_image_ids
        .par_iter()
        .map(|img_id| evaluate_one_image(img_id, &ds, &cfg, area_quantiles))
        .collect();

    let mut total_tp = 0usize;
    let mut total_fp = 0usize;
    let mut total_fn = 0usize;
    let mut total_gt = 0usize;
    let mut total_pred_at_thr = 0usize;
    let mut total_low_conf_rec = 0usize;
    let mut total_below_thr = 0usize;
    let mut all_matched_scores = Vec::new();
    let mut all_best_same = Vec::new();
    let mut all_best_any = Vec::new();
    let mut cand_matches_sum = vec![0usize; cfg.candidate_iou_thresholds.len()];

    let mut per_image_rows = Vec::with_capacity(per_image_outs.len());
    let mut per_gt_rows = Vec::new();
    let mut per_pred_rows = Vec::new();
    let mut all_error_events = Vec::new();
    let mut error_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut error_image_count = 0usize;
    let mut overlap_gt_pairs = Vec::new();
    let mut overlap_pred_pairs = Vec::new();

    for out in per_image_outs {
        total_tp += out.tp;
        total_fp += out.fp;
        total_fn += out.fn_count;
        total_gt += out.gt_count;
        total_pred_at_thr += out.pred_count_at_thr;
        total_low_conf_rec += out.low_conf_recoverable;
        total_below_thr += out.below_thr_preds;
        all_matched_scores.extend(out.matched_scores);
        all_best_same.extend(out.best_same_ious);
        all_best_any.extend(out.best_any_ious);
        for (i, c) in out.cand_recall_matches.iter().enumerate() {
            cand_matches_sum[i] += c;
        }
        if !out.error_events.is_empty() {
            error_image_count += 1;
        }
        for ev in &out.error_events {
            if let Some(et) = ev.get("error_type").and_then(Value::as_str) {
                *error_counts.entry(et.to_owned()).or_insert(0) += 1;
            }
        }
        per_image_rows.push(out.per_image_row);
        per_gt_rows.extend(out.per_gt_rows);
        per_pred_rows.extend(out.per_pred_rows);
        all_error_events.extend(out.error_events);
        overlap_gt_pairs.extend(out.overlap_gt_pairs);
        overlap_pred_pairs.extend(out.overlap_pred_pairs);
    }

    let img_n = per_image_rows.len() as f64;
    let precision = safe_div(total_tp as f64, (total_tp + total_fp) as f64);
    let recall = safe_div(total_tp as f64, (total_tp + total_fn) as f64);
    let f1 = safe_div(
        (2 * total_tp) as f64,
        (2 * total_tp + total_fp + total_fn) as f64,
    );

    let count_mae = if img_n > 0.0 {
        Some(
            per_image_rows
                .iter()
                .filter_map(|r| r.get("count_absolute_error").and_then(Value::as_f64))
                .sum::<f64>()
                / img_n,
        )
    } else {
        None
    };
    let count_bias = if img_n > 0.0 {
        Some(
            per_image_rows
                .iter()
                .filter_map(|r| r.get("count_error").and_then(Value::as_f64))
                .sum::<f64>()
                / img_n,
        )
    } else {
        None
    };
    let count_exact_rate = if img_n > 0.0 {
        Some(
            per_image_rows
                .iter()
                .filter(|r| r.get("count_exact").and_then(Value::as_bool) == Some(true))
                .count() as f64
                / img_n,
        )
    } else {
        None
    };

    let mean_matched_score = if !all_matched_scores.is_empty() {
        Some(all_matched_scores.iter().sum::<f64>() / all_matched_scores.len() as f64)
    } else {
        None
    };
    let median_matched_score = quantile(&all_matched_scores, 0.5);

    let mut aggregate = serde_json::Map::new();
    aggregate.insert("tp".into(), json!(total_tp));
    aggregate.insert("fp".into(), json!(total_fp));
    aggregate.insert("fn".into(), json!(total_fn));
    aggregate.insert("image_count".into(), json!(per_image_rows.len()));
    aggregate.insert("gt_count".into(), json!(total_gt));
    aggregate.insert("prediction_count_at_threshold".into(), json!(total_pred_at_thr));
    aggregate.insert("precision".into(), json!(precision));
    aggregate.insert("recall".into(), json!(recall));
    aggregate.insert("f1".into(), json!(f1));
    aggregate.insert("count_mae".into(), json!(count_mae));
    aggregate.insert("count_bias_pred_minus_gt".into(), json!(count_bias));
    aggregate.insert("count_exact_rate".into(), json!(count_exact_rate));
    aggregate.insert("mean_fp_per_image".into(), json!(safe_div(total_fp as f64, img_n)));
    aggregate.insert("mean_fn_per_image".into(), json!(safe_div(total_fn as f64, img_n)));
    aggregate.insert("mean_matched_score".into(), json!(mean_matched_score));
    aggregate.insert("median_matched_score".into(), json!(median_matched_score));
    aggregate.insert("below_threshold_prediction_count".into(), json!(total_below_thr));
    aggregate.insert("low_confidence_recoverable_gt_count".into(), json!(total_low_conf_rec));
    aggregate.insert(
        "low_confidence_recoverable_gt_rate".into(),
        json!(safe_div(total_low_conf_rec as f64, total_gt as f64)),
    );

    for (idx, &thr) in cfg.candidate_iou_thresholds.iter().enumerate() {
        let cov = safe_div(
            all_best_same
                .iter()
                .filter(|x| x.map(|v| v >= thr).unwrap_or(false))
                .count() as f64,
            all_best_same.len() as f64,
        );
        aggregate.insert(
            format!("recall_at_iou_{}", fmt_edge(thr)),
            json!(safe_div(cand_matches_sum[idx] as f64, total_gt as f64)),
        );
        aggregate.insert(format!("candidate_coverage_iou_{}", fmt_edge(thr)), json!(cov));
    }

    // Parallel threshold sweep
    let sweep_rows: Vec<Value> = cfg
        .score_sweep
        .par_iter()
        .map(|&thr| {
            let (mut stp, mut sfp, mut sfn) = (0usize, 0usize, 0usize);
            for img_id in &all_image_ids {
                let preds = ds.predictions.get(img_id).map(Vec::as_slice).unwrap_or(&[]);
                let gts_all = ds.gt.get(img_id).map(Vec::as_slice).unwrap_or(&[]);
                let active: Vec<&Instance> = gts_all.iter().filter(|g| !g.ignore).collect();
                let (m, up, ug) = greedy_match(preds, &active, thr, cfg.match_iou);
                stp += m.len();
                sfp += up.len();
                sfn += ug.len();
            }
            json!({
                "score_threshold": thr,
                "tp": stp,
                "fp": sfp,
                "fn": sfn,
                "precision": safe_div(stp as f64, (stp + sfp) as f64),
                "recall": safe_div(stp as f64, (stp + sfn) as f64),
                "f1": safe_div((2 * stp) as f64, (2 * stp + sfp + sfn) as f64),
                "fp_per_image": safe_div(sfp as f64, img_n),
            })
        })
        .collect();

    write_json_rows_csv(&raw_dir.join("per_image.csv"), &per_image_rows)?;
    write_json_rows_csv(&raw_dir.join("per_gt.csv"), &per_gt_rows)?;
    write_json_rows_csv(&raw_dir.join("per_prediction.csv"), &per_pred_rows)?;
    write_json_rows_csv(&raw_dir.join("error_events.csv"), &all_error_events)?;
    write_json_rows_csv(&raw_dir.join("threshold_sweep.csv"), &sweep_rows)?;
    write_json_rows_csv(&raw_dir.join("overlap_gt_pairs.csv"), &overlap_gt_pairs)?;
    write_json_rows_csv(&raw_dir.join("overlap_prediction_pairs.csv"), &overlap_pred_pairs)?;

    let summary = json!({
        "aggregate": Value::Object(aggregate),
        "error_counts": error_counts,
        "error_event_count": all_error_events.len(),
        "error_image_count": error_image_count,
        "warning_count": ds.warnings.len(),
    });
    atomic_write_text(
        &args.output.join("summary.json"),
        &(serde_json::to_string_pretty(&summary)? + "\n"),
    )?;
    atomic_write_text(
        &args.output.join("run_info.json"),
        &(serde_json::to_string_pretty(&json!({
            "status": "completed",
            "engine": "vtools-core-rust",
            "inputs": {
                "gt": clean_abs_path(&args.gt),
                "predictions": clean_abs_path(&args.pred),
            },
            "config": cfg,
        }))? + "\n"),
    )?;

    println!("本次运行目录：{}", clean_abs_path(&args.output));
    println!("诊断完成：{}", clean_abs_path(&args.output));
    println!(
        "诊断匹配：Precision={} Recall={} F1={}",
        fmt_opt(precision),
        fmt_opt(recall),
        fmt_opt(f1)
    );
    println!(
        "框重叠：GT 框对={}，疑似重复预测对={}",
        overlap_gt_pairs.len(),
        overlap_pred_pairs.len()
    );

    Ok(summary)
}

fn fmt_opt(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.4}")).unwrap_or_else(|| "N/A".to_owned())
}

fn evaluate_one_image(
    image_id: &str,
    ds: &Dataset,
    cfg: &EvalConfig,
    area_quantiles: (Option<f64>, Option<f64>, Option<f64>),
) -> ImageEvalOut {
    let info = ds.images.get(image_id);
    let image_gts = ds.gt.get(image_id).map(Vec::as_slice).unwrap_or(&[]);
    let active_gts: Vec<&Instance> = image_gts.iter().filter(|g| !g.ignore).collect();
    let ignored_gts: Vec<&Instance> = image_gts.iter().filter(|g| g.ignore).collect();
    let preds = ds.predictions.get(image_id).map(Vec::as_slice).unwrap_or(&[]);

    let (matches, mut unmatched_pred, unmatched_gt) =
        greedy_match(preds, &active_gts, cfg.score_threshold, cfg.match_iou);
    let matched_pred_set: HashSet<usize> = matches.iter().map(|&(p, _, _)| p).collect();
    let matched_gt_map: HashMap<usize, (usize, f64)> =
        matches.iter().map(|&(p, g, iou)| (g, (p, iou))).collect();

    let mut ignored_preds: HashMap<usize, (f64, &Instance)> = HashMap::new();
    if !ignored_gts.is_empty() {
        for &p_idx in &unmatched_pred {
            if let Some(hit) = ignored_match(&preds[p_idx], &ignored_gts, cfg.match_iou) {
                ignored_preds.insert(p_idx, hit);
            }
        }
        unmatched_pred.retain(|idx| !ignored_preds.contains_key(idx));
    }

    let tp = matches.len();
    let fp = unmatched_pred.len();
    let fn_count = unmatched_gt.len();
    let mut per_pred_rows = Vec::with_capacity(preds.len());
    let mut below_thr_preds = 0usize;

    for &(p_idx, g_idx, iou) in &matches {
        let p = &preds[p_idx];
        let g = active_gts[g_idx];
        per_pred_rows.push(json!({
            "image_id": image_id,
            "prediction_id": p.instance_id,
            "class_id": p.class_id,
            "score": pred_score(p),
            "error_type": "TP",
            "matched_gt_id": g.instance_id,
            "iou": iou,
            "operating_included": true,
        }));
    }

    for (p_idx, p) in preds.iter().enumerate() {
        if let Some(&(ov, gt)) = ignored_preds.get(&p_idx) {
            per_pred_rows.push(json!({
                "image_id": image_id,
                "prediction_id": p.instance_id,
                "class_id": p.class_id,
                "score": pred_score(p),
                "error_type": "ignored",
                "matched_gt_id": gt.instance_id,
                "iou": ov,
                "operating_included": false,
            }));
            continue;
        }
        if matched_pred_set.contains(&p_idx) {
            continue;
        }
        let s = pred_score(p);
        let mut best_same = -1.0f64;
        let mut best_any = -1.0f64;
        let mut nearest_gt: Option<&Instance> = None;
        for &gt in &active_gts {
            let iou = box_iou(p.bbox, gt.bbox);
            if iou > best_any {
                best_any = iou;
                nearest_gt = Some(gt);
            }
            if gt.class_id == p.class_id && iou > best_same {
                best_same = iou;
            }
        }
        if s < cfg.score_threshold {
            below_thr_preds += 1;
            let low_type = if best_same >= cfg.match_iou {
                "below_threshold_correct"
            } else if best_any >= cfg.match_iou {
                "below_threshold_classification"
            } else if best_same >= cfg.localization_iou_floor {
                "below_threshold_localization"
            } else {
                "below_threshold"
            };
            per_pred_rows.push(json!({
                "image_id": image_id,
                "prediction_id": p.instance_id,
                "class_id": p.class_id,
                "score": s,
                "error_type": low_type,
                "matched_gt_id": nearest_gt.map(|g| g.instance_id.as_str()).unwrap_or(""),
                "iou": if best_any > 0.0 { best_any } else { 0.0 },
                "operating_included": false,
            }));
            continue;
        }
        let err_type = if best_same >= cfg.match_iou {
            "duplicate"
        } else if best_any >= cfg.match_iou {
            "classification"
        } else if best_same >= cfg.localization_iou_floor {
            "localization"
        } else if best_any >= cfg.localization_iou_floor {
            "classification_localization"
        } else {
            "background"
        };
        per_pred_rows.push(json!({
            "image_id": image_id,
            "prediction_id": p.instance_id,
            "class_id": p.class_id,
            "score": s,
            "error_type": err_type,
            "matched_gt_id": nearest_gt.map(|g| g.instance_id.as_str()).unwrap_or(""),
            "iou": if best_any > 0.0 { best_any } else { 0.0 },
            "operating_included": true,
        }));
    }

    let mut per_gt_rows = Vec::with_capacity(active_gts.len());
    let mut matched_scores = Vec::new();
    let mut low_conf_recoverable = 0usize;
    let mut best_same_ious = Vec::with_capacity(active_gts.len());
    let mut best_any_ious = Vec::with_capacity(active_gts.len());
    let mut gt_miss_reasons: HashMap<&str, &str> = HashMap::new();

    for (g_idx, &gt) in active_gts.iter().enumerate() {
        let (work_same, work_same_p) = max_iou(preds, gt, cfg.score_threshold, true);
        let (work_any, _) = max_iou(preds, gt, cfg.score_threshold, false);
        let (cand_same, cand_same_p) = max_iou(preds, gt, cfg.candidate_threshold, true);
        let (cand_any, cand_any_p) = max_iou(preds, gt, cfg.candidate_threshold, false);
        best_same_ious.push(cand_same_p.map(|_| cand_same));
        best_any_ious.push(cand_any_p.map(|_| cand_any));

        let (matched, matched_pid, score, reason) = if let Some(&(p_idx, _)) = matched_gt_map.get(&g_idx) {
            let p = &preds[p_idx];
            let s = pred_score(p);
            matched_scores.push(s);
            (true, p.instance_id.as_str(), s, "TP")
        } else {
            let s = cand_same_p.map(pred_score).unwrap_or(0.0);
            let r = if cand_same_p.is_some()
                && cand_same >= cfg.match_iou
                && (work_same_p.is_none() || work_same < cfg.match_iou)
            {
                low_conf_recoverable += 1;
                "miss_low_confidence"
            } else if work_same_p.is_some() && work_same >= cfg.match_iou {
                "miss_duplicate_competition"
            } else if cand_same_p.is_some() && cand_same >= cfg.localization_iou_floor {
                "miss_localization"
            } else if cand_any_p.is_some() && cand_any >= cfg.match_iou {
                "miss_classification"
            } else if cand_any_p.is_some() && cand_any >= cfg.localization_iou_floor {
                "miss_classification_localization"
            } else {
                "miss_no_candidate"
            };
            (false, "", s, r)
        };
        gt_miss_reasons.insert(gt.instance_id.as_str(), reason);

        let w = (gt.bbox[2] - gt.bbox[0]).max(0.0);
        let h = (gt.bbox[3] - gt.bbox[1]).max(0.0);
        let short_side = w.min(h);
        let area = w * h;
        let rel_area = info
            .and_then(|inf| inf.width.zip(inf.height))
            .filter(|&(iw, ih)| iw > 0 && ih > 0)
            .map(|(iw, ih)| area / (iw as f64 * ih as f64));
        let max_gt_overlap = active_gts
            .iter()
            .enumerate()
            .filter(|&(other_idx, _)| other_idx != g_idx)
            .map(|(_, other)| box_iou(gt.bbox, other.bbox))
            .fold(0.0f64, f64::max);
        let area_group = match area_quantiles {
            (None, _, _) => "area_unknown",
            (Some(q1), q2, q3) if area < q1 => {
                let _ = (q2, q3);
                "area_q1"
            }
            (Some(q1), q2, _) if area < q2.unwrap_or(q1) => "area_q2",
            (Some(q1), q2, q3) if area < q3.unwrap_or_else(|| q2.unwrap_or(q1)) => "area_q3",
            _ => "area_q4",
        };
        let overlap_group = if max_gt_overlap >= 0.30 {
            "crowded"
        } else if max_gt_overlap >= 0.10 {
            "nearby"
        } else {
            "isolated"
        };

        per_gt_rows.push(json!({
            "image_id": image_id,
            "gt_id": gt.instance_id,
            "class_id": gt.class_id,
            "matched": matched,
            "matched_prediction_id": matched_pid,
            "match_score": score,
            "best_same_class_iou": cand_same,
            "best_any_class_iou": cand_any,
            "best_same_class_iou_at_work_threshold": work_same,
            "best_any_class_iou_at_work_threshold": work_any,
            "miss_reason": reason,
            "width_px": w,
            "height_px": h,
            "short_side_px": short_side,
            "area_px2": area,
            "relative_area": rel_area,
            "size_short_side_group": label_bin(short_side, &cfg.short_side_bins, "short_side"),
            "size_area_quantile_group": area_group,
            "max_gt_overlap": max_gt_overlap,
            "overlap_group": overlap_group,
            "density_group": label_bin(active_gts.len() as f64, &cfg.density_bins, "gt_per_image"),
        }));
    }

    // Mutually exclusive error event stream (O(U_gt * U_pred) per image, zero global table scan!)
    let mut error_events = Vec::new();
    let mut candidate_pairs: Vec<(u8, f64, f64, usize, usize, &str)> = Vec::new();
    for &g_idx in &unmatched_gt {
        let gt = active_gts[g_idx];
        for &p_idx in &unmatched_pred {
            let p = &preds[p_idx];
            let iou = box_iou(p.bbox, gt.bbox);
            if iou < cfg.localization_iou_floor {
                continue;
            }
            let (err_type, prio) = if p.class_id == gt.class_id {
                if iou >= cfg.match_iou {
                    ("duplicate", 0)
                } else {
                    ("localization", 1)
                }
            } else if iou >= cfg.match_iou {
                ("classification", 0)
            } else {
                ("classification_localization", 2)
            };
            candidate_pairs.push((prio, iou, pred_score(p), g_idx, p_idx, err_type));
        }
    }
    candidate_pairs.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| active_gts[a.3].instance_id.cmp(&active_gts[b.3].instance_id))
            .then_with(|| preds[a.4].instance_id.cmp(&preds[b.4].instance_id))
    });

    let mut used_g = HashSet::new();
    let mut used_p = HashSet::new();
    let mut seq = 0usize;
    for (_, iou, _, g_idx, p_idx, err_type) in candidate_pairs {
        if used_g.contains(&g_idx) || used_p.contains(&p_idx) {
            continue;
        }
        used_g.insert(g_idx);
        used_p.insert(p_idx);
        seq += 1;
        error_events.push(json!({
            "event_id": format!("{image_id}:error:{seq:04}"),
            "image_id": image_id,
            "error_type": err_type,
            "gt_id": active_gts[g_idx].instance_id,
            "prediction_id": preds[p_idx].instance_id,
            "iou": iou,
            "score": pred_score(&preds[p_idx]),
            "reason": err_type,
        }));
    }
    for &g_idx in &unmatched_gt {
        if used_g.contains(&g_idx) {
            continue;
        }
        seq += 1;
        let gt = active_gts[g_idx];
        let reason = gt_miss_reasons.get(gt.instance_id.as_str()).copied().unwrap_or("missed");
        error_events.push(json!({
            "event_id": format!("{image_id}:error:{seq:04}"),
            "image_id": image_id,
            "error_type": "missed",
            "gt_id": gt.instance_id,
            "prediction_id": "",
            "iou": 0.0,
            "score": Value::Null,
            "reason": reason,
        }));
    }
    for &p_idx in &unmatched_pred {
        if used_p.contains(&p_idx) {
            continue;
        }
        seq += 1;
        let p = &preds[p_idx];
        let mut best_same = (-1.0f64, None::<&Instance>);
        let mut best_any = (-1.0f64, None::<&Instance>);
        for &gt in &active_gts {
            let iou = box_iou(p.bbox, gt.bbox);
            if iou > best_any.0 {
                best_any = (iou, Some(gt));
            }
            if gt.class_id == p.class_id && iou > best_same.0 {
                best_same = (iou, Some(gt));
            }
        }
        let (err_type, linked) = if best_same.0 >= cfg.match_iou {
            ("duplicate", best_same.1)
        } else if best_any.0 >= cfg.match_iou {
            ("classification", best_any.1)
        } else if best_same.0 >= cfg.localization_iou_floor {
            ("localization", best_same.1)
        } else if best_any.0 >= cfg.localization_iou_floor {
            ("classification_localization", best_any.1)
        } else {
            ("background", None)
        };
        let iou = linked.map(|g| box_iou(p.bbox, g.bbox)).unwrap_or(0.0);
        error_events.push(json!({
            "event_id": format!("{image_id}:error:{seq:04}"),
            "image_id": image_id,
            "error_type": err_type,
            "gt_id": linked.map(|g| g.instance_id.as_str()).unwrap_or(""),
            "prediction_id": p.instance_id,
            "iou": iou,
            "score": pred_score(p),
            "reason": err_type,
        }));
    }

    // Overlap pairs (GT pairs & high-overlap prediction pairs)
    let mut overlap_gt_pairs = Vec::new();
    for i in 0..active_gts.len() {
        for j in (i + 1)..active_gts.len() {
            let a = active_gts[i];
            let b = active_gts[j];
            let inter = intersection_area(a.bbox, b.bbox);
            if inter <= 0.0 {
                continue;
            }
            let aa = box_area(a.bbox);
            let ab = box_area(b.bbox);
            let iou = inter / (aa + ab - inter);
            let smaller = aa.min(ab);
            let smaller_ratio = if smaller > 0.0 { inter / smaller } else { 0.0 };
            if iou >= cfg.overlap_iou_threshold || smaller_ratio >= cfg.overlap_smaller_area_threshold {
                overlap_gt_pairs.push(json!({
                    "image_id": image_id,
                    "gt_a": a.instance_id,
                    "gt_b": b.instance_id,
                    "class_a": a.class_id,
                    "class_b": b.class_id,
                    "iou": iou,
                    "smaller_area_ratio": smaller_ratio,
                }));
            }
        }
    }

    let op_preds: Vec<&Instance> = preds
        .iter()
        .filter(|p| pred_score(p) >= cfg.score_threshold)
        .collect();
    let mut overlap_pred_pairs = Vec::new();
    for i in 0..op_preds.len() {
        for j in (i + 1)..op_preds.len() {
            let a = op_preds[i];
            let b = op_preds[j];
            let inter = intersection_area(a.bbox, b.bbox);
            if inter <= 0.0 {
                continue;
            }
            let aa = box_area(a.bbox);
            let ab = box_area(b.bbox);
            let iou = inter / (aa + ab - inter);
            let smaller = aa.min(ab);
            let smaller_ratio = if smaller > 0.0 { inter / smaller } else { 0.0 };
            if iou >= cfg.overlap_iou_threshold || smaller_ratio >= cfg.overlap_smaller_area_threshold {
                overlap_pred_pairs.push(json!({
                    "image_id": image_id,
                    "pred_a": a.instance_id,
                    "pred_b": b.instance_id,
                    "class_a": a.class_id,
                    "class_b": b.class_id,
                    "iou": iou,
                    "smaller_area_ratio": smaller_ratio,
                }));
            }
        }
    }

    let cand_recall_matches: Vec<usize> = cfg
        .candidate_iou_thresholds
        .iter()
        .map(|&thr| greedy_match(preds, &active_gts, cfg.candidate_threshold, thr).0.len())
        .collect();

    let pred_count_at_thr = tp + fp;
    let count_error = pred_count_at_thr as isize - active_gts.len() as isize;
    let per_image_row = json!({
        "image_id": image_id,
        "gt_count": active_gts.len(),
        "prediction_count_at_threshold": pred_count_at_thr,
        "tp": tp,
        "fp": fp,
        "fn": fn_count,
        "precision": safe_div(tp as f64, (tp + fp) as f64),
        "recall": safe_div(tp as f64, (tp + fn_count) as f64),
        "f1": safe_div((2 * tp) as f64, (2 * tp + fp + fn_count) as f64),
        "count_error": count_error,
        "count_absolute_error": count_error.unsigned_abs(),
        "count_exact": count_error == 0,
        "error_event_count": error_events.len(),
    });

    ImageEvalOut {
        tp,
        fp,
        fn_count,
        gt_count: active_gts.len(),
        pred_count_at_thr,
        per_image_row,
        per_gt_rows,
        per_pred_rows,
        error_events,
        matched_scores,
        low_conf_recoverable,
        below_thr_preds,
        best_same_ious,
        best_any_ious,
        cand_recall_matches,
        overlap_gt_pairs,
        overlap_pred_pairs,
    }
}

fn write_json_rows_csv(path: &Path, rows: &[Value]) -> Result<()> {
    let mut keys: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for row in rows {
        if let Some(obj) = row.as_object() {
            for k in obj.keys() {
                if seen.insert(k.clone()) {
                    keys.push(k.clone());
                }
            }
        }
    }
    let mut buf = Vec::new();
    {
        let mut wtr = csv::Writer::from_writer(&mut buf);
        if !keys.is_empty() {
            wtr.write_record(&keys)?;
            for row in rows {
                if let Some(obj) = row.as_object() {
                    let rec: Vec<String> = keys
                        .iter()
                        .map(|k| match obj.get(k) {
                            None | Some(Value::Null) => String::new(),
                            Some(Value::String(s)) => s.clone(),
                            Some(Value::Bool(b)) => b.to_string(),
                            Some(Value::Number(n)) => n.to_string(),
                            Some(other) => other.to_string(),
                        })
                        .collect();
                    wtr.write_record(&rec)?;
                }
            }
        }
        wtr.flush()?;
    }
    atomic_write_bytes(path, &buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_match_and_iou_behave_accurately() {
        let a = [0.0, 0.0, 10.0, 10.0];
        let b = [5.0, 0.0, 15.0, 10.0];
        assert!((box_iou(a, b) - (50.0 / 150.0)).abs() < 1e-9);

        let gts = vec![Instance {
            image_id: "img1".into(),
            bbox: [0.0, 0.0, 10.0, 10.0],
            class_id: 0,
            score: None,
            instance_id: "gt0".into(),
            ignore: false,
            iscrowd: false,
        }];
        let preds = vec![
            Instance {
                image_id: "img1".into(),
                bbox: [0.0, 0.0, 10.0, 10.0],
                class_id: 0,
                score: Some(0.9),
                instance_id: "p0".into(),
                ignore: false,
                iscrowd: false,
            },
            Instance {
                image_id: "img1".into(),
                bbox: [0.0, 0.0, 10.0, 10.0],
                class_id: 0,
                score: Some(0.6),
                instance_id: "p1".into(),
                ignore: false,
                iscrowd: false,
            },
        ];
        let active: Vec<&Instance> = gts.iter().collect();
        let (m, up, ug) = greedy_match(&preds, &active, 0.25, 0.5);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].0, 0);
        assert_eq!(up, vec![1]);
        assert!(ug.is_empty());
    }
}
