use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use image::{DynamicImage, GenericImageView, ImageFormat, Rgb, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use walkdir::WalkDir;

use crate::perceptual::{compute_dhash64, compute_laplacian_sharpness, hamming_distance};
use crate::util::{atomic_write_bytes, atomic_write_text, clean_abs_path, next_run_dir, sha256_hex};

pub const BBOX_BOUNDARY_TOLERANCE: f64 = 1e-6;
pub const IMAGE_SUFFIXES: &[&str] = &[
    "jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff", "gif",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditIssue {
    pub severity: String,
    pub code: String,
    pub split: String,
    pub image: String,
    pub label: String,
    pub line: String,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct DatasetCheckArgs {
    pub data: PathBuf,
    pub output_root: Option<PathBuf>,
    pub sample_count: usize,
    pub near_dup_hamming: u32,
    pub min_sharpness: f64,
}

#[derive(Debug, Clone)]
pub struct AuditOutcome {
    pub run_dir: PathBuf,
    pub summary: Value,
    pub exit_code: i32,
}

type YoloBox = (i64, f64, f64, f64, f64);

struct PerImageResult {
    split: String,
    image_path: PathBuf,
    digest: Option<String>,
    dhash: Option<u64>,
    issues: Vec<AuditIssue>,
    class_counts: HashMap<i64, usize>,
    image_size_bucket: Option<&'static str>,
    box_size_buckets: Vec<&'static str>,
    aspect_ratio_buckets: Vec<&'static str>,
    high_overlap_pairs: usize,
    sample_rel: Option<String>,
}

pub fn is_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| IMAGE_SUFFIXES.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn parse_dataset_names(names: Option<&serde_yaml::Value>, nc: Option<i64>) -> BTreeMap<i64, String> {
    let mut out = BTreeMap::new();
    match names {
        Some(serde_yaml::Value::Mapping(map)) => {
            for (k, v) in map {
                let id = match k {
                    serde_yaml::Value::Number(n) => n.as_i64(),
                    serde_yaml::Value::String(s) => s.trim().parse::<i64>().ok(),
                    _ => None,
                };
                if let Some(id) = id {
                    let label = match v {
                        serde_yaml::Value::String(s) => s.clone(),
                        other => serde_yaml::to_string(other).unwrap_or_default().trim().to_owned(),
                    };
                    out.insert(id, label);
                }
            }
        }
        Some(serde_yaml::Value::Sequence(seq)) => {
            for (idx, v) in seq.iter().enumerate() {
                let label = match v {
                    serde_yaml::Value::String(s) => s.clone(),
                    other => serde_yaml::to_string(other).unwrap_or_default().trim().to_owned(),
                };
                out.insert(idx as i64, label);
            }
        }
        _ => {
            let count = nc.unwrap_or(0).max(0);
            for idx in 0..count {
                out.insert(idx, format!("class_{idx}"));
            }
        }
    }
    out
}

pub fn resolve_dataset_root(data_yaml: &Path, raw_path: Option<&str>, base_dir: Option<&Path>) -> PathBuf {
    let yaml_parent = data_yaml.parent().unwrap_or_else(|| Path::new("."));
    let Some(raw_str) = raw_path.map(str::trim).filter(|s| !s.is_empty()) else {
        return fs::canonicalize(yaml_parent).unwrap_or_else(|_| yaml_parent.to_path_buf());
    };
    let raw = PathBuf::from(raw_str);
    if raw.is_absolute() {
        return fs::canonicalize(&raw).unwrap_or(raw);
    }
    let mut candidates = vec![yaml_parent.join(&raw)];
    if let Some(base) = base_dir {
        candidates.push(base.join(&raw));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(&raw));
    }
    for cand in &candidates {
        if cand.exists() {
            return fs::canonicalize(cand).unwrap_or_else(|_| cand.clone());
        }
    }
    fs::canonicalize(&candidates[0]).unwrap_or_else(|_| candidates[0].clone())
}

pub fn expand_ultralytics_source(
    source: &serde_yaml::Value,
    root: &Path,
    data_yaml: &Path,
) -> Result<Vec<PathBuf>> {
    let items: Vec<&serde_yaml::Value> = match source {
        serde_yaml::Value::Sequence(seq) => seq.iter().collect(),
        other => vec![other],
    };

    let yaml_parent = data_yaml.parent().unwrap_or_else(|| Path::new("."));
    let mut result = Vec::new();

    for item in items {
        let Some(raw_str) = item.as_str() else {
            continue;
        };
        let raw = PathBuf::from(raw_str);
        let mut candidate = if raw.is_absolute() {
            raw.clone()
        } else {
            root.join(&raw)
        };
        if !candidate.exists() && !raw.is_absolute() {
            let fallback = yaml_parent.join(&raw);
            if fallback.exists() {
                candidate = fallback;
            }
        }

        if candidate.is_dir() {
            let mut dir_imgs: Vec<PathBuf> = WalkDir::new(&candidate)
                .into_iter()
                .filter_map(Result::ok)
                .filter(|e| e.file_type().is_file() && is_image_path(e.path()))
                .map(|e| e.into_path())
                .collect();
            dir_imgs.sort();
            result.extend(dir_imgs);
        } else if candidate.is_file()
            && candidate
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| matches!(e.to_ascii_lowercase().as_str(), "txt" | "list"))
                .unwrap_or(false)
        {
            let text = fs::read_to_string(&candidate)
                .with_context(|| format!("无法读取划分列表: {}", candidate.display()))?;
            let list_parent = candidate.parent().unwrap_or_else(|| Path::new("."));
            for line in text.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let listed_raw = PathBuf::from(trimmed);
                let listed = if listed_raw.is_absolute() {
                    listed_raw
                } else {
                    let cands = [
                        list_parent.join(&listed_raw),
                        root.join(&listed_raw),
                        yaml_parent.join(&listed_raw),
                    ];
                    cands
                        .iter()
                        .find(|p| p.exists())
                        .cloned()
                        .unwrap_or_else(|| cands[0].clone())
                };
                if listed.is_file() && is_image_path(&listed) {
                    result.push(listed);
                } else if listed.is_dir() {
                    let mut dir_imgs: Vec<PathBuf> = WalkDir::new(&listed)
                        .into_iter()
                        .filter_map(Result::ok)
                        .filter(|e| e.file_type().is_file() && is_image_path(e.path()))
                        .map(|e| e.into_path())
                        .collect();
                    dir_imgs.sort();
                    result.extend(dir_imgs);
                }
            }
        } else if candidate.is_file() && is_image_path(&candidate) {
            result.push(candidate);
        } else {
            bail!(
                "Ultralytics 数据集 split 路径不存在或不是图片：{}",
                candidate.display()
            );
        }
    }

    let mut unique = Vec::new();
    let mut seen = HashSet::new();
    for path in result {
        let resolved = fs::canonicalize(&path).unwrap_or(path);
        if seen.insert(resolved.clone()) {
            unique.push(resolved);
        }
    }
    Ok(unique)
}

pub fn ultralytics_label_path(image_path: &Path, root: &Path) -> PathBuf {
    let comps: Vec<Component<'_>> = image_path.components().collect();
    let last_images = comps.iter().rposition(|c| match c {
        Component::Normal(s) => s.to_str().map(|t| t.eq_ignore_ascii_case("images")).unwrap_or(false),
        _ => false,
    });
    if let Some(idx) = last_images {
        let mut out = PathBuf::new();
        for (i, comp) in comps.iter().enumerate() {
            if i == idx {
                out.push("labels");
            } else {
                out.push(comp.as_os_str());
            }
        }
        return out.with_extension("txt");
    }
    let rel = image_path
        .strip_prefix(root)
        .unwrap_or_else(|_| Path::new(image_path.file_name().unwrap_or_default()));
    root.join("labels").join(rel).with_extension("txt")
}

pub fn run_dataset_check(args: &DatasetCheckArgs) -> Result<AuditOutcome> {
    let data_yaml = fs::canonicalize(&args.data)
        .with_context(|| format!("数据集 YAML 不存在：{}", args.data.display()))?;
    if !data_yaml.is_file() {
        bail!("数据集 YAML 不存在：{}", data_yaml.display());
    }

    let output_root = match &args.output_root {
        Some(p) => p.clone(),
        None => std::env::current_dir()?.join("model_diagnostics/runs/dataset_quality"),
    };
    let run_dir = next_run_dir(&output_root)?;

    match audit_with_options(
        &data_yaml,
        &run_dir,
        args.sample_count,
        args.near_dup_hamming,
        args.min_sharpness,
    ) {
        Ok(summary) => {
            let has_errors = summary
                .get("severity_counts")
                .and_then(|v| v.get("error"))
                .and_then(Value::as_u64)
                .unwrap_or(0)
                > 0;
            let total_issues: u64 = summary
                .get("issue_counts")
                .and_then(Value::as_object)
                .map(|m| m.values().filter_map(Value::as_u64).sum())
                .unwrap_or(0);
            let status = summary
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            println!("运行目录：{}", clean_abs_path(&run_dir));
            println!("状态：{status}；问题 {total_issues} 项");
            Ok(AuditOutcome {
                run_dir,
                summary,
                exit_code: if has_errors { 1 } else { 0 },
            })
        }
        Err(err) => {
            let failed = json!({
                "status": "failed",
                "error": err.to_string(),
                "dataset_yaml": clean_abs_path(&data_yaml),
            });
            let _ = atomic_write_text(
                &run_dir.join("summary.json"),
                &(serde_json::to_string_pretty(&failed)? + "\n"),
            );
            eprintln!("检查失败：{err}");
            Ok(AuditOutcome {
                run_dir,
                summary: failed,
                exit_code: 2,
            })
        }
    }
}

pub fn audit(data_yaml: &Path, run_dir: &Path, sample_count: usize) -> Result<Value> {
    audit_with_options(data_yaml, run_dir, sample_count, 4, 0.0)
}

pub fn audit_with_options(
    data_yaml: &Path,
    run_dir: &Path,
    sample_count: usize,
    near_dup_hamming: u32,
    min_sharpness: f64,
) -> Result<Value> {
    let yaml_text = fs::read_to_string(data_yaml)
        .with_context(|| format!("无法读取 YAML: {}", data_yaml.display()))?;
    let yaml_val: serde_yaml::Value = serde_yaml::from_str(&yaml_text)
        .with_context(|| format!("解析 YAML 失败: {}", data_yaml.display()))?;
    let mapping = yaml_val
        .as_mapping()
        .ok_or_else(|| anyhow!("YAML 顶层必须是映射对象"))?;

    let task = mapping
        .get(serde_yaml::Value::String("task".into()))
        .and_then(|v| v.as_str())
        .unwrap_or("detect")
        .to_ascii_lowercase();
    if !matches!(task.as_str(), "" | "detect" | "detection") {
        bail!("仅支持检测数据集；task={task}");
    }

    let nc = mapping
        .get(serde_yaml::Value::String("nc".into()))
        .and_then(|v| v.as_i64());
    let classes = parse_dataset_names(mapping.get(serde_yaml::Value::String("names".into())), nc);
    let expected_keys: Vec<i64> = (0..classes.len() as i64).collect();
    let actual_keys: Vec<i64> = classes.keys().copied().collect();
    if classes.is_empty() || actual_keys != expected_keys {
        bail!("data.yaml 需要连续、从 0 开始的 names 或正整数 nc");
    }

    let raw_path = mapping
        .get(serde_yaml::Value::String("path".into()))
        .and_then(|v| v.as_str());
    let root = resolve_dataset_root(data_yaml, raw_path, data_yaml.parent());

    let mut split_order: Vec<(String, &serde_yaml::Value)> = Vec::new();
    for split_name in ["train", "val", "test"] {
        if let Some(val) = mapping.get(serde_yaml::Value::String(split_name.into())) {
            if !val.is_null() {
                split_order.push((split_name.to_owned(), val));
            }
        }
    }
    if !split_order.iter().any(|(s, _)| s == "val") {
        if let Some(val) = mapping.get(serde_yaml::Value::String("validation".into())) {
            if !val.is_null() {
                split_order.push(("val".to_owned(), val));
            }
        }
    }
    if split_order.is_empty() {
        bail!("data.yaml 缺少 train/val/test 图片路径");
    }

    let mut split_paths: Vec<(String, Vec<PathBuf>)> = Vec::new();
    for (split, src) in split_order {
        let expanded = expand_ultralytics_source(src, &root, data_yaml)?;
        if expanded.is_empty() {
            bail!("至少一个已配置的数据划分没有找到图片");
        }
        split_paths.push((split, expanded));
    }

    let preview_dir = run_dir.join("samples");
    fs::create_dir_all(&preview_dir)?;

    // Build flat task list with deterministic sample indices
    struct WorkItem {
        split: String,
        image: PathBuf,
        sample_name: Option<String>,
    }
    let mut work_items = Vec::new();
    for (split, images) in &split_paths {
        let mut sample_positions = BTreeSet::new();
        if sample_count > 0 && !images.is_empty() {
            let take = sample_count.min(images.len());
            let denom = take.saturating_sub(1).max(1) as f64;
            for idx in 0..take {
                let pos = ((idx as f64) * ((images.len() - 1) as f64) / denom).round() as usize;
                sample_positions.insert(pos);
            }
        }
        let mut sample_seq = 0usize;
        for (pos, image) in images.iter().enumerate() {
            let sample_name = if sample_positions.contains(&pos) {
                sample_seq += 1;
                Some(format!("{split}_{sample_seq:03}.png"))
            } else {
                None
            };
            work_items.push(WorkItem {
                split: split.clone(),
                image: image.clone(),
                sample_name,
            });
        }
    }

    // Parallel single-read image decode + SHA-256 + label audit + preview render
    let results: Vec<PerImageResult> = work_items
        .par_iter()
        .map(|item| {
            process_single_image(
                &item.split,
                &item.image,
                &root,
                &classes,
                item.sample_name.as_deref(),
                &preview_dir,
                min_sharpness,
            )
        })
        .collect();

    // Deterministic aggregation in split/image order
    let mut issues: Vec<AuditIssue> = Vec::new();
    let mut image_splits: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
    let mut hash_order: Vec<String> = Vec::new();
    let mut hash_images: HashMap<String, Vec<(String, PathBuf)>> = HashMap::new();
    let mut hash_dhash: HashMap<String, Option<u64>> = HashMap::new();
    let mut class_counts: BTreeMap<i64, usize> = classes.keys().map(|&k| (k, 0)).collect();
    let mut image_sizes: BTreeMap<String, usize> = BTreeMap::new();
    let mut box_sizes: BTreeMap<String, usize> = BTreeMap::new();
    let mut aspect_ratios: BTreeMap<String, usize> = BTreeMap::new();
    let mut high_overlap_pairs = 0usize;
    let mut samples: Vec<String> = Vec::new();

    for res in results {
        image_splits
            .entry(res.image_path.clone())
            .or_default()
            .insert(res.split.clone());
        issues.extend(res.issues);
        if let Some(digest) = res.digest {
            let entry = hash_images.entry(digest.clone()).or_insert_with(|| {
                hash_order.push(digest.clone());
                Vec::new()
            });
            hash_dhash.entry(digest).or_insert(res.dhash);
            entry.push((res.split.clone(), res.image_path.clone()));
        }
        if let Some(bucket) = res.image_size_bucket {
            *image_sizes.entry(bucket.to_owned()).or_insert(0) += 1;
        }
        for (cid, cnt) in res.class_counts {
            *class_counts.entry(cid).or_insert(0) += cnt;
        }
        for b in res.box_size_buckets {
            *box_sizes.entry(b.to_owned()).or_insert(0) += 1;
        }
        for b in res.aspect_ratio_buckets {
            *aspect_ratios.entry(b.to_owned()).or_insert(0) += 1;
        }
        high_overlap_pairs += res.high_overlap_pairs;
        if let Some(s) = res.sample_rel {
            samples.push(s);
        }
    }

    for (image, splits) in &image_splits {
        if splits.len() > 1 {
            let joined = splits.iter().cloned().collect::<Vec<_>>().join(",");
            issues.push(make_issue(
                "error",
                "split_leak_same_path",
                &joined,
                image,
                None,
                None,
                "",
            ));
        }
    }

    for digest in &hash_order {
        if let Some(entries) = hash_images.get(digest) {
            if entries.len() > 1 {
                let (first_split, first_image) = &entries[0];
                let first_str = clean_abs_path(first_image);
                for (split, image) in &entries[1..] {
                    if image == first_image {
                        continue;
                    }
                    let cross = split != first_split;
                    issues.push(make_issue(
                        if cross { "error" } else { "warning" },
                        if cross {
                            "split_leak_duplicate"
                        } else {
                            "duplicate_image"
                        },
                        split,
                        image,
                        None,
                        None,
                        &format!("与 {first_split}:{first_str} 内容相同"),
                    ));
                }
            }
        }
    }

    // Perceptual near-duplicate & cross-split video-frame leakage check
    if near_dup_hamming > 0 {
        let mut reps: Vec<(String, PathBuf, u64)> = Vec::new();
        for digest in &hash_order {
            if let (Some(Some(h)), Some(entries)) = (hash_dhash.get(digest), hash_images.get(digest)) {
                if let Some((split, img)) = entries.first() {
                    reps.push((split.clone(), img.clone(), *h));
                }
            }
        }
        let mut matched_parent: Vec<usize> = (0..reps.len()).collect();
        for i in 0..reps.len() {
            if matched_parent[i] != i {
                continue;
            }
            let (ref split_i, ref img_i, h_i) = reps[i];
            let img_i_str = clean_abs_path(img_i);
            for j in (i + 1)..reps.len() {
                if matched_parent[j] != j {
                    continue;
                }
                let dist = hamming_distance(h_i, reps[j].2);
                if dist <= near_dup_hamming {
                    matched_parent[j] = i;
                    let (ref split_j, ref img_j, _) = reps[j];
                    let cross = split_j != split_i;
                    issues.push(make_issue(
                        "warning",
                        if cross {
                            "split_leak_near_duplicate"
                        } else {
                            "near_duplicate_image"
                        },
                        split_j,
                        img_j,
                        None,
                        None,
                        &if cross {
                            format!(
                                "与 {split_i}:{img_i_str} 视觉高度相似（dHash 汉明距离={dist}），疑似同源视频抽帧泄漏"
                            )
                        } else {
                            format!("与 {split_i}:{img_i_str} 视觉高度相似（dHash 汉明距离={dist}）")
                        },
                    ));
                }
            }
        }
    }

    let mut issue_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut severity_counts: BTreeMap<String, usize> = BTreeMap::new();
    for item in &issues {
        *issue_counts.entry(item.code.clone()).or_insert(0) += 1;
        *severity_counts.entry(item.severity.clone()).or_insert(0) += 1;
    }

    let status = if issues.is_empty() {
        "passed"
    } else {
        "issues_found"
    };

    let splits_json: serde_json::Map<String, Value> = split_paths
        .iter()
        .map(|(k, v)| (k.clone(), json!(v.len())))
        .collect();
    let classes_json: serde_json::Map<String, Value> = classes
        .iter()
        .map(|(k, v)| (k.to_string(), json!(v)))
        .collect();
    let class_counts_json: serde_json::Map<String, Value> = class_counts
        .iter()
        .map(|(k, v)| (k.to_string(), json!(v)))
        .collect();

    let summary = json!({
        "status": status,
        "dataset_yaml": clean_abs_path(data_yaml),
        "dataset_root": clean_abs_path(&root),
        "splits": splits_json,
        "classes": classes_json,
        "class_counts": class_counts_json,
        "image_short_side": image_sizes,
        "box_short_side": box_sizes,
        "box_aspect_ratio": aspect_ratios,
        "high_overlap_box_pairs_iou_0_5": high_overlap_pairs,
        "issue_counts": issue_counts,
        "severity_counts": severity_counts,
        "sample_images": samples,
        "thresholds": {
            "small_box_short_side_px": 16,
            "extreme_aspect_ratio": 5,
            "near_dup_hamming": near_dup_hamming,
            "min_sharpness": min_sharpness
        }
    });

    write_issues_csv(&run_dir.join("issues.csv"), &issues)?;
    atomic_write_text(
        &run_dir.join("summary.json"),
        &(serde_json::to_string_pretty(&summary)? + "\n"),
    )?;

    let mut report = vec![
        "# 数据集质量检查".to_owned(),
        String::new(),
        format!("数据集：`{}`", clean_abs_path(data_yaml)),
        String::new(),
        format!("状态：**{status}**"),
        String::new(),
        "## 图片数".to_owned(),
        String::new(),
    ];
    for (split, imgs) in &split_paths {
        report.push(format!("- {split}: {}", imgs.len()));
    }
    report.push(String::new());
    report.push("## 问题数".to_owned());
    report.push(String::new());
    if issue_counts.is_empty() {
        report.push("- 无".to_owned());
    } else {
        for (code, count) in &issue_counts {
            report.push(format!("- {code}: {count}"));
        }
    }
    report.push(String::new());
    report.push("## 类别标注数".to_owned());
    report.push(String::new());
    for (cid, cname) in &classes {
        let cnt = class_counts.get(cid).copied().unwrap_or(0);
        report.push(format!("- {cname} ({cid}): {cnt}"));
    }
    report.push(String::new());
    report.push("## 分布".to_owned());
    report.push(String::new());
    report.push(format!("图片短边：{:?}", image_sizes));
    report.push(String::new());
    report.push(format!("标注框短边：{:?}", box_sizes));
    report.push(String::new());
    report.push(format!("框宽高比：{:?}", aspect_ratios));
    report.push(String::new());
    report.push(format!("IoU≥0.5 的标注框对：{high_overlap_pairs}"));
    report.push(String::new());
    report.push("逐项路径和标签行号见 `issues.csv`。框重叠不能直接证明真实遮挡。".to_owned());
    report.push(String::new());
    if !samples.is_empty() {
        report.push("## 标注抽样".to_owned());
        report.push(String::new());
        for s in &samples {
            report.push(format!("![{s}]({s})"));
        }
        report.push(String::new());
    }
    atomic_write_text(&run_dir.join("report.md"), &report.join("\n"))?;

    Ok(summary)
}

fn process_single_image(
    split: &str,
    image_path: &Path,
    root: &Path,
    classes: &BTreeMap<i64, String>,
    sample_name: Option<&str>,
    preview_dir: &Path,
    min_sharpness: f64,
) -> PerImageResult {
    let label_path = ultralytics_label_path(image_path, root);
    let mut issues = Vec::new();

    // Single disk read for size check + SHA-256 + full image decode!
    let raw_bytes = match fs::read(image_path) {
        Ok(b) if !b.is_empty() => b,
        Ok(_) => {
            issues.push(make_issue(
                "error",
                "corrupt_image",
                split,
                image_path,
                Some(&label_path),
                None,
                "文件大小为 0",
            ));
            return empty_result(split, image_path, issues);
        }
        Err(err) => {
            issues.push(make_issue(
                "error",
                "corrupt_image",
                split,
                image_path,
                Some(&label_path),
                None,
                &err.to_string(),
            ));
            return empty_result(split, image_path, issues);
        }
    };

    let digest = sha256_hex(&raw_bytes);
    let decoded = match image::load_from_memory(&raw_bytes) {
        Ok(img) => img,
        Err(err) => {
            issues.push(make_issue(
                "error",
                "corrupt_image",
                split,
                image_path,
                Some(&label_path),
                None,
                &err.to_string(),
            ));
            return empty_result(split, image_path, issues);
        }
    };

    let (width, height) = decoded.dimensions();
    if width == 0 || height == 0 {
        issues.push(make_issue(
            "error",
            "corrupt_image",
            split,
            image_path,
            Some(&label_path),
            None,
            "图像尺寸为 0",
        ));
        return empty_result(split, image_path, issues);
    }

    let rgb = decoded.to_rgb8();
    let uniform = is_uniform_rgb(&rgb);
    if uniform {
        issues.push(make_issue(
            "warning",
            "uniform_image",
            split,
            image_path,
            Some(&label_path),
            None,
            "",
        ));
    }
    let dhash = if uniform {
        None
    } else {
        Some(compute_dhash64(&rgb))
    };
    if !uniform && min_sharpness > 0.0 {
        let sharpness = compute_laplacian_sharpness(&rgb);
        if sharpness < min_sharpness {
            issues.push(make_issue(
                "warning",
                "blurry_image",
                split,
                image_path,
                Some(&label_path),
                None,
                &format!("清晰度={sharpness:.1} < {min_sharpness:.1}"),
            ));
        }
    }

    let short = width.min(height);
    let image_size_bucket = if short < 640 {
        "<640"
    } else if short < 1280 {
        "640-1279"
    } else {
        ">=1280"
    };

    let boxes = read_boxes(&label_path, image_path, split, classes, &mut issues);
    let high_overlap_pairs = overlap_pairs(&boxes);

    let mut class_counts = HashMap::new();
    let mut box_size_buckets = Vec::with_capacity(boxes.len());
    let mut aspect_ratio_buckets = Vec::with_capacity(boxes.len());
    let wf = width as f64;
    let hf = height as f64;

    for &(cid, _, _, bw, bh) in &boxes {
        *class_counts.entry(cid).or_insert(0) += 1;
        let pw = bw * wf;
        let ph = bh * hf;
        let box_short = pw.min(ph);
        box_size_buckets.push(if box_short < 16.0 {
            "<16px"
        } else if box_short < 32.0 {
            "16-31px"
        } else {
            ">=32px"
        });
        let ratio = (pw / ph).max(ph / pw);
        aspect_ratio_buckets.push(if ratio >= 5.0 {
            ">=5:1"
        } else if ratio >= 2.0 {
            "2-5:1"
        } else {
            "<2:1"
        });
    }

    let mut sample_rel = None;
    if let Some(sname) = sample_name {
        let dest = preview_dir.join(sname);
        match render_preview(rgb, &boxes, &dest) {
            Ok(()) => sample_rel = Some(format!("samples/{sname}")),
            Err(err) => issues.push(make_issue(
                "warning",
                "preview_failed",
                split,
                image_path,
                Some(&label_path),
                None,
                &err.to_string(),
            )),
        }
    }

    PerImageResult {
        split: split.to_owned(),
        image_path: image_path.to_path_buf(),
        digest: Some(digest),
        dhash,
        issues,
        class_counts,
        image_size_bucket: Some(image_size_bucket),
        box_size_buckets,
        aspect_ratio_buckets,
        high_overlap_pairs,
        sample_rel,
    }
}

fn empty_result(split: &str, image_path: &Path, issues: Vec<AuditIssue>) -> PerImageResult {
    PerImageResult {
        split: split.to_owned(),
        image_path: image_path.to_path_buf(),
        digest: None,
        dhash: None,
        issues,
        class_counts: HashMap::new(),
        image_size_bucket: None,
        box_size_buckets: Vec::new(),
        aspect_ratio_buckets: Vec::new(),
        high_overlap_pairs: 0,
        sample_rel: None,
    }
}

fn is_uniform_rgb(img: &RgbImage) -> bool {
    let raw = img.as_raw();
    if raw.len() < 3 {
        return true;
    }
    let (r0, g0, b0) = (raw[0], raw[1], raw[2]);
    for px in raw.chunks_exact(3) {
        if px[0] != r0 || px[1] != g0 || px[2] != b0 {
            return false;
        }
    }
    true
}

fn read_boxes(
    label: &Path,
    image: &Path,
    split: &str,
    classes: &BTreeMap<i64, String>,
    issues: &mut Vec<AuditIssue>,
) -> Vec<YoloBox> {
    if !label.exists() {
        issues.push(make_issue(
            "warning",
            "missing_label",
            split,
            image,
            Some(label),
            None,
            "",
        ));
        return Vec::new();
    }
    let text = match fs::read_to_string(label) {
        Ok(t) => t,
        Err(err) => {
            issues.push(make_issue(
                "error",
                "unreadable_label",
                split,
                image,
                Some(label),
                None,
                &err.to_string(),
            ));
            return Vec::new();
        }
    };
    let lines: Vec<&str> = text.lines().collect();
    if !lines.iter().any(|l| !l.trim().is_empty()) {
        issues.push(make_issue(
            "info",
            "empty_label",
            split,
            image,
            Some(label),
            None,
            "",
        ));
    }

    let valid_classes_str = format!(
        "[{}]",
        classes
            .keys()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    );
    let mut boxes = Vec::new();
    let mut seen: HashSet<(i64, u64, u64, u64, u64)> = HashSet::new();

    for (idx, line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        if parts.len() != 5 {
            issues.push(make_issue(
                "error",
                "invalid_label_columns",
                split,
                image,
                Some(label),
                Some(line_no),
                "检测框需要 class xc yc w h 共 5 列",
            ));
            continue;
        }
        let parsed: Result<Vec<f64>, _> = parts.iter().map(|p| p.parse::<f64>()).collect();
        let Ok(vals) = parsed else {
            issues.push(make_issue(
                "error",
                "invalid_label_number",
                split,
                image,
                Some(label),
                Some(line_no),
                "",
            ));
            continue;
        };
        if !vals.iter().all(|v| v.is_finite()) {
            issues.push(make_issue(
                "error",
                "nonfinite_label",
                split,
                image,
                Some(label),
                Some(line_no),
                "",
            ));
            continue;
        }
        let raw_class = vals[0];
        let class_id = raw_class as i64;
        if raw_class.fract() != 0.0 || !classes.contains_key(&class_id) {
            issues.push(make_issue(
                "error",
                "invalid_class",
                split,
                image,
                Some(label),
                Some(line_no),
                &format!("class={}; 有效类别={valid_classes_str}", parts[0]),
            ));
            continue;
        }
        let (mut xc, mut yc, mut bw, mut bh) = (vals[1], vals[2], vals[3], vals[4]);
        if bw <= 0.0 || bh <= 0.0 {
            issues.push(make_issue(
                "error",
                "nonpositive_box",
                split,
                image,
                Some(label),
                Some(line_no),
                "",
            ));
            continue;
        }
        let left = xc - bw / 2.0;
        let top = yc - bh / 2.0;
        let right = xc + bw / 2.0;
        let bottom = yc + bh / 2.0;
        if left.min(top) < -BBOX_BOUNDARY_TOLERANCE
            || right.max(bottom) > 1.0 + BBOX_BOUNDARY_TOLERANCE
        {
            issues.push(make_issue(
                "error",
                "out_of_bounds_box",
                split,
                image,
                Some(label),
                Some(line_no),
                "",
            ));
            continue;
        }
        if left.min(top) < 0.0 || right.max(bottom) > 1.0 {
            xc = xc.clamp(0.0, 1.0);
            yc = yc.clamp(0.0, 1.0);
            bw = bw.min(2.0 * xc.min(1.0 - xc));
            bh = bh.min(2.0 * yc.min(1.0 - yc));
        }
        let key = (class_id, xc.to_bits(), yc.to_bits(), bw.to_bits(), bh.to_bits());
        if !seen.insert(key) {
            issues.push(make_issue(
                "warning",
                "duplicate_label",
                split,
                image,
                Some(label),
                Some(line_no),
                "",
            ));
            continue;
        }
        boxes.push((class_id, xc, yc, bw, bh));
    }

    boxes
}

fn overlap_pairs(boxes: &[YoloBox]) -> usize {
    let mut count = 0usize;
    for i in 0..boxes.len() {
        let (_, ax, ay, aw, ah) = boxes[i];
        let a_area = aw * ah;
        let (ax1, ay1, ax2, ay2) = (ax - aw / 2.0, ay - ah / 2.0, ax + aw / 2.0, ay + ah / 2.0);
        for &(_, bx, by, bw, bh) in &boxes[i + 1..] {
            let left = ax1.max(bx - bw / 2.0);
            let right = ax2.min(bx + bw / 2.0);
            let top = ay1.max(by - bh / 2.0);
            let bottom = ay2.min(by + bh / 2.0);
            let inter = (right - left).max(0.0) * (bottom - top).max(0.0);
            let union = a_area + bw * bh - inter;
            if union > 0.0 && inter / union >= 0.5 {
                count += 1;
            }
        }
    }
    count
}

fn render_preview(mut canvas: RgbImage, boxes: &[YoloBox], dest: &Path) -> Result<()> {
    let (w, h) = canvas.dimensions();
    let wf = w as f64;
    let hf = h as f64;
    let red = Rgb([255u8, 0, 0]);

    for &(_, xc, yc, bw, bh) in boxes {
        let x0 = ((xc - bw / 2.0) * wf).floor().clamp(0.0, wf - 1.0) as u32;
        let y0 = ((yc - bh / 2.0) * hf).floor().clamp(0.0, hf - 1.0) as u32;
        let x1 = ((xc + bw / 2.0) * wf).ceil().clamp(0.0, wf - 1.0) as u32;
        let y1 = ((yc + bh / 2.0) * hf).ceil().clamp(0.0, hf - 1.0) as u32;
        draw_rect_outline(&mut canvas, x0, y0, x1, y1, 2, red);
    }

    let final_img = if w > 1280 || h > 1280 {
        DynamicImage::ImageRgb8(canvas).thumbnail(1280, 1280)
    } else {
        DynamicImage::ImageRgb8(canvas)
    };
    let mut encoded = std::io::Cursor::new(Vec::new());
    final_img.write_to(&mut encoded, ImageFormat::Png)?;
    atomic_write_bytes(dest, &encoded.into_inner())
}

fn draw_rect_outline(
    img: &mut RgbImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    thickness: u32,
    color: Rgb<u8>,
) {
    let (w, h) = img.dimensions();
    if x0 >= w || y0 >= h || x1 < x0 || y1 < y0 {
        return;
    }
    for t in 0..thickness {
        let top = (y0 + t).min(y1);
        let bottom = y1.saturating_sub(t).max(y0);
        for x in x0..=x1.min(w - 1) {
            img.put_pixel(x, top, color);
            img.put_pixel(x, bottom, color);
        }
        let left = (x0 + t).min(x1);
        let right = x1.saturating_sub(t).max(x0);
        for y in y0..=y1.min(h - 1) {
            img.put_pixel(left, y, color);
            img.put_pixel(right, y, color);
        }
    }
}

fn make_issue(
    severity: &str,
    code: &str,
    split: &str,
    image: &Path,
    label: Option<&Path>,
    line: Option<usize>,
    detail: &str,
) -> AuditIssue {
    AuditIssue {
        severity: severity.to_owned(),
        code: code.to_owned(),
        split: split.to_owned(),
        image: clean_abs_path(image),
        label: label.map(clean_abs_path).unwrap_or_default(),
        line: line.map(|n| n.to_string()).unwrap_or_default(),
        detail: detail.to_owned(),
    }
}

fn write_issues_csv(path: &Path, issues: &[AuditIssue]) -> Result<()> {
    let mut buf = Vec::new();
    {
        let mut wtr = csv::Writer::from_writer(&mut buf);
        wtr.write_record(["severity", "code", "split", "image", "label", "line", "detail"])?;
        for item in issues {
            wtr.write_record([
                &item.severity,
                &item.code,
                &item.split,
                &item.image,
                &item.label,
                &item.line,
                &item.detail,
            ])?;
        }
        wtr.flush()?;
    }
    atomic_write_bytes(path, &buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn save_textured(path: &Path, brightness_shift: u8) {
        let img = RgbImage::from_fn(128, 128, |x, y| {
            let r = ((x * 255) / 128) as u8;
            let g = ((y * 255) / 128) as u8;
            let b = if (x / 16 + y / 16) % 2 == 0 { 40 } else { 210 };
            Rgb([
                r.saturating_add(brightness_shift),
                g.saturating_add(brightness_shift),
                b,
            ])
        });
        img.save(path).unwrap();
    }

    #[test]
    fn near_duplicate_cross_split_leak_detected_and_uniform_ignored() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        fs::create_dir_all(root.join("images/train")).unwrap();
        fs::create_dir_all(root.join("images/val")).unwrap();
        fs::create_dir_all(root.join("labels/train")).unwrap();
        fs::create_dir_all(root.join("labels/val")).unwrap();

        save_textured(&root.join("images/train/a.png"), 0);
        save_textured(&root.join("images/val/b.png"), 6);
        fs::write(root.join("labels/train/a.txt"), "0 0.5 0.5 0.4 0.4\n").unwrap();
        fs::write(root.join("labels/val/b.txt"), "0 0.5 0.5 0.4 0.4\n").unwrap();

        // Uniform images in train & val must NOT trigger near-duplicate leakage
        RgbImage::from_pixel(64, 64, Rgb([100, 100, 100]))
            .save(root.join("images/train/u1.png"))
            .unwrap();
        RgbImage::from_pixel(64, 64, Rgb([120, 120, 120]))
            .save(root.join("images/val/u2.png"))
            .unwrap();
        fs::write(root.join("labels/train/u1.txt"), "").unwrap();
        fs::write(root.join("labels/val/u2.txt"), "").unwrap();

        let yaml = root.join("data.yaml");
        fs::write(
            &yaml,
            format!(
                "path: {}\ntrain: images/train\nval: images/val\nnames: [obj]\n",
                clean_abs_path(root)
            ),
        )
        .unwrap();

        let out_dir = root.join("report");
        fs::create_dir_all(&out_dir).unwrap();
        let summary = audit_with_options(&yaml, &out_dir, 0, 4, 0.0).unwrap();
        assert_eq!(
            summary["issue_counts"]["split_leak_near_duplicate"],
            json!(1),
            "summary={summary}"
        );
    }

    #[test]
    fn blurry_image_flagged_when_threshold_enabled() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        fs::create_dir_all(root.join("images/val")).unwrap();
        fs::create_dir_all(root.join("labels/val")).unwrap();
        // Smooth gradient has very low Laplacian variance
        RgbImage::from_fn(128, 128, |x, y| Rgb([(x / 2) as u8, (y / 2) as u8, 100]))
            .save(root.join("images/val/smooth.png"))
            .unwrap();
        fs::write(root.join("labels/val/smooth.txt"), "").unwrap();
        let yaml = root.join("data.yaml");
        fs::write(
            &yaml,
            format!(
                "path: {}\nval: images/val\nnames: [obj]\n",
                clean_abs_path(root)
            ),
        )
        .unwrap();
        let out_dir = root.join("report");
        fs::create_dir_all(&out_dir).unwrap();
        let summary = audit_with_options(&yaml, &out_dir, 0, 4, 25.0).unwrap();
        assert_eq!(summary["issue_counts"]["blurry_image"], json!(1));
    }
}
