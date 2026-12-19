use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use chrono::Local;
use serde_json::Value;
use walkdir::WalkDir;

use crate::util::{atomic_write_bytes, atomic_write_text, clean_abs_path, natural_cmp_path};

pub const DEFAULT_EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "png", "bmp", "gif", "tif", "tiff", "webp", "heic", "avif",
];

#[derive(Debug, Clone)]
pub struct FilenameConvertArgs {
    pub dir: PathBuf,
    pub dataset_format: String,
    pub labels_dir: Option<PathBuf>,
    pub coco_json: Option<PathBuf>,
    pub recursive: bool,
    pub include_hidden: bool,
    pub extensions: Option<String>,
    pub template: String,
    pub prefix: String,
    pub suffix: String,
    pub start: i64,
    pub digits: Option<usize>,
    pub lowercase_ext: bool,
    pub allow_unreferenced: bool,
    pub plan: Option<PathBuf>,
    pub apply: bool,
    pub yes: bool,
}

#[derive(Debug, Clone)]
struct RenameItem {
    old: PathBuf,
    new: PathBuf,
    kind: &'static str,
}

impl RenameItem {
    fn changed(&self) -> bool {
        self.old.as_os_str() != self.new.as_os_str()
    }
}

#[derive(Debug, Clone)]
struct CocoUpdate {
    record_index: usize,
    new_name: String,
}

fn parse_extensions(raw: Option<&str>) -> Result<HashSet<String>> {
    let mut set = HashSet::new();
    match raw {
        Some(v) => {
            for part in v.split(',') {
                let cleaned = part.trim().trim_start_matches('.').to_ascii_lowercase();
                if !cleaned.is_empty() {
                    set.insert(cleaned);
                }
            }
        }
        None => {
            for &ext in DEFAULT_EXTENSIONS {
                set.insert(ext.to_owned());
            }
        }
    }
    if set.is_empty() {
        bail!("图片扩展名不能为空");
    }
    Ok(set)
}

fn collect_images(
    directory: &Path,
    extensions: &HashSet<String>,
    recursive: bool,
    include_hidden: bool,
) -> Vec<PathBuf> {
    let walker = if recursive {
        WalkDir::new(directory)
    } else {
        WalkDir::new(directory).max_depth(1)
    };
    let mut files = Vec::new();
    for entry in walker.into_iter().filter_map(Result::ok) {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let ext_ok = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| extensions.contains(&e.to_ascii_lowercase()))
            .unwrap_or(false);
        if !ext_ok {
            continue;
        }
        if !include_hidden {
            if let Ok(rel) = path.strip_prefix(directory) {
                let hidden = rel
                    .components()
                    .any(|c| c.as_os_str().to_str().map(|s| s.starts_with('.')).unwrap_or(false));
                if hidden {
                    continue;
                }
            }
        }
        files.push(path.to_path_buf());
    }
    files.sort_by(|a, b| natural_cmp_path(a, b));
    files
}

/// Render Python-style format templates supporting `{index}`, `{index:04d}`,
/// `{index0}`, `{index0:04d}`, `{stem}`, `{old_name}`, `{ext}`, `{prefix}`, `{suffix}`.
pub fn render_name(
    template: &str,
    index: i64,
    path: &Path,
    prefix: &str,
    suffix: &str,
    lowercase_ext: bool,
) -> Result<String> {
    let ext_raw = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let extension = if ext_raw.is_empty() {
        String::new()
    } else if lowercase_ext {
        format!(".{}", ext_raw.to_ascii_lowercase())
    } else {
        format!(".{ext_raw}")
    };
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let old_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let ext_no_dot = extension.trim_start_matches('.');

    let mut base = String::new();
    let chars: Vec<char> = template.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '{' {
            if i + 1 < chars.len() && chars[i + 1] == '{' {
                base.push('{');
                i += 2;
                continue;
            }
            let start = i + 1;
            let mut end = start;
            while end < chars.len() && chars[end] != '}' {
                end += 1;
            }
            if end >= chars.len() {
                bail!("模板错误：缺少闭合 '}}'：{template}");
            }
            let expr: String = chars[start..end].iter().collect();
            let (key, spec) = match expr.split_once(':') {
                Some((k, s)) => (k.trim(), Some(s.trim())),
                None => (expr.trim(), None),
            };
            let formatted = match key {
                "index" => format_int(index, spec)?,
                "index0" => format_int(index - 1, spec)?,
                "stem" => stem.to_owned(),
                "old_name" => old_name.to_owned(),
                "ext" => ext_no_dot.to_owned(),
                "prefix" => prefix.to_owned(),
                "suffix" => suffix.to_owned(),
                other => bail!(
                    "模板错误：未知变量 '{other}'。可用变量：{{index}}、{{index0}}、{{stem}}、{{old_name}}、{{ext}}、{{prefix}}、{{suffix}}"
                ),
            };
            base.push_str(&formatted);
            i = end + 1;
        } else if chars[i] == '}' {
            if i + 1 < chars.len() && chars[i + 1] == '}' {
                base.push('}');
                i += 2;
            } else {
                bail!("模板错误：多余的 '}}'：{template}");
            }
        } else {
            base.push(chars[i]);
            i += 1;
        }
    }

    if base.trim().is_empty() {
        bail!("模板生成了空文件名");
    }
    if base == "." || base == ".." || base.contains('/') || base.contains('\\') {
        bail!("模板生成了非法文件名：{base:?}。模板不能包含路径分隔符");
    }
    if !extension.is_empty() && !base.ends_with(&extension) {
        base.push_str(&extension);
    }
    Ok(base)
}

fn format_int(value: i64, spec: Option<&str>) -> Result<String> {
    let Some(spec) = spec else {
        return Ok(value.to_string());
    };
    let clean = spec.trim_end_matches('d');
    if let Some(width_str) = clean.strip_prefix('0') {
        let width: usize = width_str
            .parse()
            .with_context(|| format!("模板错误：无效的整数格式 ':{spec}'"))?;
        Ok(format!("{value:0width$}"))
    } else if clean.is_empty() {
        Ok(value.to_string())
    } else {
        let width: usize = clean
            .parse()
            .with_context(|| format!("模板错误：无效的整数格式 ':{spec}'"))?;
        Ok(format!("{value:>width$}"))
    }
}

fn resolve_yolo_roots(directory: &Path, labels_dir: Option<&Path>) -> Result<(PathBuf, PathBuf)> {
    let dir_name = directory
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if let Some(lbl) = labels_dir {
        let label_root = fs::canonicalize(lbl).unwrap_or_else(|_| lbl.to_path_buf());
        let image_root = if directory.join("images").is_dir()
            && !matches!(dir_name.as_str(), "images" | "train" | "val" | "test")
        {
            directory.join("images")
        } else {
            directory.to_path_buf()
        };
        return Ok((image_root, label_root));
    }

    if dir_name == "images" {
        if let Some(parent) = directory.parent() {
            let sibling = parent.join("labels");
            if sibling.is_dir() {
                return Ok((directory.to_path_buf(), sibling));
            }
        }
    }
    if directory.join("images").is_dir() && directory.join("labels").is_dir() {
        return Ok((directory.join("images"), directory.join("labels")));
    }
    bail!("YOLO 数据集目录未识别。请将 --dir 指向 images 文件夹，或同时提供 --labels-dir /数据集/labels")
}

fn path_key(path: &Path) -> String {
    #[cfg(windows)]
    {
        path.to_string_lossy().to_ascii_lowercase()
    }
    #[cfg(not(windows))]
    {
        path.to_string_lossy().into_owned()
    }
}

fn validate_plan(plan: &[RenameItem]) -> Result<()> {
    let mut target_counts: HashMap<String, (usize, &Path)> = HashMap::new();
    for item in plan {
        let k = path_key(&item.new);
        target_counts
            .entry(k)
            .and_modify(|e| e.0 += 1)
            .or_insert((1, &item.new));
    }
    let dups: Vec<String> = target_counts
        .values()
        .filter(|(c, _)| *c > 1)
        .map(|(_, p)| clean_abs_path(p))
        .collect();
    if !dups.is_empty() {
        bail!("目标文件名重复：{}", dups.join(", "));
    }

    let mut source_counts: HashMap<String, (usize, &Path)> = HashMap::new();
    for item in plan {
        let k = path_key(&item.old);
        source_counts
            .entry(k)
            .and_modify(|e| e.0 += 1)
            .or_insert((1, &item.old));
    }
    for (c, p) in source_counts.values() {
        if *c > 1 && p.exists() {
            bail!("多个改名项共用同一个源文件：{}", clean_abs_path(p));
        }
    }
    for item in plan {
        if !source_counts.contains_key(&path_key(&item.new)) && item.new.exists() {
            bail!("目标已存在，为避免覆盖已停止：{}", clean_abs_path(&item.new));
        }
    }
    Ok(())
}

/// Two-phase atomic cycle-safe rename with rollback on failure.
fn apply_plan(plan: &[RenameItem]) -> Result<usize> {
    let changed: Vec<&RenameItem> = plan.iter().filter(|i| i.changed()).collect();
    if changed.is_empty() {
        return Ok(0);
    }

    let pid = std::process::id();
    let mut temporary: Vec<(PathBuf, PathBuf, PathBuf)> = Vec::with_capacity(changed.len());
    let mut committed: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(changed.len());

    let res: Result<()> = (|| {
        for (idx, item) in changed.iter().enumerate() {
            let parent = item.old.parent().unwrap_or_else(|| Path::new("."));
            let ext = item.old.extension().and_then(|e| e.to_str()).unwrap_or("");
            let mut nonce = idx;
            let temp_path = loop {
                let candidate = parent.join(format!(".image_rename_{pid}_{nonce}.{ext}"));
                if !candidate.exists() {
                    break candidate;
                }
                nonce += 100_000;
            };
            fs::rename(&item.old, &temp_path)?;
            temporary.push((item.old.clone(), temp_path, item.new.clone()));
        }
        for (_, temp_path, new_path) in &temporary {
            fs::rename(temp_path, new_path)?;
            committed.push((temp_path.clone(), new_path.clone()));
        }
        Ok(())
    })();

    if let Err(err) = res {
        for (temp_path, new_path) in committed.iter().rev() {
            if new_path.exists() {
                let _ = fs::rename(new_path, temp_path);
            }
        }
        for (old_path, temp_path, _) in temporary.iter().rev() {
            if temp_path.exists() {
                let _ = fs::rename(temp_path, old_path);
            }
        }
        return Err(err);
    }

    Ok(changed.len())
}

fn rollback_plan(plan: &[RenameItem]) -> Result<()> {
    let reverse: Vec<RenameItem> = plan
        .iter()
        .filter(|i| i.changed())
        .map(|i| RenameItem {
            old: i.new.clone(),
            new: i.old.clone(),
            kind: i.kind,
        })
        .collect();
    validate_plan(&reverse)?;
    apply_plan(&reverse)?;
    Ok(())
}

fn normalize_posix(raw: &str) -> String {
    raw.replace('\\', "/").trim_start_matches("./").to_owned()
}

fn coco_candidate_keys(path: &Path, image_root: &Path, dataset_root: &Path) -> Vec<String> {
    let mut keys = Vec::new();
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        keys.push(normalize_posix(name));
    }
    if let Ok(rel) = path.strip_prefix(image_root) {
        let s = normalize_posix(&rel.to_string_lossy());
        keys.push(s.clone());
        if image_root
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.eq_ignore_ascii_case("images"))
            .unwrap_or(false)
        {
            keys.push(format!("images/{s}"));
        }
    }
    if let Ok(rel) = path.strip_prefix(dataset_root) {
        keys.push(normalize_posix(&rel.to_string_lossy()));
    }
    keys
}

pub fn run_filename_convert(args: &FilenameConvertArgs) -> Result<usize> {
    let directory = fs::canonicalize(&args.dir)
        .with_context(|| format!("文件夹不存在：{}", args.dir.display()))?;
    if !directory.is_dir() {
        bail!("文件夹不存在：{}", directory.display());
    }
    if args.start < 0 {
        bail!("编号起始值不能小于 0");
    }

    let mut template = args.template.clone();
    if let Some(digits) = args.digits {
        if digits == 0 {
            bail!("编号位数必须大于 0");
        }
        template = format!("{{prefix}}{{index:0{digits}d}}{{suffix}}");
    }

    let extensions = parse_extensions(args.extensions.as_deref())?;
    let mut dataset_format = args.dataset_format.to_ascii_lowercase();
    if dataset_format == "auto" {
        let dir_name = directory
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if args.coco_json.is_some() {
            dataset_format = "coco".to_owned();
        } else if args.labels_dir.is_some()
            || (dir_name == "images"
                && directory
                    .parent()
                    .map(|p| p.join("labels").is_dir())
                    .unwrap_or(false))
            || (directory.join("images").is_dir() && directory.join("labels").is_dir())
        {
            dataset_format = "yolo".to_owned();
        } else {
            dataset_format = "images".to_owned();
        }
    }

    let (image_root, label_root) = match dataset_format.as_str() {
        "yolo" => {
            let (ir, lr) = resolve_yolo_roots(&directory, args.labels_dir.as_deref())?;
            (ir, Some(lr))
        }
        "coco" => {
            let ir = if directory.join("images").is_dir() {
                directory.join("images")
            } else {
                directory.clone()
            };
            (ir, None)
        }
        "images" => (directory.clone(), None),
        other => bail!("不支持的数据集格式：{other}"),
    };

    let files = collect_images(&image_root, &extensions, args.recursive, args.include_hidden);
    if files.is_empty() {
        println!("没有在 {} 找到符合条件的图片。", clean_abs_path(&image_root));
        return Ok(0);
    }

    let mut image_plan = Vec::with_capacity(files.len());
    for (offset, old) in files.iter().enumerate() {
        let rendered = render_name(
            &template,
            args.start + offset as i64,
            old,
            &args.prefix,
            &args.suffix,
            args.lowercase_ext,
        )?;
        image_plan.push(RenameItem {
            old: old.clone(),
            new: old.with_file_name(rendered),
            kind: "image",
        });
    }

    let mut all_plan = image_plan.clone();
    let mut missing_labels: Vec<RenameItem> = Vec::new();
    let mut coco_updates: Vec<CocoUpdate> = Vec::new();
    let mut coco_data: Option<Value> = None;
    let mut coco_path: Option<PathBuf> = None;
    let mut unreferenced: Vec<PathBuf> = Vec::new();

    if dataset_format == "yolo" {
        let lr = label_root.as_ref().expect("yolo label root");
        for item in &image_plan {
            let rel_old = item.old.strip_prefix(&image_root).unwrap_or(&item.old);
            let rel_new = item.new.strip_prefix(&image_root).unwrap_or(&item.new);
            let old_lbl = lr.join(rel_old).with_extension("txt");
            let new_lbl = lr.join(rel_new).with_extension("txt");
            let lbl_item = RenameItem {
                old: old_lbl.clone(),
                new: new_lbl,
                kind: "yolo-label",
            };
            if old_lbl.exists() {
                all_plan.push(lbl_item);
            } else {
                missing_labels.push(lbl_item);
            }
        }
    } else if dataset_format == "coco" {
        let raw_coco = args
            .coco_json
            .as_ref()
            .ok_or_else(|| anyhow!("COCO 格式必须填写 coco_json 或使用 --coco-json"))?;
        let resolved = if raw_coco.is_absolute() {
            raw_coco.clone()
        } else {
            directory.join(raw_coco)
        };
        if !resolved.is_file() {
            bail!("COCO JSON 不存在：{}", resolved.display());
        }
        let text = fs::read_to_string(&resolved)?;
        let stripped = text.trim_start_matches('\u{feff}');
        let parsed: Value = serde_json::from_str(stripped)?;
        let images_arr = parsed
            .get("images")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow!("不是有效的 COCO 标注文件：{}（缺少 images 数组）", resolved.display()))?;

        let ds_root = image_root.parent().unwrap_or(&directory);
        let mut by_key: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, item) in image_plan.iter().enumerate() {
            for key in coco_candidate_keys(&item.old, &image_root, ds_root) {
                by_key.entry(key).or_default().push(idx);
            }
        }

        let mut matched: HashSet<usize> = HashSet::new();
        for (rec_idx, rec) in images_arr.iter().enumerate() {
            let Some(fname) = rec.get("file_name").and_then(Value::as_str) else {
                continue;
            };
            let norm = normalize_posix(fname);
            let exact: HashSet<usize> = by_key
                .get(&norm)
                .map(|v| v.iter().copied().collect())
                .unwrap_or_default();
            let chosen = if exact.len() == 1 {
                Some(*exact.iter().next().unwrap())
            } else {
                let base = norm.rsplit('/').next().unwrap_or(&norm);
                let fallback: HashSet<usize> = by_key
                    .get(base)
                    .map(|v| v.iter().copied().collect())
                    .unwrap_or_default();
                if fallback.len() == 1 {
                    Some(*fallback.iter().next().unwrap())
                } else {
                    None
                }
            };
            if let Some(item_idx) = chosen {
                matched.insert(item_idx);
                let item = &image_plan[item_idx];
                if item.changed() {
                    let new_leaf = item.new.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    let new_name = match norm.rsplit_once('/') {
                        Some((dir_part, _)) => format!("{dir_part}/{new_leaf}"),
                        None => new_leaf.to_owned(),
                    };
                    coco_updates.push(CocoUpdate {
                        record_index: rec_idx,
                        new_name,
                    });
                }
            }
        }

        for (idx, item) in image_plan.iter().enumerate() {
            if item.changed() && !matched.contains(&idx) {
                unreferenced.push(item.old.clone());
            }
        }
        if !unreferenced.is_empty() && !args.allow_unreferenced {
            let examples: Vec<String> = unreferenced
                .iter()
                .take(3)
                .map(|p| clean_abs_path(p))
                .collect();
            bail!(
                "有 {} 张图片没有在 COCO JSON 中匹配到。示例：{}；为避免 JSON 与图片不一致，默认停止。确认后可加 --allow-unreferenced。",
                unreferenced.len(),
                examples.join(", ")
            );
        }

        coco_data = Some(parsed);
        coco_path = Some(resolved);
    }

    let mut validation_plan = all_plan.clone();
    validation_plan.extend(missing_labels.iter().cloned());
    validate_plan(&validation_plan)?;

    let changed = all_plan.iter().filter(|i| i.changed()).count();
    let image_count = all_plan.iter().filter(|i| i.kind == "image").count();
    let label_count = all_plan.iter().filter(|i| i.kind == "yolo-label").count();
    println!(
        "数据集格式：{dataset_format}；图片目录：{}",
        clean_abs_path(&image_root)
    );
    println!("共发现 {image_count} 张图片，关联标签 {label_count} 个，预计修改 {changed} 个文件。");
    for item in all_plan.iter().take(40) {
        let marker = if item.changed() { "→" } else { "=" };
        let kind_label = if item.kind == "image" { "图片" } else { "标签" };
        println!(
            "  [{kind_label}] {} {marker} {}",
            clean_abs_path(&item.old),
            item.new.file_name().and_then(|n| n.to_str()).unwrap_or("")
        );
    }
    if all_plan.len() > 40 {
        println!(
            "  ... 其余 {} 项省略，可用 --plan 导出完整清单。",
            all_plan.len() - 40
        );
    }
    if !missing_labels.is_empty() {
        println!(
            "提示：{} 张图片没有对应 YOLO 标签，已跳过不存在的标签文件。",
            missing_labels.len()
        );
    }

    if let Some(plan_path) = &args.plan {
        if plan_path.exists() {
            bail!("清单文件已存在：{}", plan_path.display());
        }
        let mut csv_bytes = vec![0xEF, 0xBB, 0xBF]; // UTF-8 BOM
        {
            let mut wtr = csv::Writer::from_writer(&mut csv_bytes);
            wtr.write_record(["类型", "原文件", "新文件"])?;
            for item in &all_plan {
                wtr.write_record([
                    item.kind,
                    &clean_abs_path(&item.old),
                    &clean_abs_path(&item.new),
                ])?;
            }
            wtr.flush()?;
        }
        atomic_write_bytes(plan_path, &csv_bytes)?;
        println!("完整改名清单已保存：{}", clean_abs_path(plan_path));
    }

    if !args.apply {
        println!("当前为预览模式。确认无误后，命令末尾加 --apply。");
        return Ok(0);
    }
    if changed == 0 && coco_updates.is_empty() {
        println!("没有需要修改的文件名或标注记录。");
        return Ok(0);
    }
    if !args.yes {
        println!("请加 --yes 确认非交互式执行，或先使用预览模式检查清单。");
        return Ok(0);
    }

    apply_plan(&all_plan)?;

    let mut backup_path: Option<PathBuf> = None;
    if dataset_format == "coco" {
        if let (Some(cp), Some(mut data)) = (coco_path, coco_data) {
            if !coco_updates.is_empty() {
                if let Some(arr) = data.get_mut("images").and_then(Value::as_array_mut) {
                    for u in &coco_updates {
                        if let Some(obj) = arr.get_mut(u.record_index).and_then(Value::as_object_mut)
                        {
                            obj.insert("file_name".to_owned(), Value::String(u.new_name.clone()));
                        }
                    }
                }
                let ts = Local::now().format("%Y%m%d_%H%M%S");
                let backup = cp.with_file_name(format!(
                    "{}.{ts}.{}.bak",
                    cp.file_name().and_then(|n| n.to_str()).unwrap_or("coco.json"),
                    std::process::id()
                ));
                if let Err(err) = fs::copy(&cp, &backup)
                    .map_err(anyhow::Error::from)
                    .and_then(|_| {
                        atomic_write_text(&cp, &(serde_json::to_string_pretty(&data)? + "\n"))
                    })
                {
                    let _ = rollback_plan(&all_plan);
                    return Err(err);
                }
                backup_path = Some(backup);
            }
        }
    }

    let ts = Local::now().format("%Y-%m-%d %H:%M:%S");
    println!("已完成：{changed} 个文件名（{ts}）。");
    if let Some(bp) = backup_path {
        println!("COCO 原 JSON 已备份为：{}", clean_abs_path(&bp));
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_templates_with_zero_padding_and_cycle_swap() {
        let name = render_name(
            "{prefix}{index:04d}_{stem}{suffix}",
            7,
            Path::new("cat.JPG"),
            "v1_",
            "_ok",
            true,
        )
        .unwrap();
        assert_eq!(name, "v1_0007_cat_ok.jpg");
    }
}
