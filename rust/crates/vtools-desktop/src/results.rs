use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::{anyhow, Result};
use serde::Serialize;
use walkdir::WalkDir;

use crate::state::AppPaths;

pub const TEXT_SUFFIXES: &[&str] = &[".json", ".csv", ".html", ".md", ".txt", ".yaml", ".yml"];
pub const IMAGE_SUFFIXES: &[&str] = &[
    ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tif", ".tiff", ".svg",
];
pub const MODEL_SUFFIXES: &[&str] = &[".pt", ".pth", ".onnx", ".engine", ".kmodel"];
const SKIP_DIRS: &[&str] = &[".git", ".vtools_ui", "__pycache__", "node_modules", "target"];
const RESULT_MARKERS: &[&str] = &["runs", "runs-profile", "results", "outputs", "reports"];
const PREVIEW_BYTES: usize = 256 * 1024;
const MAX_FILES: usize = 5000;

#[derive(Debug, Clone, Serialize)]
pub struct ResultEntry {
    pub path: String,
    pub relative: String,
    pub size: u64,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TextPreview {
    pub text: String,
    pub truncated: bool,
}

pub fn file_suffix_lower(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| format!(".{}", e.to_ascii_lowercase()))
        .unwrap_or_default()
}

pub fn classify_suffix(suffix: &str) -> Option<&'static str> {
    if IMAGE_SUFFIXES.contains(&suffix) {
        Some("image")
    } else if TEXT_SUFFIXES.contains(&suffix) {
        Some("text")
    } else if MODEL_SUFFIXES.contains(&suffix) {
        Some("model")
    } else {
        None
    }
}

pub fn list_results(root: &Path, project_root: &Path) -> Result<Vec<ResultEntry>> {
    if !root.is_dir() {
        return Err(anyhow!("结果目录不存在：{}", root.display()));
    }
    let clean_root = crate::state::clean_path(root);
    let clean_proj = crate::state::clean_path(project_root);
    let project_scan = clean_root == clean_proj;

    let mut entries: Vec<(ResultEntry, SystemTime)> = Vec::new();

    let walker = WalkDir::new(&clean_root)
        .follow_links(false)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            if e.file_type().is_dir() {
                let name = e.file_name().to_string_lossy();
                if name.starts_with('.') || SKIP_DIRS.contains(&name.as_ref()) {
                    return false;
                }
            }
            true
        });

    for entry in walker.flatten() {
        if !entry.file_type().is_file() || entry.path_is_symlink() {
            continue;
        }
        let path = entry.path();
        let rel = match path.strip_prefix(&clean_root) {
            Ok(r) => r,
            Err(_) => continue,
        };
        if project_scan {
            let has_marker = rel.parent().map_or(false, |parent| {
                parent.components().any(|c| {
                    let s = c.as_os_str().to_string_lossy();
                    RESULT_MARKERS.contains(&s.as_ref())
                })
            });
            if !has_marker {
                continue;
            }
        }
        let suffix = file_suffix_lower(path);
        let Some(kind) = classify_suffix(&suffix) else {
            continue;
        };
        let Ok(meta) = fs::metadata(path) else {
            continue;
        };
        let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        entries.push((
            ResultEntry {
                path: path.to_string_lossy().to_string(),
                relative: rel.to_string_lossy().to_string(),
                size: meta.len(),
                kind: kind.to_string(),
            },
            mtime,
        ));
        if entries.len() >= MAX_FILES {
            break;
        }
    }

    entries.sort_by(|a, b| b.1.cmp(&a.1));
    Ok(entries.into_iter().map(|(e, _)| e).collect())
}

pub fn result_file(root: &Path, raw: &str, paths: &AppPaths) -> Result<PathBuf> {
    let clean_root = crate::state::clean_path(root);
    let target = paths.project_path(raw);
    if !target.starts_with(&clean_root) {
        return Err(anyhow!("只能查看所选结果目录内的文件"));
    }
    let suffix = file_suffix_lower(&target);
    if !target.is_file() || classify_suffix(&suffix).is_none() {
        return Err(anyhow!("不支持的结果文件"));
    }
    Ok(target)
}

pub fn preview_text(path: &Path) -> Result<TextPreview> {
    let mut file = File::open(path)?;
    let mut buf = vec![0u8; PREVIEW_BYTES + 1];
    let mut total = 0;
    while total < buf.len() {
        let n = file.read(&mut buf[total..])?;
        if n == 0 {
            break;
        }
        total += n;
    }
    let truncated = total > PREVIEW_BYTES;
    let slice = &buf[..total.min(PREVIEW_BYTES)];
    Ok(TextPreview {
        text: String::from_utf8_lossy(slice).to_string(),
        truncated,
    })
}

pub fn open_local(path: &Path) -> Result<()> {
    open::that_detached(path).map_err(|e| anyhow!("无法打开路径 {}：{e}", path.display()))
}
