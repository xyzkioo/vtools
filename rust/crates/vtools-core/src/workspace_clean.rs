use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::util::{atomic_write_text, clean_abs_path, next_run_dir};

const WEIGHT_EXTENSIONS: &[&str] = &["pt", "pth", "onnx", "kmodel", "engine"];
const MIN_HARDLINK_BYTES: u64 = 1024 * 1024; // 1 MiB
const TEMP_DIR_PREFIXES: &[&str] = &[
    "pip-build-tracker-",
    "pip-ephem-wheel-cache-",
    "pip-install-",
    "pip-unpack-",
    "pip-metadata-",
    "pip-target-",
    "torchinductor_",
];

#[derive(Debug, Clone)]
pub struct WorkspaceCleanArgs {
    pub root: PathBuf,
    pub output_root: Option<PathBuf>,
    pub clean_temps: bool,
    pub clean_run_venvs: bool,
    pub clean_redundant_zips: bool,
    pub hardlink_weights: bool,
    pub apply: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanItem {
    pub category: String,
    pub path: String,
    pub bytes: u64,
    pub detail: String,
    pub action: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanReport {
    pub root: String,
    pub applied: bool,
    pub total_reclaimable_bytes: u64,
    pub total_reclaimed_bytes: u64,
    pub category_bytes: BTreeMap<String, u64>,
    pub category_counts: BTreeMap<String, usize>,
    pub items: Vec<CleanItem>,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FileId {
    dev: u64,
    ino: u64,
}

#[cfg(unix)]
fn file_identity(path: &Path) -> Option<FileId> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::metadata(path).ok()?;
    Some(FileId {
        dev: meta.dev(),
        ino: meta.ino(),
    })
}

#[cfg(windows)]
fn file_identity(path: &Path) -> Option<FileId> {
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[repr(C)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time: FileTime,
        last_access_time: FileTime,
        last_write_time: FileTime,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(
            h_file: *mut core::ffi::c_void,
            info: *mut ByHandleFileInformation,
        ) -> i32;
    }

    let file = File::open(path).ok()?;
    let mut info = ByHandleFileInformation {
        file_attributes: 0,
        creation_time: FileTime { low: 0, high: 0 },
        last_access_time: FileTime { low: 0, high: 0 },
        last_write_time: FileTime { low: 0, high: 0 },
        volume_serial_number: 0,
        file_size_high: 0,
        file_size_low: 0,
        number_of_links: 0,
        file_index_high: 0,
        file_index_low: 0,
    };
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
    if ok == 0 {
        return None;
    }
    let ino = ((info.file_index_high as u64) << 32) | info.file_index_low as u64;
    Some(FileId {
        dev: info.volume_serial_number as u64,
        ino,
    })
}

fn dir_size(path: &Path) -> u64 {
    WalkDir::new(path)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .map(|e| e.metadata().map(|m| m.len()).unwrap_or(0))
        .sum()
}

fn is_weight_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| WEIGHT_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

fn sha256_streaming(path: &Path) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Some(hex)
}

fn is_temp_dir_name(name: &str) -> bool {
    TEMP_DIR_PREFIXES.iter().any(|p| name.starts_with(p))
}

fn is_partial_update_file(name: &str) -> bool {
    name.ends_with(".part") || (name.starts_with(".vtools-") && name.contains("-setup.exe."))
}

fn is_inside_runs_dir(path: &Path) -> bool {
    path.components().any(|c| {
        c.as_os_str()
            .to_str()
            .map(|s| s.eq_ignore_ascii_case("runs"))
            .unwrap_or(false)
    })
}

fn looks_like_venv_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    if path.join("pyvenv.cfg").is_file() {
        return true;
    }
    if path.join("Lib").join("site-packages").is_dir() {
        return true;
    }
    if let Ok(entries) = fs::read_dir(path.join("lib")) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("python") && e.path().join("site-packages").is_dir() {
                return true;
            }
        }
    }
    false
}

fn replace_with_hardlink(target: &Path, duplicate: &Path) -> Result<()> {
    let parent = duplicate
        .parent()
        .ok_or_else(|| anyhow_msg("无法定位重复文件父目录"))?;
    let tmp_name = format!(
        ".{}.hl-tmp-{}",
        duplicate
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file"),
        std::process::id()
    );
    let tmp_path = parent.join(tmp_name);
    if tmp_path.exists() {
        let _ = fs::remove_file(&tmp_path);
    }
    fs::hard_link(target, &tmp_path)
        .with_context(|| format!("创建硬链接失败：{} -> {}", target.display(), tmp_path.display()))?;
    if let Err(err) = fs::rename(&tmp_path, duplicate) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| format!("替换硬链接失败：{}", duplicate.display()));
    }
    Ok(())
}

fn anyhow_msg(msg: &str) -> anyhow::Error {
    anyhow::anyhow!("{msg}")
}

fn fmt_mb(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else {
        format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
    }
}

pub fn run_workspace_clean(args: &WorkspaceCleanArgs) -> Result<(CleanReport, PathBuf)> {
    let root = fs::canonicalize(&args.root)
        .with_context(|| format!("扫描目录不存在：{}", args.root.display()))?;
    if !root.is_dir() {
        bail!("扫描目标必须是目录：{}", root.display());
    }

    let mut items: Vec<CleanItem> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut size_buckets: HashMap<u64, Vec<PathBuf>> = HashMap::new();
    let mut skipped_dirs: Vec<PathBuf> = Vec::new();

    let mut walker = WalkDir::new(&root).into_iter();
    while let Some(Ok(entry)) = walker.next() {
        let path = entry.path();
        if path == root {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();

        if entry.file_type().is_dir() {
            // Skip heavy irrelevant build/vcs directories
            if matches!(name.as_str(), ".git" | "node_modules" | "target" | "__pycache__") {
                walker.skip_current_dir();
                continue;
            }
            if args.clean_temps && is_temp_dir_name(&name) {
                let bytes = dir_size(path);
                skipped_dirs.push(path.to_path_buf());
                let action = if args.apply {
                    match fs::remove_dir_all(path) {
                        Ok(()) => "deleted".to_string(),
                        Err(err) => {
                            errors.push(format!("删除临时目录失败 {}: {err}", path.display()));
                            "error".to_string()
                        }
                    }
                } else {
                    "would_delete".to_string()
                };
                items.push(CleanItem {
                    category: "temp_dir".to_string(),
                    path: clean_abs_path(path),
                    bytes,
                    detail: "残留 pip/编译临时目录".to_string(),
                    action,
                });
                walker.skip_current_dir();
                continue;
            }
            if is_inside_runs_dir(path) && looks_like_venv_dir(path) {
                let bytes = dir_size(path);
                let action = if args.apply && args.clean_run_venvs {
                    match fs::remove_dir_all(path) {
                        Ok(()) => "deleted".to_string(),
                        Err(err) => {
                            errors.push(format!("删除实验目录虚拟环境失败 {}: {err}", path.display()));
                            "error".to_string()
                        }
                    }
                } else {
                    "would_delete".to_string()
                };
                items.push(CleanItem {
                    category: "run_venv".to_string(),
                    path: clean_abs_path(path),
                    bytes,
                    detail: "混入 runs/ 实验目录的 Python 虚拟环境".to_string(),
                    action,
                });
                walker.skip_current_dir();
                continue;
            }
        } else if entry.file_type().is_file() {
            if args.clean_temps && is_partial_update_file(&name) {
                let bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
                let action = if args.apply {
                    match fs::remove_file(path) {
                        Ok(()) => "deleted".to_string(),
                        Err(err) => {
                            errors.push(format!("删除残片文件失败 {}: {err}", path.display()));
                            "error".to_string()
                        }
                    }
                } else {
                    "would_delete".to_string()
                };
                items.push(CleanItem {
                    category: "temp_file".to_string(),
                    path: clean_abs_path(path),
                    bytes,
                    detail: "中断下载残片文件".to_string(),
                    action,
                });
                continue;
            }

            if name.to_ascii_lowercase().ends_with(".zip") {
                if let Some(stem) = path.file_stem() {
                    let sibling_dir = path.parent().unwrap_or(&root).join(stem);
                    if sibling_dir.is_dir() {
                        let non_empty = fs::read_dir(&sibling_dir)
                            .map(|mut it| it.next().is_some())
                            .unwrap_or(false);
                        if non_empty {
                            let bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
                            let action = if args.apply && args.clean_redundant_zips {
                                match fs::remove_file(path) {
                                    Ok(()) => "deleted".to_string(),
                                    Err(err) => {
                                        errors.push(format!("删除重复压缩包失败 {}: {err}", path.display()));
                                        "error".to_string()
                                    }
                                }
                            } else {
                                "report_only".to_string()
                            };
                            items.push(CleanItem {
                                category: "redundant_zip".to_string(),
                                path: clean_abs_path(path),
                                bytes,
                                detail: format!("同级已存在非空解压目录 {}", clean_abs_path(&sibling_dir)),
                                action,
                            });
                        }
                    }
                }
            }

            if args.hardlink_weights && is_weight_file(path) {
                if let Ok(meta) = entry.metadata() {
                    let len = meta.len();
                    if len >= MIN_HARDLINK_BYTES {
                        size_buckets.entry(len).or_default().push(path.to_path_buf());
                    }
                }
            }
        }
    }

    // Parallel SHA-256 deduplication of same-size weight files
    let dup_candidates: Vec<(u64, PathBuf)> = size_buckets
        .into_iter()
        .filter(|(_, paths)| paths.len() >= 2)
        .flat_map(|(sz, paths)| paths.into_iter().map(move |p| (sz, p)))
        .collect();

    let hashed: Vec<(u64, String, PathBuf, Option<FileId>)> = dup_candidates
        .par_iter()
        .filter_map(|(sz, path)| {
            let digest = sha256_streaming(path)?;
            let id = file_identity(path);
            Some((*sz, digest, path.clone(), id))
        })
        .collect();

    let mut hash_groups: BTreeMap<(u64, String), Vec<(PathBuf, Option<FileId>)>> = BTreeMap::new();
    for (sz, digest, path, fid) in hashed {
        hash_groups.entry((sz, digest)).or_default().push((path, fid));
    }

    for ((sz, digest), mut group) in hash_groups {
        if group.len() < 2 {
            continue;
        }
        group.sort_by(|a, b| a.0.cmp(&b.0));
        let (canonical_path, canonical_id) = &group[0];
        let canonical_str = clean_abs_path(canonical_path);
        for (dup_path, dup_id) in &group[1..] {
            if canonical_id.is_some() && canonical_id == dup_id {
                // Already hardlinked to the exact same inode/file index
                continue;
            }
            if let (Some(c), Some(d)) = (canonical_id, dup_id) {
                if c.dev != d.dev {
                    continue; // Cannot hardlink across different volumes/drives
                }
            }
            let action = if args.apply {
                match replace_with_hardlink(canonical_path, dup_path) {
                    Ok(()) => "hardlinked".to_string(),
                    Err(err) => {
                        errors.push(format!("{err}"));
                        "error".to_string()
                    }
                }
            } else {
                "would_hardlink".to_string()
            };
            items.push(CleanItem {
                category: "duplicate_weight".to_string(),
                path: clean_abs_path(dup_path),
                bytes: sz,
                detail: format!("与 {canonical_str} 内容完全相同（sha256={}…）", &digest[..12]),
                action,
            });
        }
    }

    let mut category_bytes: BTreeMap<String, u64> = BTreeMap::new();
    let mut category_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_reclaimable = 0u64;
    let mut total_reclaimed = 0u64;

    for item in &items {
        *category_bytes.entry(item.category.clone()).or_insert(0) += item.bytes;
        *category_counts.entry(item.category.clone()).or_insert(0) += 1;
        total_reclaimable += item.bytes;
        if matches!(item.action.as_str(), "deleted" | "hardlinked") {
            total_reclaimed += item.bytes;
        }
    }

    let report = CleanReport {
        root: clean_abs_path(&root),
        applied: args.apply,
        total_reclaimable_bytes: total_reclaimable,
        total_reclaimed_bytes: total_reclaimed,
        category_bytes,
        category_counts,
        items,
        errors,
    };

    let out_root = args
        .output_root
        .clone()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")).join("runs").join("workspace_clean"));
    let run_dir = next_run_dir(&out_root)?;
    atomic_write_text(
        &run_dir.join("clean_report.json"),
        &(serde_json::to_string_pretty(&report)? + "\n"),
    )?;

    let mut md = vec![
        "# 工作区空间审计与消重报告".to_string(),
        String::new(),
        format!("- 扫描目录：`{}`", report.root),
        format!("- 执行模式：{}", if report.applied { "**已执行清理/硬链接**" } else { "只读预演（Dry-Run）" }),
        format!("- 可释放空间：**{}**", fmt_mb(report.total_reclaimable_bytes)),
    ];
    if report.applied {
        md.push(format!("- 实际已释放：**{}**", fmt_mb(report.total_reclaimed_bytes)));
    }
    md.push(String::new());
    md.push("## 分类汇总".to_string());
    md.push(String::new());
    if report.category_counts.is_empty() {
        md.push("- 未发现可清理垃圾或重复权重。".to_string());
    } else {
        for (cat, cnt) in &report.category_counts {
            let b = report.category_bytes.get(cat).copied().unwrap_or(0);
            let label = match cat.as_str() {
                "temp_dir" => "残留临时目录",
                "temp_file" => "中断下载残片",
                "run_venv" => "实验目录内嵌虚拟环境",
                "redundant_zip" => "与解压目录重复的压缩包",
                "duplicate_weight" => "可硬链接消重的相同权重",
                other => other,
            };
            md.push(format!("- **{label}** (`{cat}`)：{cnt} 项，{}", fmt_mb(b)));
        }
    }
    md.push(String::new());
    md.push("## 明细清单（前 100 项）".to_string());
    md.push(String::new());
    for item in report.items.iter().take(100) {
        md.push(format!(
            "- `[{}]` `{}` ({}) — {}（{}）",
            item.action,
            item.path,
            fmt_mb(item.bytes),
            item.detail,
            item.category
        ));
    }
    if !report.errors.is_empty() {
        md.push(String::new());
        md.push("## 错误".to_string());
        for e in &report.errors {
            md.push(format!("- {e}"));
        }
    }
    atomic_write_text(&run_dir.join("clean_report.md"), &(md.join("\n") + "\n"))?;

    println!(
        "工作区审计完成（{}）：发现 {} 项，可释放 {}（实删/硬链接 {}）",
        if report.applied { "已执行" } else { "预演" },
        report.items.len(),
        fmt_mb(report.total_reclaimable_bytes),
        fmt_mb(report.total_reclaimed_bytes)
    );
    for (cat, cnt) in &report.category_counts {
        let b = report.category_bytes.get(cat).copied().unwrap_or(0);
        println!("  - {cat}: {cnt} 项，{}", fmt_mb(b));
    }
    println!("报告目录：{}", clean_abs_path(&run_dir));

    Ok((report, run_dir))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn dry_run_and_apply_clean_and_hardlink_weights() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();

        // 1. Orphan temp dir
        fs::create_dir_all(root.join("pip-build-tracker-abc")).unwrap();
        fs::write(root.join("pip-build-tracker-abc/lock"), b"123").unwrap();

        // 2. Embedded venv inside runs/
        fs::create_dir_all(root.join("runs/exp1/env/Lib/site-packages")).unwrap();
        fs::write(root.join("runs/exp1/env/Lib/site-packages/dummy.py"), b"x = 1\n").unwrap();

        // 3. Redundant zip beside non-empty folder
        fs::create_dir_all(root.join("proj")).unwrap();
        fs::write(root.join("proj/main.py"), b"pass\n").unwrap();
        fs::write(root.join("proj.zip"), vec![0u8; 4096]).unwrap();

        // 4. Duplicate >1MB weights
        let payload = vec![0x42u8; 1024 * 1024 + 128];
        fs::create_dir_all(root.join("run1")).unwrap();
        fs::create_dir_all(root.join("run2")).unwrap();
        fs::write(root.join("run1/best.pt"), &payload).unwrap();
        fs::write(root.join("run2/best.pt"), &payload).unwrap();

        let report_out = TempDir::new().unwrap();

        // Dry-run must NOT delete or hardlink anything
        let (dry, _) = run_workspace_clean(&WorkspaceCleanArgs {
            root: root.to_path_buf(),
            output_root: Some(report_out.path().to_path_buf()),
            clean_temps: true,
            clean_run_venvs: true,
            clean_redundant_zips: false,
            hardlink_weights: true,
            apply: false,
        })
        .unwrap();
        assert_eq!(dry.category_counts.get("temp_dir"), Some(&1));
        assert_eq!(dry.category_counts.get("run_venv"), Some(&1));
        assert_eq!(dry.category_counts.get("redundant_zip"), Some(&1));
        assert_eq!(dry.category_counts.get("duplicate_weight"), Some(&1));
        assert!(root.join("pip-build-tracker-abc").exists());
        assert!(root.join("runs/exp1/env").exists());
        assert_ne!(
            file_identity(&root.join("run1/best.pt")),
            file_identity(&root.join("run2/best.pt"))
        );

        // Apply removes temp_dir + run_venv and hardlinks duplicate weight (keeps redundant zip unless enabled)
        let (applied, _) = run_workspace_clean(&WorkspaceCleanArgs {
            root: root.to_path_buf(),
            output_root: Some(report_out.path().to_path_buf()),
            clean_temps: true,
            clean_run_venvs: true,
            clean_redundant_zips: false,
            hardlink_weights: true,
            apply: true,
        })
        .unwrap();
        assert!(!root.join("pip-build-tracker-abc").exists());
        assert!(!root.join("runs/exp1/env").exists());
        assert!(root.join("proj.zip").exists());
        assert_eq!(
            file_identity(&root.join("run1/best.pt")),
            file_identity(&root.join("run2/best.pt"))
        );
        assert_eq!(fs::read(root.join("run2/best.pt")).unwrap(), payload);
        assert!(applied.total_reclaimed_bytes >= payload.len() as u64);

        // Re-scanning must report 0 unlinked duplicate weights
        let (rescan, _) = run_workspace_clean(&WorkspaceCleanArgs {
            root: root.to_path_buf(),
            output_root: Some(report_out.path().to_path_buf()),
            clean_temps: true,
            clean_run_venvs: true,
            clean_redundant_zips: false,
            hardlink_weights: true,
            apply: false,
        })
        .unwrap();
        assert_eq!(rescan.category_counts.get("duplicate_weight"), None);
    }
}
