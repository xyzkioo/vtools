use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::Serialize;

use crate::state::{expand_tilde, home_dir, AppPaths};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Serialize)]
pub struct EnvEntry {
    pub label: String,
    pub path: String,
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    let exts: Vec<String> = if cfg!(windows) {
        env::var("PATHEXT")
            .unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".to_string())
            .split(';')
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase())
            .collect()
    } else {
        vec![String::new()]
    };

    for dir in env::split_paths(&path_var) {
        let direct = dir.join(name);
        if direct.is_file() {
            return Some(direct);
        }
        if cfg!(windows) {
            for ext in &exts {
                let candidate = dir.join(format!("{name}{ext}"));
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn normalize_no_symlink(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

fn interpreter_rel_path() -> &'static str {
    if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    }
}

fn uv_project_python_environments() -> Vec<(String, PathBuf)> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(h) = home_dir() {
        roots.push(h.join("python-envs"));
    }
    if let Ok(extra) = env::var("VTOOLS_UV_PROJECTS_ROOT") {
        for raw in env::split_paths(&extra) {
            if !raw.as_os_str().is_empty() {
                roots.push(expand_tilde(&raw.to_string_lossy()));
            }
        }
    }

    let mut found: BTreeMap<String, (String, PathBuf)> = BTreeMap::new();
    let interp = interpreter_rel_path();

    if let Ok(active) = env::var("UV_PROJECT_ENVIRONMENT") {
        let trimmed = active.trim();
        if !trimmed.is_empty() {
            let mut prefix = expand_tilde(trimmed);
            if !prefix.is_absolute() {
                if let Ok(cwd) = env::current_dir() {
                    prefix = cwd.join(prefix);
                }
            }
            let exe = normalize_no_symlink(&prefix.join(interp));
            if exe.is_file() {
                let name = prefix
                    .parent()
                    .and_then(|p| p.file_name())
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "uv".to_string());
                found.insert(exe.to_string_lossy().to_string(), (format!("{name} (uv)"), exe));
            }
        }
    }

    let mut seen_roots = BTreeSet::new();
    for root in roots {
        if !seen_roots.insert(root.clone()) {
            continue;
        }
        let mut projects = vec![root.clone()];
        if let Ok(entries) = fs::read_dir(&root) {
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    projects.push(entry.path());
                }
            }
        }
        for project in projects {
            if !project.join("pyproject.toml").is_file() {
                continue;
            }
            let exe = normalize_no_symlink(&project.join(".venv").join(interp));
            if exe.is_file() {
                let name = project
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "project".to_string());
                found.insert(exe.to_string_lossy().to_string(), (format!("{name} (uv)"), exe));
            }
        }
    }

    found.into_values().collect()
}

pub fn default_python_executable(paths: &AppPaths) -> String {
    let uv_envs = uv_project_python_environments();
    for (label, exe) in &uv_envs {
        let base = label.strip_suffix(" (uv)").unwrap_or(label);
        if base.eq_ignore_ascii_case("vtools") {
            return exe.to_string_lossy().to_string();
        }
    }
    if env::var("VTOOLS_UV_PROJECTS_ROOT").is_ok() {
        if let Some((_, exe)) = uv_envs.first() {
            return exe.to_string_lossy().to_string();
        }
    }
    // Check repository local .venv / .venv-build
    let interp = interpreter_rel_path();
    for folder in [".venv", ".venv-build"] {
        let candidate = normalize_no_symlink(&paths.root_dir.join(folder).join(interp));
        if candidate.is_file() {
            return candidate.to_string_lossy().to_string();
        }
    }
    for name in ["python", "python3"] {
        if let Some(found) = find_in_path(name) {
            return normalize_no_symlink(&found).to_string_lossy().to_string();
        }
    }
    String::new()
}

pub fn discover_environments(paths: &AppPaths, saved_python: &str) -> Vec<EnvEntry> {
    let mut candidates: BTreeSet<String> = BTreeSet::new();
    let mut labels: BTreeMap<String, String> = BTreeMap::new();

    let mut add_python = |raw: &Path, label: Option<String>| {
        if raw.is_file() {
            let norm = normalize_no_symlink(raw);
            let s = norm.to_string_lossy().to_string();
            candidates.insert(s.clone());
            if let Some(lbl) = label {
                labels.insert(s, lbl);
            }
        }
    };

    if !saved_python.trim().is_empty() {
        let p = paths.python_executable_path(saved_python);
        add_python(&p, None);
    }

    let interp = interpreter_rel_path();
    for folder in [".venv", ".venv-build"] {
        let p = paths.root_dir.join(folder).join(interp);
        add_python(&p, Some(format!("repo ({folder})")));
    }

    for name in ["python", "python3"] {
        if let Some(found) = find_in_path(name) {
            add_python(&found, None);
        }
    }

    let mut prefixes: BTreeSet<PathBuf> = BTreeSet::new();
    if let Some(h) = home_dir() {
        let env_txt = h.join(".conda").join("environments.txt");
        if let Ok(content) = fs::read_to_string(&env_txt) {
            for line in content.lines() {
                let t = line.trim();
                if !t.is_empty() {
                    prefixes.insert(expand_tilde(t));
                }
            }
        }
    }

    // Try `conda env list --json` if conda is available (only if we didn't get prefixes or want full list)
    let mut conda_candidates: Vec<PathBuf> = Vec::new();
    if let Ok(c) = env::var("CONDA_EXE") {
        let p = expand_tilde(&c);
        if p.is_file() {
            conda_candidates.push(p);
        }
    }
    if let Some(p) = find_in_path("conda") {
        if !conda_candidates.contains(&p) {
            conda_candidates.push(p);
        }
    }
    if let Some(h) = home_dir() {
        for sub in [
            "miniconda3/bin/conda",
            "anaconda3/bin/conda",
            "miniforge3/bin/conda",
            "mambaforge/bin/conda",
            "miniconda3/Scripts/conda.exe",
            "anaconda3/Scripts/conda.exe",
        ] {
            let p = h.join(sub);
            if p.is_file() && !conda_candidates.contains(&p) {
                conda_candidates.push(p);
            }
        }
    }

    for conda_exe in conda_candidates {
        let mut cmd = Command::new(&conda_exe);
        cmd.args(["env", "list", "--json"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        if let Ok(output) = cmd.output() {
            if output.status.success() {
                if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&output.stdout) {
                    if let Some(arr) = val.get("envs").and_then(|v| v.as_array()) {
                        for raw in arr {
                            if let Some(s) = raw.as_str() {
                                prefixes.insert(expand_tilde(s));
                            }
                        }
                    }
                }
                break;
            }
        }
    }

    let conda_py = if cfg!(windows) {
        "python.exe"
    } else {
        "bin/python"
    };
    for prefix in prefixes {
        let py = prefix.join(conda_py);
        let lbl = prefix
            .file_name()
            .map(|s| format!("{} (conda)", s.to_string_lossy()));
        add_python(&py, lbl);
    }

    for (label, exe) in uv_project_python_environments() {
        add_python(&exe, Some(label));
    }

    candidates
        .into_iter()
        .map(|path| {
            let default_label = Path::new(&path)
                .parent()
                .and_then(|p| p.parent())
                .and_then(|p| p.file_name())
                .map(|s| s.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| path.clone());
            let label = labels.get(&path).cloned().unwrap_or(default_label);
            EnvEntry { label, path }
        })
        .collect()
}

fn prepend_env_path(env_map: &mut BTreeMap<String, String>, key: &str, value: &Path) {
    let sep = if cfg!(windows) { ";" } else { ":" };
    let target = normalize_no_symlink(value);
    let target_str = target.to_string_lossy().to_string();
    let existing = env_map.get(key).cloned().unwrap_or_default();
    let mut parts: Vec<String> = vec![target_str.clone()];
    for item in existing.split(sep).filter(|s| !s.is_empty()) {
        let same = if cfg!(windows) {
            item.eq_ignore_ascii_case(&target_str)
        } else {
            item == target_str
        };
        if !same {
            parts.push(item.to_string());
        }
    }
    env_map.insert(key.to_string(), parts.join(sep));
}

/// Build a predictable environment for external Python tool subprocesses,
/// matching `vtools_ui/process_environment.py`.
#[allow(dead_code)]
pub fn build_tool_environment(executable: &Path, runtime_root: &Path) -> BTreeMap<String, String> {
    build_tool_environment_with_extra(executable, runtime_root, &[])
}

pub fn build_tool_environment_with_extra(
    executable: &Path,
    runtime_root: &Path,
    extra_pythonpaths: &[PathBuf],
) -> BTreeMap<String, String> {
    let mut env_map: BTreeMap<String, String> = env::vars().collect();
    env_map.insert("PYTHONUNBUFFERED".to_string(), "1".to_string());
    env_map.insert("PYTHONIOENCODING".to_string(), "utf-8".to_string());
    env_map.insert("PYTHONUTF8".to_string(), "1".to_string());

    // Ultralytics pure-mode shield: block silent background pip installs and telemetry by default
    for (k, v) in [
        ("YOLO_AUTOINSTALL", "false"),
        ("YOLO_OFFLINE", "true"),
        ("ULTRALYTICS_SYNC", "false"),
        ("WANDB_DISABLED", "true"),
        ("COMET_DISABLE_AUTO_LOGGING", "1"),
    ] {
        env_map.entry(k.to_string()).or_insert_with(|| v.to_string());
    }

    let exe_norm = normalize_no_symlink(executable);
    let root_norm = crate::state::clean_path(runtime_root);

    let path_key = if cfg!(windows) {
        env_map
            .keys()
            .find(|k| k.eq_ignore_ascii_case("PATH"))
            .cloned()
            .unwrap_or_else(|| "PATH".to_string())
    } else {
        "PATH".to_string()
    };

    prepend_env_path(&mut env_map, "PYTHONPATH", &root_norm);
    let python_root = root_norm.join("python");
    if python_root.is_dir() {
        prepend_env_path(&mut env_map, "PYTHONPATH", &python_root);
    }
    for extra in extra_pythonpaths {
        if extra.is_dir() {
            prepend_env_path(&mut env_map, "PYTHONPATH", extra);
        }
    }
    if let Some(exe_dir) = exe_norm.parent() {
        prepend_env_path(&mut env_map, &path_key, exe_dir);

        let mut prefix = exe_dir.to_path_buf();
        let dir_name = exe_dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        if !cfg!(windows)
            || dir_name.eq_ignore_ascii_case("scripts")
            || exe_dir
                .parent()
                .map(|p| p.join("pyvenv.cfg").is_file())
                .unwrap_or(false)
        {
            if let Some(p) = exe_dir.parent() {
                prefix = p.to_path_buf();
            }
        }

        if cfg!(windows) {
            for folder in [prefix.clone(), prefix.join("Library").join("bin")] {
                if folder.is_dir() {
                    prepend_env_path(&mut env_map, &path_key, &folder);
                }
            }
            prepend_env_path(&mut env_map, &path_key, exe_dir);
        } else {
            let conda_lib = prefix.join("lib");
            if conda_lib.join("libstdc++.so.6").is_file() {
                prepend_env_path(&mut env_map, "LD_LIBRARY_PATH", &conda_lib);
            }
        }

        if prefix.join("conda-meta").is_dir() {
            env_map.insert(
                "CONDA_PREFIX".to_string(),
                prefix.to_string_lossy().to_string(),
            );
            if let Some(name) = prefix.file_name() {
                env_map.insert(
                    "CONDA_DEFAULT_ENV".to_string(),
                    name.to_string_lossy().to_string(),
                );
            }
        } else {
            env_map.remove("CONDA_PREFIX");
            env_map.remove("CONDA_DEFAULT_ENV");
        }

        if prefix.join("pyvenv.cfg").is_file() {
            env_map.insert(
                "VIRTUAL_ENV".to_string(),
                prefix.to_string_lossy().to_string(),
            );
        } else {
            env_map.remove("VIRTUAL_ENV");
        }

        if let Some(gp) = prefix.parent().and_then(|p| p.parent()) {
            let dotnet_root = gp.join("lib").join("dotnet");
            if dotnet_root.join("host").join("fxr").is_dir() && !env_map.contains_key("DOTNET_ROOT")
            {
                let ds = dotnet_root.to_string_lossy().to_string();
                env_map.insert("DOTNET_ROOT".to_string(), ds.clone());
                env_map.insert("DOTNET_ROOT_X64".to_string(), ds);
            }
        }
    }

    env_map
}
