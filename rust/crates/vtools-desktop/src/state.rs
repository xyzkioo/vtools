use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use vtools_core::util::atomic_write_text;

pub fn clean_path(p: &Path) -> PathBuf {
    PathBuf::from(vtools_core::util::clean_abs_path(p))
}

pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone)]
pub struct AppPaths {
    pub root_dir: PathBuf,
    pub state_dir: PathBuf,
    pub is_packaged: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    pub results_root: String,
    pub history_limit: usize,
    pub python_executable: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryRecord {
    pub id: String,
    pub time: String,
    pub task: String,
    pub status: String,
    pub config: String,
    pub exit_code: Option<i32>,
    pub result_dir: Option<String>,
    pub log_path: Option<String>,
}

pub fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        env::var_os("USERPROFILE")
            .map(PathBuf::from)
            .or_else(|| {
                let drive = env::var_os("HOMEDRIVE")?;
                let path = env::var_os("HOMEPATH")?;
                let mut p = PathBuf::from(drive);
                p.push(path);
                Some(p)
            })
    }
    #[cfg(not(windows))]
    {
        env::var_os("HOME").map(PathBuf::from)
    }
}

pub fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~" {
        if let Some(h) = home_dir() {
            return h;
        }
    } else if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        if let Some(h) = home_dir() {
            return h.join(rest);
        }
    }
    PathBuf::from(raw)
}

fn check_writable(dir: &Path) -> Result<()> {
    let logs = dir.join("logs");
    fs::create_dir_all(&logs)?;
    let probe = logs.join(format!(".write-probe-{}", Uuid::new_v4().simple()));
    fs::write(&probe, b"ok")?;
    let _ = fs::remove_file(&probe);
    Ok(())
}

fn find_repo_root(start: &Path) -> Option<(PathBuf, bool)> {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        if dir.join("run_tools.py").is_file() && dir.join("model_diagnostics").is_dir() {
            return Some((clean_path(dir), false));
        }
        let bundled = dir.join("tool-sources");
        if bundled.join("run_tools.py").is_file() {
            return Some((clean_path(&bundled), true));
        }
        let internal_bundled = dir.join("_internal").join("tool-sources");
        if internal_bundled.join("run_tools.py").is_file() {
            return Some((clean_path(&internal_bundled), true));
        }
        cur = dir.parent();
    }
    None
}

impl AppPaths {
    pub fn resolve(explicit_root: Option<PathBuf>) -> Result<Self> {
        let exe_path = env::current_exe().unwrap_or_else(|_| PathBuf::from("."));
        let exe_dir = exe_path
            .parent()
            .map(clean_path)
            .unwrap_or_else(|| PathBuf::from("."));
        let cwd = env::current_dir()
            .map(|p| clean_path(&p))
            .unwrap_or_else(|_| PathBuf::from("."));

        let (root_dir, is_packaged) = if let Some(explicit) = explicit_root {
            (clean_path(&explicit), false)
        } else if let Ok(env_root) = env::var("VTOOLS_ROOT") {
            if !env_root.trim().is_empty() {
                (clean_path(&expand_tilde(env_root.trim())), false)
            } else if let Some(found) = find_repo_root(&exe_dir).or_else(|| find_repo_root(&cwd)) {
                found
            } else {
                (exe_dir.clone(), true)
            }
        } else if let Some(found) = find_repo_root(&exe_dir).or_else(|| find_repo_root(&cwd)) {
            found
        } else {
            (exe_dir.clone(), true)
        };

        let state_dir = if let Ok(explicit_state) = env::var("VTOOLS_USER_DATA") {
            let p = clean_path(&expand_tilde(explicit_state.trim()));
            check_writable(&p)?;
            p
        } else if !is_packaged {
            let dev_state = root_dir.join(".vtools_ui");
            if check_writable(&dev_state).is_ok() {
                dev_state
            } else {
                fallback_state_dir(&exe_dir)?
            }
        } else {
            let portable = exe_dir.join("user-data");
            if check_writable(&portable).is_ok() {
                portable
            } else {
                fallback_state_dir(&exe_dir)?
            }
        };

        Ok(Self {
            root_dir,
            state_dir,
            is_packaged,
        })
    }

    pub fn settings_path(&self) -> PathBuf {
        self.state_dir.join("settings.json")
    }

    pub fn history_path(&self) -> PathBuf {
        self.state_dir.join("history.json")
    }

    pub fn project_path(&self, raw: &str) -> PathBuf {
        let expanded = expand_tilde(raw.trim());
        let joined = if expanded.is_absolute() {
            expanded
        } else {
            self.root_dir.join(expanded)
        };
        clean_path(&joined)
    }

    pub fn python_executable_path(&self, raw: &str) -> PathBuf {
        let expanded = expand_tilde(raw.trim());
        let joined = if expanded.is_absolute() {
            expanded
        } else {
            self.root_dir.join(expanded)
        };
        // Preserve symlinks for venvs while collapsing `.` and `..`
        let mut out = PathBuf::new();
        for comp in joined.components() {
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

    pub fn default_results_root(&self) -> PathBuf {
        if self.is_packaged {
            self.state_dir.join("runs")
        } else {
            self.root_dir.clone()
        }
    }

    pub fn results_root_path(&self, raw: &str) -> PathBuf {
        let trimmed = raw.trim();
        let candidate = if trimmed.is_empty() {
            self.default_results_root()
        } else {
            self.project_path(trimmed)
        };
        if self.is_packaged
            && (candidate == self.root_dir || candidate.starts_with(&self.root_dir))
        {
            return clean_path(&self.state_dir.join("runs"));
        }
        candidate
    }

    pub fn read_settings(&self) -> Settings {
        let default_py = crate::env_discover::default_python_executable(self);
        let mut settings = Settings {
            results_root: self.default_results_root().to_string_lossy().to_string(),
            history_limit: 40,
            python_executable: default_py,
        };
        if let Ok(text) = fs::read_to_string(self.settings_path()) {
            if let Ok(val) = serde_json::from_str::<Value>(&text) {
                if let Some(obj) = val.as_object() {
                    if let Some(r) = obj.get("results_root").and_then(|v| v.as_str()) {
                        settings.results_root = r.to_string();
                    }
                    if let Some(lim) = obj.get("history_limit").and_then(|v| v.as_u64()) {
                        settings.history_limit = (lim as usize).clamp(1, 200);
                    }
                    if let Some(py) = obj.get("python_executable").and_then(|v| v.as_str()) {
                        if !py.trim().is_empty() {
                            settings.python_executable = py.to_string();
                        }
                    }
                }
            }
        }
        settings.results_root = self
            .results_root_path(&settings.results_root)
            .to_string_lossy()
            .to_string();
        settings.history_limit = settings.history_limit.clamp(1, 200);
        settings
    }

    pub fn save_settings(&self, changes: &Value) -> Result<Settings> {
        let mut settings = self.read_settings();
        if let Some(obj) = changes.as_object() {
            if let Some(raw_root) = obj.get("results_root").and_then(|v| v.as_str()) {
                let resolved = self.results_root_path(raw_root);
                if self.is_packaged {
                    let _ = fs::create_dir_all(&resolved);
                }
                settings.results_root = resolved.to_string_lossy().to_string();
            }
            if let Some(raw_py) = obj.get("python_executable").and_then(|v| v.as_str()) {
                let trimmed = raw_py.trim();
                if trimmed.is_empty() {
                    settings.python_executable = String::new();
                } else {
                    let candidate = self.python_executable_path(trimmed);
                    if !candidate.is_file() {
                        return Err(anyhow!("Python 解释器不存在：{}", candidate.display()));
                    }
                    settings.python_executable = candidate.to_string_lossy().to_string();
                }
            }
            if let Some(lim_val) = obj.get("history_limit") {
                let lim = lim_val
                    .as_i64()
                    .or_else(|| lim_val.as_str().and_then(|s| s.parse::<i64>().ok()))
                    .ok_or_else(|| anyhow!("保留任务记录数必须是有效整数"))?;
                settings.history_limit = (lim.clamp(1, 200)) as usize;
            }
        }
        let json = serde_json::to_string_pretty(&settings)?;
        atomic_write_text(&self.settings_path(), &json)?;
        Ok(settings)
    }

    pub fn history(&self) -> Vec<HistoryRecord> {
        fs::read_to_string(self.history_path())
            .ok()
            .and_then(|text| serde_json::from_str::<Vec<HistoryRecord>>(&text).ok())
            .unwrap_or_default()
    }

    pub fn add_history(&self, record: HistoryRecord) -> Result<()> {
        let limit = self.read_settings().history_limit;
        let mut records = self.history();
        records.insert(0, record);
        records.truncate(limit);
        let json = serde_json::to_string_pretty(&records)?;
        atomic_write_text(&self.history_path(), &json)
    }

    pub fn clear_history(&self) -> Result<()> {
        let p = self.history_path();
        if p.exists() {
            fs::remove_file(p)?;
        }
        Ok(())
    }
}

fn fallback_state_dir(_exe_dir: &Path) -> Result<PathBuf> {
    if let Some(home) = home_dir() {
        let primary = home.join(".vtools_ui");
        if check_writable(&primary).is_ok() {
            return Ok(primary);
        }
    }
    #[cfg(windows)]
    if let Ok(local) = env::var("LOCALAPPDATA") {
        let fb = PathBuf::from(local).join("vtools");
        check_writable(&fb)?;
        return Ok(fb);
    }
    let tmp = env::temp_dir().join("vtools_ui");
    check_writable(&tmp)?;
    Ok(tmp)
}

/// Generate a readable sequential run name with a short random suffix (`runN-abcde`).
pub fn visible_run_name(root: &Path) -> String {
    let mut largest: u64 = 0;
    if let Ok(entries) = fs::read_dir(root) {
        for entry in entries.flatten() {
            if !entry.path().is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(rest) = name.strip_prefix("run") {
                if let Some((num_str, _)) = rest.split_once('-') {
                    if let Ok(n) = num_str.parse::<u64>() {
                        largest = largest.max(n);
                    }
                }
            }
        }
    }
    let bytes = *Uuid::new_v4().as_bytes();
    let suffix: String = bytes[..5]
        .iter()
        .map(|b| (b'a' + (b % 26)) as char)
        .collect();
    format!("run{}-{suffix}", largest + 1)
}
