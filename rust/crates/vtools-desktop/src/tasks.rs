use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, Result};
use chrono::Local;
use regex::Regex;
use serde::Serialize;
use serde_json::Value;
use tokio::sync::Notify;
use tracing::{info, warn};
use uuid::Uuid;

use crate::catalog::{
    default_config_for_tool, default_entry_for_tool, find_variant, tool_modules, MODEL_SUFFIXES,
};
use crate::config::load_config;
use crate::env_discover::build_tool_environment_with_extra;
use crate::state::{visible_run_name, AppPaths, HistoryRecord};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Serialize)]
pub struct RunState {
    pub id: String,
    pub tool_id: String,
    pub status: String,
    pub started_at: String,
    pub exit_code: Option<i32>,
    pub result_dir: Option<String>,
    pub config: Option<String>,
    pub log_path: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TaskEvent {
    pub id: usize,
    pub kind: String,
    pub payload: Value,
}

#[derive(Debug, Clone)]
struct PlannedCommand {
    executable: PathBuf,
    args: Vec<String>,
    config: Option<String>,
    use_python_env: bool,
    display_prefix: &'static str,
    extra_pythonpaths: Vec<PathBuf>,
    preflight_notes: Vec<String>,
}

struct TaskInner {
    state: Option<RunState>,
    events: Vec<TaskEvent>,
    stopping: bool,
    child_pid: Option<u32>,
}

#[derive(Clone)]
pub struct TaskManager {
    paths: AppPaths,
    inner: Arc<Mutex<TaskInner>>,
    notify: Arc<Notify>,
}

fn is_active_status(status: &str) -> bool {
    matches!(status, "starting" | "running" | "stopping")
}

fn is_terminal_status(status: &str) -> bool {
    matches!(
        status,
        "succeeded" | "succeeded_with_issues" | "failed" | "stopped"
    )
}

fn has_model_suffix(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    MODEL_SUFFIXES.iter().any(|s| lower.ends_with(s))
}

fn val_to_string(v: &Value) -> Option<String> {
    match v {
        Value::Null => None,
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        }
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn validate_option(raw: Option<String>, options: &[&str], label: &str) -> Result<String> {
    let val = raw.unwrap_or_else(|| options[0].to_string());
    if !options.iter().any(|o| *o == val) {
        return Err(anyhow!("{label} 无效：{val}"));
    }
    Ok(val)
}

fn check_writable_output(paths: &AppPaths, resolved: &Path, label: &str) -> Result<()> {
    if paths.is_packaged
        && (resolved == paths.root_dir || resolved.starts_with(&paths.root_dir))
    {
        return Err(anyhow!("{label}不能放在安装目录，请选择用户可写目录"));
    }
    Ok(())
}

fn format_command_display(exe: &Path, args: &[String], prefix: &str) -> String {
    let quote = |s: &str| {
        if s.is_empty() || s.chars().any(|c| c.is_whitespace() || c == '"') {
            format!("\"{}\"", s.replace('"', "\\\""))
        } else {
            s.to_string()
        }
    };
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote(&exe.to_string_lossy()));
    for a in args {
        parts.push(quote(a));
    }
    if prefix.is_empty() {
        format!("$ {}", parts.join(" "))
    } else {
        format!("{prefix}$ {}", parts.join(" "))
    }
}

fn resolve_config_relative(config_path: &Path, config_data: &Value, raw: &str) -> PathBuf {
    let p = PathBuf::from(raw.trim());
    if p.is_absolute() {
        return crate::state::clean_path(&p);
    }
    let cfg_dir = config_path.parent().unwrap_or_else(|| Path::new("."));
    let project_root = config_data
        .get("project")
        .and_then(|v| v.get("root"))
        .and_then(|v| v.as_str())
        .map(|r| {
            let rp = PathBuf::from(r);
            if rp.is_absolute() {
                rp
            } else {
                cfg_dir.join(rp)
            }
        })
        .unwrap_or_else(|| cfg_dir.to_path_buf());
    crate::state::clean_path(&project_root.join(p))
}

impl TaskManager {
    pub fn new(paths: AppPaths) -> Self {
        Self {
            paths,
            inner: Arc::new(Mutex::new(TaskInner {
                state: None,
                events: Vec::new(),
                stopping: false,
                child_pid: None,
            })),
            notify: Arc::new(Notify::new()),
        }
    }

    pub fn state(&self) -> Option<RunState> {
        self.inner.lock().ok().and_then(|g| g.state.clone())
    }

    pub fn is_running(&self) -> bool {
        self.state()
            .map(|s| is_active_status(&s.status))
            .unwrap_or(false)
    }

    fn emit(&self, kind: &str, payload: Value) {
        if let Ok(mut g) = self.inner.lock() {
            let id = g.events.len();
            g.events.push(TaskEvent {
                id,
                kind: kind.to_string(),
                payload,
            });
        }
        self.notify.notify_waiters();
    }

    pub async fn events_after(
        &self,
        cursor: usize,
        run_id: Option<&str>,
        timeout: Duration,
    ) -> Result<(Vec<TaskEvent>, bool)> {
        let check = || -> Result<Option<(Vec<TaskEvent>, bool)>> {
            let g = self.inner.lock().map_err(|_| anyhow!("任务锁异常"))?;
            if let Some(expected_id) = run_id {
                if !expected_id.is_empty()
                    && g.state.as_ref().map(|s| s.id.as_str()) != Some(expected_id)
                {
                    return Err(anyhow!("任务不存在"));
                }
            }
            let active = g
                .state
                .as_ref()
                .map(|s| is_active_status(&s.status))
                .unwrap_or(false);
            let done = g
                .state
                .as_ref()
                .map(|s| is_terminal_status(&s.status))
                .unwrap_or(true);
            if g.events.len() > cursor || !active {
                let slice = if cursor < g.events.len() {
                    g.events[cursor..].to_vec()
                } else {
                    Vec::new()
                };
                return Ok(Some((slice, done)));
            }
            Ok(None)
        };

        // Register notified future BEFORE checking state to avoid missed wakeups.
        let notified = self.notify.notified();
        if let Some(ready) = check()? {
            return Ok(ready);
        }
        let _ = tokio::time::timeout(timeout, notified).await;

        let g = self.inner.lock().map_err(|_| anyhow!("任务锁异常"))?;
        if let Some(expected_id) = run_id {
            if !expected_id.is_empty()
                && g.state.as_ref().map(|s| s.id.as_str()) != Some(expected_id)
            {
                return Err(anyhow!("任务不存在"));
            }
        }
        let done = g
            .state
            .as_ref()
            .map(|s| is_terminal_status(&s.status))
            .unwrap_or(true);
        let slice = if cursor < g.events.len() {
            g.events[cursor..].to_vec()
        } else {
            Vec::new()
        };
        Ok((slice, done))
    }

    pub fn start(&self, request: &Value) -> Result<RunState> {
        let planned = self.build_command(request)?;
        let tool_id = request
            .get("tool_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("未知工具"))?
            .to_string();

        let run_id = Uuid::new_v4().simple().to_string();
        let started_at = Local::now().format("%Y-%m-%dT%H:%M:%S").to_string();

        let initial = {
            let mut g = self.inner.lock().map_err(|_| anyhow!("任务锁异常"))?;
            if g.state
                .as_ref()
                .map(|s| is_active_status(&s.status))
                .unwrap_or(false)
            {
                return Err(anyhow!("已有任务正在运行"));
            }
            let st = RunState {
                id: run_id.clone(),
                tool_id: tool_id.clone(),
                status: "starting".to_string(),
                started_at,
                exit_code: None,
                result_dir: None,
                config: planned.config.clone(),
                log_path: None,
            };
            g.state = Some(st.clone());
            g.events.clear();
            g.stopping = false;
            g.child_pid = None;
            g.events.push(TaskEvent {
                id: 0,
                kind: "state".to_string(),
                payload: serde_json::to_value(&st).unwrap_or(Value::Null),
            });
            st
        };
        self.notify.notify_waiters();

        info!(
            run_id = %run_id,
            tool_id = %tool_id,
            native_rust = !planned.use_python_env,
            exe = %planned.executable.display(),
            "starting task"
        );

        let manager = self.clone();
        std::thread::spawn(move || {
            manager.run_worker(run_id, planned);
        });

        Ok(initial)
    }

    pub fn stop(&self) {
        let pid_opt = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            let is_active = g
                .state
                .as_ref()
                .map(|s| is_active_status(&s.status))
                .unwrap_or(false);
            if !is_active {
                return;
            }
            g.stopping = true;
            let snapshot = {
                let st = g.state.as_mut().unwrap();
                st.status = "stopping".to_string();
                serde_json::to_value(&*st).unwrap_or(Value::Null)
            };
            let id = g.events.len();
            g.events.push(TaskEvent {
                id,
                kind: "state".to_string(),
                payload: snapshot,
            });
            g.child_pid
        };
        self.notify.notify_waiters();
        if let Some(pid) = pid_opt {
            terminate_pid(pid);
        }
    }

    fn build_command(&self, request: &Value) -> Result<PlannedCommand> {
        let tool_id = request
            .get("tool_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("未知工具"))?;
        let values = match request.get("values") {
            None | Some(Value::Null) => serde_json::Map::new(),
            Some(Value::Object(m)) => m.clone(),
            _ => return Err(anyhow!("参数必须是对象")),
        };
        let settings = self.paths.read_settings();
        let self_exe = env::current_exe().map_err(|e| anyhow!("无法定位当前程序：{e}"))?;

        // 1. Native Rust accelerated path: dataset_quality
        if tool_id == "dataset_quality" {
            let raw_data = values
                .get("data")
                .and_then(val_to_string)
                .ok_or_else(|| anyhow!("请填写数据集 YAML"))?;
            let data_path = self.paths.project_path(&raw_data);
            let mut args = vec![
                "--run-core".to_string(),
                "dataset-check".to_string(),
                "--data".to_string(),
                data_path.to_string_lossy().to_string(),
            ];
            if let Some(raw_out) = values.get("output_root").and_then(val_to_string) {
                let out_path = self.paths.project_path(&raw_out);
                check_writable_output(&self.paths, &out_path, "报告输出目录")?;
                args.push("--output-root".to_string());
                args.push(out_path.to_string_lossy().to_string());
            } else {
                let default_out = if self.paths.is_packaged {
                    self.paths
                        .results_root_path(&settings.results_root)
                        .join("dataset_quality")
                } else {
                    self.paths.root_dir.join("runs").join("dataset_quality")
                };
                fs::create_dir_all(&default_out)?;
                args.push("--output-root".to_string());
                args.push(default_out.to_string_lossy().to_string());
            }
            if let Some(sc_val) = values.get("sample_count").and_then(val_to_string) {
                let n: i64 = sc_val
                    .parse()
                    .map_err(|_| anyhow!("每个划分抽样图数量必须是整数"))?;
                if n < 0 {
                    return Err(anyhow!("每个划分抽样图数量不能为负数"));
                }
                args.push("--sample-count".to_string());
                args.push(n.to_string());
            }
            if let Some(nd_val) = values.get("near_dup_hamming").and_then(val_to_string) {
                let n: i64 = nd_val
                    .parse()
                    .map_err(|_| anyhow!("感知相似帧汉明距离阈值必须是整数"))?;
                if n < 0 {
                    return Err(anyhow!("感知相似帧汉明距离阈值不能为负数"));
                }
                args.push("--near-dup-hamming".to_string());
                args.push(n.to_string());
            }
            if let Some(ms_val) = values.get("min_sharpness").and_then(val_to_string) {
                let f: f64 = ms_val
                    .parse()
                    .map_err(|_| anyhow!("模糊检测清晰度阈值必须是数字"))?;
                if f < 0.0 {
                    return Err(anyhow!("模糊检测清晰度阈值不能为负数"));
                }
                args.push("--min-sharpness".to_string());
                args.push(f.to_string());
            }
            return Ok(PlannedCommand {
                executable: self_exe,
                args,
                config: None,
                use_python_env: false,
                display_prefix: "[Rust 内置引擎] ",
                extra_pythonpaths: Vec::new(),
                preflight_notes: Vec::new(),
            });
        }

        // 2. Variant tools (`data`, `transform`, and `workspace_guard`)
        if matches!(tool_id, "data" | "transform" | "workspace_guard") {
            let variant_id = request
                .get("variant")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let variant =
                find_variant(tool_id, variant_id).ok_or_else(|| anyhow!("请选择有效的工具类型"))?;

            let has_ffmpeg = tool_id == "data"
                && variant_id == "video"
                && vtools_core::video_extract::find_ffmpeg().is_some();
            let is_native_rust = (tool_id == "data" && matches!(variant_id, "resize" | "filename"))
                || has_ffmpeg
                || (tool_id == "workspace_guard" && matches!(variant_id, "clean" | "pt_inspect"));
            let mut args: Vec<String> = if is_native_rust {
                vec!["--run-core".to_string(), variant.cli_tool.to_string()]
            } else {
                vec![
                    self.paths
                        .root_dir
                        .join("python")
                        .join("cli.py")
                        .to_string_lossy()
                        .to_string(),
                    variant.cli_tool.to_string(),
                ]
            };

            for field in variant.fields {
                let raw = values.get(field.key);
                if field.kind == "bool" {
                    let b = raw.and_then(|v| v.as_bool());
                    if field.key == "normalize" {
                        if b == Some(false) {
                            args.push("--no-norm".to_string());
                        }
                    } else if field.key == "optimize_dfl" {
                        if b == Some(false) {
                            args.push("--no-optimize-dfl".to_string());
                        }
                    } else if field.key == "apply" && tool_id == "data" {
                        if b == Some(true) {
                            args.push("--apply".to_string());
                            args.push("--yes".to_string());
                        } else {
                            args.push("--dry-run".to_string());
                        }
                    } else if matches!(
                        field.key,
                        "clean_temps" | "clean_run_venvs" | "clean_redundant_zips" | "hardlink_weights"
                    ) {
                        if let Some(flag_val) = b {
                            args.push(field.flag.to_string());
                            args.push(if flag_val { "true" } else { "false" }.to_string());
                        }
                    } else if b == Some(true) {
                        args.push(field.flag.to_string());
                    }
                    continue;
                }
                let text = raw.and_then(val_to_string);
                if field.required && text.is_none() {
                    return Err(anyhow!("请填写{}", field.label));
                }
                let Some(mut val_str) = text else {
                    continue;
                };
                if let Some(opts_raw) = field.kind.strip_prefix("select:") {
                    let opts: Vec<&str> = opts_raw.split('|').collect();
                    val_str = validate_option(Some(val_str), &opts, field.label)?;
                } else if matches!(field.kind, "file" | "dir" | "file_or_dir" | "save_file") {
                    let resolved = self.paths.project_path(&val_str);
                    if variant_id == "kmodel" && matches!(field.key, "onnx" | "kmodel") {
                        check_writable_output(&self.paths, &resolved, field.label)?;
                    }
                    if matches!(field.key, "output" | "plan" | "output_root") {
                        check_writable_output(&self.paths, &resolved, field.label)?;
                    }
                    val_str = resolved.to_string_lossy().to_string();
                }
                args.push(field.flag.to_string());
                args.push(val_str);
            }

            if variant_id == "filename" {
                let rec = values
                    .get("recursive")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                args.push(if rec { "--recursive" } else { "--no-recursive" }.to_string());
            }
            if variant_id == "video" {
                args.push("--naming".to_string());
                args.push("auto".to_string());
            }

            if is_native_rust {
                return Ok(PlannedCommand {
                    executable: self_exe,
                    args,
                    config: None,
                    use_python_env: false,
                    display_prefix: "[Rust 内置引擎] ",
                    extra_pythonpaths: Vec::new(),
                    preflight_notes: Vec::new(),
                });
            }

            if self.paths.is_packaged
                && matches!(variant_id, "kmodel" | "k230_studio")
                && !args.iter().any(|a| a == "--output-dir")
            {
                let parent = self
                    .paths
                    .results_root_path(&settings.results_root)
                    .join("transform")
                    .join(variant_id);
                let run_out = parent.join(visible_run_name(&parent));
                fs::create_dir_all(&run_out)?;
                args.push("--output-dir".to_string());
                args.push(run_out.to_string_lossy().to_string());
            }

            let py = self.resolve_external_python(request, &settings.python_executable)?;
            self.verify_script_exists(&args[0])?;

            let mut extra_pythonpaths = Vec::new();
            let mut preflight_notes = Vec::new();
            if tool_id == "transform" && matches!(variant_id, "kmodel" | "k230_studio") {
                let weight_raw = values
                    .get("pt")
                    .or_else(|| values.get("input"))
                    .and_then(val_to_string);
                if let Some(wr) = weight_raw {
                    let wp = self.paths.project_path(&wr);
                    if matches!(
                        wp.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                        Some("pt" | "pth")
                    ) {
                        let (ep, pn) = self.preflight_weight_and_packages(&py, &wp, &[])?;
                        extra_pythonpaths.extend(ep);
                        preflight_notes.extend(pn);
                    }
                }
                if variant_id == "kmodel" {
                    let (_, pn) = self.preflight_required_packages(&py, &["nncase"], &extra_pythonpaths)?;
                    preflight_notes.extend(pn);
                }
            }

            return Ok(PlannedCommand {
                executable: py,
                args,
                config: None,
                use_python_env: true,
                display_prefix: "",
                extra_pythonpaths,
                preflight_notes,
            });
        }

        // 3. Environment check
        if tool_id == "environment" {
            let cli_script = self
                .paths
                .root_dir
                .join("python")
                .join("cli.py")
                .to_string_lossy()
                .to_string();
            self.verify_script_exists(&cli_script)?;
            let mut args = vec![cli_script, "env-check".to_string()];
            if let Some(src) = values.get("source").and_then(val_to_string) {
                args.push("--source".to_string());
                args.push(self.paths.project_path(&src).to_string_lossy().to_string());
            }
            let dev = validate_option(
                values.get("device").and_then(val_to_string),
                &["auto", "cpu", "cuda:0"],
                "设备",
            )?;
            let size = values
                .get("size")
                .and_then(val_to_string)
                .unwrap_or_else(|| "64".to_string());
            args.extend(["--device".to_string(), dev, "--input-size".to_string(), size]);
            for (k, flag) in [("weights", "--weights"), ("yaml", "--yaml")] {
                if let Some(v) = values.get(k).and_then(val_to_string) {
                    args.push(flag.to_string());
                    args.push(self.paths.project_path(&v).to_string_lossy().to_string());
                }
            }
            if values.get("export").and_then(|v| v.as_bool()) == Some(true) {
                args.push("--check-export".to_string());
            }
            if values.get("skip_model").and_then(|v| v.as_bool()) == Some(true) {
                args.push("--skip-model".to_string());
            }
            let py = self.resolve_external_python(request, &settings.python_executable)?;
            return Ok(PlannedCommand {
                executable: py,
                args,
                config: None,
                use_python_env: true,
                display_prefix: "",
                extra_pythonpaths: Vec::new(),
                preflight_notes: Vec::new(),
            });
        }

        // 4. Model tools (`diagnostics`, `visualization`, `benchmark`)
        let default_cfg =
            default_config_for_tool(tool_id).ok_or_else(|| anyhow!("未知工具：{tool_id}"))?;
        let raw_cfg = request
            .get("config_path")
            .and_then(val_to_string)
            .unwrap_or_else(|| default_cfg.to_string());
        let cfg_path = self.paths.project_path(&raw_cfg);
        if !cfg_path.is_file() {
            return Err(anyhow!("配置文件不存在：{}", cfg_path.display()));
        }
        let loaded = load_config(
            &cfg_path,
            &self.paths.root_dir,
            &self.paths.state_dir,
            self.paths.is_packaged,
        )?;
        let effective_cfg_path = PathBuf::from(&loaded.path);
        let config_data = &loaded.data;

        let edits_map = match request.get("module_edits") {
            None | Some(Value::Null) => serde_json::Map::new(),
            Some(Value::Object(m)) => m.clone(),
            _ => return Err(anyhow!("模块修改必须是对象")),
        };

        let mut available: HashSet<String> = tool_modules(tool_id)
            .iter()
            .map(|(id, _)| (*id).to_string())
            .collect();
        if let Some(mods) = config_data.get("modules").and_then(|v| v.as_object()) {
            for k in mods.keys() {
                available.insert(k.clone());
            }
        }

        // Check if `diagnostics` can run natively in Rust `vtools-core diagnose-eval`
        if tool_id == "diagnostics" {
            let mut effective_mods: BTreeMap<String, bool> = BTreeMap::new();
            if let Some(mods) = config_data.get("modules").and_then(|v| v.as_object()) {
                for (k, v) in mods {
                    if let Some(b) = v.as_bool() {
                        effective_mods.insert(k.clone(), b);
                    }
                }
            }
            for (k, v) in &edits_map {
                let b = v
                    .as_bool()
                    .ok_or_else(|| anyhow!("无效模块：{k}"))?;
                if !available.contains(k) {
                    return Err(anyhow!("无效模块：{k}"));
                }
                effective_mods.insert(k.clone(), b);
            }

            let needs_visual_output = effective_mods.get("output.images").copied().unwrap_or(false)
                || effective_mods.get("output.html").copied().unwrap_or(false);
            let resource_opt = values.get("resource").and_then(val_to_string);
            let is_pred_only = if let Some(ref res) = resource_opt {
                !has_model_suffix(res)
            } else {
                config_data
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().eq_ignore_ascii_case("predictions_file"))
                    .unwrap_or(false)
            };

            let ds_obj = config_data.get("dataset").and_then(|v| v.as_object());
            let gt_raw = values
                .get("data")
                .and_then(val_to_string)
                .or_else(|| {
                    ds_obj.and_then(|d| {
                        d.get("data")
                            .or_else(|| d.get("yaml"))
                            .or_else(|| d.get("gt"))
                            .and_then(val_to_string)
                    })
                });
            let gt_format = ds_obj
                .and_then(|d| d.get("gt_format"))
                .and_then(val_to_string)
                .unwrap_or_else(|| "auto".to_string());
            let is_ndjson = gt_format.eq_ignore_ascii_case("ndjson")
                || gt_raw
                    .as_deref()
                    .map(|s| s.to_ascii_lowercase().ends_with(".ndjson"))
                    .unwrap_or(false);

            let pred_obj = config_data
                .get("predictions_file")
                .and_then(|v| v.as_object());
            let pred_raw = resource_opt.clone().or_else(|| {
                pred_obj
                    .and_then(|p| p.get("predictions"))
                    .and_then(val_to_string)
            });
            let pred_format = pred_obj
                .and_then(|p| p.get("pred_format"))
                .and_then(val_to_string)
                .unwrap_or_else(|| "auto".to_string());

            if is_pred_only && !needs_visual_output && !is_ndjson {
                if let (Some(gt_s), Some(pred_s)) = (gt_raw, pred_raw) {
                    let gt_path = if values.get("data").and_then(val_to_string).is_some() {
                        self.paths.project_path(&gt_s)
                    } else {
                        resolve_config_relative(&effective_cfg_path, config_data, &gt_s)
                    };
                    let pred_path = if resource_opt.is_some() {
                        self.paths.project_path(&pred_s)
                    } else {
                        resolve_config_relative(&effective_cfg_path, config_data, &pred_s)
                    };
                    let split = ds_obj
                        .and_then(|d| d.get("split"))
                        .and_then(val_to_string)
                        .unwrap_or_else(|| "val".to_string());

                    let run_parent = if self.paths.is_packaged {
                        self.paths
                            .results_root_path(&settings.results_root)
                            .join("diagnostics")
                    } else if let Some(run_root) = config_data
                        .get("run")
                        .and_then(|v| v.get("root"))
                        .and_then(val_to_string)
                    {
                        resolve_config_relative(&effective_cfg_path, config_data, &run_root)
                    } else {
                        self.paths.root_dir.join("runs").join("diagnostics")
                    };
                    fs::create_dir_all(&run_parent)?;
                    let out_dir = run_parent.join(visible_run_name(&run_parent));

                    let args = vec![
                        "--run-core".to_string(),
                        "diagnose-eval".to_string(),
                        "--gt".to_string(),
                        gt_path.to_string_lossy().to_string(),
                        "--pred".to_string(),
                        pred_path.to_string_lossy().to_string(),
                        "--output".to_string(),
                        out_dir.to_string_lossy().to_string(),
                        "--gt-format".to_string(),
                        gt_format,
                        "--pred-format".to_string(),
                        pred_format,
                        "--split".to_string(),
                        split,
                        "--config".to_string(),
                        effective_cfg_path.to_string_lossy().to_string(),
                    ];
                    return Ok(PlannedCommand {
                        executable: self_exe,
                        args,
                        config: Some(loaded.path),
                        use_python_env: false,
                        display_prefix: "[Rust 内置引擎] ",
                        extra_pythonpaths: Vec::new(),
                        preflight_notes: Vec::new(),
                    });
                }
            }
        }

        // External Python execution for ML tools
        let backend = if tool_id == "benchmark" {
            validate_option(
                values.get("backend").and_then(val_to_string),
                &["pytorch", "tensorrt", "consistency", "all", "checkpoint"],
                "测速类型",
            )?
        } else {
            String::new()
        };

        let cli_script = self
            .paths
            .root_dir
            .join("python")
            .join("cli.py")
            .to_string_lossy()
            .to_string();
        let cli_subcommand = if backend == "all" {
            "benchmark-all"
        } else if !backend.is_empty() {
            backend.as_str()
        } else {
            default_entry_for_tool(tool_id).unwrap_or(tool_id)
        };
        let mut args: Vec<String> = vec![
            cli_script,
            cli_subcommand.to_string(),
            "--config".to_string(),
            loaded.path.clone(),
        ];

        if let Some(res) = values.get("resource").and_then(val_to_string) {
            let res_path = self.paths.project_path(&res).to_string_lossy().to_string();
            let flag = if tool_id == "diagnostics" {
                if has_model_suffix(&res_path) {
                    "--weights"
                } else {
                    "--predictions"
                }
            } else if tool_id == "visualization"
                || matches!(backend.as_str(), "pytorch" | "tensorrt" | "consistency")
            {
                "--weights"
            } else {
                "--model"
            };
            args.push(flag.to_string());
            args.push(res_path);
        }

        if tool_id == "diagnostics" {
            if let Some(d) = values.get("data").and_then(val_to_string) {
                args.push("--data".to_string());
                args.push(self.paths.project_path(&d).to_string_lossy().to_string());
            }
        }
        if tool_id == "visualization" || (tool_id == "benchmark" && backend != "checkpoint") {
            if let Some(s) = values.get("source").and_then(val_to_string) {
                args.push("--source".to_string());
                args.push(self.paths.project_path(&s).to_string_lossy().to_string());
            }
        }
        if backend != "checkpoint" {
            if let Some(dev) = values.get("device").and_then(val_to_string) {
                if dev != "auto" {
                    let valid = validate_option(Some(dev), &["auto", "cpu", "cuda:0"], "设备")?;
                    args.push("--device".to_string());
                    args.push(valid);
                }
            }
        }

        for (mod_id, val) in &edits_map {
            let Some(enabled) = val.as_bool() else {
                return Err(anyhow!("无效模块：{mod_id}"));
            };
            if !available.contains(mod_id) {
                return Err(anyhow!("无效模块：{mod_id}"));
            }
            if backend == "checkpoint" {
                return Err(anyhow!("该测速类型请在 YAML 中设置模块"));
            }
            args.push(if enabled { "--enable" } else { "--disable" }.to_string());
            args.push(mod_id.clone());
        }

        if self.paths.is_packaged && backend != "checkpoint" {
            let tool_root = self
                .paths
                .results_root_path(&settings.results_root)
                .join(tool_id);
            fs::create_dir_all(&tool_root)?;
            args.push("--run-dir".to_string());
            args.push(
                tool_root
                    .join(visible_run_name(&tool_root))
                    .to_string_lossy()
                    .to_string(),
            );
        }

        let py = self.resolve_external_python(request, &settings.python_executable)?;
        self.verify_script_exists(&args[0])?;

        // 0.5s preflight: inspect `.pt`/`.pth` custom modules & required optional backends
        let mut extra_pythonpaths = Vec::new();
        let mut preflight_notes = Vec::new();
        let mut required_pkgs: Vec<&str> = Vec::new();
        if tool_id == "benchmark"
            && (backend == "tensorrt"
                || edits_map.get("speed.tensorrt_call").and_then(|v| v.as_bool()) == Some(true))
        {
            required_pkgs.push("tensorrt");
        }
        if let Some(res) = values.get("resource").and_then(val_to_string) {
            let wp = self.paths.project_path(&res);
            let ext = wp
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase());
            if matches!(ext.as_deref(), Some("pt" | "pth")) && wp.is_file() {
                let (ep, pn) = self.preflight_weight_and_packages(&py, &wp, &required_pkgs)?;
                extra_pythonpaths.extend(ep);
                preflight_notes.extend(pn);
            } else if !required_pkgs.is_empty() {
                let (_, pn) = self.preflight_required_packages(&py, &required_pkgs, &extra_pythonpaths)?;
                preflight_notes.extend(pn);
            }
        } else if !required_pkgs.is_empty() {
            let (_, pn) = self.preflight_required_packages(&py, &required_pkgs, &extra_pythonpaths)?;
            preflight_notes.extend(pn);
        }

        Ok(PlannedCommand {
            executable: py,
            args,
            config: Some(loaded.path),
            use_python_env: true,
            display_prefix: "",
            extra_pythonpaths,
            preflight_notes,
        })
    }

    fn preflight_weight_and_packages(
        &self,
        py: &Path,
        weights: &Path,
        required_pkgs: &[&str],
    ) -> Result<(Vec<PathBuf>, Vec<String>)> {
        let mut extra_paths = Vec::new();
        let mut notes = Vec::new();
        let mut check_mods: Vec<String> = required_pkgs.iter().map(|s| (*s).to_string()).collect();

        if let Ok(report) =
            vtools_core::pt_inspect::inspect_pt_file(weights, &[self.paths.root_dir.clone()])
        {
            for (mod_name, dir_str) in &report.resolved_module_dirs {
                let dir_path = PathBuf::from(dir_str);
                if !extra_paths.contains(&dir_path) {
                    extra_paths.push(dir_path);
                }
                notes.push(format!(
                    "[预检] 检测到权重引用自定义模块 {mod_name}，已自动挂载：{dir_str}"
                ));
            }
            for missing_mod in &report.unresolved_modules {
                if !check_mods.contains(missing_mod) {
                    check_mods.push(missing_mod.clone());
                }
            }
        }

        if !check_mods.is_empty() {
            let refs: Vec<&str> = check_mods.iter().map(String::as_str).collect();
            let (_, more) = self.preflight_required_packages(py, &refs, &extra_paths)?;
            notes.extend(more);
        }
        Ok((extra_paths, notes))
    }

    fn preflight_required_packages(
        &self,
        py: &Path,
        modules: &[&str],
        extra_pythonpaths: &[PathBuf],
    ) -> Result<(Vec<PathBuf>, Vec<String>)> {
        if modules.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mods_json = serde_json::to_string(modules).unwrap_or_else(|_| "[]".to_string());
        let probe = format!(
            "import importlib.util, json; mods={mods_json}; print(json.dumps([m for m in mods if importlib.util.find_spec(m) is None]))"
        );
        let mut cmd = Command::new(py);
        cmd.args(["-c", &probe])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        cmd.env_clear();
        for (k, v) in build_tool_environment_with_extra(py, &self.paths.root_dir, extra_pythonpaths) {
            cmd.env(k, v);
        }
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        if let Ok(output) = cmd.output() {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                if let Ok(missing) = serde_json::from_str::<Vec<String>>(text.trim()) {
                    if !missing.is_empty() {
                        return Err(anyhow!(
                            "前置预检拦截：当前 Python 环境缺少必需模块 [{}]。请先安装依赖或挂载自定义模块目录（解释器：{}）",
                            missing.join(", "),
                            py.display()
                        ));
                    }
                }
            }
        }
        Ok((Vec::new(), Vec::new()))
    }

    fn resolve_external_python(&self, request: &Value, default_py: &str) -> Result<PathBuf> {
        let raw = request
            .get("python_executable")
            .and_then(val_to_string)
            .unwrap_or_else(|| default_py.to_string());
        if raw.trim().is_empty() {
            return Err(anyhow!(
                "此功能需要外部 Python 模型环境，请在右上角环境选择器或设置中选择已安装依赖的 Python 解释器"
            ));
        }
        let path = self.paths.python_executable_path(&raw);
        if !path.is_file() {
            return Err(anyhow!("Python 解释器不存在：{}", path.display()));
        }
        Ok(path)
    }

    fn verify_script_exists(&self, script: &str) -> Result<()> {
        if !Path::new(script).is_file() {
            return Err(anyhow!("入口文件不存在：{script}"));
        }
        Ok(())
    }

    fn run_worker(&self, run_id: String, planned: PlannedCommand) {
        let log_dir = self.paths.state_dir.join("logs");
        let log_file = log_dir.join(format!("{run_id}.log"));
        let cmd_display = format_command_display(
            &planned.executable,
            &planned.args,
            planned.display_prefix,
        );
        let mut header = String::new();
        for note in &planned.preflight_notes {
            header.push_str(note);
            header.push('\n');
        }
        header.push_str(&cmd_display);
        header.push('\n');
        self.emit("log", Value::String(header.clone()));

        let mut exit_code: i32 = 127;
        let run_result: Result<i32> = (|| {
            fs::create_dir_all(&log_dir)?;
            fs::write(&log_file, &header)?;

            let (mut reader, writer) = std::io::pipe()?;
            let writer_err = writer.try_clone()?;

            let mut cmd = Command::new(&planned.executable);
            cmd.args(&planned.args)
                .current_dir(&self.paths.root_dir)
                .stdin(Stdio::null())
                .stdout(Stdio::from(writer))
                .stderr(Stdio::from(writer_err));

            if planned.use_python_env {
                cmd.env_clear();
                for (k, v) in build_tool_environment_with_extra(
                    &planned.executable,
                    &self.paths.root_dir,
                    &planned.extra_pythonpaths,
                ) {
                    cmd.env(k, v);
                }
            }

            #[cfg(windows)]
            cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);

            let mut child: Child = cmd.spawn()?;
            drop(cmd);

            let pid = child.id();
            let should_stop = {
                let mut g = self.inner.lock().map_err(|_| anyhow!("任务锁异常"))?;
                g.child_pid = Some(pid);
                let stopping = g.stopping;
                if let Some(st) = g.state.as_mut() {
                    if st.id == run_id {
                        st.status = if stopping { "stopping" } else { "running" }.to_string();
                    }
                }
                stopping
            };
            if let Some(st) = self.state() {
                self.emit("state", serde_json::to_value(&st).unwrap_or(Value::Null));
            }
            if should_stop {
                terminate_pid(pid);
            }

            let mut log_handle = OpenOptions::new().append(true).open(&log_file)?;
            let mut buf = [0u8; 4096];
            let mut pending = Vec::<u8>::new();
            let mut line_buf = String::new();
            let capture_re = ResultCapture::new();

            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                pending.extend_from_slice(&buf[..n]);
                let text = drain_valid_utf8(&mut pending, false);
                if !text.is_empty() {
                    let _ = log_handle.write_all(text.as_bytes());
                    let _ = log_handle.flush();
                    self.emit("log", Value::String(text.clone()));
                    line_buf.push_str(&text);
                    line_buf = self.capture_result(&capture_re, &line_buf);
                }
            }
            let tail = drain_valid_utf8(&mut pending, true);
            if !tail.is_empty() {
                let _ = log_handle.write_all(tail.as_bytes());
                let _ = log_handle.flush();
                self.emit("log", Value::String(tail.clone()));
                line_buf.push_str(&tail);
            }
            line_buf.push('\n');
            let _ = self.capture_result(&capture_re, &line_buf);

            let status = child.wait()?;
            Ok(status.code().unwrap_or(1))
        })();

        match run_result {
            Ok(code) => exit_code = code,
            Err(err) => {
                warn!(run_id = %run_id, error = %err, "task execution failed");
                let err_line = format!("任务执行或日志写入失败：{err}\n");
                self.emit("log", Value::String(err_line.clone()));
                if let Ok(mut f) = OpenOptions::new().append(true).open(&log_file) {
                    let _ = f.write_all(err_line.as_bytes());
                }
            }
        }

        let final_state = {
            let Ok(mut g) = self.inner.lock() else {
                return;
            };
            g.child_pid = None;
            let stopped = g.stopping;
            let Some(st) = g.state.as_mut() else {
                return;
            };
            if st.id != run_id {
                return;
            }
            st.exit_code = Some(exit_code);
            let status_str = if stopped {
                "stopped"
            } else if exit_code == 0 {
                "succeeded"
            } else if exit_code == 1 && completed_with_issues(&st.tool_id, &log_file) {
                "succeeded_with_issues"
            } else {
                "failed"
            };
            st.status = status_str.to_string();
            st.log_path = if log_file.is_file() {
                Some(log_file.to_string_lossy().to_string())
            } else {
                None
            };
            st.clone()
        };

        let status_label = match final_state.status.as_str() {
            "succeeded" => "成功",
            "failed" => "失败",
            "stopped" => "已停止",
            "succeeded_with_issues" => {
                if final_state.tool_id == "benchmark" {
                    "完成（有差异）"
                } else {
                    "检查完成（有问题）"
                }
            }
            other => other,
        };

        let record = HistoryRecord {
            id: run_id.clone(),
            time: Local::now().format("%Y-%m-%d %H:%M").to_string(),
            task: final_state.tool_id.clone(),
            status: status_label.to_string(),
            config: final_state
                .config
                .clone()
                .unwrap_or_else(|| "默认配置".to_string()),
            exit_code: Some(exit_code),
            result_dir: final_state.result_dir.clone(),
            log_path: final_state.log_path.clone(),
        };
        if let Err(err) = self.paths.add_history(record) {
            self.emit("log", Value::String(format!("任务记录写入失败：{err}\n")));
        }

        info!(
            run_id = %run_id,
            status = %final_state.status,
            exit_code = exit_code,
            result_dir = ?final_state.result_dir,
            "task completed"
        );
        self.emit(
            "state",
            serde_json::to_value(&final_state).unwrap_or(Value::Null),
        );
    }

    fn capture_result(&self, re: &ResultCapture, buffer: &str) -> String {
        let mut remainder = String::new();
        let mut lines: Vec<&str> = buffer.split_inclusive(&['\n', '\r'][..]).collect();
        if let Some(last) = lines.last() {
            if !last.ends_with('\n') && !last.ends_with('\r') {
                remainder = lines.pop().unwrap().to_string();
            }
        }
        for line in lines {
            let msg = line.trim();
            if let Some(raw_path) = re.extract(msg) {
                let candidate = self.paths.project_path(&raw_path);
                if !candidate.exists() {
                    continue;
                }
                let dir = if candidate.is_file() {
                    candidate.parent().unwrap_or(&candidate).to_path_buf()
                } else {
                    candidate
                };
                if let Ok(mut g) = self.inner.lock() {
                    if let Some(st) = g.state.as_mut() {
                        st.result_dir = Some(dir.to_string_lossy().to_string());
                    }
                }
            }
        }
        if remainder.len() > 8192 {
            let mut start = remainder.len() - 8192;
            while !remainder.is_char_boundary(start) && start < remainder.len() {
                start += 1;
            }
            remainder[start..].to_string()
        } else {
            remainder
        }
    }
}

struct ResultCapture {
    primary: Regex,
    arrow: Regex,
}

impl ResultCapture {
    fn new() -> Self {
        Self {
            primary: Regex::new(
                r"(?:本次运行目录|运行目录|结果目录|输出目录|报告目录|可视化报告已保存|汇总结果已保存|模块列表已保存|完整改名清单已保存|权重检查完成；结果已保存|结果已保存|生成|导出|简化)\s*[:：]\s*(.+?)\s*$",
            )
            .expect("valid regex"),
            arrow: Regex::new(r"完成\s*[:：].*?->\s*(.+?)(?:[，,（(].*)?$").expect("valid regex"),
        }
    }

    fn extract(&self, message: &str) -> Option<String> {
        let cap = self
            .primary
            .captures(message)
            .or_else(|| self.arrow.captures(message))?;
        let raw = cap.get(1)?.as_str().trim().trim_matches('"');
        if raw.is_empty() {
            None
        } else {
            Some(raw.to_string())
        }
    }
}

fn completed_with_issues(tool_id: &str, log_file: &Path) -> bool {
    let Ok(text) = fs::read_to_string(log_file) else {
        return false;
    };
    if tool_id == "dataset_quality" {
        return text.contains("状态：issues_found")
            || text.to_ascii_lowercase().contains("issues found");
    }
    if tool_id != "benchmark" {
        return false;
    }
    if text.contains("Traceback (most recent call last)")
        || text.contains("阶段失败")
        || text.contains("错误：")
    {
        return false;
    }
    if text.contains("一致性总状态：error") {
        return false;
    }
    ["failed", "warning", "inconclusive", "issues_found"]
        .iter()
        .any(|s| text.contains(&format!("一致性总状态：{s}")))
}

fn drain_valid_utf8(pending: &mut Vec<u8>, flush: bool) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(unsafe { std::str::from_utf8_unchecked(&pending[..valid]) });
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    pending.drain(..valid + err_len);
                } else {
                    // Incomplete trailing multibyte UTF-8 sequence
                    if flush {
                        out.push('\u{FFFD}');
                        pending.clear();
                    } else {
                        pending.drain(..valid);
                    }
                    break;
                }
            }
        }
    }
    out
}

fn terminate_pid(pid: u32) {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("taskkill");
        cmd.args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW);
        let _ = cmd.status();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_utf8_handles_split_chinese_chars() {
        let full = "诊断完成：测试日志\n";
        let bytes = full.as_bytes();
        let mut pending = Vec::new();
        let mut out = String::new();
        // Feed 2 bytes at a time, splitting every 3-byte Chinese character
        for chunk in bytes.chunks(2) {
            pending.extend_from_slice(chunk);
            out.push_str(&drain_valid_utf8(&mut pending, false));
        }
        out.push_str(&drain_valid_utf8(&mut pending, true));
        assert_eq!(out, full);
    }

    #[test]
    fn result_capture_extracts_paths() {
        let rc = ResultCapture::new();
        assert_eq!(
            rc.extract("本次运行目录：D:\\runs\\run1").as_deref(),
            Some("D:\\runs\\run1")
        );
        assert_eq!(
            rc.extract("共处理 60 张图片，输出目录：D:\\out\\resized").as_deref(),
            Some("D:\\out\\resized")
        );
        assert_eq!(
            rc.extract("完成：a.jpg -> D:\\out\\a.jpg（640x360）").as_deref(),
            Some("D:\\out\\a.jpg")
        );
    }
}
