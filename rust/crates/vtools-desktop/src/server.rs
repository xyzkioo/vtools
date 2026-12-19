use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, Result};
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rust_embed::RustEmbed;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tracing::{info, warn};
use uuid::Uuid;

use crate::catalog::public_catalog;
use crate::config::{flatten_config, load_config, parse_yaml, patch_config, save_config};
use crate::env_discover::discover_environments;
use crate::results::{
    classify_suffix, file_suffix_lower, list_results, open_local, preview_text, result_file,
};
use crate::state::{AppPaths, APP_VERSION};
use crate::tasks::TaskManager;
use crate::updater::UpdateManager;

#[derive(RustEmbed)]
#[folder = "../../../vtools_ui/webapp/frontend/dist"]
struct FrontendAssets;

#[derive(Clone)]
pub struct AppState {
    pub paths: AppPaths,
    pub token: String,
    pub desktop_mode: bool,
    pub tasks: TaskManager,
    pub updater: UpdateManager,
    pub results_root: Arc<Mutex<PathBuf>>,
}

impl AppState {
    pub fn new(paths: AppPaths, desktop_mode: bool) -> Self {
        let initial_root = paths.results_root_path(&paths.read_settings().results_root);
        if paths.is_packaged {
            let _ = std::fs::create_dir_all(&initial_root);
        }
        // 64 hex chars (256-bit random session token)
        let token = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        let tasks = TaskManager::new(paths.clone());
        Self {
            paths,
            token,
            desktop_mode,
            tasks,
            updater: UpdateManager::default(),
            results_root: Arc::new(Mutex::new(initial_root)),
        }
    }

    fn current_results_root(&self) -> PathBuf {
        self.results_root
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| self.paths.default_results_root())
    }

    fn set_results_root(&self, root: PathBuf) {
        if let Ok(mut g) = self.results_root.lock() {
            *g = root;
        }
    }
}

pub struct RunningServer {
    pub addr: SocketAddr,
    pub token: String,
    pub state: AppState,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

impl RunningServer {
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}/?token={}", self.addr.port(), self.token)
    }

    pub fn origin(&self) -> String {
        format!("http://127.0.0.1:{}", self.addr.port())
    }

    pub fn shutdown(&mut self) {
        self.state.tasks.stop();
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

pub async fn start_server(paths: AppPaths, desktop_mode: bool) -> Result<RunningServer> {
    let state = AppState::new(paths, desktop_mode);
    let token = state.token.clone();

    let app = Router::new()
        // GET API
        .route("/api/bootstrap", get(api_bootstrap))
        .route("/api/update/check", get(api_update_check))
        .route("/api/update/progress", get(api_update_progress))
        .route("/api/environments", get(api_environments))
        .route("/api/config", get(api_config_get))
        .route("/api/history", get(api_history))
        .route("/api/runs/log", get(api_runs_log))
        .route("/api/runs/current", get(api_runs_current))
        .route("/api/runs/events", get(api_runs_events))
        .route("/api/results", get(api_results))
        .route("/api/results/preview", get(api_results_preview))
        // POST API
        .route("/api/settings", post(api_settings_save))
        .route("/api/history/clear", post(api_history_clear))
        .route("/api/config/parse", post(api_config_parse))
        .route("/api/config/patch", post(api_config_patch))
        .route("/api/config/save", post(api_config_save))
        .route("/api/update/install", post(api_update_install))
        .route("/api/runs", post(api_runs_start))
        .route("/api/runs/stop", post(api_runs_stop))
        .route("/api/runs/log/open", post(api_runs_log_open))
        .route("/api/results/open", post(api_results_open))
        // Desktop-only bridge endpoints (gated on desktop_mode + session token)
        .route("/api/desktop/pick_path", post(api_desktop_pick_path))
        .route("/api/desktop/copy_text", post(api_desktop_copy_text))
        // Static frontend fallback
        .fallback(serve_static)
        .with_state(state.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();

    info!(addr = %addr, desktop_mode, "loopback HTTP API listening");

    tokio::spawn(async move {
        let srv = axum::serve(listener, app).with_graceful_shutdown(async {
            let _ = rx.await;
        });
        if let Err(err) = srv.await {
            warn!(error = %err, "HTTP server exited with error");
        }
    });

    Ok(RunningServer {
        addr,
        token,
        state,
        shutdown_tx: Some(tx),
    })
}

fn is_authorized(state: &AppState, headers: &HeaderMap, query: &HashMap<String, String>) -> bool {
    if let Some(hdr) = headers.get("x-vtools-token").and_then(|v| v.to_str().ok()) {
        if hdr == state.token {
            return true;
        }
    }
    if let Some(tok) = query.get("token") {
        if tok == &state.token {
            return true;
        }
    }
    false
}

fn unauthorized(msg: &str) -> Response {
    json_response(StatusCode::UNAUTHORIZED, json!({ "error": msg }))
}

fn bad_request(err: impl std::fmt::Display) -> Response {
    json_response(StatusCode::BAD_REQUEST, json!({ "error": err.to_string() }))
}

fn json_response(status: StatusCode, body: Value) -> Response {
    (
        status,
        [
            (header::CONTENT_TYPE, "application/json; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        serde_json::to_string(&body).unwrap_or_else(|_| "{}".to_string()),
    )
        .into_response()
}

fn check_get_auth(
    state: &AppState,
    headers: &HeaderMap,
    query: &HashMap<String, String>,
) -> Option<Response> {
    if is_authorized(state, headers, query) {
        None
    } else {
        Some(unauthorized("会话已失效，请重新启动工作台"))
    }
}

fn check_post_auth(
    state: &AppState,
    headers: &HeaderMap,
    query: &HashMap<String, String>,
) -> Option<Response> {
    if is_authorized(state, headers, query) {
        None
    } else {
        Some(unauthorized("未授权"))
    }
}

async fn api_bootstrap(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_get_auth(&state, &headers, &query) {
        return r;
    }
    let payload = json!({
        "catalog": public_catalog(),
        "settings": state.paths.read_settings(),
        "history": state.paths.history(),
        "state": state.tasks.state(),
        "version": APP_VERSION,
    });
    json_response(StatusCode::OK, payload)
}

async fn api_update_check(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_get_auth(&state, &headers, &query) {
        return r;
    }
    match state
        .updater
        .check_update(&state.paths.state_dir, state.paths.is_packaged)
        .await
    {
        Ok(info) => json_response(StatusCode::OK, info),
        Err(e) => bad_request(e),
    }
}

async fn api_update_progress(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_get_auth(&state, &headers, &query) {
        return r;
    }
    json_response(
        StatusCode::OK,
        json!({ "progress": state.updater.progress() }),
    )
}

async fn api_environments(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_get_auth(&state, &headers, &query) {
        return r;
    }
    let paths = state.paths.clone();
    let saved = paths.read_settings().python_executable;
    match tokio::task::spawn_blocking(move || discover_environments(&paths, &saved)).await {
        Ok(envs) => json_response(StatusCode::OK, json!({ "environments": envs })),
        Err(e) => bad_request(e),
    }
}

async fn api_config_get(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_get_auth(&state, &headers, &query) {
        return r;
    }
    let raw = query.get("path").cloned().unwrap_or_default();
    let target = state.paths.project_path(&raw);
    match load_config(
        &target,
        &state.paths.root_dir,
        &state.paths.state_dir,
        state.paths.is_packaged,
    ) {
        Ok(doc) => json_response(StatusCode::OK, serde_json::to_value(doc).unwrap()),
        Err(e) => bad_request(e),
    }
}

async fn api_history(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_get_auth(&state, &headers, &query) {
        return r;
    }
    json_response(
        StatusCode::OK,
        json!({ "history": state.paths.history() }),
    )
}

fn resolve_run_log_path(state: &AppState, run_id: &str) -> Result<PathBuf> {
    if run_id.len() != 32 || !run_id.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')) {
        return Err(anyhow!("运行日志不存在"));
    }
    let expected = crate::state::clean_path(
        &state
            .paths
            .state_dir
            .join("logs")
            .join(format!("{run_id}.log")),
    );
    let mut recorded_path: Option<String> = state
        .paths
        .history()
        .into_iter()
        .find(|h| h.id == run_id)
        .and_then(|h| h.log_path);
    if recorded_path.is_none() {
        if let Some(cur) = state.tasks.state() {
            if cur.id == run_id {
                recorded_path = cur.log_path;
            }
        }
    }
    let Some(rp) = recorded_path else {
        return Err(anyhow!("运行日志不存在"));
    };
    let clean_rp = crate::state::clean_path(&PathBuf::from(rp));
    if clean_rp != expected || !expected.is_file() {
        return Err(anyhow!("运行日志不存在"));
    }
    Ok(expected)
}

async fn api_runs_log(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_get_auth(&state, &headers, &query) {
        return r;
    }
    let run_id = query.get("id").cloned().unwrap_or_default();
    let expected = match resolve_run_log_path(&state, &run_id) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    const LIMIT: u64 = 2 * 1024 * 1024;
    let res: Result<Value> = (|| {
        let mut f = File::open(&expected)?;
        let size = f.metadata()?.len();
        if size > LIMIT {
            f.seek(SeekFrom::Start(size - LIMIT))?;
        }
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        Ok(json!({
            "text": String::from_utf8_lossy(&buf),
            "truncated": size > LIMIT,
            "path": expected.to_string_lossy(),
        }))
    })();
    match res {
        Ok(v) => json_response(StatusCode::OK, v),
        Err(e) => bad_request(e),
    }
}

async fn api_runs_current(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_get_auth(&state, &headers, &query) {
        return r;
    }
    json_response(StatusCode::OK, json!({ "state": state.tasks.state() }))
}

async fn api_runs_events(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_get_auth(&state, &headers, &query) {
        return r;
    }
    let run_id = query.get("id").map(|s| s.as_str());
    let cursor = query
        .get("cursor")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    match state
        .tasks
        .events_after(cursor, run_id, Duration::from_secs(15))
        .await
    {
        Ok((events, done)) => {
            let next_cursor = cursor + events.len();
            json_response(
                StatusCode::OK,
                json!({
                    "events": events,
                    "cursor": next_cursor,
                    "done": done,
                }),
            )
        }
        Err(e) => bad_request(e),
    }
}

async fn api_results(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_get_auth(&state, &headers, &query) {
        return r;
    }
    let raw = query
        .get("root")
        .cloned()
        .unwrap_or_else(|| state.current_results_root().to_string_lossy().to_string());
    let root = state.paths.project_path(&raw);
    let proj_root = state.paths.root_dir.clone();
    let root_clone = root.clone();
    match tokio::task::spawn_blocking(move || list_results(&root_clone, &proj_root)).await {
        Ok(Ok(files)) => {
            state.set_results_root(root.clone());
            json_response(
                StatusCode::OK,
                json!({
                    "root": root.to_string_lossy(),
                    "files": files,
                }),
            )
        }
        Ok(Err(e)) => bad_request(e),
        Err(e) => bad_request(e),
    }
}

async fn api_results_preview(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_get_auth(&state, &headers, &query) {
        return r;
    }
    let raw = query.get("path").cloned().unwrap_or_default();
    let root = state.current_results_root();
    let target = match result_file(&root, &raw, &state.paths) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    let suffix = file_suffix_lower(&target);
    match classify_suffix(&suffix) {
        Some("text") => match preview_text(&target) {
            Ok(p) => json_response(StatusCode::OK, serde_json::to_value(p).unwrap()),
            Err(e) => bad_request(e),
        },
        Some("image") => match std::fs::read(&target) {
            Ok(bytes) => {
                let mime = mime_guess::from_path(&target)
                    .first_or_octet_stream()
                    .to_string();
                (
                    StatusCode::OK,
                    [
                        (header::CONTENT_TYPE, mime),
                        (header::CACHE_CONTROL, "no-store".to_string()),
                    ],
                    bytes,
                )
                    .into_response()
            }
            Err(e) => bad_request(e),
        },
        _ => json_response(
            StatusCode::OK,
            json!({ "text": "模型文件请从所在目录打开。", "truncated": false }),
        ),
    }
}

async fn api_settings_save(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    match state.paths.save_settings(&body) {
        Ok(settings) => {
            let root = state.paths.project_path(&settings.results_root);
            state.set_results_root(root);
            json_response(StatusCode::OK, json!({ "settings": settings }))
        }
        Err(e) => bad_request(e),
    }
}

async fn api_history_clear(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    match state.paths.clear_history() {
        Ok(()) => json_response(StatusCode::OK, json!({ "history": [] })),
        Err(e) => bad_request(e),
    }
}

async fn api_config_parse(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    let text = body.get("text").and_then(|v| v.as_str()).unwrap_or("");
    match parse_yaml(text) {
        Ok(data) => {
            let fields = flatten_config(&data, "");
            json_response(StatusCode::OK, json!({ "data": data, "fields": fields }))
        }
        Err(e) => bad_request(e),
    }
}

async fn api_config_patch(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    let text = body.get("text").and_then(|v| v.as_str()).unwrap_or("");
    let path = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
    let value = body.get("value").cloned().unwrap_or(Value::Null);
    let from_form = body.get("from_form").and_then(|v| v.as_bool()) == Some(true);
    match patch_config(text, path, value, from_form) {
        Ok(patched) => json_response(StatusCode::OK, serde_json::to_value(patched).unwrap()),
        Err(e) => bad_request(e),
    }
}

async fn api_config_save(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    let raw_path = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
    let text = body.get("text").and_then(|v| v.as_str()).unwrap_or("");
    let target = state.paths.project_path(raw_path);
    match save_config(
        &target,
        text,
        &state.paths.root_dir,
        &state.paths.state_dir,
        state.paths.is_packaged,
    ) {
        Ok(saved) => json_response(StatusCode::OK, serde_json::to_value(saved).unwrap()),
        Err(e) => bad_request(e),
    }
}

async fn api_update_install(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    if state.tasks.is_running() {
        return bad_request("请先结束正在运行的任务再安装更新");
    }
    match state
        .updater
        .install_update(&state.paths.state_dir, state.paths.is_packaged)
        .await
    {
        Ok(v) => json_response(StatusCode::OK, v),
        Err(e) => bad_request(e),
    }
}

async fn api_runs_start(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    match state.tasks.start(&body) {
        Ok(st) => json_response(StatusCode::OK, json!({ "state": st })),
        Err(e) => bad_request(e),
    }
}

async fn api_runs_stop(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    state.tasks.stop();
    json_response(StatusCode::OK, json!({ "state": state.tasks.state() }))
}

async fn api_runs_log_open(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    let run_id = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
    let folder = body.get("folder").and_then(|v| v.as_bool()).unwrap_or(false);
    let target = match resolve_run_log_path(&state, run_id) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    let to_open = if folder {
        target.parent().unwrap_or(&target)
    } else {
        target.as_path()
    };
    match open_local(to_open) {
        Ok(()) => json_response(StatusCode::OK, json!({ "ok": true })),
        Err(e) => bad_request(e),
    }
}

async fn api_results_open(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    let raw = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
    let folder = body.get("folder").and_then(|v| v.as_bool()).unwrap_or(true);
    let root = state.current_results_root();
    let target = match result_file(&root, raw, &state.paths) {
        Ok(p) => p,
        Err(e) => return bad_request(e),
    };
    let to_open = if folder {
        target.parent().unwrap_or(&target)
    } else {
        target.as_path()
    };
    match open_local(to_open) {
        Ok(()) => json_response(StatusCode::OK, json!({ "ok": true })),
        Err(e) => bad_request(e),
    }
}

async fn api_desktop_pick_path(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    if !state.desktop_mode {
        return bad_request("文件选择对话框仅在桌面窗口模式下可用");
    }
    let kind = body
        .get("kind")
        .and_then(|v| v.as_str())
        .unwrap_or("file")
        .to_string();
    let res = tokio::task::spawn_blocking(move || -> Result<String> {
        let picked = match kind.as_str() {
            "file" => rfd::FileDialog::new().set_title("选择文件").pick_file(),
            "dir" => rfd::FileDialog::new().set_title("选择目录").pick_folder(),
            "save_file" => rfd::FileDialog::new()
                .set_title("选择保存位置")
                .save_file(),
            other => return Err(anyhow!("不支持的文件选择类型：{other}")),
        };
        Ok(picked
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default())
    })
    .await;
    match res {
        Ok(Ok(value)) => json_response(StatusCode::OK, json!({ "value": value })),
        Ok(Err(e)) => bad_request(e),
        Err(e) => bad_request(e),
    }
}

async fn api_desktop_copy_text(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if let Some(r) = check_post_auth(&state, &headers, &query) {
        return r;
    }
    let text = body
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let res = tokio::task::spawn_blocking(move || -> bool {
        let Ok(mut cb) = arboard::Clipboard::new() else {
            return false;
        };
        cb.set_text(text).is_ok()
    })
    .await
    .unwrap_or(false);
    json_response(StatusCode::OK, json!({ "value": res }))
}

async fn serve_static(uri: Uri) -> Response {
    let raw_path = uri.path().trim_start_matches('/');
    if raw_path.starts_with("api/") {
        return json_response(StatusCode::NOT_FOUND, json!({ "error": "接口不存在" }));
    }
    let key = if raw_path.is_empty() {
        "index.html"
    } else {
        raw_path
    };
    let asset = FrontendAssets::get(key).or_else(|| FrontendAssets::get("index.html"));
    let Some(file) = asset else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "error": "前端资源未构建，请先运行 npm install 和 npm run build" }),
        );
    };
    let mime = mime_guess::from_path(if FrontendAssets::get(key).is_some() {
        key
    } else {
        "index.html"
    })
    .first_or_octet_stream()
    .to_string();
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, mime)],
        file.data.into_owned(),
    )
        .into_response()
}
