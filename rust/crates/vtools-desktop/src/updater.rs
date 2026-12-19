use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Result};
use regex::Regex;
use reqwest::Client;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::state::APP_VERSION;

const RELEASE_LIST_API: &str = "https://api.github.com/repos/xyzkioo/vtools/releases?per_page=30";
const ATOM_FEED: &str = "https://github.com/xyzkioo/vtools/releases.atom";
const DOWNLOAD_PREFIX: &str = "https://github.com/xyzkioo/vtools/releases/download/";
const MAX_PACKAGE_BYTES: u64 = 1024 * 1024 * 1024;
const CACHE_TTL_SECS: u64 = 24 * 3600;

#[derive(Clone, Default)]
pub struct UpdateManager {
    state: Arc<Mutex<UpdateState>>,
}

#[derive(Default)]
struct UpdateState {
    installing: bool,
    progress: Option<Value>,
}

fn current_platform() -> &'static str {
    if cfg!(windows) {
        "windows"
    } else {
        "linux"
    }
}

fn linux_arch() -> &'static str {
    match env::consts::ARCH {
        "aarch64" => "arm64",
        _ => "amd64",
    }
}

fn asset_name(plat: &str, version: &str) -> String {
    if plat == "windows" {
        format!("vtools-{version}-windows-x64-setup.exe")
    } else {
        format!("vtools_{version}_{}.deb", linux_arch())
    }
}

fn parse_version(text: &str) -> Option<[u64; 4]> {
    let trimmed = text.trim().strip_prefix('v').unwrap_or(text.trim());
    let parts: Vec<&str> = trimmed.split('.').collect();
    if parts.len() < 2 || parts.len() > 4 {
        return None;
    }
    let mut out = [0u64; 4];
    for (i, p) in parts.iter().enumerate() {
        if p.is_empty() || !p.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        out[i] = p.parse::<u64>().ok()?;
    }
    Some(out)
}

fn is_newer(candidate: &str) -> bool {
    let Some(c) = parse_version(candidate) else {
        return false;
    };
    let Some(cur) = parse_version(APP_VERSION) else {
        return true;
    };
    c > cur
}

fn build_client() -> Result<Client> {
    Client::builder()
        .timeout(Duration::from_secs(20))
        .user_agent(format!("vtools/{APP_VERSION}"))
        .build()
        .map_err(|e| anyhow!("无法初始化网络客户端：{e}"))
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn cache_path(state_dir: &Path) -> PathBuf {
    state_dir.join("update-cache.json")
}

fn load_cache(state_dir: &Path) -> Option<(Value, u64)> {
    let text = fs::read_to_string(cache_path(state_dir)).ok()?;
    let val: Value = serde_json::from_str(&text).ok()?;
    let saved_at = val.get("saved_at")?.as_u64()?;
    let platforms = val.get("platforms")?.clone();
    if !platforms.is_object() || now_secs().saturating_sub(saved_at) > CACHE_TTL_SECS {
        return None;
    }
    Some((platforms, saved_at))
}

fn save_cache(state_dir: &Path, platforms: &Value) {
    let payload = json!({
        "saved_at": now_secs(),
        "platforms": platforms,
    });
    let _ = vtools_core::util::atomic_write_text(
        &cache_path(state_dir),
        &serde_json::to_string(&payload).unwrap_or_default(),
    );
}

#[derive(Debug, Clone)]
struct Candidate {
    version: String,
    key: [u64; 4],
    trusted: Option<(String, String, u64)>,
}

fn platform_row(plat: &str, candidates: &[Candidate], is_packaged: bool) -> Value {
    let label = if plat == "windows" {
        "Windows x64"
    } else {
        "Linux (.deb)"
    };
    let is_current = plat == current_platform();
    let Some(best) = candidates.first() else {
        return json!({
            "key": plat,
            "label": label,
            "latest_version": "",
            "status": "missing",
            "message": format!("{label} 尚无已发布的安装包"),
            "can_install": false,
            "is_current_platform": is_current,
        });
    };
    let Some((url, digest, size)) = &best.trusted else {
        return json!({
            "key": plat,
            "label": label,
            "latest_version": best.version,
            "status": "untrusted",
            "message": format!("{label} {} 缺少可信的 SHA-256 摘要", best.version),
            "can_install": false,
            "is_current_platform": is_current,
        });
    };
    let name = asset_name(plat, &best.version);
    if !is_newer(&best.version) {
        return json!({
            "key": plat,
            "label": label,
            "latest_version": best.version,
            "status": "current",
            "message": format!("{label} 已是最新 {}", best.version),
            "can_install": false,
            "is_current_platform": is_current,
            "asset_name": name,
            "asset_url": url,
            "asset_digest": digest,
            "asset_size": size,
        });
    }
    let msg = if is_current {
        format!("{label} 最新 {}", best.version)
    } else {
        format!("{label} 最新 {}（仅该平台可安装）", best.version)
    };
    json!({
        "key": plat,
        "label": label,
        "latest_version": best.version,
        "status": "available",
        "message": msg,
        "can_install": is_current && is_packaged,
        "is_current_platform": is_current,
        "asset_name": name,
        "asset_url": url,
        "asset_digest": digest,
        "asset_size": size,
    })
}

async fn fetch_via_api(client: &Client, is_packaged: bool) -> Result<Value> {
    let resp = client
        .get(RELEASE_LIST_API)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| anyhow!("无法连接 GitHub：{e}"))?;
    let status = resp.status();
    if status.as_u16() == 403 || status.as_u16() == 429 {
        return Err(anyhow!("GitHub 接口访问次数受限（HTTP {}）", status.as_u16()));
    }
    if !status.is_success() {
        return Err(anyhow!("GitHub 返回 HTTP {}", status.as_u16()));
    }
    let releases: Vec<Value> = resp
        .json()
        .await
        .map_err(|e| anyhow!("发布信息不是有效 JSON：{e}"))?;

    let mut rows = serde_json::Map::new();
    for plat in ["windows", "linux"] {
        let mut candidates = Vec::new();
        for rel in &releases {
            if rel.get("draft").and_then(|v| v.as_bool()).unwrap_or(false)
                || rel.get("prerelease").and_then(|v| v.as_bool()).unwrap_or(false)
            {
                continue;
            }
            let tag = rel.get("tag_name").and_then(|v| v.as_str()).unwrap_or("");
            let Some(key) = parse_version(tag) else {
                continue;
            };
            let version = tag.trim().strip_prefix('v').unwrap_or(tag.trim()).to_string();
            let expected_name = asset_name(plat, &version);
            let Some(assets) = rel.get("assets").and_then(|v| v.as_array()) else {
                continue;
            };
            let Some(asset) = assets
                .iter()
                .find(|a| a.get("name").and_then(|v| v.as_str()) == Some(expected_name.as_str()))
            else {
                continue;
            };
            let url = asset
                .get("browser_download_url")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let digest_raw = asset.get("digest").and_then(|v| v.as_str()).unwrap_or("");
            let size = asset.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
            let trusted = if url.starts_with(DOWNLOAD_PREFIX)
                && size > 0
                && size <= MAX_PACKAGE_BYTES
                && digest_raw.starts_with("sha256:")
                && digest_raw.len() == 71
                && digest_raw[7..].chars().all(|c| c.is_ascii_hexdigit())
            {
                Some((url.to_string(), digest_raw[7..].to_ascii_lowercase(), size))
            } else {
                None
            };
            candidates.push(Candidate {
                version,
                key,
                trusted,
            });
        }
        candidates.sort_by(|a, b| b.key.cmp(&a.key));
        rows.insert(
            plat.to_string(),
            platform_row(plat, &candidates, is_packaged),
        );
    }
    Ok(Value::Object(rows))
}

async fn fetch_via_atom(client: &Client, is_packaged: bool) -> Result<Value> {
    let resp = client
        .get(ATOM_FEED)
        .header("Accept", "application/atom+xml")
        .send()
        .await
        .map_err(|e| anyhow!("无法连接 GitHub：{e}"))?;
    if !resp.status().is_success() {
        return Err(anyhow!("GitHub 返回 HTTP {}", resp.status().as_u16()));
    }
    let text = resp.text().await?;
    let ver_re = Regex::new(r"/releases/tag/v(\d+(?:\.\d+){1,3})")?;
    let sha_re = Regex::new(r"\b([0-9a-fA-F]{64})\b")?;

    let mut versions: Vec<(String, [u64; 4])> = Vec::new();
    for cap in ver_re.captures_iter(&text) {
        let v = cap[1].to_string();
        if let Some(k) = parse_version(&v) {
            if !versions.iter().any(|(existing, _)| existing == &v) {
                versions.push((v, k));
            }
        }
    }
    versions.sort_by(|a, b| b.1.cmp(&a.1));
    versions.truncate(12);

    let mut rows = serde_json::Map::new();
    for plat in ["windows", "linux"] {
        let mut candidates = Vec::new();
        for (version, key) in &versions {
            let name = asset_name(plat, version);
            let url = format!("{DOWNLOAD_PREFIX}v{version}/{name}");
            let Ok(head) = client.head(&url).send().await else {
                continue;
            };
            if !head.status().is_success() {
                continue;
            }
            let size = head
                .headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            if size == 0 || size > MAX_PACKAGE_BYTES {
                continue;
            }
            let sidecar_url = format!("{url}.sha256");
            let digest = match client.get(&sidecar_url).send().await {
                Ok(r) if r.status().is_success() => r
                    .text()
                    .await
                    .ok()
                    .and_then(|t| sha_re.captures(&t).map(|c| c[1].to_ascii_lowercase()))
                    .unwrap_or_default(),
                _ => String::new(),
            };
            let trusted = if !digest.is_empty() {
                Some((url, digest, size))
            } else {
                None
            };
            candidates.push(Candidate {
                version: version.clone(),
                key: *key,
                trusted,
            });
            break;
        }
        rows.insert(
            plat.to_string(),
            platform_row(plat, &candidates, is_packaged),
        );
    }
    Ok(Value::Object(rows))
}

impl UpdateManager {
    pub fn progress(&self) -> Option<Value> {
        self.state.lock().ok().and_then(|s| s.progress.clone())
    }

    fn set_progress(&self, progress: Option<Value>) {
        if let Ok(mut s) = self.state.lock() {
            s.progress = progress;
        }
    }

    pub async fn check_update(&self, state_dir: &Path, is_packaged: bool) -> Result<Value> {
        let plat = current_platform();
        let force_enable = env::var("VTOOLS_ENABLE_UPDATER").ok().as_deref() == Some("1");
        if !is_packaged && !force_enable {
            return Ok(json!({
                "status": "unsupported",
                "current_version": APP_VERSION,
                "platform": plat,
                "latest_version": "",
                "message": "更新器仅用于安装版；源码运行请直接更新代码",
                "platforms": {},
            }));
        }

        let client = build_client()?;
        let (rows, digest_source, note) = match fetch_via_api(&client, is_packaged).await {
            Ok(rows) => (rows, "api", String::new()),
            Err(api_err) => match fetch_via_atom(&client, is_packaged).await {
                Ok(rows) => (
                    rows,
                    "sha256-sidecar",
                    format!("{api_err}；已改用发布列表与 .sha256 校验文件，版本信息可能略滞后"),
                ),
                Err(atom_err) => {
                    if let Some((cached_rows, saved_at)) = load_cache(state_dir) {
                        let age_hours = (now_secs().saturating_sub(saved_at) as f64) / 3600.0;
                        (
                            cached_rows,
                            "cache",
                            format!("{api_err}；{atom_err}；显示 {age_hours:.1} 小时前缓存的结果"),
                        )
                    } else {
                        return Err(anyhow!("{api_err}；{atom_err}"));
                    }
                }
            },
        };

        if digest_source != "cache" {
            save_cache(state_dir, &rows);
        }

        let win_ver = rows
            .get("windows")
            .and_then(|v| v.get("latest_version"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let lin_ver = rows
            .get("linux")
            .and_then(|v| v.get("latest_version"))
            .and_then(|v| v.as_str())
            .unwrap_or("");

        if win_ver.is_empty() && lin_ver.is_empty() {
            let msg = if note.is_empty() {
                "GitHub 尚无发布版".to_string()
            } else {
                format!("GitHub 尚无发布版（{note}）")
            };
            return Ok(json!({
                "status": "unpublished",
                "current_version": APP_VERSION,
                "platform": plat,
                "latest_version": "",
                "message": msg,
                "platforms": rows,
                "digest_source": digest_source,
            }));
        }

        let mine = rows.get(plat).cloned().unwrap_or(Value::Null);
        let mine_status = mine.get("status").and_then(|v| v.as_str()).unwrap_or("missing");
        let top_status = if mine_status == "missing" {
            "missing_asset"
        } else {
            mine_status
        };

        let mut info = json!({
            "status": top_status,
            "current_version": APP_VERSION,
            "platform": plat,
            "latest_version": mine.get("latest_version").and_then(|v| v.as_str()).unwrap_or(""),
            "message": mine.get("message").and_then(|v| v.as_str()).unwrap_or(""),
            "platforms": rows,
            "digest_source": digest_source,
        });
        if !note.is_empty() {
            info["note"] = Value::String(note);
        }
        if mine_status == "available" {
            for field in ["asset_name", "asset_url", "asset_digest", "asset_size"] {
                if let Some(v) = mine.get(field) {
                    info[field] = v.clone();
                }
            }
        }
        Ok(info)
    }

    pub async fn install_update(&self, state_dir: &Path, is_packaged: bool) -> Result<Value> {
        {
            let mut st = self.state.lock().map_err(|_| anyhow!("更新状态锁异常"))?;
            if st.installing {
                return Err(anyhow!("已有更新正在进行"));
            }
            st.installing = true;
            st.progress = Some(json!({ "phase": "checking" }));
        }

        let res = self.install_update_inner(state_dir, is_packaged).await;
        if let Ok(mut st) = self.state.lock() {
            st.installing = false;
            st.progress = None;
        }
        res
    }

    async fn install_update_inner(&self, state_dir: &Path, is_packaged: bool) -> Result<Value> {
        let info = self.check_update(state_dir, is_packaged).await?;
        if info.get("status").and_then(|v| v.as_str()) != Some("available") {
            let msg = info
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("当前没有可安装的更新");
            return Err(anyhow!("{msg}"));
        }

        let url = info
            .get("asset_url")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("缺少安装包下载地址"))?;
        let name = info
            .get("asset_name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("缺少安装包名称"))?;
        let expected_digest = info
            .get("asset_digest")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("缺少校验摘要"))?;
        let total = info.get("asset_size").and_then(|v| v.as_u64()).unwrap_or(0);

        let updates_dir = state_dir.join("updates");
        fs::create_dir_all(&updates_dir)?;
        let target = updates_dir.join(name);
        let tmp = updates_dir.join(format!("{name}.part"));

        let client = Client::builder()
            .timeout(Duration::from_secs(600))
            .user_agent(format!("vtools/{APP_VERSION}"))
            .build()?;
        let mut resp = client
            .get(url)
            .header("Accept", "application/octet-stream")
            .send()
            .await
            .map_err(|e| anyhow!("下载安装包失败：{e}"))?;
        if !resp.status().is_success() {
            return Err(anyhow!("下载安装包返回 HTTP {}", resp.status().as_u16()));
        }

        let mut file = fs::File::create(&tmp)?;
        let mut hasher = Sha256::new();
        let mut downloaded: u64 = 0;
        while let Some(chunk) = resp.chunk().await? {
            file.write_all(&chunk)?;
            hasher.update(&chunk);
            downloaded += chunk.len() as u64;
            self.set_progress(Some(json!({
                "phase": "downloading",
                "downloaded": downloaded,
                "total": total.max(downloaded),
                "attempt": 1,
                "max_attempts": 1,
            })));
        }
        file.flush()?;
        drop(file);

        self.set_progress(Some(json!({ "phase": "verifying" })));
        let actual = format!("{:x}", hasher.finalize());
        if !actual.eq_ignore_ascii_case(expected_digest) {
            let _ = fs::remove_file(&tmp);
            return Err(anyhow!("安装包 SHA-256 校验失败，已中止安装"));
        }
        if target.exists() {
            let _ = fs::remove_file(&target);
        }
        fs::rename(&tmp, &target)?;

        self.set_progress(Some(json!({ "phase": "installing" })));
        if cfg!(windows) {
            Command::new(&target)
                .current_dir(&updates_dir)
                .spawn()
                .map_err(|e| anyhow!("无法启动安装向导：{e}"))?;
            Ok(json!({
                "message": format!("已下载 {name} 并通过 SHA-256 校验，安装向导已启动；在向导里完成安装后重新打开工作台")
            }))
        } else {
            let out = Command::new("pkexec")
                .args(["/usr/bin/apt-get", "install", "-y"])
                .arg(&target)
                .output()
                .map_err(|e| anyhow!("无法执行 pkexec 安装：{e}"))?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                return Err(anyhow!("安装更新失败：{err}"));
            }
            let ver = info
                .get("latest_version")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            Ok(json!({
                "message": format!("已安装 {ver}，请关闭并重新打开工作台")
            }))
        }
    }
}
