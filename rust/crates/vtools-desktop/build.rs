use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn find_webview2_loader(build_dir: &Path, arch: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(build_dir).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("webview2-com-sys") {
            continue;
        }
        let path = entry.path();
        // Cargo classic layout: build/webview2-com-sys-<hash>/out/<arch>/WebView2Loader.dll
        let direct = path.join("out").join(arch).join("WebView2Loader.dll");
        if direct.is_file() {
            return Some(direct);
        }
        // Cargo new layout: build/webview2-com-sys/<hash>/out/<arch>/WebView2Loader.dll
        if let Ok(sub) = fs::read_dir(&path) {
            for s in sub.flatten() {
                let nested = s.path().join("out").join(arch).join("WebView2Loader.dll");
                if nested.is_file() {
                    return Some(nested);
                }
            }
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os != "windows" || target_env != "gnu" {
        return;
    }

    let arch = match env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default().as_str() {
        "x86_64" => "x64",
        "x86" => "x86",
        "aarch64" => "arm64",
        _ => return,
    };

    let Ok(out_dir) = env::var("OUT_DIR") else {
        return;
    };
    let mut cur = PathBuf::from(out_dir);
    let mut build_dir = None;
    while let Some(parent) = cur.parent() {
        if cur.file_name().and_then(|s| s.to_str()) == Some("build") {
            build_dir = Some(cur.clone());
            break;
        }
        cur = parent.to_path_buf();
    }
    let Some(bdir) = build_dir else {
        return;
    };
    let Some(profile_dir) = bdir.parent() else {
        return;
    };

    if let Some(src) = find_webview2_loader(&bdir, arch) {
        let dst = profile_dir.join("WebView2Loader.dll");
        let _ = fs::copy(&src, &dst);
    }
}
