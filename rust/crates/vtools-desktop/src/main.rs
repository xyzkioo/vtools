#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod catalog;
mod config;
mod env_discover;
mod logging;
mod results;
mod server;
mod state;
mod tasks;
mod updater;
mod webview;

use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Result;
use clap::Parser;
use tracing::{error, info};

use crate::state::{AppPaths, APP_VERSION};

#[derive(Parser, Debug)]
#[command(
    name = "vtools-desktop",
    version,
    about = "vtools 轻量级原生 Rust 桌面工作台（WebView2 + 内置 Rust 加速核心）"
)]
struct DesktopCli {
    /// 在系统默认浏览器中打开工作台，而不是启动桌面窗口
    #[arg(long)]
    browser: bool,

    /// 仅启动本地 HTTP API 服务并打印 URL，不打开窗口或浏览器（适用于自动化测试）
    #[arg(long)]
    headless: bool,

    /// 安装启动验证：离屏加载 WebView 并校验前端渲染与桌面桥接后退出
    #[arg(long, hide = true)]
    install_check: bool,

    /// 指定工具脚本根目录（默认自动向上探测仓库目录或 tool-sources）
    #[arg(long)]
    root: Option<PathBuf>,
}

fn main() -> ExitCode {
    // Fast-path: act as built-in `vtools-core` worker subprocess with zero GUI/Tokio overhead.
    let mut raw_args = std::env::args_os();
    let _bin = raw_args.next();
    if let Some(first) = raw_args.next() {
        if first == OsStr::new("--run-core") {
            let mut forwarded: Vec<OsString> = Vec::new();
            forwarded.push(OsString::from("vtools-core"));
            forwarded.extend(raw_args);
            return vtools_core::cli::run_cli_from(forwarded);
        }
    }

    let cli = DesktopCli::parse();
    match run_app(cli) {
        Ok(code) => ExitCode::from(code as u8),
        Err(err) => {
            eprintln!("vtools 启动失败：{err}");
            error!(error = %err, "vtools desktop startup failed");
            ExitCode::from(1)
        }
    }
}

fn run_app(cli: DesktopCli) -> Result<i32> {
    let paths = AppPaths::resolve(cli.root)?;
    let _log_guard = logging::init_logging(&paths.state_dir)?;

    info!(
        version = APP_VERSION,
        root = %paths.root_dir.display(),
        state = %paths.state_dir.display(),
        packaged = paths.is_packaged,
        "vtools desktop initializing"
    );

    let desktop_mode = !cli.browser && !cli.headless;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;

    let mut running = rt.block_on(server::start_server(paths.clone(), desktop_mode))?;
    let url = running.url();
    let origin = running.origin();

    if cli.headless {
        println!("VTOOLS_URL={url}");
        println!("VTOOLS_ORIGIN={origin}");
        let _ = std::io::stdout().flush();
        rt.block_on(async {
            let _ = tokio::signal::ctrl_c().await;
        });
        running.shutdown();
        return Ok(0);
    }

    if cli.browser {
        println!("vtools 工作台：{url}");
        let _ = std::io::stdout().flush();
        let _ = open::that_detached(&url);
        rt.block_on(async {
            let _ = tokio::signal::ctrl_c().await;
        });
        running.shutdown();
        return Ok(0);
    }

    let state_dir = paths.state_dir.clone();
    let verify = cli.install_check;
    // Note: tao's event_loop.run diverges (`-> !`) on Windows/Linux/macOS,
    // so cleanup runs via on_close before exiting the event loop.
    let code = webview::run_webview(&url, &origin, &state_dir, verify, move || {
        running.shutdown();
    })?;
    Ok(code)
}
