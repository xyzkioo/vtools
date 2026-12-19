use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Result};
use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tao::platform::run_return::EventLoopExtRunReturn;
use tao::window::{Icon, WindowBuilder};
use tracing::{info, warn};
use wry::{WebContext, WebViewBuilder};

use crate::state::APP_VERSION;

const APP_ICON_ICO: &[u8] = include_bytes!("../../../../packaging/vtools.ico");

#[derive(Debug)]
enum UserEvent {
    VerifyOk,
    VerifyTimeout,
}

fn load_window_icon() -> Option<Icon> {
    let img = image::load_from_memory(APP_ICON_ICO).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    Icon::from_rgba(img.into_raw(), w, h).ok()
}

fn build_init_script(origin: &str, verify: bool) -> String {
    let origin_json = serde_json::to_string(origin).unwrap_or_else(|_| "\"\"".to_string());
    let version_json = serde_json::to_string(APP_VERSION).unwrap_or_else(|_| "\"\"".to_string());
    let verify_snippet = if verify {
        format!(
            r#"
  (function() {{
    const targetVer = {version_json};
    const timer = setInterval(function() {{
      const root = document.querySelector('#root');
      if (window.vtoolsDesktop && window.vtoolsDesktop.api && root && root.textContent && root.textContent.includes(targetVer)) {{
        clearInterval(timer);
        if (window.ipc && typeof window.ipc.postMessage === 'function') {{
          window.ipc.postMessage('vtools_verify_ok');
        }}
      }}
    }}, 100);
  }})();
"#
        )
    } else {
        String::new()
    };

    format!(
        r#"(function() {{
  if (location.origin !== {origin_json}) return;
  const token = new URLSearchParams(location.search).get('token') || '';
  if (!token) return;
  async function callDesktop(endpoint, body) {{
    const res = await fetch('/api/desktop/' + endpoint, {{
      method: 'POST',
      headers: {{ 'X-Vtools-Token': token, 'Content-Type': 'application/json' }},
      body: JSON.stringify(body),
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || '桌面桥接调用失败');
    return data.value;
  }}
  window.vtoolsDesktop = {{
    api: {{
      pick_path: function(kind) {{ return callDesktop('pick_path', {{ kind: kind }}); }},
      copy_text: function(text) {{ return callDesktop('copy_text', {{ text: text }}); }},
    }}
  }};
  window.dispatchEvent(new Event('vtoolsdesktopready'));{verify_snippet}
}})();
"#
    )
}

pub fn run_webview(
    url: &str,
    origin: &str,
    state_dir: &Path,
    verify: bool,
    on_close: impl FnOnce() + 'static,
) -> Result<i32> {
    let mut event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    let mut wb = WindowBuilder::new()
        .with_title("vtools 工作台")
        .with_inner_size(LogicalSize::new(1280.0, 800.0))
        .with_min_inner_size(LogicalSize::new(1080.0, 680.0))
        .with_visible(!verify);

    if let Some(icon) = load_window_icon() {
        wb = wb.with_window_icon(Some(icon));
    }

    let window = wb
        .build(&event_loop)
        .map_err(|e| anyhow!("无法创建桌面窗口：{e}"))?;

    let webview_data_dir = state_dir.join("webview2");
    std::fs::create_dir_all(&webview_data_dir)?;
    let mut web_context = WebContext::new(Some(webview_data_dir));

    let init_script = build_init_script(origin, verify);
    let allowed_origin = origin.to_string();
    let ipc_proxy = proxy.clone();

    let builder = WebViewBuilder::with_web_context(&mut web_context)
        .with_url(url)
        .with_background_color((244, 244, 246, 255))
        .with_initialization_script(&init_script)
        .with_navigation_handler(move |target_url: String| {
            if target_url == "about:blank"
                || target_url == allowed_origin
                || target_url.starts_with(&format!("{allowed_origin}/"))
                || target_url.starts_with(&format!("{allowed_origin}?"))
            {
                return true;
            }
            if target_url.starts_with("http://") || target_url.starts_with("https://") {
                if let Err(err) = open::that_detached(&target_url) {
                    warn!(url = %target_url, error = %err, "failed to open external URL");
                }
            }
            false
        })
        .with_ipc_handler(move |req| {
            if req.body() == "vtools_verify_ok" {
                let _ = ipc_proxy.send_event(UserEvent::VerifyOk);
            }
        });

    let _webview = builder
        .build(&window)
        .map_err(|e| anyhow!("无法初始化系统 WebView（请确认已安装 Microsoft Edge WebView2 Runtime）：{e}"))?;

    if verify {
        let timeout_proxy = proxy.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(25));
            let _ = timeout_proxy.send_event(UserEvent::VerifyTimeout);
        });
    } else {
        info!("vtools Rust native WebView2 window displayed");
    }

    let exit_code = Arc::new(AtomicI32::new(if verify { 1 } else { 0 }));
    let exit_code_loop = exit_code.clone();
    let mut on_close = Some(on_close);

    event_loop.run_return(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                if let Some(cb) = on_close.take() {
                    cb();
                }
                *control_flow = ControlFlow::Exit;
            }
            Event::UserEvent(UserEvent::VerifyOk) => {
                println!("安装启动验证：通过");
                exit_code_loop.store(0, Ordering::SeqCst);
                if let Some(cb) = on_close.take() {
                    cb();
                }
                *control_flow = ControlFlow::Exit;
            }
            Event::UserEvent(UserEvent::VerifyTimeout) => {
                eprintln!("安装启动验证：超时失败");
                exit_code_loop.store(1, Ordering::SeqCst);
                if let Some(cb) = on_close.take() {
                    cb();
                }
                *control_flow = ControlFlow::Exit;
            }
            _ => {}
        }
    });

    Ok(exit_code.load(Ordering::SeqCst))
}
