use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{anyhow, bail, Context, Result};
use clap::{Parser, Subcommand};
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

#[derive(Parser)]
#[command(
    name = "vtools-xtask",
    version,
    about = "Build, version-sync, bundle, and package vtools installers"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Sync version across rust/Cargo.toml, frontend/package.json, and verify VERSION.md
    SyncVersion {
        #[arg(long)]
        version: String,
    },
    /// Assemble dist/vtools/ directory bundle from built frontend + Rust release binaries
    Bundle {
        #[arg(long)]
        profile_dir: Option<PathBuf>,
        #[arg(long)]
        output_dir: Option<PathBuf>,
    },
    /// Build Windows Inno Setup installer and .sha256 sidecar
    Installer {
        #[arg(long)]
        iscc: Option<PathBuf>,
        #[arg(long)]
        bundle_dir: Option<PathBuf>,
    },
    /// Build Linux .deb package and .sha256 sidecar
    Deb {
        #[arg(long)]
        arch: Option<String>,
        #[arg(long)]
        bundle_dir: Option<PathBuf>,
    },
}

fn repo_root() -> Result<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .ancestors()
        .nth(3)
        .map(Path::to_path_buf)
        .ok_or_else(|| anyhow!("无法定位仓库根目录"))
}

fn read_workspace_version(root: &Path) -> Result<String> {
    let cargo_toml = root.join("rust").join("Cargo.toml");
    let text = fs::read_to_string(&cargo_toml)
        .with_context(|| format!("读取失败：{}", cargo_toml.display()))?;
    let re = Regex::new(r#"(?m)^\[workspace\.package\][\s\S]*?^version\s*=\s*"([^"]+)""#)?;
    re.captures(&text)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
        .ok_or_else(|| anyhow!("未在 {} 中找到 [workspace.package] version", cargo_toml.display()))
}

fn validate_semver(ver: &str) -> Result<()> {
    let re = Regex::new(r"^\d+\.\d+\.\d+$")?;
    if !re.is_match(ver.trim()) {
        bail!("版本号必须是 X.Y.Z 格式，收到：{ver}");
    }
    Ok(())
}

fn update_cargo_version(text: &str, new_ver: &str) -> Result<String> {
    let re = Regex::new(r#"(?m)(^\[workspace\.package\][\s\S]*?^version\s*=\s*")[^"]+(")"#)?;
    if !re.is_match(text) {
        bail!("Cargo.toml 中未找到 [workspace.package] version");
    }
    Ok(re
        .replace(text, format!("${{1}}{new_ver}${{2}}"))
        .into_owned())
}

fn update_package_json_version(text: &str, new_ver: &str) -> Result<String> {
    let mut val: Value = serde_json::from_str(text).context("frontend/package.json 解析失败")?;
    let obj = val
        .as_object_mut()
        .ok_or_else(|| anyhow!("frontend/package.json 顶层必须是对象"))?;
    obj.insert("version".to_string(), Value::String(new_ver.to_string()));
    let mut out = serde_json::to_string_pretty(&val)?;
    out.push('\n');
    Ok(out)
}

fn cmd_sync_version(version: &str) -> Result<()> {
    let ver = version.trim().strip_prefix('v').unwrap_or(version.trim());
    validate_semver(ver)?;
    let root = repo_root()?;

    let cargo_path = root.join("rust").join("Cargo.toml");
    let cargo_text = fs::read_to_string(&cargo_path)?;
    let cargo_updated = update_cargo_version(&cargo_text, ver)?;
    fs::write(&cargo_path, cargo_updated)?;

    let pkg_path = root.join("frontend").join("package.json");
    let pkg_text = fs::read_to_string(&pkg_path)?;
    let pkg_updated = update_package_json_version(&pkg_text, ver)?;
    fs::write(&pkg_path, pkg_updated)?;

    let ver_md_path = root.join("VERSION.md");
    let ver_md = fs::read_to_string(&ver_md_path)?;
    let heading = format!("### v{ver}");
    if !ver_md.contains(&heading) {
        println!("[警告] VERSION.md 尚未包含 `{heading}` 小节，发版前请补充发行说明");
    } else {
        println!("[通过] VERSION.md 已包含 `{heading}`");
    }
    println!("[完成] 已同步版本号为 {ver}（rust/Cargo.toml, frontend/package.json）");
    Ok(())
}

fn should_skip_python_entry(path: &Path) -> bool {
    for comp in path.components() {
        let s = comp.as_os_str().to_string_lossy();
        if matches!(
            s.as_ref(),
            "__pycache__" | ".pytest_cache" | ".mypy_cache" | ".ruff_cache"
        ) {
            return true;
        }
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if matches!(ext.to_ascii_lowercase().as_str(), "pyc" | "pyo" | "pyd") {
            return true;
        }
    }
    false
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)
        .with_context(|| format!("无法打开文件计算哈希：{}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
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
    Ok(hex)
}

fn format_sha256_sidecar(hex_digest: &str, filename: &str) -> String {
    format!("{}  {}\n", hex_digest.to_ascii_lowercase(), filename)
}

fn copy_file_clean(src: &Path, dst: &Path) -> Result<()> {
    if !src.is_file() {
        bail!("缺少必需文件：{}", src.display());
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::copy(src, dst)
        .with_context(|| format!("复制失败：{} -> {}", src.display(), dst.display()))?;
    Ok(())
}

fn copy_python_sources(src_root: &Path, dst_root: &Path) -> Result<usize> {
    let mut count = 0usize;
    for entry in WalkDir::new(src_root).into_iter().filter_map(Result::ok) {
        let path = entry.path();
        let rel = path.strip_prefix(src_root)?;
        if rel.as_os_str().is_empty() || should_skip_python_entry(rel) {
            continue;
        }
        if entry.file_type().is_file() {
            copy_file_clean(path, &dst_root.join(rel))?;
            count += 1;
        }
    }
    Ok(count)
}

fn cmd_bundle(profile_dir: Option<PathBuf>, output_dir: Option<PathBuf>) -> Result<()> {
    let root = repo_root()?;
    let version = read_workspace_version(&root)?;
    let frontend_index = root.join("frontend").join("dist").join("index.html");
    if !frontend_index.is_file() || fs::metadata(&frontend_index)?.len() == 0 {
        bail!("缺少前端构建产物 {}；请先在 frontend/ 执行 npm run build", frontend_index.display());
    }

    let prof = profile_dir.unwrap_or_else(|| root.join("rust").join("target").join("release"));
    let bundle = output_dir.unwrap_or_else(|| root.join("dist").join("vtools"));

    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
    let desktop_bin = prof.join(format!("vtools-desktop{exe_suffix}"));
    let core_bin = prof.join(format!("vtools-core{exe_suffix}"));
    if !desktop_bin.is_file() {
        bail!("未找到桌面二进制 {}；请先执行 cargo build --release --workspace", desktop_bin.display());
    }
    if !core_bin.is_file() {
        bail!("未找到核心二进制 {}；请先执行 cargo build --release --workspace", core_bin.display());
    }

    if bundle.exists() {
        fs::remove_dir_all(&bundle)
            .with_context(|| format!("清理旧目录包失败：{}", bundle.display()))?;
    }
    fs::create_dir_all(&bundle)?;

    copy_file_clean(&desktop_bin, &bundle.join(format!("vtools{exe_suffix}")))?;
    copy_file_clean(&core_bin, &bundle.join(format!("vtools-core{exe_suffix}")))?;
    copy_file_clean(&root.join("LICENSE"), &bundle.join("LICENSE"))?;

    let assets = root.join("rust").join("crates").join("vtools-desktop").join("assets");
    if cfg!(windows) {
        let loader = prof.join("WebView2Loader.dll");
        if loader.is_file() {
            copy_file_clean(&loader, &bundle.join("WebView2Loader.dll"))?;
        }
        let ico = assets.join("vtools.ico");
        if ico.is_file() {
            copy_file_clean(&ico, &bundle.join("vtools.ico"))?;
        }
    } else {
        let svg = assets.join("vtools.svg");
        if svg.is_file() {
            copy_file_clean(&svg, &bundle.join("vtools.svg"))?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for name in ["vtools", "vtools-core"] {
                let p = bundle.join(name);
                if p.is_file() {
                    let mut perms = fs::metadata(&p)?.permissions();
                    perms.set_mode(0o755);
                    fs::set_permissions(&p, perms)?;
                }
            }
        }
    }

    let py_count = copy_python_sources(
        &root.join("python"),
        &bundle.join("tool-sources").join("python"),
    )?;

    let mut files_map: BTreeMap<String, String> = BTreeMap::new();
    let mut total_bytes: u64 = 0;
    for entry in WalkDir::new(&bundle).into_iter().filter_map(Result::ok) {
        if !entry.file_type().is_file() {
            continue;
        }
        let p = entry.path();
        let rel = p
            .strip_prefix(&bundle)?
            .to_string_lossy()
            .replace('\\', "/");
        total_bytes += fs::metadata(p)?.len();
        files_map.insert(rel, sha256_file(p)?);
    }

    let manifest = json!({
        "version": version,
        "platform": env::consts::OS,
        "arch": env::consts::ARCH,
        "python_source_files": py_count,
        "file_count": files_map.len(),
        "total_bytes": total_bytes,
        "files": files_map,
    });
    fs::write(
        bundle.join("build-manifest.json"),
        format!("{}\n", serde_json::to_string_pretty(&manifest)?),
    )?;

    println!(
        "[完成] 已生成目录包 {}（版本 {version}，{} 个文件，{:.2} MB）",
        bundle.display(),
        files_map.len(),
        total_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

fn find_iscc(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p);
        }
        bail!("指定的 ISCC.exe 不存在：{}", p.display());
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join("ISCC.exe");
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    for var in ["LOCALAPPDATA", "ProgramFiles(x86)", "ProgramFiles"] {
        if let Ok(base) = env::var(var) {
            let root = if var == "LOCALAPPDATA" {
                PathBuf::from(base).join("Programs")
            } else {
                PathBuf::from(base)
            };
            let cand = root.join("Inno Setup 6").join("ISCC.exe");
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    bail!("未找到 Inno Setup 6（ISCC.exe），请安装或通过 --iscc 指定路径")
}

fn cmd_installer(iscc: Option<PathBuf>, bundle_dir: Option<PathBuf>) -> Result<()> {
    if !cfg!(windows) {
        bail!("Windows 安装包请在 Windows 上构建");
    }
    let root = repo_root()?;
    let version = read_workspace_version(&root)?;
    let bundle = bundle_dir.unwrap_or_else(|| root.join("dist").join("vtools"));
    if !bundle.join("vtools.exe").is_file()
        || !bundle.join("tool-sources").join("python").join("cli.py").is_file()
    {
        bail!("缺少目录包 {}；请先运行 cargo xtask bundle", bundle.display());
    }
    let out_dir = bundle
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| root.join("dist"));
    let iss_file = root.join("packaging").join("vtools.iss");
    let icon_file = root
        .join("rust")
        .join("crates")
        .join("vtools-desktop")
        .join("assets")
        .join("vtools.ico");
    let compiler = find_iscc(iscc)?;

    let status = Command::new(&compiler)
        .arg(format!("/DAppVersion={version}"))
        .arg(format!("/DSourceDir={}", bundle.display()))
        .arg(format!("/DOutputDir={}", out_dir.display()))
        .arg(format!("/DIconFile={}", icon_file.display()))
        .arg(&iss_file)
        .current_dir(&root)
        .status()
        .with_context(|| format!("无法启动 {}", compiler.display()))?;
    if !status.success() {
        bail!("ISCC 编译失败，退出码：{:?}", status.code());
    }

    let filename = format!("vtools-{version}-windows-x64-setup.exe");
    let dest = out_dir.join(&filename);
    if !dest.is_file() {
        bail!("未找到预期安装包输出：{}", dest.display());
    }
    let digest = sha256_file(&dest)?;
    let sidecar = out_dir.join(format!("{filename}.sha256"));
    fs::write(&sidecar, format_sha256_sidecar(&digest, &filename))?;
    let size_mb = fs::metadata(&dest)?.len() as f64 / (1024.0 * 1024.0);
    println!("[完成] 安装包：{}（{size_mb:.2} MB）", dest.display());
    println!("[完成] 校验文件：{}（sha256={digest}）", sidecar.display());
    Ok(())
}

#[cfg(unix)]
fn normalize_unix_modes(stage: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    for entry in WalkDir::new(stage).into_iter().filter_map(Result::ok) {
        let p = entry.path();
        if entry.file_type().is_symlink() {
            continue;
        }
        let mut perms = fs::metadata(p)?.permissions();
        if entry.file_type().is_dir() {
            perms.set_mode(0o755);
        } else {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            let is_exec = perms.mode() & 0o100 != 0 || matches!(name, "vtools" | "vtools-core");
            perms.set_mode(if is_exec { 0o755 } else { 0o644 });
        }
        fs::set_permissions(p, perms)?;
    }
    Ok(())
}

fn render_deb_control(version: &str, target_arch: &str) -> String {
    format!(
        "Package: vtools\n\
Version: {version}\n\
Architecture: {target_arch}\n\
Maintainer: xyzkioo\n\
Section: science\n\
Priority: optional\n\
Depends: libwebkit2gtk-4.1-0, libgtk-3-0t64 | libgtk-3-0\n\
Description: Visual model workbench\n\
{indent}Lightweight native Rust workbench for model diagnostics, visualization, benchmarks, and conversion.\n",
        indent = " ",
    )
}

fn cmd_deb(arch: Option<String>, bundle_dir: Option<PathBuf>) -> Result<()> {
    #[cfg(not(unix))]
    {
        let _ = (arch, bundle_dir);
        bail!(".deb 必须在 Linux 上构建");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let root = repo_root()?;
        let version = read_workspace_version(&root)?;
        let bundle = bundle_dir.unwrap_or_else(|| root.join("dist").join("vtools"));
        if !bundle.join("vtools").is_file()
            || !bundle.join("tool-sources").join("python").join("cli.py").is_file()
        {
            bail!("缺少目录包 {}；请先运行 cargo xtask bundle", bundle.display());
        }
        let target_arch = match arch {
            Some(a) => a,
            None => {
                let out = Command::new("dpkg")
                    .arg("--print-architecture")
                    .output()
                    .context("未找到 dpkg")?;
                String::from_utf8_lossy(&out.stdout).trim().to_string()
            }
        };
        if target_arch.is_empty() {
            bail!("无法确定 Debian 架构");
        }
        let out_dir = bundle
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| root.join("dist"));
        fs::create_dir_all(&out_dir)?;

        let stage = out_dir.join(format!(".vtools-deb-stage-{version}"));
        if stage.exists() {
            fs::remove_dir_all(&stage)?;
        }
        fs::create_dir_all(stage.join("opt").join("vtools"))?;
        fs::set_permissions(&stage, fs::Permissions::from_mode(0o755))?;

        for entry in WalkDir::new(&bundle).into_iter().filter_map(Result::ok) {
            let p = entry.path();
            let rel = p.strip_prefix(&bundle)?;
            if rel.as_os_str().is_empty() {
                continue;
            }
            if entry.file_type().is_file() {
                copy_file_clean(p, &stage.join("opt").join("vtools").join(rel))?;
            }
        }

        let desktop_dst = stage
            .join("usr")
            .join("share")
            .join("applications")
            .join("vtools.desktop");
        copy_file_clean(&root.join("packaging").join("vtools.desktop"), &desktop_dst)?;

        let icon_src = root
            .join("rust")
            .join("crates")
            .join("vtools-desktop")
            .join("assets")
            .join("vtools.svg");
        let icon_dst = stage
            .join("usr")
            .join("share")
            .join("icons")
            .join("hicolor")
            .join("scalable")
            .join("apps")
            .join("vtools.svg");
        copy_file_clean(&icon_src, &icon_dst)?;

        let debian = stage.join("DEBIAN");
        fs::create_dir_all(&debian)?;
        let control = render_deb_control(&version, &target_arch);
        fs::write(debian.join("control"), control)?;
        normalize_unix_modes(&stage)?;

        let filename = format!("vtools_{version}_{target_arch}.deb");
        let tmp_deb = out_dir.join(format!(".{filename}.tmp"));
        let final_deb = out_dir.join(&filename);
        let status = Command::new("dpkg-deb")
            .args(["--build", "--root-owner-group"])
            .arg(&stage)
            .arg(&tmp_deb)
            .status()
            .context("执行 dpkg-deb 失败")?;
        let _ = fs::remove_dir_all(&stage);
        if !status.success() {
            let _ = fs::remove_file(&tmp_deb);
            bail!("dpkg-deb 构建失败，退出码：{:?}", status.code());
        }
        fs::rename(&tmp_deb, &final_deb)?;

        let digest = sha256_file(&final_deb)?;
        let sidecar = out_dir.join(format!("{filename}.sha256"));
        fs::write(&sidecar, format_sha256_sidecar(&digest, &filename))?;
        println!("[完成] Debian 包：{}", final_deb.display());
        println!("[完成] 校验文件：{}（sha256={digest}）", sidecar.display());
        Ok(())
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::SyncVersion { version } => cmd_sync_version(&version),
        Commands::Bundle {
            profile_dir,
            output_dir,
        } => cmd_bundle(profile_dir, output_dir),
        Commands::Installer { iscc, bundle_dir } => cmd_installer(iscc, bundle_dir),
        Commands::Deb { arch, bundle_dir } => cmd_deb(arch, bundle_dir),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_version_updates_cargo_toml_and_package_json() {
        let cargo = "[workspace]\nmembers = []\n\n[workspace.package]\nversion = \"0.5.15\"\nedition = \"2021\"\n";
        let updated = update_cargo_version(cargo, "0.6.1").unwrap();
        assert!(updated.contains("version = \"0.6.1\""));
        assert!(updated.contains("edition = \"2021\""));

        let pkg = "{\n  \"name\": \"vtools-workbench\",\n  \"version\": \"0.5.15\"\n}\n";
        let pkg_updated = update_package_json_version(pkg, "0.6.1").unwrap();
        let val: Value = serde_json::from_str(&pkg_updated).unwrap();
        assert_eq!(val["version"], "0.6.1");
    }

    #[test]
    fn python_bundle_filter_skips_caches() {
        assert!(should_skip_python_entry(Path::new("runtime/__pycache__/a.cpython-310.pyc")));
        assert!(should_skip_python_entry(Path::new("foo.pyo")));
        assert!(should_skip_python_entry(Path::new(".pytest_cache/v/cache")));
        assert!(!should_skip_python_entry(Path::new("transform/k230_studio.py")));
        assert!(!should_skip_python_entry(Path::new("diagnostics/config/config.yaml")));
    }

    #[test]
    fn sha256_sidecar_matches_updater_expectation() {
        let digest = "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF";
        let text = format_sha256_sidecar(digest, "vtools-0.6.0-windows-x64-setup.exe");
        assert_eq!(
            text,
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef  vtools-0.6.0-windows-x64-setup.exe\n"
        );
    }

    #[test]
    fn deb_control_indents_extended_description() {
        let control = render_deb_control("0.6.0", "amd64");
        let lines: Vec<&str> = control.lines().collect();
        assert_eq!(lines[7], "Description: Visual model workbench");
        assert!(
            lines[8].starts_with(" Lightweight "),
            "unexpected line 9: {:?}",
            lines[8]
        );
        assert!(control.ends_with('\n'));
    }
}
