use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{anyhow, bail, Context, Result};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{ColorType, ImageEncoder, RgbImage};
use serde_json::json;
use walkdir::WalkDir;

use crate::perceptual::{compute_dhash64, compute_laplacian_sharpness, hamming_distance};
use crate::util::{atomic_write_bytes, atomic_write_text, clean_abs_path, natural_cmp_path, sha256_hex};

pub const VIDEO_EXTENSIONS: &[&str] = &["mp4", "avi", "mov", "mkv", "flv", "wmv", "webm", "m4v", "ts"];

#[derive(Debug, Clone)]
pub struct VideoExtractArgs {
    pub input: PathBuf,
    pub output_dir: Option<PathBuf>,
    pub every_n: usize,
    pub start_frame: usize,
    pub end_frame: Option<usize>,
    pub recursive: bool,
    pub extension: String,
    pub jpeg_quality: u8,
    pub overwrite: bool,
    pub smart: bool,
    pub dedup_hamming: Option<u32>,
    pub min_sharpness: Option<f64>,
    pub naming: String,
    pub prefix: Option<String>,
}

#[derive(Debug, Clone)]
pub struct VideoProbe {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub total_frames: u64,
}

#[derive(Debug, Clone)]
pub struct ExtractionSummary {
    pub video: PathBuf,
    pub output_dir: PathBuf,
    pub saved: usize,
    pub skipped_blur: usize,
    pub skipped_dup: usize,
    pub seen_frames: usize,
    pub fps: f64,
}

fn find_exe_in_path(name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    let exts: Vec<String> = if cfg!(windows) {
        vec![".exe".to_string(), ".cmd".to_string(), ".bat".to_string()]
    } else {
        vec![String::new()]
    };
    for dir in env::split_paths(&path_var) {
        for ext in &exts {
            let cand = dir.join(format!("{name}{ext}"));
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// Auto-discover ffmpeg (and optional sibling ffprobe) across env vars, PATH, and WinGet folders.
pub fn find_ffmpeg() -> Option<(PathBuf, Option<PathBuf>)> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(explicit) = env::var("VTOOLS_FFMPEG") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            candidates.push(p);
        }
    }
    if let Some(p) = find_exe_in_path("ffmpeg") {
        candidates.push(p);
    }
    #[cfg(windows)]
    {
        if let Ok(local) = env::var("LOCALAPPDATA") {
            let winget_pkgs = PathBuf::from(local).join("Microsoft").join("WinGet").join("Packages");
            if winget_pkgs.is_dir() {
                for entry in WalkDir::new(&winget_pkgs).max_depth(4).into_iter().filter_map(Result::ok) {
                    if entry.file_type().is_file()
                        && entry
                            .file_name()
                            .to_string_lossy()
                            .eq_ignore_ascii_case("ffmpeg.exe")
                    {
                        candidates.push(entry.into_path());
                    }
                }
            }
        }
        for fixed in [
            r"C:\ffmpeg\bin\ffmpeg.exe",
            r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
        ] {
            let p = PathBuf::from(fixed);
            if p.is_file() {
                candidates.push(p);
            }
        }
    }
    #[cfg(not(windows))]
    {
        for fixed in ["/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/opt/homebrew/bin/ffmpeg"] {
            let p = PathBuf::from(fixed);
            if p.is_file() {
                candidates.push(p);
            }
        }
    }

    let ffmpeg = candidates.into_iter().next()?;
    let probe_name = if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" };
    let ffprobe = ffmpeg
        .parent()
        .map(|d| d.join(probe_name))
        .filter(|p| p.is_file())
        .or_else(|| find_exe_in_path("ffprobe"));
    Some((ffmpeg, ffprobe))
}

fn is_video_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| VIDEO_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

fn collect_videos(input: &Path, recursive: bool) -> Result<Vec<PathBuf>> {
    if input.is_file() {
        if !is_video_path(input) {
            bail!(
                "不支持的视频格式：{}",
                input.extension().and_then(|e| e.to_str()).unwrap_or("无扩展名")
            );
        }
        return Ok(vec![input.to_path_buf()]);
    }
    if !input.is_dir() {
        bail!("输入路径不存在或不是文件/目录：{}", input.display());
    }
    let mut videos = Vec::new();
    let max_depth = if recursive { usize::MAX } else { 1 };
    for entry in WalkDir::new(input)
        .max_depth(max_depth)
        .into_iter()
        .filter_map(Result::ok)
    {
        if entry.file_type().is_file() && is_video_path(entry.path()) {
            videos.push(entry.into_path());
        }
    }
    videos.sort_by(|a, b| natural_cmp_path(a, b));
    Ok(videos)
}

fn normalize_ext(raw: &str) -> Result<String> {
    let lower = raw.trim().to_ascii_lowercase();
    let with_dot = if lower.starts_with('.') {
        lower
    } else {
        format!(".{lower}")
    };
    if !matches!(with_dot.as_str(), ".jpg" | ".jpeg" | ".png") {
        bail!("--extension 只支持 jpg、jpeg、png");
    }
    Ok(with_dot)
}

fn build_output_dir(video: &Path, input: &Path, output_dir: Option<&Path>, multiple: bool) -> PathBuf {
    let stem = video.file_stem().and_then(|s| s.to_str()).unwrap_or("video");
    let ext = video.extension().and_then(|s| s.to_str()).unwrap_or("");
    let tag = if ext.is_empty() {
        stem.to_string()
    } else {
        format!("{stem}_{ext}")
    };
    match output_dir {
        None => video.parent().unwrap_or_else(|| Path::new(".")).join(format!("{tag}_frames")),
        Some(out) if multiple => {
            let rel_parent = if input.is_dir() {
                video.strip_prefix(input).ok().and_then(Path::parent).unwrap_or_else(|| Path::new(""))
            } else {
                Path::new("")
            };
            out.join(rel_parent).join(tag)
        }
        Some(out) => out.to_path_buf(),
    }
}

fn parse_fps_fraction(raw: &str) -> f64 {
    if let Some((num, den)) = raw.split_once('/') {
        let n = num.trim().parse::<f64>().unwrap_or(0.0);
        let d = den.trim().parse::<f64>().unwrap_or(1.0);
        if d > 0.0 {
            return n / d;
        }
    }
    raw.trim().parse::<f64>().unwrap_or(0.0)
}

fn probe_video(ffprobe: Option<&Path>, video: &Path) -> Result<VideoProbe> {
    let Some(probe_bin) = ffprobe else {
        bail!("未找到 ffprobe，无法探测视频分辨率");
    };
    let out = Command::new(probe_bin)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
        ])
        .arg(video)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("运行 ffprobe 失败：{}", probe_bin.display()))?;
    if !out.status.success() {
        bail!(
            "ffprobe 解析视频失败：{}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let val: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let stream = val
        .get("streams")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .ok_or_else(|| anyhow!("视频中未找到视频轨：{}", video.display()))?;
    let width = stream.get("width").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let height = stream.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let fps = stream
        .get("r_frame_rate")
        .and_then(|v| v.as_str())
        .map(parse_fps_fraction)
        .unwrap_or(0.0);
    let total_frames = stream
        .get("nb_frames")
        .and_then(|v| v.as_str().and_then(|s| s.parse::<u64>().ok()).or_else(|| v.as_u64()))
        .unwrap_or(0);
    if width == 0 || height == 0 {
        bail!("视频尺寸无效：{width}x{height}");
    }
    Ok(VideoProbe {
        width,
        height,
        fps,
        total_frames,
    })
}

fn next_sequence_index(output_dir: &Path, prefix: &str) -> usize {
    let mut next_idx = 0usize;
    let pat = format!("{prefix}_");
    if let Ok(entries) = fs::read_dir(output_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                if let Some(rest) = stem.strip_prefix(&pat) {
                    if let Ok(num) = rest.parse::<usize>() {
                        next_idx = next_idx.max(num + 1);
                    }
                }
            }
        }
    }
    next_idx
}

fn make_frame_filename(
    naming: &str,
    prefix: &str,
    video_tag: &str,
    seq: usize,
    frame_index: usize,
    ext: &str,
) -> String {
    match naming {
        "legacy" => format!("frame_{frame_index:08}{ext}"),
        "video_prefix" => format!("{video_tag}_{frame_index:06}{ext}"),
        "append" => format!("{prefix}_{seq:05}{ext}"),
        _ => {
            if !prefix.is_empty() {
                format!("{prefix}_{seq:05}{ext}")
            } else {
                format!("{video_tag}_{frame_index:06}{ext}")
            }
        }
    }
}

fn encode_rgb(img: &RgbImage, ext: &str, jpeg_quality: u8) -> Result<Vec<u8>> {
    let (w, h) = img.dimensions();
    let mut buf = Vec::new();
    if matches!(ext, ".jpg" | ".jpeg") {
        let mut enc = JpegEncoder::new_with_quality(&mut buf, jpeg_quality);
        enc.encode(img.as_raw(), w, h, ColorType::Rgb8.into())?;
    } else {
        let enc = PngEncoder::new(&mut buf);
        enc.write_image(img.as_raw(), w, h, ColorType::Rgb8.into())?;
    }
    Ok(buf)
}

fn short_video_tag(video: &Path) -> String {
    let raw_stem = video.file_stem().and_then(|s| s.to_str()).unwrap_or("vid");
    let clean: String = raw_stem
        .chars()
        .take(16)
        .map(|c| if c.is_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    let hash_src = format!("{}", clean_abs_path(video));
    let short_hash = &sha256_hex(hash_src.as_bytes())[..6];
    format!("{clean}_{short_hash}")
}

fn extract_single_video(
    ffmpeg: &Path,
    ffprobe: Option<&Path>,
    video: &Path,
    output_dir: &Path,
    args: &VideoExtractArgs,
    ext: &str,
) -> Result<ExtractionSummary> {
    let probe = probe_video(ffprobe, video)?;
    let frame_bytes = probe.width as usize * probe.height as usize * 3;
    fs::create_dir_all(output_dir)?;

    let dedup_hamming = args.dedup_hamming.unwrap_or(if args.smart { 4 } else { 0 });
    let min_sharpness = args.min_sharpness.unwrap_or(if args.smart { 25.0 } else { 0.0 });
    let smart_active = args.smart || dedup_hamming > 0 || min_sharpness > 0.0;

    let eff_naming = if args.naming == "auto" {
        if args.prefix.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false) {
            "append"
        } else {
            "video_prefix"
        }
    } else {
        args.naming.as_str()
    };
    let prefix = args.prefix.as_deref().unwrap_or("frame").trim().to_string();
    let vtag = short_video_tag(video);
    let mut seq = if !args.overwrite && matches!(eff_naming, "append") {
        next_sequence_index(output_dir, &prefix)
    } else {
        0
    };

    let mut child = Command::new(ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(video)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("启动 ffmpeg 失败：{}", ffmpeg.display()))?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("无法读取 ffmpeg 输出流"))?;

    let mut frame_buf = vec![0u8; frame_bytes];
    let mut frame_index = 0usize;
    let mut seen_frames = 0usize;
    let mut saved = 0usize;
    let mut skipped_blur = 0usize;
    let mut skipped_dup = 0usize;
    let mut kept_hashes: Vec<u64> = Vec::new();
    let mut manifest_items: Vec<serde_json::Value> = Vec::new();

    // Window buffer keeps the sharpest frame seen inside the current `every_n` frame window
    let mut best_in_window: Option<(usize, f64, RgbImage)> = None;
    let mut window_has_frame = false;

    let flush_window = |best: &mut Option<(usize, f64, RgbImage)>,
                        has_any: &mut bool,
                        kept_hashes: &mut Vec<u64>,
                        saved: &mut usize,
                        skipped_blur: &mut usize,
                        skipped_dup: &mut usize,
                        seq: &mut usize,
                        manifest_items: &mut Vec<serde_json::Value>|
     -> Result<()> {
        if !*has_any {
            return Ok(());
        }
        *has_any = false;
        let Some((idx, sharp, img)) = best.take() else {
            *skipped_blur += 1;
            return Ok(());
        };
        let hash = if dedup_hamming > 0 || args.smart {
            Some(compute_dhash64(&img))
        } else {
            None
        };
        if dedup_hamming > 0 {
            if let Some(h) = hash {
                if kept_hashes.iter().any(|&prev| hamming_distance(prev, h) <= dedup_hamming) {
                    *skipped_dup += 1;
                    return Ok(());
                }
            }
        }
        let fname = make_frame_filename(eff_naming, &prefix, &vtag, *seq, idx, ext);
        let dest = output_dir.join(&fname);
        if dest.exists() && !args.overwrite {
            bail!("输出文件已存在（可加 --overwrite 覆盖，或使用 --naming auto/append）：{}", dest.display());
        }
        let encoded = encode_rgb(&img, ext, args.jpeg_quality)?;
        atomic_write_bytes(&dest, &encoded)?;
        if let Some(h) = hash {
            kept_hashes.push(h);
        }
        *saved += 1;
        *seq += 1;
        if smart_active {
            manifest_items.push(json!({
                "file": fname,
                "source_frame": idx,
                "sharpness": (sharp * 100.0).round() / 100.0,
                "dhash": hash.map(|v| format!("{v:016x}")),
            }));
        }
        Ok(())
    };

    loop {
        match stdout.read_exact(&mut frame_buf) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(err) => return Err(err).context("读取 ffmpeg 视频帧失败"),
        }
        if let Some(end) = args.end_frame {
            if frame_index > end {
                break;
            }
        }
        if frame_index >= args.start_frame {
            seen_frames += 1;
            let rel = frame_index - args.start_frame;
            let in_window_pos = rel % args.every_n;

            if !smart_active {
                if in_window_pos == 0 {
                    let img = RgbImage::from_raw(probe.width, probe.height, frame_buf.clone())
                        .ok_or_else(|| anyhow!("构建 RGB 帧失败"))?;
                    let fname = make_frame_filename(eff_naming, &prefix, &vtag, seq, frame_index, ext);
                    let dest = output_dir.join(&fname);
                    if dest.exists() && !args.overwrite {
                        bail!("输出文件已存在（可加 --overwrite 覆盖，或使用 --naming auto/append）：{}", dest.display());
                    }
                    let encoded = encode_rgb(&img, ext, args.jpeg_quality)?;
                    atomic_write_bytes(&dest, &encoded)?;
                    saved += 1;
                    seq += 1;
                }
            } else {
                if in_window_pos == 0 && window_has_frame {
                    flush_window(
                        &mut best_in_window,
                        &mut window_has_frame,
                        &mut kept_hashes,
                        &mut saved,
                        &mut skipped_blur,
                        &mut skipped_dup,
                        &mut seq,
                        &mut manifest_items,
                    )?;
                }
                window_has_frame = true;
                let img = RgbImage::from_raw(probe.width, probe.height, frame_buf.clone())
                    .ok_or_else(|| anyhow!("构建 RGB 帧失败"))?;
                let sharp = compute_laplacian_sharpness(&img);
                if sharp >= min_sharpness {
                    let replace = match &best_in_window {
                        None => true,
                        Some((_, best_sharp, _)) => sharp > *best_sharp,
                    };
                    if replace {
                        best_in_window = Some((frame_index, sharp, img));
                    }
                }
            }
        }
        frame_index += 1;
    }

    if smart_active && window_has_frame {
        flush_window(
            &mut best_in_window,
            &mut window_has_frame,
            &mut kept_hashes,
            &mut saved,
            &mut skipped_blur,
            &mut skipped_dup,
            &mut seq,
            &mut manifest_items,
        )?;
    }

    let _ = child.kill();
    let _ = child.wait();

    if smart_active {
        let manifest_path = output_dir.join("ingest_manifest.json");
        let manifest = json!({
            "video": clean_abs_path(video),
            "output_dir": clean_abs_path(output_dir),
            "every_n": args.every_n,
            "dedup_hamming": dedup_hamming,
            "min_sharpness": min_sharpness,
            "naming": eff_naming,
            "seen_frames": seen_frames,
            "saved": saved,
            "skipped_blur": skipped_blur,
            "skipped_dup": skipped_dup,
            "frames": manifest_items,
        });
        atomic_write_text(&manifest_path, &(serde_json::to_string_pretty(&manifest)? + "\n"))?;
    }

    if saved == 0 && !smart_active {
        bail!("视频未能解码出目标帧：{}", video.display());
    }

    Ok(ExtractionSummary {
        video: video.to_path_buf(),
        output_dir: output_dir.to_path_buf(),
        saved,
        skipped_blur,
        skipped_dup,
        seen_frames,
        fps: probe.fps,
    })
}

pub fn run_video_extract(args: &VideoExtractArgs) -> Result<Vec<ExtractionSummary>> {
    if args.every_n < 1 {
        bail!("--every-n 必须是大于等于 1 的整数");
    }
    if let Some(end) = args.end_frame {
        if end < args.start_frame {
            bail!("--end-frame 不能小于 --start-frame");
        }
    }
    if args.jpeg_quality > 100 {
        bail!("--jpeg-quality 必须在 0-100 之间");
    }
    let ext = normalize_ext(&args.extension)?;
    let (ffmpeg, ffprobe) = find_ffmpeg().ok_or_else(|| {
        anyhow!("未找到 FFmpeg；请安装 FFmpeg（winget install Gyan.FFmpeg）或设置 VTOOLS_FFMPEG")
    })?;
    let videos = collect_videos(&args.input, args.recursive)?;
    if videos.is_empty() {
        bail!("没有找到支持的视频文件：{}", args.input.display());
    }

    let multiple = videos.len() > 1;
    let mut results = Vec::new();
    for video in &videos {
        let out_dir = build_output_dir(video, &args.input, args.output_dir.as_deref(), multiple);
        let summary = extract_single_video(&ffmpeg, ffprobe.as_deref(), video, &out_dir, args, &ext)?;
        if args.smart || args.dedup_hamming.unwrap_or(0) > 0 || args.min_sharpness.unwrap_or(0.0) > 0.0 {
            println!(
                "完成：{} -> {}，保存 {} 帧（跳过相似帧 {} 帧，剔除模糊帧 {} 帧，共扫描 {} 帧，FPS：{:.3}）",
                clean_abs_path(&summary.video),
                clean_abs_path(&summary.output_dir),
                summary.saved,
                summary.skipped_dup,
                summary.skipped_blur,
                summary.seen_frames,
                summary.fps
            );
        } else {
            println!(
                "完成：{} -> {}，保存 {} 帧（共扫描 {} 帧，FPS：{:.3}）",
                clean_abs_path(&summary.video),
                clean_abs_path(&summary.output_dir),
                summary.saved,
                summary.seen_frames,
                summary.fps
            );
        }
        println!("输出目录：{}", clean_abs_path(&summary.output_dir));
        results.push(summary);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn sequence_naming_continues_without_collision() {
        let tmp = TempDir::new().unwrap();
        fs::write(tmp.path().join("08_00000.jpg"), b"a").unwrap();
        fs::write(tmp.path().join("08_00007.jpg"), b"b").unwrap();
        assert_eq!(next_sequence_index(tmp.path(), "08"), 8);
        assert_eq!(
            make_frame_filename("append", "08", "vid_123456", 8, 40, ".jpg"),
            "08_00008.jpg"
        );
        assert_eq!(
            make_frame_filename("video_prefix", "", "clip_abcdef", 0, 12, ".jpg"),
            "clip_abcdef_000012.jpg"
        );
        assert_eq!(
            make_frame_filename("legacy", "", "clip_abcdef", 0, 12, ".jpg"),
            "frame_00000012.jpg"
        );
    }
}
