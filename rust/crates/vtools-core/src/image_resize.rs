use std::collections::HashSet;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, GenericImageView, ImageDecoder, ImageFormat, ImageReader, RgbImage};
use rayon::prelude::*;
use walkdir::WalkDir;

use crate::util::{atomic_write_bytes, clean_abs_path, natural_cmp_path};

const RESIZE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "bmp", "gif", "tif", "tiff", "webp"];

#[derive(Debug, Clone)]
pub struct ImageResizeArgs {
    pub input: PathBuf,
    pub output_dir: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub mode: String,
    pub recursive: bool,
    pub overwrite: bool,
    pub output_format: String,
    pub jpeg_quality: u8,
}

fn is_supported_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| RESIZE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

fn collect_images(input_path: &Path, recursive: bool) -> Result<Vec<PathBuf>> {
    if input_path.is_file() {
        if !is_supported_image(input_path) {
            let ext = input_path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("");
            bail!("不支持的图片格式：.{ext}");
        }
        return Ok(vec![input_path.to_path_buf()]);
    }
    if !input_path.is_dir() {
        bail!("输入路径不存在：{}", input_path.display());
    }
    let walker = if recursive {
        WalkDir::new(input_path)
    } else {
        WalkDir::new(input_path).max_depth(1)
    };
    let mut files: Vec<PathBuf> = walker
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file() && is_supported_image(e.path()))
        .map(|e| e.into_path())
        .collect();
    files.sort_by(|a, b| natural_cmp_path(a, b));
    Ok(files)
}

pub fn run_image_resize(args: &ImageResizeArgs) -> Result<usize> {
    if args.width == 0 || args.height == 0 {
        bail!("width 和 height 必须大于 0");
    }
    if args.jpeg_quality > 100 {
        bail!("jpeg_quality 必须在 0-100 之间");
    }
    let mode = args.mode.to_ascii_lowercase();
    if !matches!(mode.as_str(), "fit" | "stretch" | "crop") {
        bail!("不支持的缩放方式：{mode}");
    }
    let output_format = args.output_format.to_ascii_lowercase();
    if !matches!(output_format.as_str(), "same" | "jpg" | "png" | "webp") {
        bail!("不支持的输出格式：{output_format}");
    }

    let input_path = fs::canonicalize(&args.input)
        .with_context(|| format!("输入路径不存在：{}", args.input.display()))?;
    let mut images = collect_images(&input_path, args.recursive)?;
    if images.is_empty() {
        println!("没有在 {} 找到图片。", clean_abs_path(&input_path));
        return Ok(0);
    }

    let output_dir = match &args.output_dir {
        Some(p) => {
            if p.is_absolute() {
                p.clone()
            } else {
                std::env::current_dir()?.join(p)
            }
        }
        None => {
            if input_path.is_file() {
                input_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("resized")
            } else {
                input_path.join("resized")
            }
        }
    };
    let output_dir_norm = fs::canonicalize(&output_dir).unwrap_or_else(|_| output_dir.clone());
    if output_dir_norm == input_path || input_path.starts_with(&output_dir_norm) {
        bail!("输出目录不能是输入目录本身或其父目录");
    }
    if input_path.is_dir() {
        images.retain(|src| !src.starts_with(&output_dir_norm));
    }

    // Build and validate entire plan BEFORE writing any files (no partial clobber on collision)
    let mut plan: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(images.len());
    let mut targets: HashSet<String> = HashSet::new();
    for source in images {
        let rel = if input_path.is_file() {
            PathBuf::from(source.file_name().unwrap_or_default())
        } else {
            source.strip_prefix(&input_path).unwrap_or(&source).to_path_buf()
        };
        let target = if output_format != "same" {
            output_dir.join(rel.with_extension(&output_format))
        } else {
            output_dir.join(rel)
        };
        let key = target.to_string_lossy().to_ascii_lowercase();
        if !targets.insert(key) {
            bail!(
                "多张输入图片会写入同一输出文件：{}；请保留原格式或先调整文件名",
                target.display()
            );
        }
        if target.exists() && !args.overwrite {
            bail!("输出文件已存在（可加 --overwrite）：{}", target.display());
        }
        plan.push((source, target));
    }

    // Multi-threaded SIMD resize + atomic persist
    let results: Result<Vec<(PathBuf, PathBuf, u32, u32)>> = plan
        .par_iter()
        .map(|(source, target)| {
            let (out_w, out_h) = resize_and_save_one(
                source,
                target,
                args.width,
                args.height,
                &mode,
                &output_format,
                args.jpeg_quality,
            )?;
            Ok((source.clone(), target.clone(), out_w, out_h))
        })
        .collect();

    let completed = results?;
    for (source, target, w, h) in &completed {
        println!(
            "完成：{} -> {}（{w}x{h}）",
            clean_abs_path(source),
            clean_abs_path(target)
        );
    }
    println!(
        "共处理 {} 张图片，输出目录：{}",
        completed.len(),
        clean_abs_path(&output_dir)
    );
    Ok(completed.len())
}

fn resize_and_save_one(
    source: &Path,
    target: &Path,
    target_w: u32,
    target_h: u32,
    mode: &str,
    output_format: &str,
    jpeg_quality: u8,
) -> Result<(u32, u32)> {
    let reader = ImageReader::open(source)
        .with_context(|| format!("无法打开图片：{}", source.display()))?
        .with_guessed_format()?;
    let source_fmt = reader.format();
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder)?;
    if let Some(orient) = orientation {
        img.apply_orientation(orient);
    }

    let resized = resize_dynamic_simd(&img, target_w, target_h, mode)?;
    let (out_w, out_h) = resized.dimensions();

    let fmt = resolve_output_format(output_format, source_fmt, target)?;
    let encoded = encode_image(&resized, fmt, jpeg_quality)?;
    atomic_write_bytes(target, &encoded)?;
    Ok((out_w, out_h))
}

fn resize_dynamic_simd(
    img: &DynamicImage,
    target_w: u32,
    target_h: u32,
    mode: &str,
) -> Result<DynamicImage> {
    let (src_w, src_h) = img.dimensions();
    if src_w == 0 || src_h == 0 {
        bail!("图像尺寸为 0");
    }

    let (work_img, dst_w, dst_h) = match mode {
        "stretch" => (img.clone(), target_w, target_h),
        "crop" => {
            // Center-crop to target aspect ratio before SIMD resize
            let target_ratio = target_w as f64 / target_h as f64;
            let src_ratio = src_w as f64 / src_h as f64;
            let (crop_w, crop_h) = if src_ratio > target_ratio {
                (((src_h as f64 * target_ratio).round() as u32).clamp(1, src_w), src_h)
            } else {
                (src_w, ((src_w as f64 / target_ratio).round() as u32).clamp(1, src_h))
            };
            let x = (src_w - crop_w) / 2;
            let y = (src_h - crop_h) / 2;
            (img.crop_imm(x, y, crop_w, crop_h), target_w, target_h)
        }
        _ => {
            // fit / contain keeping aspect ratio
            let scale = (target_w as f64 / src_w as f64).min(target_h as f64 / src_h as f64);
            let nw = ((src_w as f64 * scale).round() as u32).max(1);
            let nh = ((src_h as f64 * scale).round() as u32).max(1);
            (img.clone(), nw, nh)
        }
    };

    let has_alpha = work_img.color().has_alpha();
    let opts = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3));
    let mut resizer = Resizer::new();

    if has_alpha {
        let rgba = work_img.to_rgba8();
        let (rw, rh) = rgba.dimensions();
        let src_fir = FirImage::from_vec_u8(rw, rh, rgba.into_raw(), PixelType::U8x4)?;
        let mut dst_fir = FirImage::new(dst_w, dst_h, PixelType::U8x4);
        resizer.resize(&src_fir, &mut dst_fir, Some(&opts))?;
        let out = image::RgbaImage::from_raw(dst_w, dst_h, dst_fir.into_vec())
            .context("重建 RGBA 图像失败")?;
        Ok(DynamicImage::ImageRgba8(out))
    } else {
        let rgb = work_img.to_rgb8();
        let (rw, rh) = rgb.dimensions();
        let src_fir = FirImage::from_vec_u8(rw, rh, rgb.into_raw(), PixelType::U8x3)?;
        let mut dst_fir = FirImage::new(dst_w, dst_h, PixelType::U8x3);
        resizer.resize(&src_fir, &mut dst_fir, Some(&opts))?;
        let out = RgbImage::from_raw(dst_w, dst_h, dst_fir.into_vec())
            .context("重建 RGB 图像失败")?;
        Ok(DynamicImage::ImageRgb8(out))
    }
}

fn resolve_output_format(
    output_format: &str,
    source_fmt: Option<ImageFormat>,
    target: &Path,
) -> Result<ImageFormat> {
    match output_format {
        "jpg" | "jpeg" => Ok(ImageFormat::Jpeg),
        "png" => Ok(ImageFormat::Png),
        "webp" => Ok(ImageFormat::WebP),
        _ => {
            if let Some(fmt) = source_fmt {
                return Ok(fmt);
            }
            ImageFormat::from_path(target).context("无法识别输出图片格式")
        }
    }
}

fn composite_alpha_on_white(img: &DynamicImage) -> RgbImage {
    if !img.color().has_alpha() {
        return img.to_rgb8();
    }
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    for (src, dst) in rgba.pixels().zip(out.pixels_mut()) {
        let a = u16::from(src[3]);
        let inv = 255 - a;
        dst[0] = ((u16::from(src[0]) * a + 255 * inv + 127) / 255) as u8;
        dst[1] = ((u16::from(src[1]) * a + 255 * inv + 127) / 255) as u8;
        dst[2] = ((u16::from(src[2]) * a + 255 * inv + 127) / 255) as u8;
    }
    out
}

fn encode_image(img: &DynamicImage, fmt: ImageFormat, jpeg_quality: u8) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    match fmt {
        ImageFormat::Jpeg => {
            let rgb = composite_alpha_on_white(img);
            let mut enc = JpegEncoder::new_with_quality(&mut buf, jpeg_quality);
            enc.encode_image(&rgb)?;
        }
        other => {
            let mut cursor = Cursor::new(&mut buf);
            img.write_to(&mut cursor, other)?;
        }
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composites_transparent_pixels_onto_white_for_jpeg() {
        let mut rgba = image::RgbaImage::new(4, 4);
        for px in rgba.pixels_mut() {
            *px = image::Rgba([255, 0, 0, 0]); // fully transparent red
        }
        let rgb = composite_alpha_on_white(&DynamicImage::ImageRgba8(rgba));
        assert_eq!(rgb.get_pixel(0, 0).0, [255, 255, 255]);
    }
}
