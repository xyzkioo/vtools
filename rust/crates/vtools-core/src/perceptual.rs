use image::RgbImage;

/// Compute a 64-bit horizontal difference hash (dHash) over a 9x8 area-averaged luminance grid.
/// Resilient to minor JPEG recompression, slight brightness shifts, and resizing.
pub fn compute_dhash64(rgb: &RgbImage) -> u64 {
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return 0;
    }
    let raw = rgb.as_raw();
    let stride = w as usize * 3;
    let mut grid = [0.0f64; 9 * 8];

    for gy in 0..8usize {
        let y0 = gy * h as usize / 8;
        let y1 = ((gy + 1) * h as usize / 8).max(y0 + 1).min(h as usize);
        for gx in 0..9usize {
            let x0 = gx * w as usize / 9;
            let x1 = ((gx + 1) * w as usize / 9).max(x0 + 1).min(w as usize);
            let mut sum = 0u64;
            let mut count = 0u64;
            for y in y0..y1 {
                let row = &raw[y * stride..];
                for x in x0..x1 {
                    let i = x * 3;
                    let r = row[i] as u64;
                    let g = row[i + 1] as u64;
                    let b = row[i + 2] as u64;
                    sum += (77 * r + 150 * g + 29 * b) >> 8;
                    count += 1;
                }
            }
            grid[gy * 9 + gx] = if count > 0 {
                sum as f64 / count as f64
            } else {
                0.0
            };
        }
    }

    let mut hash = 0u64;
    let mut bit = 0u32;
    for gy in 0..8usize {
        let row = &grid[gy * 9..];
        for gx in 0..8usize {
            if row[gx] > row[gx + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// Hamming distance between two 64-bit perceptual hashes (0 = perceptually identical, 64 = opposite).
#[inline]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Compute Laplacian variance sharpness score on an RGB image.
/// Automatically subsamples high-resolution images to ~640px scale so thresholds stay consistent
/// across 480p / 1080p / 4K inputs and evaluation stays sub-millisecond.
pub fn compute_laplacian_sharpness(rgb: &RgbImage) -> f64 {
    let (w, h) = rgb.dimensions();
    if w < 3 || h < 3 {
        return 0.0;
    }
    let step = (w.max(h) / 640).max(1) as usize;
    let sw = (w as usize + step - 1) / step;
    let sh = (h as usize + step - 1) / step;
    if sw < 3 || sh < 3 {
        return 0.0;
    }

    let raw = rgb.as_raw();
    let stride = w as usize * 3;
    let mut gray = vec![0.0f64; sw * sh];
    for sy in 0..sh {
        let y = (sy * step).min(h as usize - 1);
        let row = &raw[y * stride..];
        for sx in 0..sw {
            let x = (sx * step).min(w as usize - 1);
            let i = x * 3;
            let lum = (77u32 * row[i] as u32 + 150u32 * row[i + 1] as u32 + 29u32 * row[i + 2] as u32) >> 8;
            gray[sy * sw + sx] = lum as f64;
        }
    }

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut n = 0u64;
    for y in 1..(sh - 1) {
        let row_prev = &gray[(y - 1) * sw..];
        let row_curr = &gray[y * sw..];
        let row_next = &gray[(y + 1) * sw..];
        for x in 1..(sw - 1) {
            let lap = 4.0 * row_curr[x]
                - row_prev[x]
                - row_next[x]
                - row_curr[x - 1]
                - row_curr[x + 1];
            sum += lap;
            sum_sq += lap * lap;
            n += 1;
        }
    }
    if n == 0 {
        return 0.0;
    }
    let mean = sum / n as f64;
    (sum_sq / n as f64 - mean * mean).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn make_checker(w: u32, h: u32, cell: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let v = if ((x / cell) + (y / cell)) % 2 == 0 {
                235u8
            } else {
                20u8
            };
            Rgb([v, v, v])
        })
    }

    fn box_blur(src: &RgbImage, radius: i32) -> RgbImage {
        let (w, h) = src.dimensions();
        RgbImage::from_fn(w, h, |x, y| {
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            let mut c = 0u32;
            for dy in -radius..=radius {
                let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as u32;
                for dx in -radius..=radius {
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as u32;
                    let p = src.get_pixel(nx, ny);
                    sr += p[0] as u32;
                    sg += p[1] as u32;
                    sb += p[2] as u32;
                    c += 1;
                }
            }
            Rgb([(sr / c) as u8, (sg / c) as u8, (sb / c) as u8])
        })
    }

    #[test]
    fn sharpness_drops_drastically_after_blur() {
        let sharp = make_checker(160, 160, 8);
        let blurred = box_blur(&sharp, 4);
        let s_sharp = compute_laplacian_sharpness(&sharp);
        let s_blur = compute_laplacian_sharpness(&blurred);
        assert!(s_sharp > 500.0, "expected sharp score > 500, got {s_sharp}");
        assert!(
            s_sharp > s_blur * 10.0,
            "expected sharp ({s_sharp}) >> blur ({s_blur})"
        );
    }

    #[test]
    fn dhash_matches_perturbed_and_separates_distinct_images() {
        let img_a = RgbImage::from_fn(180, 160, |x, y| {
            let r = ((x * 255) / 180) as u8;
            let g = ((y * 255) / 160) as u8;
            let b = if (x / 30 + y / 30) % 2 == 0 { 40 } else { 200 };
            Rgb([r, g, b])
        });
        let img_a_shifted = RgbImage::from_fn(180, 160, |x, y| {
            let p = img_a.get_pixel(x, y);
            Rgb([
                p[0].saturating_add(10),
                p[1].saturating_add(10),
                p[2].saturating_add(10),
            ])
        });
        let img_b = RgbImage::from_fn(180, 160, |x, y| {
            let v = if x < 90 { 25 } else { 230 };
            let g = ((160 - y) * 255 / 160) as u8;
            Rgb([v, g, 255 - v])
        });

        let ha = compute_dhash64(&img_a);
        let ha2 = compute_dhash64(&img_a_shifted);
        let hb = compute_dhash64(&img_b);
        assert!(
            hamming_distance(ha, ha2) <= 2,
            "expected brightness-shifted clone distance <= 2, got {}",
            hamming_distance(ha, ha2)
        );
        assert!(
            hamming_distance(ha, hb) > 12,
            "expected distinct image distance > 12, got {}",
            hamming_distance(ha, hb)
        );
    }
}
