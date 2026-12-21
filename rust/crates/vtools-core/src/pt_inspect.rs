use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use flate2::read::DeflateDecoder;
use serde::{Deserialize, Serialize};

use crate::util::clean_abs_path;

const STANDARD_ROOT_MODULES: &[&str] = &[
    "torch",
    "ultralytics",
    "numpy",
    "collections",
    "builtins",
    "__builtin__",
    "copy_reg",
    "copyreg",
    "_codecs",
    "pathlib",
    "posixpath",
    "ntpath",
    "os",
    "functools",
    "typing",
    "math",
    "fractions",
    "decimal",
    "datetime",
    "argparse",
    "enum",
    "re",
    "io",
    "sys",
    "types",
    "operator",
    "itertools",
    "warnings",
    "__main__",
    "torchvision",
    "timm",
    "scipy",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PtInspectReport {
    pub weights_path: String,
    pub elapsed_ms: f64,
    pub format: String,
    pub pickle_entries: Vec<String>,
    pub standard_modules: Vec<String>,
    pub custom_modules: Vec<String>,
    pub resolved_module_dirs: BTreeMap<String, String>,
    pub unresolved_modules: Vec<String>,
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Locate and decompress `*/data.pkl` inside a PyTorch ZIP checkpoint without reading tensor blobs.
fn extract_pickle_from_zip(file: &mut File, file_len: u64) -> Result<(Vec<String>, Vec<Vec<u8>>)> {
    let tail_len = file_len.min(65557) as usize;
    file.seek(SeekFrom::Start(file_len - tail_len as u64))?;
    let mut tail = vec![0u8; tail_len];
    file.read_exact(&mut tail)?;

    // Scan backwards for End of Central Directory signature `PK\x05\x06`
    let mut eocd_pos = None;
    if tail.len() >= 22 {
        for i in (0..=(tail.len() - 22)).rev() {
            if tail[i..i + 4] == [0x50, 0x4b, 0x05, 0x06] {
                eocd_pos = Some(i);
                break;
            }
        }
    }
    let Some(eocd_idx) = eocd_pos else {
        bail!("未找到 ZIP 结尾目录（可能不是 PyTorch ZIP 格式权重）");
    };

    let mut total_entries = read_u16_le(&tail, eocd_idx + 10) as u64;
    let mut cd_size = read_u32_le(&tail, eocd_idx + 12) as u64;
    let mut cd_offset = read_u32_le(&tail, eocd_idx + 16) as u64;

    // Handle ZIP64 EOCD locator (`PK\x06\x07`) if present
    if (cd_offset == 0xFFFF_FFFF || cd_size == 0xFFFF_FFFF) && eocd_idx >= 20 {
        let loc_idx = eocd_idx - 20;
        if tail[loc_idx..loc_idx + 4] == [0x50, 0x4b, 0x06, 0x07] {
            let z64_off = read_u64_le(&tail, loc_idx + 8);
            if z64_off + 56 <= file_len {
                let mut z64 = [0u8; 56];
                file.seek(SeekFrom::Start(z64_off))?;
                file.read_exact(&mut z64)?;
                if z64[..4] == [0x50, 0x4b, 0x06, 0x06] {
                    total_entries = read_u64_le(&z64, 32);
                    cd_size = read_u64_le(&z64, 40);
                    cd_offset = read_u64_le(&z64, 48);
                }
            }
        }
    }

    if cd_offset + cd_size > file_len || cd_size > 128 * 1024 * 1024 {
        bail!("ZIP 中央目录边界异常");
    }

    file.seek(SeekFrom::Start(cd_offset))?;
    let mut cd = vec![0u8; cd_size as usize];
    file.read_exact(&mut cd)?;

    let mut pos = 0usize;
    let mut entries = Vec::new();
    let mut streams = Vec::new();
    let mut parsed_count = 0u64;

    while pos + 46 <= cd.len() && parsed_count < total_entries {
        if cd[pos..pos + 4] != [0x50, 0x4b, 0x01, 0x02] {
            break;
        }
        let method = read_u16_le(&cd, pos + 10);
        let mut comp_size = read_u32_le(&cd, pos + 20) as u64;
        let mut uncomp_size = read_u32_le(&cd, pos + 24) as u64;
        let name_len = read_u16_le(&cd, pos + 28) as usize;
        let extra_len = read_u16_le(&cd, pos + 30) as usize;
        let comment_len = read_u16_le(&cd, pos + 32) as usize;
        let mut local_off = read_u32_le(&cd, pos + 42) as u64;

        let name_end = pos + 46 + name_len;
        if name_end + extra_len + comment_len > cd.len() {
            break;
        }
        let name = String::from_utf8_lossy(&cd[pos + 46..name_end]).to_string();

        // Parse ZIP64 extra field if needed
        let extra = &cd[name_end..name_end + extra_len];
        let mut ep = 0usize;
        while ep + 4 <= extra.len() {
            let hdr_id = read_u16_le(extra, ep);
            let data_sz = read_u16_le(extra, ep + 2) as usize;
            let body_end = ep + 4 + data_sz;
            if body_end > extra.len() {
                break;
            }
            if hdr_id == 0x0001 {
                let mut cur = ep + 4;
                if uncomp_size == 0xFFFF_FFFF && cur + 8 <= body_end {
                    uncomp_size = read_u64_le(extra, cur);
                    cur += 8;
                }
                if comp_size == 0xFFFF_FFFF && cur + 8 <= body_end {
                    comp_size = read_u64_le(extra, cur);
                    cur += 8;
                }
                if local_off == 0xFFFF_FFFF && cur + 8 <= body_end {
                    local_off = read_u64_le(extra, cur);
                }
            }
            ep = body_end;
        }

        if name.ends_with(".pkl") && comp_size <= 64 * 1024 * 1024 && uncomp_size <= 128 * 1024 * 1024 {
            let mut lhdr = [0u8; 30];
            file.seek(SeekFrom::Start(local_off))?;
            file.read_exact(&mut lhdr)?;
            if lhdr[..4] == [0x50, 0x4b, 0x03, 0x04] {
                let l_name_len = read_u16_le(&lhdr, 26) as u64;
                let l_extra_len = read_u16_le(&lhdr, 28) as u64;
                let data_start = local_off + 30 + l_name_len + l_extra_len;
                file.seek(SeekFrom::Start(data_start))?;
                let mut raw = vec![0u8; comp_size as usize];
                file.read_exact(&mut raw)?;
                let decoded = match method {
                    0 => raw,
                    8 => {
                        let mut dec = DeflateDecoder::new(&raw[..]);
                        let mut out = Vec::new();
                        dec.read_to_end(&mut out)?;
                        out
                    }
                    other => bail!("不支持的 ZIP 压缩方式：{other}（{name}）"),
                };
                entries.push(name);
                streams.push(decoded);
            }
        }

        pos = name_end + extra_len + comment_len;
        parsed_count += 1;
    }

    Ok((entries, streams))
}

fn is_valid_module_ident(s: &str) -> bool {
    if s.is_empty() || s.len() > 200 {
        return false;
    }
    for part in s.split('.') {
        if part.is_empty() {
            return false;
        }
        let mut chars = part.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        if !(first.is_ascii_alphabetic() || first == '_') {
            return false;
        }
        if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return false;
        }
    }
    true
}

/// Lightweight Python Pickle opcode scanner (protocols 0..5) extracting referenced module names
/// from both `GLOBAL` (`c`) and `STACK_GLOBAL` (`\x93`) instructions.
pub fn scan_pickle_modules(data: &[u8]) -> BTreeSet<String> {
    let mut modules = BTreeSet::new();
    let mut str_stack: Vec<String> = Vec::new();
    let mut memo: BTreeMap<u32, String> = BTreeMap::new();
    let mut last_str: Option<String> = None;
    let mut next_memo_id: u32 = 0;

    let read_line = |buf: &[u8], pos: &mut usize| -> Option<String> {
        let start = *pos;
        let rel = buf[start..].iter().position(|&b| b == b'\n')?;
        let s = String::from_utf8_lossy(&buf[start..start + rel])
            .trim_end_matches('\r')
            .to_string();
        *pos = start + rel + 1;
        Some(s)
    };

    let push_str = |s: String, stack: &mut Vec<String>, last: &mut Option<String>| {
        if stack.len() > 128 {
            stack.remove(0);
        }
        *last = Some(s.clone());
        stack.push(s);
    };

    let mut pos = 0usize;
    let len = data.len();
    while pos < len {
        let op = data[pos];
        pos += 1;
        match op {
            0x80 => {
                // PROTO (1 byte)
                pos = (pos + 1).min(len);
            }
            0x95 => {
                // FRAME (8 bytes)
                pos = (pos + 8).min(len);
            }
            b'c' => {
                // GLOBAL: module\nname\n
                if let (Some(module), Some(_name)) = (read_line(data, &mut pos), read_line(data, &mut pos)) {
                    if is_valid_module_ident(&module) {
                        modules.insert(module);
                    }
                } else {
                    break;
                }
            }
            0x93 => {
                // STACK_GLOBAL: pops (name, module)
                if str_stack.len() >= 2 {
                    let _name = str_stack.pop().unwrap();
                    let module = str_stack.pop().unwrap();
                    if is_valid_module_ident(&module) {
                        modules.insert(module);
                    }
                }
                last_str = None;
            }
            0x8c => {
                // SHORT_BINUNICODE
                if pos >= len {
                    break;
                }
                let n = data[pos] as usize;
                pos += 1;
                if pos + n > len {
                    break;
                }
                let s = String::from_utf8_lossy(&data[pos..pos + n]).to_string();
                pos += n;
                push_str(s, &mut str_stack, &mut last_str);
            }
            0x58 => {
                // BINUNICODE
                if pos + 4 > len {
                    break;
                }
                let n = read_u32_le(data, pos) as usize;
                pos += 4;
                if pos + n > len {
                    break;
                }
                let s = String::from_utf8_lossy(&data[pos..pos + n]).to_string();
                pos += n;
                push_str(s, &mut str_stack, &mut last_str);
            }
            0x8d => {
                // BINUNICODE8
                if pos + 8 > len {
                    break;
                }
                let n = read_u64_le(data, pos) as usize;
                pos += 8;
                if pos + n > len {
                    break;
                }
                let s = String::from_utf8_lossy(&data[pos..pos + n]).to_string();
                pos += n;
                push_str(s, &mut str_stack, &mut last_str);
            }
            0x55 => {
                // SHORT_BINSTRING
                if pos >= len {
                    break;
                }
                let n = data[pos] as usize;
                pos += 1;
                if pos + n > len {
                    break;
                }
                let s = String::from_utf8_lossy(&data[pos..pos + n]).to_string();
                pos += n;
                push_str(s, &mut str_stack, &mut last_str);
            }
            0x54 => {
                // BINSTRING
                if pos + 4 > len {
                    break;
                }
                let n = read_u32_le(data, pos) as usize;
                pos += 4;
                if pos + n > len {
                    break;
                }
                let s = String::from_utf8_lossy(&data[pos..pos + n]).to_string();
                pos += n;
                push_str(s, &mut str_stack, &mut last_str);
            }
            0x53 => {
                // STRING (quoted line)
                if let Some(line) = read_line(data, &mut pos) {
                    let trimmed = line.trim().trim_matches('\'').trim_matches('"').to_string();
                    push_str(trimmed, &mut str_stack, &mut last_str);
                } else {
                    break;
                }
            }
            0x94 => {
                // MEMOIZE
                if let Some(ref s) = last_str {
                    memo.insert(next_memo_id, s.clone());
                }
                next_memo_id += 1;
            }
            0x71 => {
                // BINPUT (1 byte)
                if pos >= len {
                    break;
                }
                let id = data[pos] as u32;
                pos += 1;
                if let Some(ref s) = last_str {
                    memo.insert(id, s.clone());
                }
            }
            0x72 => {
                // LONG_BINPUT (4 bytes)
                if pos + 4 > len {
                    break;
                }
                let id = read_u32_le(data, pos);
                pos += 4;
                if let Some(ref s) = last_str {
                    memo.insert(id, s.clone());
                }
            }
            0x68 => {
                // BINGET (1 byte)
                if pos >= len {
                    break;
                }
                let id = data[pos] as u32;
                pos += 1;
                if let Some(s) = memo.get(&id).cloned() {
                    push_str(s, &mut str_stack, &mut last_str);
                } else {
                    last_str = None;
                }
            }
            0x6a => {
                // LONG_BINGET (4 bytes)
                if pos + 4 > len {
                    break;
                }
                let id = read_u32_le(data, pos);
                pos += 4;
                if let Some(s) = memo.get(&id).cloned() {
                    push_str(s, &mut str_stack, &mut last_str);
                } else {
                    last_str = None;
                }
            }
            b'C' => {
                // SHORT_BINBYTES
                if pos >= len {
                    break;
                }
                let n = data[pos] as usize;
                pos = (pos + 1 + n).min(len);
                last_str = None;
            }
            b'B' => {
                // BINBYTES
                if pos + 4 > len {
                    break;
                }
                let n = read_u32_le(data, pos) as usize;
                pos = (pos + 4).saturating_add(n).min(len);
                last_str = None;
            }
            0x8e => {
                // BINBYTES8
                if pos + 8 > len {
                    break;
                }
                let n = read_u64_le(data, pos) as usize;
                pos = (pos + 8).saturating_add(n).min(len);
                last_str = None;
            }
            0x4b => {
                // BININT1
                pos = (pos + 1).min(len);
                last_str = None;
            }
            0x4d => {
                // BININT2
                pos = (pos + 2).min(len);
                last_str = None;
            }
            0x4a => {
                // BININT (4 bytes)
                pos = (pos + 4).min(len);
                last_str = None;
            }
            0x47 => {
                // BINFLOAT (8 bytes)
                pos = (pos + 8).min(len);
                last_str = None;
            }
            0x8a => {
                // LONG1
                if pos >= len {
                    break;
                }
                let n = data[pos] as usize;
                pos = (pos + 1 + n).min(len);
                last_str = None;
            }
            0x8b => {
                // LONG4
                if pos + 4 > len {
                    break;
                }
                let n = read_u32_le(data, pos) as usize;
                pos = (pos + 4).saturating_add(n).min(len);
                last_str = None;
            }
            b'I' | b'F' | b'L' | b'V' | b'p' | b'g' => {
                // Text-terminated opcodes
                if read_line(data, &mut pos).is_none() {
                    break;
                }
                last_str = None;
            }
            b'(' | b')' | b']' | b'}' | b'e' | b'a' | b's' | b'u' | b'R' | b'b' | b'N'
            | 0x88 | 0x89 | 0x85 | 0x86 | 0x87 | 0x51 | 0x74 => {
                // Structural opcodes reset `last_str` without clearing `str_stack` for tuples
                last_str = None;
            }
            b'.' => {
                // STOP
                break;
            }
            _ => {
                last_str = None;
            }
        }
    }

    modules
}

fn find_module_dir(root_mod: &str, search_dirs: &[PathBuf]) -> Option<PathBuf> {
    let py_file = format!("{root_mod}.py");
    for base in search_dirs {
        if !base.is_dir() {
            continue;
        }
        if base.join(&py_file).is_file() || base.join(root_mod).join("__init__.py").is_file() {
            return Some(base.clone());
        }
        // Check one level deep (e.g. sibling `ultralytics-ezcn/` or `modules/`)
        if let Ok(entries) = fs::read_dir(base) {
            for entry in entries.flatten() {
                let p = entry.path();
                if !p.is_dir() {
                    continue;
                }
                if p.join(&py_file).is_file() || p.join(root_mod).join("__init__.py").is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

pub fn inspect_pt_file(weights: &Path, extra_search_roots: &[PathBuf]) -> Result<PtInspectReport> {
    let t0 = Instant::now();
    let path = fs::canonicalize(weights)
        .with_context(|| format!("权重文件不存在：{}", weights.display()))?;
    if !path.is_file() {
        bail!("不是有效权重文件：{}", path.display());
    }
    let mut file = File::open(&path)?;
    let file_len = file.metadata()?.len();

    let (entries, streams, format) = match extract_pickle_from_zip(&mut file, file_len) {
        Ok((e, s)) if !s.is_empty() => (e, s, "pytorch_zip".to_string()),
        Ok(_) => (Vec::new(), Vec::new(), "pytorch_zip_no_pkl".to_string()),
        Err(_) => {
            // Fallback for legacy non-ZIP pickle `.pt` files (read up to 4 MB header)
            file.seek(SeekFrom::Start(0))?;
            let read_len = file_len.min(4 * 1024 * 1024) as usize;
            let mut raw = vec![0u8; read_len];
            file.read_exact(&mut raw)?;
            (vec!["<legacy-pickle>".to_string()], vec![raw], "legacy_pickle".to_string())
        }
    };

    let mut all_modules = BTreeSet::new();
    for s in &streams {
        for m in scan_pickle_modules(s) {
            all_modules.insert(m);
        }
    }

    let mut std_roots = BTreeSet::new();
    let mut custom_roots = BTreeSet::new();
    for m in all_modules {
        let root = m.split('.').next().unwrap_or(&m).to_string();
        if STANDARD_ROOT_MODULES.contains(&root.as_str()) {
            std_roots.insert(root);
        } else {
            custom_roots.insert(root);
        }
    }

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Some(parent) = path.parent() {
        search_dirs.push(parent.to_path_buf());
        let mut cur = parent;
        for _ in 0..3 {
            if let Some(up) = cur.parent() {
                search_dirs.push(up.to_path_buf());
                cur = up;
            } else {
                break;
            }
        }
    }
    for root in extra_search_roots {
        search_dirs.push(root.clone());
    }

    let mut resolved = BTreeMap::new();
    let mut unresolved = Vec::new();
    for cm in &custom_roots {
        if let Some(found) = find_module_dir(cm, &search_dirs) {
            resolved.insert(cm.clone(), clean_abs_path(&found));
        } else {
            unresolved.push(cm.clone());
        }
    }

    Ok(PtInspectReport {
        weights_path: clean_abs_path(&path),
        elapsed_ms: (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0,
        format,
        pickle_entries: entries,
        standard_modules: std_roots.into_iter().collect(),
        custom_modules: custom_roots.into_iter().collect(),
        resolved_module_dirs: resolved,
        unresolved_modules: unresolved,
    })
}

pub fn run_pt_inspect(weights: &Path, search_roots: &[PathBuf]) -> Result<PtInspectReport> {
    let report = inspect_pt_file(weights, search_roots)?;
    println!(
        "权重检查：{}（{}，耗时 {:.2} ms）",
        report.weights_path, report.format, report.elapsed_ms
    );
    println!("标准依赖模块：{}", if report.standard_modules.is_empty() { "无".to_string() } else { report.standard_modules.join(", ") });
    if report.custom_modules.is_empty() {
        println!("自定义模块：无（未发现私有模块引用）");
    } else {
        println!("自定义模块：{}", report.custom_modules.join(", "));
        for (m, dir) in &report.resolved_module_dirs {
            println!("  [已定位] {m} -> {dir}");
        }
        for m in &report.unresolved_modules {
            println!("  [缺失] {m}（未在附近目录或搜索路径找到 {m}.py / {m}/__init__.py）");
        }
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !report.unresolved_modules.is_empty() {
        return Err(anyhow!(
            "检测到未定位的自定义模块：{}",
            report.unresolved_modules.join(", ")
        ));
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn make_protocol4_pickle() -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&[0x80, 0x04]); // PROTO 4
        // STACK_GLOBAL("p2_detail_modules", "MLCA")
        for s in ["p2_detail_modules", "MLCA"] {
            p.push(0x8c);
            p.push(s.len() as u8);
            p.extend_from_slice(s.as_bytes());
            p.push(0x94);
        }
        p.push(0x93);
        // STACK_GLOBAL("torch.nn.modules.conv", "Conv2d")
        for s in ["torch.nn.modules.conv", "Conv2d"] {
            p.push(0x8c);
            p.push(s.len() as u8);
            p.extend_from_slice(s.as_bytes());
            p.push(0x94);
        }
        p.push(0x93);
        p.push(b'.'); // STOP
        p
    }

    fn make_stored_zip(entry_name: &str, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let name = entry_name.as_bytes();
        // Local file header
        out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // stored
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // crc
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(payload);

        // Central directory header
        let cd_offset = out.len() as u32;
        out.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(name);
        let cd_size = out.len() as u32 - cd_offset;

        // EOCD
        out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn detects_custom_module_and_resolves_nearby_py() {
        let tmp = TempDir::new().unwrap();
        let pt = tmp.path().join("best.pt");
        let zip_bytes = make_stored_zip("archive/data.pkl", &make_protocol4_pickle());
        fs::write(&pt, zip_bytes).unwrap();
        fs::write(tmp.path().join("p2_detail_modules.py"), "class MLCA: pass\n").unwrap();

        let report = inspect_pt_file(&pt, &[]).unwrap();
        assert_eq!(report.format, "pytorch_zip");
        assert!(report.standard_modules.contains(&"torch".to_string()));
        assert_eq!(report.custom_modules, vec!["p2_detail_modules".to_string()]);
        assert!(report.resolved_module_dirs.contains_key("p2_detail_modules"));
        assert!(report.unresolved_modules.is_empty());
    }
}
