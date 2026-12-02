//! Minimal pure-Rust NumPy `.npy` v1.0/v2.0 `<f4` (little-endian f32, C-order) reader & writer.
//! Used by local mechinterp CLI tools (`mmproj-encode`, `--embd-override`, `probe`, `steer`).

use std::fs;
use std::path::Path;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Write a C-contiguous `<f4` array with `shape` to `path` using a 128-byte aligned v1.0 header.
pub fn write_npy_f32(path: impl AsRef<Path>, shape: &[usize], data: &[f32]) -> Result<(), String> {
    let expected: usize = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| "npy shape product overflow".to_string())?;
    if data.len() != expected {
        return Err(format!("npy data len {} != shape product {expected}", data.len()));
    }
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => format!("({})", shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    // Total preamble = 10 bytes (magic 6 + ver 2 + hdr_len 2); pad header+newline to multiple of 64.
    let min_hdr = dict.len() + 1;
    let total_hdr = (10 + min_hdr).div_ceil(64) * 64;
    let hdr_len = total_hdr - 10;
    while dict.len() + 1 < hdr_len {
        dict.push(' ');
    }
    dict.push('\n');
    let hdr_len_u16 = u16::try_from(dict.len()).map_err(|_| "npy header > 65535 B".to_string())?;

    let mut out = Vec::with_capacity(total_hdr + data.len() * 4);
    out.extend_from_slice(NPY_MAGIC);
    out.extend_from_slice(&[1u8, 0u8]);
    out.extend_from_slice(&hdr_len_u16.to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path.as_ref(), &out)
        .map_err(|e| format!("write {}: {e}", path.as_ref().display()))
}

/// Read a C-contiguous `<f4` `.npy` file (v1.0 or v2.0), returning `(shape, flat_data)`.
pub fn read_npy_f32(path: impl AsRef<Path>) -> Result<(Vec<usize>, Vec<f32>), String> {
    let bytes = fs::read(path.as_ref())
        .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;
    parse_npy_f32(&bytes)
}

pub fn parse_npy_f32(b: &[u8]) -> Result<(Vec<usize>, Vec<f32>), String> {
    if b.len() < 10 || &b[0..6] != NPY_MAGIC {
        return Err("invalid .npy magic".into());
    }
    let major = b[6];
    let (hdr_len, hdr_off) = match major {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10usize),
        2 | 3 => {
            if b.len() < 12 {
                return Err("truncated .npy v2 header".into());
            }
            (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12usize)
        }
        other => return Err(format!("unsupported .npy major version {other}")),
    };
    let data_off = hdr_off.checked_add(hdr_len).ok_or("npy header overflow")?;
    if data_off > b.len() {
        return Err("truncated .npy header".into());
    }
    let hdr = std::str::from_utf8(&b[hdr_off..data_off])
        .map_err(|e| format!("invalid UTF-8 in .npy header: {e}"))?;
    if !(hdr.contains("'<f4'") || hdr.contains("\"<f4\"") || hdr.contains("'f4'") || hdr.contains("\"f4\"")) {
        return Err(format!("unsupported .npy dtype (expected '<f4'): {}", hdr.trim()));
    }
    if hdr.contains("True") {
        return Err("fortran_order=True .npy arrays are not supported".into());
    }
    let shape_pos = hdr.find("shape").ok_or("missing 'shape' in .npy header")?;
    let paren_l = hdr[shape_pos..].find('(').ok_or("missing '(' in .npy shape")? + shape_pos;
    let paren_r = hdr[paren_l..].find(')').ok_or("missing ')' in .npy shape")? + paren_l;
    let inner = hdr[paren_l + 1..paren_r].trim();
    let mut shape = Vec::new();
    if !inner.is_empty() {
        for part in inner.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let d: usize = p.parse().map_err(|_| format!("bad .npy shape dim '{p}'"))?;
            shape.push(d);
        }
    }
    let n_elems: usize = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or("npy shape product overflow")?;
    let need_bytes = n_elems.checked_mul(4).ok_or("npy byte size overflow")?;
    if data_off + need_bytes > b.len() {
        return Err(format!(
            "truncated .npy data: have {} B, need {need_bytes} B for shape {shape:?}",
            b.len() - data_off
        ));
    }
    let mut out = Vec::with_capacity(n_elems);
    for i in 0..n_elems {
        let o = data_off + i * 4;
        out.push(f32::from_le_bytes(b[o..o + 4].try_into().unwrap()));
    }
    Ok((shape, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_f32_roundtrip_1d_and_2d() {
        let tmp = std::env::temp_dir().join("inkling_test_roundtrip.npy");
        let vals = vec![1.5f32, -2.25, 0.0, 42.0, -0.125, 3.5];
        write_npy_f32(&tmp, &[2, 3], &vals).unwrap();
        let (shape, got) = read_npy_f32(&tmp).unwrap();
        assert_eq!(shape, vec![2, 3]);
        assert_eq!(got, vals);

        write_npy_f32(&tmp, &[6], &vals).unwrap();
        let (shape1, got1) = read_npy_f32(&tmp).unwrap();
        assert_eq!(shape1, vec![6]);
        assert_eq!(got1, vals);
        let _ = fs::remove_file(&tmp);
    }
}
