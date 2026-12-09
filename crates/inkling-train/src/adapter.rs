//! Writes a trained LoRA adapter in llama.cpp's GGUF adapter format (what `--lora` loads, here and in llama.cpp).

use anyhow::{Context, Result};
use std::io::Write;

pub struct Tensor {
    pub name: String,
    /// ggml order: [columns, rows]
    pub dims: [u64; 2],
    pub data: Vec<f32>,
}

pub enum Meta {
    Str(String),
    F32(f32),
    U32(u32),
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

/// GGUF v3 with F32 tensors, written to `path` through a temporary file (an interrupted save keeps the old adapter).
pub fn write(path: &std::path::Path, meta: &[(&str, Meta)], tensors: &[Tensor]) -> Result<()> {
    const ALIGN: usize = 32;
    let mut h = Vec::new();
    h.extend(b"GGUF");
    h.extend(3u32.to_le_bytes());
    h.extend((tensors.len() as u64).to_le_bytes());
    h.extend((meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
        put_str(&mut h, k);
        match v {
            Meta::U32(x) => {
                h.extend(4u32.to_le_bytes());
                h.extend(x.to_le_bytes());
            }
            Meta::F32(x) => {
                h.extend(6u32.to_le_bytes());
                h.extend(x.to_le_bytes());
            }
            Meta::Str(s) => {
                h.extend(8u32.to_le_bytes());
                put_str(&mut h, s);
            }
        }
    }
    let mut off = 0usize;
    for t in tensors {
        put_str(&mut h, &t.name);
        h.extend(2u32.to_le_bytes());
        h.extend(t.dims[0].to_le_bytes());
        h.extend(t.dims[1].to_le_bytes());
        h.extend(0u32.to_le_bytes()); // F32
        h.extend((off as u64).to_le_bytes());
        off += (t.data.len() * 4).div_ceil(ALIGN) * ALIGN;
    }
    h.resize(h.len().div_ceil(ALIGN) * ALIGN, 0);
    let tmp = path.with_extension("gguf.part");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp).with_context(|| format!("cannot write {}", tmp.display()))?);
    f.write_all(&h)?;
    for t in tensors {
        let bytes: Vec<u8> = t.data.iter().flat_map(|x| x.to_le_bytes()).collect();
        f.write_all(&bytes)?;
        f.write_all(&vec![0u8; bytes.len().div_ceil(ALIGN) * ALIGN - bytes.len()])?;
    }
    f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    std::fs::rename(&tmp, path).with_context(|| format!("cannot write {}", path.display()))?;
    Ok(())
}
