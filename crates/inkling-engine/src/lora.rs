//! LoRA adapters in llama.cpp's GGUF format (`general.type = adapter`, `adapter.type = lora`), applied at runtime:
//! after a projection y = W x, the kernels in lora.cu add alpha / r * B (A x). Merging into the weights is not an
//! option for quantized models: an adapter's delta is a few percent of one Q8_0 rounding step, so re-quantizing the
//! merged matrix gives back the base weights. Only the attention projections (q, k, v, output) can be adapted, which
//! covers the adapters published for Inkling 2 Mini.

use anyhow::{Context, Result, bail, ensure};
use inkling_core::Gguf;

use crate::weights::{Q8M, tensor_f32};

/// Base tensors an adapter may change, per layer `blk.N.`, in the order of `LoraLayer::m`.
pub const TARGETS: [&str; 4] = ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"];
pub const Q: usize = 0;
pub const K: usize = 1;
pub const V: usize = 2;
pub const O: usize = 3;

pub struct Lora {
    g: Gguf,
    /// alpha / r
    pub scale: f32,
    pub rank: usize,
    pub name: String,
    /// number of base matrices the adapter changes
    pub n_mats: usize,
}

/// One adapted matrix on the GPU: A (F16 [r][K]; also as Q8_0 for the int8 GEMM of long chains) and B transposed
/// (F16 [r][n], read coalesced).
#[derive(Clone, Copy, Default, Debug)]
pub struct LoraMat {
    pub a: u64,
    pub aq: Q8M,
    pub b: u64,
    pub n: usize,
}

/// The adapter's matrices of one physical layer (a = 0 where it leaves the projection alone).
#[derive(Clone, Copy, Default, Debug)]
pub struct LoraLayer {
    pub m: [LoraMat; 4],
}

impl Lora {
    /// Open `path` and check that every tensor in it adapts a matrix of `base` this engine can apply it to.
    pub fn open(path: &str, base: &Gguf) -> Result<Self> {
        let g = Gguf::open(path).with_context(|| format!("--lora {path}"))?;
        let kind = g.str("general.type").unwrap_or("");
        ensure!(kind == "adapter" && g.str("adapter.type").ok() == Some("lora"), "--lora {path}: not a LoRA adapter GGUF");
        let (arch, base_arch) = (g.str("general.architecture")?, base.str("general.architecture")?);
        ensure!(arch == base_arch, "--lora {path}: the adapter is for `{arch}`, the model is `{base_arch}`");
        let mut rank = 0;
        let mut n_mats = 0;
        for t in &g.tensors {
            let Some(target) = t.name.strip_suffix(".lora_a") else {
                ensure!(t.name.ends_with(".lora_b"), "--lora {path}: unexpected tensor {}", t.name);
                continue;
            };
            ensure!(
                target.starts_with("blk.") && TARGETS.iter().any(|s| target.ends_with(&format!(".{s}"))),
                "--lora {path}: the adapter changes {target}; only attention q, k, v and output can be adapted"
            );
            let w = base.require(target).with_context(|| format!("--lora {path}: the model has no {target}"))?;
            let b = g.require(&format!("{target}.lora_b")).with_context(|| format!("--lora {path}"))?;
            // ggml dims are [columns, rows]: A is r x K, B is N x r, W is N x K
            ensure!(t.dims.len() == 2 && b.dims.len() == 2 && w.dims.len() == 2, "--lora {path}: {target}: expected 2-D tensors");
            let (k, r, n) = (t.dims[0] as usize, t.dims[1] as usize, b.dims[1] as usize);
            ensure!(
                k == w.dims[0] as usize && n == w.dims[1] as usize && b.dims[0] as usize == r,
                "--lora {path}: {target}: shapes {:?} / {:?} do not fit the model's {:?}",
                t.dims,
                b.dims,
                w.dims
            );
            ensure!(rank == 0 || rank == r, "--lora {path}: mixed ranks ({rank} and {r})");
            rank = r;
            n_mats += 1;
        }
        if n_mats == 0 {
            bail!("--lora {path}: the adapter has no tensors");
        }
        ensure!(rank % 2 == 0 && rank <= 64, "--lora {path}: rank {rank} is not supported (even, at most 64)");
        // llama.cpp: scale = alpha / rank, or 1 when the file gives no alpha
        let alpha = g.f64("adapter.lora.alpha").unwrap_or(0.0) as f32;
        let scale = if alpha > 0.0 { alpha / rank as f32 } else { 1.0 };
        let name = std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Self { g, scale, rank, name, n_mats })
    }

    /// GPU bytes of the adapter's matrices (F16, plus A as Q8_0).
    pub fn bytes(&self) -> usize {
        let q8 = |t: &inkling_core::gguf::TensorInfo| if t.name.ends_with(".lora_a") { t.n_elements() as usize / 32 * 34 } else { 0 };
        self.g.tensors.iter().map(|t| t.n_elements() as usize * 2 + q8(t)).sum()
    }

    /// `layer`'s projection `target` (index into TARGETS), if the adapter changes it: A as F16, A as Q8_0 blocks,
    /// B transposed as F16, and the projection's rows.
    pub fn mats(&self, layer: usize, target: usize) -> Result<Option<(Vec<u16>, Vec<u8>, Vec<u16>, usize)>> {
        let name = format!("blk.{layer}.{}", TARGETS[target]);
        if self.g.tensor(&format!("{name}.lora_a")).is_none() {
            return Ok(None);
        }
        let f16 = |v: Vec<f32>| v.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
        let a = tensor_f32(&self.g, &format!("{name}.lora_a"))?;
        let b = tensor_f32(&self.g, &format!("{name}.lora_b"))?;
        let (r, n) = (self.rank, b.len() / self.rank);
        let bt: Vec<f32> = (0..r * n).map(|i| b[(i % n) * r + i / n]).collect();
        let mut aq = vec![0u8; a.len() / 32 * 34];
        quantize_q8_0(&a, &mut aq);
        Ok(Some((f16(a), aq, f16(bt), n)))
    }
}

/// ggml's reference Q8_0 quantization: per 32 values, d = max|x| / 127 (stored as F16), q = round(x / d).
fn quantize_q8_0(x: &[f32], out: &mut [u8]) {
    for (xb, ob) in x.chunks_exact(32).zip(out.chunks_exact_mut(34)) {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        ob[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for (q, &v) in ob[2..].iter_mut().zip(xb) {
            *q = (v * id).round() as i8 as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_round_trip() {
        let x: Vec<f32> = (0..64).map(|i| ((i * 37 % 64) as f32 - 31.5) * 0.013).collect();
        let mut q = vec![0u8; 68];
        quantize_q8_0(&x, &mut q);
        for (bi, b) in q.chunks_exact(34).enumerate() {
            let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
            for (i, &v) in b[2..].iter().enumerate() {
                let x0 = x[bi * 32 + i];
                assert!((d * v as i8 as f32 - x0).abs() <= d * 0.51 + 1e-6, "{x0} vs {}", d * v as i8 as f32);
            }
        }
        let mut z = vec![1u8; 34];
        quantize_q8_0(&[0.0; 32], &mut z);
        assert!(z.iter().all(|&v| v == 0));
    }
}
