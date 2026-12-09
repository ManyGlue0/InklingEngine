//! The training loop: LoRA on attention q / k / v / output of every layer, AdamW with warmup and cosine decay,
//! gradient accumulation over `--batch` examples (loss = mean over the trained tokens of the batch), a held-out
//! evaluation before and after, and the adapter saved as GGUF along the way.

use crate::adapter::{self, Meta, Tensor};
use crate::examples::Example;
use anyhow::{Context, Result, bail};
use inkling_engine::train::{Lora, TARGETS, Trainer};
use std::time::Instant;

pub struct Hyper {
    pub rank: usize,
    pub alpha: f32,
    pub lr: f32,
    pub epochs: f32,
    pub batch: usize,
    pub steps: Option<usize>,
    pub save_every: usize,
    pub seed: u64,
    pub out: std::path::PathBuf,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
    }
}

fn mask(e: &Example) -> Vec<bool> {
    let mut m = vec![false; e.tokens.len()];
    for r in &e.train {
        m[r.clone()].iter_mut().for_each(|x| *x = true);
    }
    m
}

/// trained targets of an example (token i + 1 predicted at position i)
fn n_targets(e: &Example) -> usize {
    let m = mask(e);
    (1..m.len()).filter(|&i| m[i]).count()
}

fn fmt_time(s: f64) -> String {
    if s < 90.0 {
        format!("{s:.0} s")
    } else if s < 5400.0 {
        format!("{:.0} min", s / 60.0)
    } else {
        format!("{:.1} h", s / 3600.0)
    }
}

fn save(path: &std::path::Path, lora: &Lora, p: &[f32], arch: &str, name: &str, steps: usize) -> Result<()> {
    let mut tensors = Vec::new();
    for il in 0..lora.off.len() {
        for (j, target) in TARGETS.iter().enumerate() {
            let (i, o) = lora.dims[j];
            let (oa, ob) = lora.off[il][j];
            let r = lora.rank;
            tensors.push(Tensor { name: format!("blk.{il}.{target}.weight.lora_a"), dims: [i as u64, r as u64], data: p[oa..oa + r * i].to_vec() });
            tensors.push(Tensor { name: format!("blk.{il}.{target}.weight.lora_b"), dims: [r as u64, o as u64], data: p[ob..ob + o * r].to_vec() });
        }
    }
    let meta = [
        ("general.architecture", Meta::Str(arch.to_owned())),
        ("general.type", Meta::Str("adapter".into())),
        ("general.name", Meta::Str(name.to_owned())),
        ("adapter.type", Meta::Str("lora".into())),
        ("adapter.lora.alpha", Meta::F32(lora.alpha)),
        ("training.steps", Meta::U32(steps as u32)),
    ];
    adapter::write(path, &meta, &tensors)
}

pub fn train(model: &str, mut examples: Vec<Example>, source: &str, h: &Hyper) -> Result<()> {
    if examples.is_empty() {
        bail!("nothing to train on");
    }
    let mut rng = Rng(h.seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    rng.shuffle(&mut examples);
    // held-out examples: 5% (at most 100) when there are at least 200
    let n_eval = if examples.len() >= 200 { (examples.len() / 20).min(100) } else { 0 };
    let eval: Vec<Example> = examples.drain(..n_eval).collect();
    let tmax = examples.iter().chain(&eval).map(|e| e.tokens.len()).max().unwrap();
    let per_epoch = examples.len().div_ceil(h.batch);
    let total = h.steps.unwrap_or(((per_epoch as f32 * h.epochs).ceil() as usize).max(1));
    let warmup = (total / 20).clamp(1, 100);
    let tokens_per_epoch: usize = examples.iter().map(|e| e.tokens.len()).sum();

    eprintln!("loading {model} ...");
    let eng = inkling_engine::Engine::load(model, 1024)?;
    let arch = inkling_core::Gguf::open(model)?.str("general.architecture")?.to_owned();
    let lora = Lora::new(&eng.gpu, &eng.cfg, h.rank, h.alpha)?;
    // A: uniform(-1/sqrt(in), 1/sqrt(in)); B = 0, so training starts from the base model
    let mut p = vec![0f32; lora.n];
    for il in 0..eng.cfg.n_phys {
        for (j, &(i, _)) in lora.dims.iter().enumerate() {
            let oa = lora.off[il][j].0;
            let b = 1.0 / (i as f32).sqrt();
            for x in &mut p[oa..oa + h.rank * i] {
                *x = (2.0 * rng.unit() - 1.0) * b;
            }
        }
    }
    lora.upload(&eng.gpu, &p)?;
    let scratch = eng.gpu.alloc(256)?;
    let mut tr = Trainer::new(&eng, tmax, Some(lora))?;
    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
    println!(
        "Training  {} examples ({} tokens per epoch), {} steps of {} examples, LoRA rank {} (alpha {}), lr {:e}{}",
        crate::thousands(examples.len()),
        crate::thousands(tokens_per_epoch),
        crate::thousands(total),
        h.batch,
        h.rank,
        h.alpha,
        h.lr,
        if n_eval > 0 { format!(", {n_eval} held out") } else { String::new() }
    );
    println!("Memory    {:.1} GiB for training, {:.1} GiB of GPU memory still free", gib(tr.vram_bytes()), gib(eng.gpu.free_vram()?));
    println!("Adapter   {}", h.out.display());

    let eval_loss = |tr: &mut Trainer| -> Result<f32> {
        let n: usize = eval.iter().map(n_targets).sum();
        let mut sum = 0.0;
        for e in &eval {
            tr.set_sequence(&e.tokens, &mask(e), Some(n.max(1) as f32))?;
            sum += tr.eval_loss()?;
        }
        Ok(sum)
    };
    let first_eval = if n_eval > 0 {
        let l = eval_loss(&mut tr)?;
        println!("Held-out loss before training: {l:.4}");
        Some(l)
    } else {
        None
    };

    let t0 = Instant::now();
    let (mut last_print, mut last_save) = (Instant::now(), 0usize);
    let (mut seen_tokens, mut order, mut cursor) = (0usize, (0..examples.len()).collect::<Vec<_>>(), usize::MAX);
    let mut ema = None::<f32>;
    for step in 1..=total {
        let mut batch = Vec::with_capacity(h.batch);
        while batch.len() < h.batch.min(examples.len()) {
            if cursor >= order.len() {
                rng.shuffle(&mut order);
                cursor = 0;
            }
            batch.push(order[cursor]);
            cursor += 1;
        }
        let n: usize = batch.iter().map(|&i| n_targets(&examples[i])).sum();
        let lr = if step <= warmup {
            h.lr * step as f32 / warmup as f32
        } else {
            let q = (step - warmup) as f32 / (total - warmup).max(1) as f32;
            h.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * q).cos()))
        };
        let lora = tr.lora.as_ref().unwrap();
        lora.zero_grad(&eng.gpu)?;
        let mut loss = 0.0;
        for &i in &batch {
            let e = &examples[i];
            tr.set_sequence(&e.tokens, &mask(e), Some(n.max(1) as f32))?;
            loss += tr.step()?;
            seen_tokens += e.tokens.len();
        }
        let lora = tr.lora.as_ref().unwrap();
        let gn = lora.adamw(&eng.gpu, &scratch, step, lr, 0.0, 1.0)?;
        ema = Some(ema.map_or(loss, |m| 0.9 * m + 0.1 * loss));
        let el = t0.elapsed().as_secs_f64();
        if step <= 3 || step == total || last_print.elapsed().as_secs_f64() >= 15.0 {
            last_print = Instant::now();
            let eta = el / step as f64 * (total - step) as f64;
            println!(
                "step {step:>5}/{total}  loss {loss:.4} (avg {:.4})  lr {lr:.2e}  grad {gn:.3}  {:.0} tok/s  {} left",
                ema.unwrap(),
                seen_tokens as f64 / el,
                fmt_time(eta)
            );
        }
        if (h.save_every > 0 && step - last_save >= h.save_every) || step == total {
            last_save = step;
            let lora = tr.lora.as_ref().unwrap();
            save(&h.out, lora, &lora.download(&eng.gpu)?, &arch, &format!("inkling train: {source}"), step)
                .with_context(|| format!("saving the adapter to {}", h.out.display()))?;
        }
    }
    println!("Trained {total} steps in {}", fmt_time(t0.elapsed().as_secs_f64()));
    if let Some(before) = first_eval {
        let after = eval_loss(&mut tr)?;
        println!("Held-out loss: {before:.4} before, {after:.4} after");
    }
    println!("Saved {}  (use it with --lora {})", h.out.display(), h.out.display());
    Ok(())
}
