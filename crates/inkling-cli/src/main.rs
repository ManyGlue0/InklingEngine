use std::time::Instant;

use anyhow::{Result, bail, ensure};
use inkling_cuda::Gpu;
use inkling_cuda::cudarc::driver::{LaunchConfig, PushKernelArg};

/// Engine-wide flags accepted by every command; they are forwarded as the INKLING_* variables the engine reads.
const ENGINE_FLAGS: &[(&str, &str)] =
    &[("--kv", "INKLING_KV"), ("--kv-k", "INKLING_KV_K"), ("--kv-v", "INKLING_KV_V"), ("--offload", "INKLING_OFFLOAD"),
      ("--draft", "INKLING_DRAFT"), ("--draft-n", "INKLING_DRAFT_N"), ("--parallel", "INKLING_PARALLEL"),
      ("--lora", "INKLING_LORA")];

fn main() -> Result<()> {
    let mut args: Vec<String> = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let (name, inline) = match a.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n.to_owned(), Some(v.to_owned())),
            _ => (a.clone(), None),
        };
        if let Some(&(_, var)) = ENGINE_FLAGS.iter().find(|(f, _)| *f == name) {
            let Some(v) = inline.or_else(|| it.next()) else { bail!("{name} needs a value") };
            if var == "INKLING_DRAFT" {
                ensure!(std::path::Path::new(&v).exists(), "--draft: no such file or folder `{v}`");
            } else if var == "INKLING_LORA" {
                ensure!(std::path::Path::new(&v).is_file(), "--lora: no such file `{v}`");
            } else if var == "INKLING_PARALLEL" {
                ensure!(matches!(v.parse::<usize>(), Ok(1..=8)), "--parallel: expected 1 to 8 streams, got `{v}`");
            } else if var == "INKLING_DRAFT_N" {
                ensure!(matches!(v.parse::<usize>(), Ok(1..=7)), "--draft-n: expected 1 to 7, got `{v}`");
            } else if var == "INKLING_OFFLOAD" {
                let ok = matches!(v.to_ascii_lowercase().as_str(), "auto" | "off" | "none" | "all") || v.parse::<usize>().is_ok();
                ensure!(ok, "--offload: expected auto, off, all or a number of layers, got `{v}`");
            } else if var == "INKLING_KV" && (v.contains(',') || v.contains(':')) {
                // `--kv q8:q4` sets keys and values; `--kv q4,q6` is a list (bench runs each)
                for kv in v.split(',') {
                    parse_kv_pair(kv)?;
                }
                // SAFETY: single-threaded at this point, before any engine or server thread starts
                unsafe {
                    if v.contains(',') {
                        std::env::set_var("INKLING_KV_LIST", &v);
                    } else {
                        let (k, val) = v.split_once(':').unwrap();
                        std::env::set_var("INKLING_KV_K", k);
                        std::env::set_var("INKLING_KV_V", val);
                    }
                }
                continue;
            } else {
                inkling_engine::KvType::parse(&v)?;
            }
            // SAFETY: single-threaded at this point, before any engine or server thread starts
            unsafe { std::env::set_var(var, v) };
        } else {
            args.push(a);
        }
    }
    if std::env::var_os("INKLING_KV_LIST").is_some() && args.first().map(String::as_str) != Some("bench") {
        bail!("a list of KV types (--kv q4,q6) only works with bench; give one type, or K:V such as q8:q4");
    }
    match args.first().map(String::as_str) {
        Some("smoke") => smoke(),
        Some("vraminfo") => {
            let gpu = Gpu::new(0)?;
            let (free, total) = inkling_cuda::cudarc::driver::result::mem_get_info()?;
            println!("{}: {} MiB total, CUDA reports {} MiB free, usable (with NVML) {} MiB", gpu.info.name, total >> 20, free >> 20, gpu.free_vram()? >> 20);
            Ok(())
        }
        Some("inspect") if args.len() > 1 => inspect(&args[1]),
        Some("tokenize") if args.len() > 2 => tokenize(&args[1], &args[2], args.iter().any(|a| a == "--special")),
        Some("validate") if args.len() > 2 && std::path::Path::new(&args[2]).join("positions.npy").exists() => validate_deep(&args[1], &args[2]),
        Some("validate") if args.len() > 2 && args.iter().any(|a| a == "--prefill") => validate_prefill(&args[1], &args[2]),
        Some("validate") if args.len() > 2 => validate(&args[1], &args[2]),
        Some("gemmtest") if args.len() > 1 => gemmtest(&args[1]),
        Some("codectest") if args.len() > 1 => codectest(&args[1], args.get(2).map(String::as_str).unwrap_or("codectest-out")),
        Some("cpumoetest") if args.len() > 1 => cpumoetest(&args[1]),
        Some("kvstudy") if args.len() > 1 => kvstudy(&args[1], args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32768)),
        Some("cachetest") if args.len() > 1 => cachetest(&args[1]),
        Some("attnbench") if args.len() > 1 => attnbench(args[1].parse()?, args.get(2).map(String::as_str).unwrap_or("q6"), args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200)),
        Some("rendertest") if args.len() > 1 => rendertest(&args[1]),
        Some("visiontest") if args.len() > 2 => visiontest(&args[1], &args[2], args.get(3).and_then(|s| s.parse().ok()).unwrap_or(400)),
        Some("serve") if args.len() > 1 => serve(&args[1], &args[2..]),
        Some("train") => inkling_train::cli(&args[1..]),
        Some("traintest") if args.len() > 2 => traintest(&args[1], &args[2], args.get(3).and_then(|s| s.parse().ok()).unwrap_or(256), args.get(4).map(|s| s.as_str())),
        Some("bench") if args.len() > 1 => bench(&args[1], &args[2..]),
        Some("spectest") if args.len() > 2 => spectest(&args[1], &args[2], args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3), args.get(4).and_then(|s| s.parse().ok()).unwrap_or(256)),
        Some("chaintest") if args.len() > 1 => chaintest(&args[1]),
        Some("partest") if args.len() > 1 => partest(&args[1], args.get(2).and_then(|s| s.parse().ok()).unwrap_or(128)),
        Some("specbench") if args.len() > 1 => specbench(&args[1], args.get(2).map(|s| parse_tokens(s)).transpose()?.unwrap_or(4096)),
        Some("generate") if args.len() > 2 => generate(&args[1], &args[2], args.get(3).and_then(|s| s.parse().ok()).unwrap_or(64)),
        Some("--version" | "-V" | "version") => {
            println!("inkling {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        _ => bail!(
            "InklingEngine {} - Inkling 2 Mini inference on NVIDIA GPUs\n\n\
             usage:\n\
             \x20 inkling serve <model.gguf> [--mmproj FILE] [--ctx N] [--host H] [--port P] [--api-key KEY] [--model-id NAME]\n\
             \x20               [--temp T] [--top-p P] [--top-k K] [--min-p P] [--repeat-penalty R] [--repeat-last-n N]\n\
             \x20               [--reasoning-budget N] [--no-loop-guard] [--cors] [--insecure-no-auth] [--parallel N] [--silent]\n\
             \x20 serve prints a line per finished request (speed, cached tokens, draft acceptance); --silent turns it off\n\
             \x20 --parallel N serves up to N requests at once (1 to 8; each gets --ctx / N of the context)\n\
             \x20 --ctx takes 131072, 128k or 1M; the limit is 1M per stream, so --parallel 4 --ctx 4M gives 4 x 1M\n\
             \x20 serve on an address other machines can reach (--host 0.0.0.0) needs --api-key KEY (or\n\
             \x20 INKLING_API_KEY), or --insecure-no-auth to serve without one\n\
             \x20 inkling generate <model.gguf> <prompt> [max_tokens]\n\
             \x20 inkling bench <model.gguf> [--ctx N] [--fill 0,128k,512k,1M] [--kv q4,q6] [--gen N]\n\
             \x20 inkling train <model.gguf> --data DATASET [--out ADAPTER.gguf] [--dry-run]: train a LoRA adapter on\n\
             \x20 your GPU from a Hugging Face dataset id or local files (inkling train --help lists the options)\n\
             \x20 commands that load the model also take --kv q4|q5|q6|q8|f16 (KV cache type, default q6; K:V such\n\
             \x20 as q8:q4 sets keys and values separately) and --offload auto|off|all|N (MoE layers kept in\n\
             \x20 system RAM and run on the CPU when the GPU is too small; default auto), and --draft PATH\n\
             \x20 (speculative decoding: a DFlash2 folder or a DSpark .gguf) with --draft-n N (tokens drafted per\n\
             \x20 step, 1 to 7, default 3), and --lora FILE (a LoRA adapter GGUF in llama.cpp's format, applied to the\n\
             \x20 attention projections at runtime)\n\
             \x20 inkling inspect <model.gguf> | tokenize <model.gguf> <file> [--special] | vraminfo | smoke | --version\n\n\
             developer checks: validate, kvstudy, cachetest, rendertest, gemmtest, visiontest, traintest (see CONTRIBUTING.md)",
            env!("CARGO_PKG_VERSION")
        ),
    }
}

/// Sampling from INKLING_TEMP / INKLING_TOP_P / INKLING_TOP_K / INKLING_MIN_P / INKLING_SEED (greedy by default).
fn sampling_from_env() -> inkling_engine::Sampling {
    let f = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    inkling_engine::Sampling {
        temperature: f("INKLING_TEMP", 0.0),
        top_p: f("INKLING_TOP_P", 1.0),
        min_p: f("INKLING_MIN_P", 0.0),
        top_k: f("INKLING_TOP_K", 0.0) as i32,
        seed: std::env::var("INKLING_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(42),
        repeat_penalty: f("INKLING_REPEAT_PENALTY", 1.0),
        presence_penalty: f("INKLING_PRESENCE_PENALTY", 0.0),
        frequency_penalty: f("INKLING_FREQUENCY_PENALTY", 0.0),
        last_n: f("INKLING_REPEAT_LAST_N", 64.0) as i32,
        ban: -1,
    }
}

/// Vision encoder vs llama-mtmd-debug (`-p encode -n N --image rainbow`): prints the projected embeddings like
/// common_debug_cb_eval, then encoder timings for a few image sizes.
fn visiontest(model: &str, mmproj: &str, n: usize) -> Result<()> {
    let mut eng = inkling_engine::Engine::load(model, 4096)?;
    eng.load_vision(mmproj)?;
    // the reference debug tool's "rainbow" pattern, fed as already-normalized pixels
    let mut pix = vec![0f32; n * n * 3];
    let (cx, cy) = (n as f32 / 2.0, n as f32 / 2.0);
    let max_dist = (cx * cx + cy * cy).sqrt();
    for y in 0..n {
        for x in 0..n {
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            let mut hue = dy.atan2(dx) / (2.0 * 3.14159265);
            if hue < 0.0 {
                hue += 1.0;
            }
            let sat = ((dx * dx + dy * dy).sqrt() / max_dist).min(1.0);
            let h6 = hue * 6.0;
            let i6 = h6 as i32;
            let f = h6 - i6 as f32;
            let (p, q, t) = (1.0 - sat, 1.0 - sat * f, 1.0 - sat * (1.0 - f));
            let (r, g, b) = match i6 % 6 {
                0 => (1.0, t, p),
                1 => (q, 1.0, p),
                2 => (p, 1.0, t),
                3 => (p, q, 1.0),
                4 => (t, p, 1.0),
                _ => (1.0, p, q),
            };
            pix[(y * n + x) * 3..][..3].copy_from_slice(&[r, g, b]);
        }
    }
    let gp = n.div_ceil(40) * 2;
    let e = eng.encode_pixels(n, n, gp, gp, &pix, [0.0; 3])?;
    let w = eng.cfg.n_embd;
    let row = |i: usize| {
        let r = &e.data[i * w..(i + 1) * w];
        println!("  [{:>11.4}, {:>11.4}, {:>11.4}, ..., {:>11.4}, {:>11.4}, {:>11.4}]", r[0], r[1], r[2], r[w - 3], r[w - 2], r[w - 1]);
    };
    println!("projected {{{w}, {}}}", e.n);
    for i in [0, 1, 2, e.n - 3, e.n - 2, e.n - 1] {
        row(i);
    }
    println!("  sum = {:.6}", e.data.iter().map(|&x| x as f64).sum::<f64>());
    for side in [640usize, 1280, 2560] {
        let img = inkling_engine::Image { width: side, height: side, rgb: vec![128; side * side * 3] };
        eng.encode_image(&img)?; // warm-up
        let t = Instant::now();
        let e = eng.encode_image(&img)?;
        println!("encode {side}x{side}: {} tokens in {:.1} ms", e.n, t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}

/// Prefill GEMM self-test vs the decode matvec, plus GEMM throughput.
/// Natively decoded quant formats: dequantize the first rows of up to 3 tensors per format with the Rust decoder
/// and the CUDA decoder and compare them; the Rust rows are also written to `out` (raw f32 + index.tsv) for
/// tools/codec_oracle.py, which checks them against gguf-py's reference dequantizers.
fn codectest(model: &str, out: &str) -> Result<()> {
    use inkling_cuda::Arg;
    use inkling_engine::codecs;
    let g = inkling_core::Gguf::open(model)?;
    let gpu = Gpu::new(0)?;
    std::fs::create_dir_all(out)?;
    let mut index = String::new();
    let mut seen = std::collections::HashMap::<u32, usize>::new();
    let mut worst = 0f32;
    for (i, t) in g.tensors.iter().enumerate() {
        let id = t.ty.id();
        if !codecs::supported(id) {
            continue;
        }
        let c = seen.entry(id).or_default();
        if *c >= 3 {
            continue;
        }
        *c += 1;
        let k = t.dims[0] as usize;
        let rb = codecs::row_bytes(id, k);
        let total_rows = t.n_bytes / rb;
        let nrows = total_rows.min(4);
        let data = &g.data(t)[..nrows * rb];
        let rust: Vec<f32> = (0..nrows).flat_map(|r| codecs::dequant_row(id, &data[r * rb..(r + 1) * rb], k)).collect();
        let mut padded = data.to_vec();
        padded.resize(data.len() + 64, 0);
        let wb = gpu.upload(&padded)?;
        let ob = gpu.alloc(nrows * k * 4)?;
        gpu.launch("ink_dequant_rows", (nrows as u32, 1), 128, &[Arg::Ptr(wb.ptr), Arg::I32(id as i32), Arg::I32(k as i32), Arg::Ptr(ob.ptr)])?;
        let gv = gpu.read_f32(ob.ptr, nrows * k)?;
        let mag = rust.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = rust.iter().zip(&gv).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        worst = worst.max(err / mag.max(1e-30));
        println!("{:8} {:40} k={k:5}: max |rust - cuda| = {err:.3e} (max |w| {mag:.3e})", t.ty.name(), t.name);
        let file = format!("{i}.bin");
        std::fs::write(std::path::Path::new(out).join(&file), inkling_cuda::as_bytes(&rust))?;
        index.push_str(&format!("{}\t{file}\t{nrows}\t{k}\n", t.name));
    }
    std::fs::write(std::path::Path::new(out).join("index.tsv"), index)?;
    println!("worst relative |rust - cuda|: {worst:.2e}; Rust rows in {out}/ (check with tools/codec_oracle.py)");
    Ok(())
}

/// CPU expert executor vs the GPU kernel on the same weights and inputs, for every offloaded layer
/// (INKLING_OFFLOAD=all by default).
fn cpumoetest(model: &str) -> Result<()> {
    if std::env::var_os("INKLING_OFFLOAD").is_none() {
        // SAFETY: single-threaded, before the engine starts
        unsafe { std::env::set_var("INKLING_OFFLOAD", "all") };
    }
    let eng = inkling_engine::Engine::load(model, 4096)?;
    for (li, rel, mag) in eng.test_cpu_moe(4)? {
        println!("layer {li:2}: relative RMS |cpu - gpu| = {rel:.2e} (max |y| {mag:.3})");
    }
    for li in [0usize, 23] {
        let (us, gbs, raw) = eng.bench_cpu_moe(li, 200)?;
        println!("layer {li:2}: {us:.0} us per visit, {gbs:.1} GB/s of expert weights (plain parallel read: {raw:.1} GB/s)");
    }
    Ok(())
}

fn gemmtest(model: &str) -> Result<()> {
    let eng = inkling_engine::Engine::load(model, 4096)?;
    for t in [1usize, 37, 64, 512] {
        let (err, mag, ms) = eng.test_gemm(0, t, 20)?;
        let flops = 2.0 * t as f64 * 2304.0 * (6528.0 + 2048.0);
        println!("T={t:4}: max |gemm - matvec| = {err:.3e} (max |y| {mag:.2}) | {ms:.3} ms = {:.1} TOPS", flops / ms / 1e9);
    }
    Ok(())
}

/// KV-cache format study: KL / top-1 of each cache type (K and V) against the f16 cache, over `n` tokens of
/// llama.cpp docs and sources (reference/ checkout). Loads the engine once per type.
fn kvstudy(model: &str, n: usize) -> Result<()> {
    use inkling_engine::KvType::{self, *};
    let tok = inkling_core::Tokenizer::from_gguf(&inkling_core::Gguf::open(model)?)?;
    // evaluation text: llama.cpp docs (prose) then its core sources (code), from the git-ignored reference checkout
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    for dir in ["reference/src/docs", "reference/src/src"] {
        let mut stack = vec![std::path::PathBuf::from(dir)];
        let mut found = Vec::new();
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d)?.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "md" || x == "cpp" || x == "h") {
                    found.push(p);
                }
            }
        }
        found.sort();
        files.extend(found);
    }
    let mut ids = Vec::new();
    for f in &files {
        ids.extend(tok.encode(&(std::fs::read_to_string(f).unwrap_or_default() + "\n\n"), false)?);
        if ids.len() >= n {
            break;
        }
    }
    ensure!(ids.len() >= n, "only {} tokens of evaluation text (needs the reference/ checkout)", ids.len());
    ids.truncate(n);
    // KL at ~2048 sampled positions (the baseline logits of all positions would not fit in RAM at long context)
    let stride = (n / 2048).max(1);
    let keep = |pos: usize| pos % stride == stride - 1;
    let set = |k: KvType, v: KvType| unsafe {
        std::env::set_var("INKLING_KV_K", k.name());
        std::env::set_var("INKLING_KV_V", v.name());
    };
    set(F16, F16);
    let mut base: Vec<Vec<f32>> = Vec::new();
    {
        let mut eng = inkling_engine::Engine::load(model, n)?;
        eng.prefill_each(&ids, &mut |pos, row| {
            if keep(pos) {
                base.push(row.to_vec());
            }
        })?;
    }
    println!("== {n} tokens of llama.cpp docs + sources, KL against the f16 cache at {} positions", base.len());
    // INKLING_KVSTUDY_FAKE=bits (or kbits:vbits, 0 = none): also fake-quantize K/V on top of each cache
    if let Ok(b) = std::env::var("INKLING_KVSTUDY_FAKE") {
        let (kb, vb) = b.split_once(':').unwrap_or((&b, &b));
        unsafe {
            std::env::set_var("INKLING_KQ", kb);
            std::env::set_var("INKLING_VQ", vb);
        }
    }
    // INKLING_KVSTUDY=k:v,k:v,... overrides the list of cache types
    let mut list = vec![(F16, F16), (Q8, Q8), (Q6, Q6), (Q6, Q5), (Q5, Q5), (Q4, Q4), (Q8, Q6), (Q8, Q4), (Q6, Q4), (Q4, Q6)];
    if let Ok(spec) = std::env::var("INKLING_KVSTUDY") {
        list.clear();
        for kv in spec.split(',') {
            let (k, v) = kv.split_once(':').unwrap_or((kv, kv));
            list.push((KvType::parse(k)?, KvType::parse(v)?));
        }
    }
    for (k, v) in list {
        set(k, v);
        let mut eng = inkling_engine::Engine::load(model, n)?;
        let (mut kls, mut agree, mut i) = (Vec::with_capacity(base.len()), 0usize, 0usize);
        eng.prefill_each(&ids, &mut |pos, row| {
            if keep(pos) {
                let (kl, top1) = kl_top1(row, &base[i]);
                kls.push(kl);
                agree += top1 as usize;
                i += 1;
            }
        })?;
        let m = kls.len();
        let mean = kls.iter().sum::<f64>() / m as f64;
        let late = kls[3 * m / 4..].iter().sum::<f64>() / (m - 3 * m / 4) as f64;
        kls.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let per_tok = inkling_engine::kv_bytes_per_token(&eng.cfg, k, v);
        println!(
            "  K {:<3} V {:<3} {:>6.2} KB/token  mean KL {mean:.5} (last quarter {late:.5})  p99 {:.4}  top-1 {:.2}%",
            k.name(), v.name(), per_tok as f64 / 1024.0, kls[m * 99 / 100], 100.0 * agree as f64 / m as f64
        );
    }
    unsafe {
        std::env::remove_var("INKLING_KV_K");
        std::env::remove_var("INKLING_KV_V");
    }
    Ok(())
}

/// Prompt caching must not change results: cached continuations vs fresh runs (greedy), plus sampling.
fn cachetest(model: &str) -> Result<()> {
    let mut eng = inkling_engine::Engine::load(model, 8192)?;
    let tok = inkling_core::Tokenizer::from_gguf(&inkling_core::Gguf::open(model)?)?;
    let g = inkling_engine::Sampling::greedy();
    let a = tok.encode("<|message_user|><|content_text|>Name three rivers in Europe.<|end_message|><|message_model|><|content_text|>", true)?;
    let fresh = |eng: &mut inkling_engine::Engine, p: &[u32]| -> Result<Vec<u32>> {
        eng.reset()?;
        eng.generate(p, 24, &g, |_| true)
    };
    let out_a = fresh(&mut eng, &a)?;
    // (1) extension of prompt + generated tokens: state reused directly
    let mut b = a.clone();
    b.extend_from_slice(&out_a);
    b.extend(tok.encode(" Also, ", false)?);
    let fb = fresh(&mut eng, &b)?;
    eng.reset()?;
    eng.generate(&a, 24, &g, |_| true)?;
    let (cb, reused_b) = eng.generate_ex(&b, 24, &g, &mut |_| true)?;
    println!("extension: reused {reused_b} of {} prompt tokens, identical to fresh: {}", b.len(), cb == fb);
    // (2) different continuation of the same prompt: conv snapshot restored
    let mut c = a.clone();
    c.extend(tok.encode(" The Danube, the Rhine and", false)?);
    let fc = fresh(&mut eng, &c)?;
    eng.reset()?;
    eng.generate(&a, 24, &g, |_| true)?;
    let (cc, reused_c) = eng.generate_ex(&c, 24, &g, &mut |_| true)?;
    println!("snapshot: reused {reused_c} of {} prompt tokens, identical to fresh: {}", c.len(), cc == fc);
    // (3) same prompt again (regenerate)
    let (ca, reused_a) = eng.generate_ex(&c, 24, &g, &mut |_| true)?;
    println!("repeat: reused {reused_a} of {} prompt tokens, identical: {}", c.len(), ca == fc);
    // sampling: two seeds differ, same seed repeats
    let s1 = inkling_engine::Sampling { temperature: 0.8, top_p: 0.95, min_p: 0.0, top_k: 0, seed: 1, ..inkling_engine::Sampling::greedy() };
    let s2 = inkling_engine::Sampling { seed: 2, ..s1 };
    let x1 = eng.generate(&a, 24, &s1, |_| true)?;
    let x1b = eng.generate(&a, 24, &s1, |_| true)?;
    let x2 = eng.generate(&a, 24, &s2, |_| true)?;
    println!("sampling: seed 1 repeatable: {}, seed 2 differs: {}", x1 == x1b, x1 != x2);
    println!("  greedy: {}", tok.decode(&out_a, false).replace('\n', " "));
    println!("  seed 1: {}", tok.decode(&x1, false).replace('\n', " "));
    println!("  seed 2: {}", tok.decode(&x2, false).replace('\n', " "));
    Ok(())
}

/// Render chat test cases with the native template (one JSON string per line; compare with tools/chat_oracle.py).
fn rendertest(cases: &str) -> Result<()> {
    let v: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(cases)?)?;
    for c in v {
        let msgs = c["messages"].as_array().cloned().unwrap_or_default();
        let tools = c.get("tools").and_then(|t| t.as_array()).cloned();
        let r = inkling_core::chat::render(&msgs, tools.as_deref(), c.get("reasoning_effort"))?;
        println!("{}", serde_json::to_string(&r)?);
    }
    Ok(())
}

/// OpenAI-compatible server: inkling serve <model> [--host H] [--port P] [--ctx N] [--api-key K] [--temp T]
/// [--top-p P] [--top-k K] [--min-p P] [--repeat-penalty R] [--repeat-last-n N] [--mmproj FILE] [--model-id NAME]
/// [--reasoning-budget N] (unlimited by default) [--no-loop-guard] [--cors] [--insecure-no-auth] [--silent]
fn serve(model: &str, flags: &[String]) -> Result<()> {
    let get = |name: &str| flags.iter().position(|a| a == name).and_then(|i| flags.get(i + 1)).cloned();
    let num = |name: &str| -> Result<Option<f64>> { get(name).map(|v| v.parse::<f64>().map_err(|e| anyhow::anyhow!("{name}: {e}"))).transpose() };
    let mut d = inkling_server::Defaults::default();
    if let Some(v) = num("--temp")? { d.temperature = v as f32; }
    if let Some(v) = num("--top-p")? { d.top_p = v as f32; }
    if let Some(v) = num("--top-k")? { d.top_k = v as i32; }
    if let Some(v) = num("--min-p")? { d.min_p = v as f32; }
    if let Some(v) = num("--repeat-penalty")? { d.repeat_penalty = v as f32; }
    if let Some(v) = num("--repeat-last-n")? { d.repeat_last_n = v as i32; }
    let model_id = get("--model-id").unwrap_or_else(|| {
        std::path::Path::new(model).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "inkling-2-mini".into())
    });
    let reasoning_budget = if flags.iter().any(|a| a == "--reasoning-budget") {
        let v = get("--reasoning-budget").ok_or_else(|| anyhow::anyhow!("--reasoning-budget needs a value"))?;
        Some(v.parse::<usize>().map_err(|e| anyhow::anyhow!("--reasoning-budget: {e}"))?)
    } else {
        None
    };
    let api_key = if flags.iter().any(|a| a == "--api-key") {
        Some(get("--api-key").filter(|v| !v.is_empty() && !v.starts_with("--")).ok_or_else(|| anyhow::anyhow!("--api-key needs a non-empty value"))?)
    } else {
        std::env::var("INKLING_API_KEY").ok()
    };
    let opts = inkling_server::Options {
        host: get("--host").unwrap_or_else(|| "127.0.0.1".into()),
        port: num("--port")?.map(|v| v as u16).unwrap_or(8080),
        n_ctx: get("--ctx").map(|v| parse_tokens(&v)).transpose()?.unwrap_or(131072),
        api_key,
        insecure_no_auth: flags.iter().any(|a| a == "--insecure-no-auth"),
        cors: flags.iter().any(|a| a == "--cors"),
        model_id,
        defaults: d,
        mmproj: get("--mmproj"),
        reasoning_budget,
        loop_guard: !flags.iter().any(|a| a == "--no-loop-guard"),
        log: !flags.iter().any(|a| a == "--silent"),
    };
    inkling_server::serve(model, opts)
}

/// A KV cache spec: one type for keys and values ("q6") or K:V ("q8:q4").
fn parse_kv_pair(s: &str) -> Result<(inkling_engine::KvType, inkling_engine::KvType)> {
    use inkling_engine::KvType;
    Ok(match s.split_once(':') {
        Some((k, v)) => (KvType::parse(k)?, KvType::parse(v)?),
        None => (KvType::parse(s)?, KvType::parse(s)?),
    })
}

/// A token count, plain ("131072") or with a binary suffix ("128k" = 131072, "1M" = 1048576, "1.5M").
fn parse_tokens(s: &str) -> Result<usize> {
    let t = s.trim().to_ascii_lowercase();
    let (num, mul) = if let Some(n) = t.strip_suffix('k') {
        (n, 1024.0)
    } else if let Some(n) = t.strip_suffix('m') {
        (n, 1048576.0)
    } else {
        (t.as_str(), 1.0)
    };
    let v: f64 = num.parse().map_err(|_| anyhow::anyhow!("`{s}` is not a token count (examples: 4096, 128k, 1M)"))?;
    ensure!(v.is_finite() && v >= 0.0, "`{s}` is not a token count");
    Ok((v * mul).round() as usize)
}

/// 131072 -> "128k", 1048576 -> "1M", other counts as plain numbers.
fn fmt_tokens(n: usize) -> String {
    if n >= 1 << 20 && n % (1 << 20) == 0 {
        format!("{}M", n >> 20)
    } else if n >= 1024 && n % 1024 == 0 {
        format!("{}k", n >> 10)
    } else {
        n.to_string()
    }
}

/// Speed at chosen context depths, for one or more KV cache types:
/// inkling bench <model> [--ctx N] [--fill 0,128k,512k,1M] [--kv q4,q6] [--gen N].
/// Each KV type loads the engine once and fills the context in a single pass: prefill to the first depth, decode
/// `gen` tokens there, continue the prefill from the cached state to the next depth, and so on. Reports the prompt
/// speed of each prefill segment and the decode speed at each depth.
fn bench(model: &str, flags: &[String]) -> Result<()> {
    use inkling_engine::{KvType, Sampling};
    let (mut ctx, mut fill, mut n_gen) = (None, vec![0usize], 128usize);
    let mut it = flags.iter();
    while let Some(f) = it.next() {
        let (name, inline) = match f.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n, Some(v.to_owned())),
            _ => (f.as_str(), None),
        };
        let mut val = || inline.clone().or_else(|| it.next().cloned()).ok_or_else(|| anyhow::anyhow!("{name} needs a value"));
        match name {
            "--ctx" => ctx = Some(parse_tokens(&val()?)?),
            "--fill" => fill = val()?.split(',').map(parse_tokens).collect::<Result<_>>()?,
            "--gen" => n_gen = parse_tokens(&val()?)?,
            _ => bail!("bench: unknown option `{f}` (options: --ctx N, --fill LIST, --kv LIST, --gen N, --offload MODE)"),
        }
    }
    // the prompt cache continues from a snapshot only while the tokens decoded after it fit the sliding-window margin
    ensure!((1..=2000).contains(&n_gen), "--gen must be between 1 and 2000");
    fill.sort_unstable();
    fill.dedup();
    let g = inkling_core::Gguf::open(model)?;
    let cfg = inkling_core::Config::from_gguf(&g)?;
    let tok = inkling_core::Tokenizer::from_gguf(&g)?;
    drop(g);
    let max_fill = *fill.last().unwrap();
    let ctx = ctx.unwrap_or_else(|| (max_fill + n_gen + 1).next_multiple_of(1024).clamp(4096, cfg.context_length));
    ensure!(ctx > n_gen + 1, "--ctx {ctx} leaves no room for --gen {n_gen}");
    // a prompt of depth d plus the decoded tokens must fit the context: the deepest point may be a little short
    let limit = ctx - n_gen - 1;
    // (depth, label): rows keep the requested size as their label ("1M" even when shortened to fit)
    let mut depths: Vec<(usize, String)> = fill.iter().map(|&d| (d.clamp(1, limit), fmt_tokens(d))).collect();
    depths.dedup_by_key(|p| p.0);
    if max_fill > limit {
        println!("note: --fill {} is capped to {limit} tokens so that the {n_gen} decoded tokens fit in --ctx {ctx}", fmt_tokens(max_fill));
    }
    let kvs: Vec<(KvType, KvType)> = match std::env::var("INKLING_KV_LIST") {
        Ok(list) => list.split(',').map(parse_kv_pair).collect::<Result<_>>()?,
        Err(_) => vec![KvType::from_env()?],
    };
    // filler text compiled into the binary, repeated to the deepest point (speed does not depend on the content)
    let base = tok.encode(include_str!("../../../tests/data/prompt_long.txt"), false)?;
    let seq: Vec<u32> = base.iter().cycle().take(depths.last().unwrap().0).copied().collect();
    let name = std::path::Path::new(model).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    println!("{name}, context {} ({ctx} tokens), {n_gen} decoded tokens at each depth", fmt_tokens(ctx));
    let label = |k: KvType, v: KvType| if k == v { k.name().to_owned() } else { format!("{}:{}", k.name(), v.name()) };
    let gib = |b: f64| b / (1u64 << 30) as f64;
    // per KV type: (label, rows of (depth, prompt tok/s of the segment ending there, decode tok/s))
    let mut all: Vec<(String, Vec<(usize, Option<f64>, f64)>)> = Vec::new();
    for &(k, v) in &kvs {
        // SAFETY: single-threaded here; the previous engine (and its CPU threads) was dropped
        unsafe {
            std::env::set_var("INKLING_KV_K", k.name());
            std::env::set_var("INKLING_KV_V", v.name());
        }
        let t = Instant::now();
        let mut eng = inkling_engine::Engine::load(model, ctx)?;
        let (free, total) = inkling_cuda::cudarc::driver::result::mem_get_info()?;
        let per_tok = inkling_engine::kv_bytes_per_token(&eng.cfg, k, v);
        println!(
            "\nKV {}: {:.1} KiB/token, {:.2} GiB at this context | loaded in {:.1} s, VRAM in use {:.1} / {:.1} GiB ({})",
            label(k, v), per_tok as f64 / 1024.0, gib((per_tok * ctx) as f64), t.elapsed().as_secs_f64(),
            gib((total - free) as f64), gib(total as f64), eng.gpu.info.name
        );
        let greedy = Sampling::greedy();
        eng.generate(&seq[..seq.len().min(16)], 4, &greedy, |_| true)?; // warm-up: capture the graphs
        eng.reset()?;
        println!("  {:>7}  {:<38}  {}", "depth", "prompt", "decode");
        let mut rows = Vec::new();
        let mut prev = 0;
        let mut prev_label = String::from("0");
        for (d, lbl) in &depths {
            let d = *d;
            use std::io::Write;
            print!("  {lbl:>7}  ");
            let _ = std::io::stdout().flush();
            let t0 = Instant::now();
            let mut first = None;
            let (out, reused) = eng.generate_ex(&seq[..d], n_gen, &greedy, &mut |_| {
                first.get_or_insert(t0.elapsed().as_secs_f64());
                true
            })?;
            let total_s = t0.elapsed().as_secs_f64();
            let ttft = first.unwrap_or(total_s);
            let dec = (out.len() - 1) as f64 / (total_s - ttft).max(1e-9);
            // prompt speed only for segments long enough to mean something
            let (start, from) = if reused > 0 { (prev, prev_label.as_str()) } else { (0, "0") };
            let pp = (d - start >= 512).then(|| (d - start) as f64 / ttft);
            let pp_txt = pp.map_or(String::new(), |r| format!("{from}→{lbl}: {r:.0} tok/s in {ttft:.1} s"));
            println!("{pp_txt:<38}  {dec:.1} tok/s");
            rows.push((d, pp, dec));
            prev = d;
            prev_label = lbl.clone();
        }
        if let Some((calls, us)) = eng.cpu_moe_stats() {
            println!("  CPU experts: {us:.0} us per layer visit ({calls} visits)");
        }
        if eng.has_draft() {
            let s = eng.spec_stats;
            println!("  speculative decoding: {:.2} tokens per step ({} of {} drafted tokens accepted)", s.tokens_per_pass(), s.accepted, s.drafted);
        }
        if eng.moe_tl.is_some() {
            for slot in [10usize, 21] {
                let tl = eng.moe_timeline(slot)?;
                let t0 = tl.iter().map(|r| r[0]).min().unwrap();
                let rel = |k: usize, f: fn(u64, u64) -> u64| tl.iter().map(|r| r[k] - t0).fold(if f(0, 1) == 0 { u64::MAX } else { 0 }, f) as f64 / 1e3;
                print!("moe timeline slot {slot} (us, min..max over blocks):");
                for (k, name) in ["start", "staged", "A done", "barrier", "h staged", "end"].iter().enumerate() {
                    print!(" {name} {:.1}..{:.1} |", rel(k, u64::min), rel(k, u64::max));
                }
                println!();
            }
        }
        all.push((label(k, v), rows));
    }
    unsafe {
        std::env::remove_var("INKLING_KV_K");
        std::env::remove_var("INKLING_KV_V");
    }
    if all.len() > 1 {
        println!("\ndecode tok/s by depth:");
        print!("  {:>7}", "depth");
        for (l, _) in &all {
            print!("  {l:>8}");
        }
        println!();
        for (i, (_, lbl)) in depths.iter().enumerate() {
            print!("  {lbl:>7}");
            for (_, rows) in &all {
                print!("  {:>8.1}", rows[i].2);
            }
            println!();
        }
    }
    Ok(())
}

/// Greedy generation from a raw prompt (special tokens parsed); reports prefill and decode speed.
/// Speculative decoding check: greedy generation with and without the drafter on a chat prompt; acceptance,
/// speed and whether the outputs agree.
fn spectest(model: &str, draft: &str, k: usize, n_gen: usize) -> Result<()> {
    let mut eng = inkling_engine::Engine::load(model, 16384)?;
    let tok = inkling_core::Tokenizer::from_gguf(&inkling_core::Gguf::open(model)?)?;
    eng.attach_draft(draft)?;
    let prompts = [
        "Write a Python function that returns the n-th Fibonacci number iteratively, with a short docstring.",
        "Explain in a few paragraphs why the sky is blue.",
        "List the planets of the solar system with one fact about each.",
    ];
    let eos = tok.eos;
    // INKLING_TEMP etc. as for generate (sampling_from_env); greedy by default
    let smp = sampling_from_env();
    for p in prompts {
        let msgs = vec![serde_json::json!({"role": "user", "content": p})];
        let text = inkling_core::chat::render(&msgs, None, Some(&serde_json::json!(0.0)))?;
        let ids = tok.encode(&text, true)?;
        eng.use_spec = false;
        let t0 = Instant::now();
        let base = eng.generate(&ids, n_gen, &smp, |t| t != eos)?;
        let t_base = t0.elapsed().as_secs_f64();
        eng.use_spec = true;
        let before = eng.spec_stats;
        let t0 = Instant::now();
        let (spec, _) = eng.generate_spec(&ids, n_gen, k, &smp, &mut |t| t != eos)?;
        let t_spec = t0.elapsed().as_secs_f64();
        let mut st = eng.spec_stats;
        st.passes -= before.passes;
        st.drafted -= before.drafted;
        st.accepted -= before.accepted;
        let same = base.iter().zip(&spec).take_while(|(a, b)| a == b).count();
        println!(
            "k={k}: {:.1} tokens/pass ({} of {} drafts accepted, {:.0}%), base {:.1} tok/s, spec {:.1} tok/s, outputs agree for {same}/{} tokens",
            st.tokens_per_pass(), st.accepted, st.drafted, 100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
            base.len() as f64 / t_base, spec.len() as f64 / t_spec, base.len().min(spec.len())
        );
        let piece = |v: &[u32]| v.iter().map(|&t| String::from_utf8_lossy(&tok.token_bytes(t, true)).into_owned()).collect::<Vec<_>>().join("|");
        if same < base.len().min(spec.len()) {
            let lo = same.saturating_sub(4);
            println!("  diverge at {same}: base [{}]  spec [{}]", piece(&base[lo..(same + 4).min(base.len())]), piece(&spec[lo..(same + 4).min(spec.len())]));
        }
        let s: String = spec.iter().map(|&t| String::from_utf8_lossy(&tok.token_bytes(t, true)).into_owned()).collect();
        println!("  {}", s.chars().take(300).collect::<String>().replace('\n', " "));
    }
    Ok(())
}

/// Parallel streams check (run with --parallel N): N chat prompts decoded together. Every batched step must give the
/// same tokens as stepping each stream alone; also compares with single-stream generation and reports the speed.
fn partest(model: &str, n_gen: usize) -> Result<()> {
    let mut eng = inkling_engine::Engine::load(model, 16384)?;
    let n = eng.n_streams();
    let tok = inkling_core::Tokenizer::from_gguf(&inkling_core::Gguf::open(model)?)?;
    let topics = [
        "Write a Python function that returns the n-th Fibonacci number iteratively, with a short docstring.",
        "Explain in a few paragraphs why the sky is blue.",
        "List the planets of the solar system with one fact about each.",
        "Write a haiku about GPUs, then explain it.",
        "What are the main differences between TCP and UDP?",
        "Give me a recipe for a simple tomato pasta.",
        "Summarize the plot of a heist movie you invent, in five sentences.",
        "Write a Rust function that reverses the words of a sentence.",
    ];
    let smp = sampling_from_env();
    let prompts: Vec<Vec<u32>> = (0..n)
        .map(|i| {
            let msgs = vec![serde_json::json!({"role": "user", "content": topics[i % topics.len()]})];
            let text = inkling_core::chat::render(&msgs, None, Some(&serde_json::json!(0.0)))?;
            tok.encode(&text, true)
        })
        .collect::<Result<_>>()?;
    // 1) reference: each stream alone (rows of one)
    let mut alone = vec![Vec::new(); n];
    for s in 0..n {
        eng.par_begin(s, &prompts[s], &[], &smp)?;
        for _ in 0..n_gen {
            alone[s].push(eng.par_step(&[s])?[0]);
        }
    }
    // 2) all streams in one batch (the prompts are cached now: started again from the same prompts)
    let rows: Vec<usize> = (0..n).collect();
    for s in 0..n {
        let reused = eng.par_begin(s, &prompts[s], &[], &smp)?;
        ensure!(reused + 1 == prompts[s].len(), "stream {s}: expected the whole prompt head from the cache, got {reused}");
    }
    let mut batch = vec![Vec::new(); n];
    let t0 = Instant::now();
    for _ in 0..n_gen {
        for (s, t) in eng.par_step(&rows)?.into_iter().enumerate() {
            batch[s].push(t);
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let mut exact = true;
    for s in 0..n {
        let same = alone[s].iter().zip(&batch[s]).take_while(|(a, b)| a == b).count();
        exact &= same == n_gen;
        println!("stream {s}: batched = alone for {same}/{n_gen} tokens");
    }
    println!("{n} streams x {n_gen} tokens: {:.1} tok/s in total, {:.1} tok/s per stream, {:.2} ms per step", (n * n_gen) as f64 / dt, n_gen as f64 / dt, dt * 1e3 / n_gen as f64);
    // 3) single-stream generation on stream 0 (decode path) for comparison
    eng.select_stream(0)?;
    let t0 = Instant::now();
    let (single, reused) = eng.generate_ex(&prompts[0], n_gen, &smp, &mut |_| true)?;
    let dt1 = t0.elapsed().as_secs_f64();
    let same = single.iter().zip(&batch[0]).take_while(|(a, b)| a == b).count();
    println!("single stream: {:.1} tok/s; stream 0 agrees with it for {same}/{n_gen} tokens ({reused} of {} prompt tokens cached)", n_gen as f64 / dt1, prompts[0].len());
    let s: String = batch[n - 1].iter().map(|&t| String::from_utf8_lossy(&tok.token_bytes(t, true)).into_owned()).collect();
    println!("stream {}: {}", n - 1, s.chars().take(240).collect::<String>().replace('\n', " "));
    // more than 6 rows run the projections on the tensor-core GEMM instead of the batched matvec (another
    // summation order); INKLING_NO_MV_B=1 uses the GEMM for every row count, then the comparison is exact again
    if n > 6 && std::env::var_os("INKLING_NO_MV_B").is_none() {
        if !exact {
            println!("note: with more than 6 streams the projections use another kernel; run with INKLING_NO_MV_B=1 for an exact comparison");
        }
        return Ok(());
    }
    ensure!(exact, "batched steps differ from single-row steps");
    Ok(())
}

/// Short-chain check: logits of 1..8 tokens processed as one chunk vs. the same tokens decoded one at a time.
fn chaintest(model: &str) -> Result<()> {
    let mut eng = inkling_engine::Engine::load(model, 8192)?;
    let tok = inkling_core::Tokenizer::from_gguf(&inkling_core::Gguf::open(model)?)?;
    let base = tok.encode(include_str!("../../../tests/data/prompt_long.txt"), false)?;
    let nv = eng.cfg.n_vocab_unpadded;
    let n0 = 800;
    let lsm = |r: &[f32]| {
        let m = r.iter().cloned().fold(f32::MIN, f32::max);
        let z: f64 = r.iter().map(|&v| ((v - m) as f64).exp()).sum();
        r.iter().map(|&v| (v - m) as f64 - z.ln()).collect::<Vec<f64>>()
    };
    let argmax = |r: &[f32]| r.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    for t in [1usize, 2, 3, 5, 8] {
        let toks = &base[n0..n0 + t];
        eng.prefill_fresh(&base[..n0])?;
        let chain = eng.chunk_rows(toks, n0)?;
        eng.prefill_fresh(&base[..n0])?;
        let mut kl_max = 0f64;
        let mut agree = 0;
        for (i, &tk) in toks.iter().enumerate() {
            let r = eng.step(tk, n0 + i, None)?;
            let c = &chain[i * nv..(i + 1) * nv];
            let (p, q) = (lsm(&r), lsm(c));
            let kl: f64 = p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum();
            kl_max = kl_max.max(kl);
            agree += (argmax(&r) == argmax(c)) as usize;
        }
        println!("T={t}: max KL(step || chain) {kl_max:.5}, argmax agree {agree}/{t}");
    }
    Ok(())
}

/// Timing study for speculative decoding: one decode step vs. one t-token verify pass at a given depth.
fn specbench(model: &str, depth: usize) -> Result<()> {
    let mut eng = inkling_engine::Engine::load(model, depth + 64)?;
    let tok = inkling_core::Tokenizer::from_gguf(&inkling_core::Gguf::open(model)?)?;
    let base = tok.encode(include_str!("../../../tests/data/prompt_long.txt"), false)?;
    let fill: Vec<u32> = base.iter().copied().cycle().take(depth).collect();
    if depth > 0 {
        eng.prefill_fresh(&fill)?;
    }
    let ts: Vec<usize> = match std::env::var("INKLING_SPEC_TS") {
        Ok(v) => v.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?,
        Err(_) => vec![1, 2, 3, 4, 5, 6, 8, 12, 16],
    };
    let (dec, ver) = eng.bench_verify(depth, &ts, 50)?;
    println!("depth {}: decode step {dec:.2} ms ({:.1} tok/s)", fmt_tokens(depth), 1e3 / dec);
    println!("{:>4} {:>10} {:>10} {:>16}", "t", "verify ms", "x decode", "break-even acc");
    for (t, v) in ts.iter().zip(&ver) {
        // tokens per verify pass needed to match plain decode
        println!("{t:>4} {v:>10.2} {:>10.2} {:>16.2}", v / dec, v / dec);
    }
    if let Some(b) = eng.moe_b_tl.as_ref() {
        // phase timeline of the last short-chain MoE launch: median block, us since the earliest start
        let raw = eng.gpu.read_f32(b.ptr, b.bytes / 4)?;
        let v: Vec<u64> = raw.chunks(2).map(|c| c[0].to_bits() as u64 | (c[1].to_bits() as u64) << 32).collect();
        let nb = (v.len() - 4) / 8;
        let st = &v[nb * 8..];
        println!("  union: {:.1} experts per layer on average ({:.1} on FP4 layers, {} launches)", st[0] as f64 / st[1].max(1) as f64, st[2] as f64 / st[3].max(1) as f64, st[1]);
        let t0 = (0..nb).map(|i| v[i * 8]).min().unwrap_or(0);
        let names = ["start", "A done", "Q start", "Q done", "B start", "B done", "C start", "end"];
        for (k, nm) in names.iter().enumerate() {
            let mut xs: Vec<f64> = (0..nb).map(|i| (v[i * 8 + k] - t0) as f64 / 1e3).collect();
            xs.sort_by(f64::total_cmp);
            println!("  {nm:>8}: median {:7.1} us, max {:7.1} us", xs[nb / 2], xs[nb - 1]);
        }
    }
    Ok(())
}

fn generate(model: &str, prompt: &str, n_gen: usize) -> Result<()> {
    use std::io::Write;
    let mut eng = inkling_engine::Engine::load(model, 16384)?;
    let tok = inkling_core::Tokenizer::from_gguf(&inkling_core::Gguf::open(model)?)?;
    let text = std::fs::read_to_string(prompt).unwrap_or_else(|_| prompt.to_owned());
    let ids = tok.encode(&text, true)?;
    print!("{}", text);
    let t0 = Instant::now();
    let mut first: Option<f64> = None;
    let eos = tok.eos;
    let out = eng.generate(&ids, n_gen, &sampling_from_env(), |t| {
        if first.is_none() {
            first = Some(t0.elapsed().as_secs_f64());
        }
        if t == eos {
            return false;
        }
        print!("{}", String::from_utf8_lossy(&tok.token_bytes(t, true)));
        let _ = std::io::stdout().flush();
        true
    })?;
    let total = t0.elapsed().as_secs_f64();
    let ttft = first.unwrap_or(total);
    let n = out.len().saturating_sub(1);
    println!("
---
prompt {} tok, time to first token {:.0} ms ({:.0} tok/s) | decode {} tok in {:.2}s ({:.1} tok/s)",
        ids.len(), ttft * 1e3, ids.len() as f64 / ttft, n, total - ttft, n as f64 / (total - ttft).max(1e-9));
    Ok(())
}

/// Relative L2 error ‖a−b‖/‖b‖.
fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

/// KL(ref || ours) over softmax of logits, and whether the argmax agrees.
fn kl_top1(ours: &[f32], reference: &[f32]) -> (f64, bool) {
    let lse = |v: &[f32]| {
        let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lo, lr) = (lse(ours), lse(reference));
    let mut kl = 0f64;
    for (o, r) in ours.iter().zip(reference) {
        let pr = (*r as f64 - lr).exp();
        kl += pr * ((*r as f64 - lr) - (*o as f64 - lo));
    }
    let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    (kl, am(ours) == am(reference))
}

/// Replay a refdump prompt token by token; compare every layer output (l_out-<slot>) and the logits.
/// Batched prefill of the whole dump prompt; KL / top-1 of every position's logits against the reference.
/// Long-prompt validation against a `refdump --every S` dump (logits only at sampled positions and the last 32):
/// prefill all but the last 32 tokens (rows compared at the sampled positions), then decode the last 32 one by one.
fn validate_deep(model: &str, dump: &str) -> Result<()> {
    use inkling_core::npy;
    let dir = std::path::Path::new(dump);
    let toks: Vec<u32> = npy::read(dir.join("tokens.npy"))?.data.iter().map(|&v| v as u32).collect();
    let pos: Vec<usize> = npy::read(dir.join("positions.npy"))?.data.iter().map(|&v| v as usize).collect();
    let ref_logits = npy::read(dir.join("logits.npy"))?;
    let nvr = ref_logits.shape[1];
    let t_n = toks.len();
    let tail = 32.min(t_n - 1);
    let mut eng = inkling_engine::Engine::load(model, (t_n + 64).next_power_of_two().max(4096))?;
    let nv = eng.cfg.n_vocab_unpadded;
    let row_of = |t: usize| pos.binary_search(&t).ok();
    let mut res: Vec<(usize, f64, bool, &str)> = Vec::new();
    eng.prefill_each(&toks[..t_n - tail], &mut |t, row| {
        if let Some(i) = row_of(t) {
            let (kl, top1) = kl_top1(row, &ref_logits.data[i * nvr..i * nvr + nv]);
            res.push((t, kl, top1, "prefill"));
        }
    })?;
    for t in t_n - tail..t_n {
        let row = eng.step(toks[t], t, None)?;
        if let Some(i) = row_of(t) {
            let (kl, top1) = kl_top1(&row, &ref_logits.data[i * nvr..i * nvr + nv]);
            res.push((t, kl, top1, "decode"));
        }
    }
    // mean KL per depth band
    let bands = [0usize, 1024, 4096, 8192, 16384, 32768, 65536, 131072, usize::MAX];
    for w in bands.windows(2) {
        for kind in ["prefill", "decode"] {
            let v: Vec<&(usize, f64, bool, &str)> = res.iter().filter(|r| r.0 >= w[0] && r.0 < w[1] && r.3 == kind).collect();
            if v.is_empty() { continue; }
            let mean = v.iter().map(|r| r.1).sum::<f64>() / v.len() as f64;
            let worst = v.iter().map(|r| r.1).fold(0.0, f64::max);
            let agree = v.iter().filter(|r| r.2).count();
            println!("{kind:>7} positions {:>6}..{:<6} n={:4}  mean KL {mean:.5}  max {worst:.4}  top-1 {agree}/{}", w[0], w[1].min(t_n), v.len(), v.len());
        }
    }
    Ok(())
}

fn validate_prefill(model: &str, dump: &str) -> Result<()> {
    use inkling_core::npy;
    let dir = std::path::Path::new(dump);
    let toks = npy::read(dir.join("tokens.npy"))?;
    let ref_logits = npy::read(dir.join("logits.npy"))?;
    let t_n = toks.data.len();
    let mut eng = inkling_engine::Engine::load(model, 4096)?;
    let nv = eng.cfg.n_vocab_unpadded;
    let n_vocab_ref = ref_logits.shape[1];
    let ids: Vec<u32> = toks.data.iter().map(|&v| v as u32).collect();
    eng.prefill_logits(&ids)?; // warm-up
    let t0 = Instant::now();
    let logits = eng.prefill_logits(&ids)?;
    let el = t0.elapsed().as_secs_f64();
    let mut kls = Vec::with_capacity(t_n);
    let mut agree = 0usize;
    for t in 0..t_n {
        let (kl, top1) = kl_top1(&logits[t * nv..(t + 1) * nv], &ref_logits.data[t * n_vocab_ref..t * n_vocab_ref + nv]);
        if t < 3 || kl > 0.05 || std::env::var_os("INKLING_KL_ALL").is_some() {
            println!("t={t:3}  KL={kl:.5}  top1={}", if top1 { "same" } else { "DIFF" });
        }
        kls.push(kl);
        agree += top1 as usize;
    }
    let mean = kls.iter().sum::<f64>() / t_n as f64;
    kls.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("--- prefill {t_n} tokens: mean KL {mean:.5}, median {:.6}, p99 {:.4}, top-1 agreement {agree}/{t_n} ({:.0} ms incl. logits readback)",
        kls[t_n / 2], kls[(t_n * 99 / 100).min(t_n - 1)], el * 1e3);
    Ok(())
}

/// Training forward pass against llama.cpp's logits (KL, top-1) on the first `n` tokens of a dump.
fn traintest(model: &str, dump: &str, n: usize, grad_dir: Option<&str>) -> Result<()> {
    use inkling_core::npy;
    let dir = std::path::Path::new(dump);
    let toks = npy::read(dir.join("tokens.npy"))?;
    let ref_logits = npy::read(dir.join("logits.npy"))?;
    let n = n.min(toks.data.len());
    let tokens: Vec<u32> = toks.data[..n].iter().map(|&x| x as u32).collect();
    let eng = inkling_engine::Engine::load(model, 4096)?;
    if let Some(il) = grad_dir.and_then(|g| g.strip_prefix("--bench=")) {
        let mut tr = inkling_engine::train::Trainer::new(&eng, n, None)?;
        return tr.bench_gemm(il.parse()?);
    }
    if let Some(dir) = grad_dir {
        // LoRA gradients for tools/train_oracle.py --compare DIR: random adapter (rank 8, scale 2), every position trained
        let rank = 8;
        let lora = inkling_engine::train::Lora::new(&eng.gpu, &eng.cfg, rank, 2.0 * rank as f32)?;
        let mut rng = 0x9E3779B97F4A7C15u64;
        let mut normal = || {
            let mut u = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                ((rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            let (a, b) = (u(), u());
            ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
        };
        let mut p = vec![0f32; lora.n];
        for il in 0..eng.cfg.n_phys {
            for (j, &(i, o)) in lora.dims.iter().enumerate() {
                let (oa, ob) = lora.off[il][j];
                for x in &mut p[oa..oa + rank * i] {
                    *x = normal() / (i as f32).sqrt();
                }
                for x in &mut p[ob..ob + o * rank] {
                    *x = normal() * 0.01;
                }
            }
        }
        lora.upload(&eng.gpu, &p)?;
        let mut tr = inkling_engine::train::Trainer::new(&eng, n, Some(lora))?;
        println!("trainer buffers {:.2} GiB, free VRAM {:.2} GiB", tr.vram_bytes() as f64 / (1u64 << 30) as f64, eng.gpu.free_vram()? as f64 / (1u64 << 30) as f64);
        tr.set_sequence(&tokens, &vec![true; n], None)?;
        let t0 = Instant::now();
        let loss = tr.step()?;
        eng.gpu.sync()?;
        println!("loss {loss:.5}; forward + backward {:.2} s", t0.elapsed().as_secs_f64());
        let l = tr.lora.as_ref().unwrap();
        let g = eng.gpu.read_f32(l.g.ptr, l.n)?;
        let dir = std::path::Path::new(dir);
        std::fs::create_dir_all(dir)?;
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(dir.join("lora.bin"), bytes(&p))?;
        std::fs::write(dir.join("grad.bin"), bytes(&g))?;
        std::fs::write(dir.join("tokens.bin"), tokens.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        std::fs::write(dir.join("routes.bin"), tr.routes()?.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        std::fs::write(dir.join("meta.json"), format!("{{\"rank\": {rank}, \"scale\": 2.0, \"loss\": {loss}, \"tokens\": {n}}}"))?;
        return Ok(());
    }
    let mut tr = inkling_engine::train::Trainer::new(&eng, n, None)?;
    println!("trainer buffers {:.2} GiB, free VRAM {:.2} GiB", tr.vram_bytes() as f64 / (1u64 << 30) as f64, eng.gpu.free_vram()? as f64 / (1u64 << 30) as f64);
    tr.set_sequence(&tokens, &vec![true; n], None)?;
    let t0 = Instant::now();
    tr.forward()?;
    eng.gpu.sync()?;
    let tf = t0.elapsed().as_secs_f64();
    let lg = tr.logits()?;
    let nv = eng.cfg.n_vocab_unpadded;
    let nvr = ref_logits.shape[1];
    let (mut kl_sum, mut kl_max, mut agree) = (0f64, 0f64, 0usize);
    for t in 0..n {
        let a = &lg[t * nv..(t + 1) * nv];
        let r = &ref_logits.data[t * nvr..t * nvr + nv];
        let lse = |x: &[f32]| {
            let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
        };
        let (la, lr) = (lse(a), lse(r));
        let kl: f64 = r.iter().zip(a).map(|(&rv, &av)| {
            let lp = rv as f64 - lr;
            lp.exp() * (lp - (av as f64 - la))
        }).sum();
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        let am = |x: &[f32]| x.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0;
        agree += (am(a) == am(r)) as usize;
    }
    println!("{n} tokens: forward {:.2} s; KL mean {:.5} max {:.4}; top-1 {:.1}%", tf, kl_sum / n as f64, kl_max, 100.0 * agree as f64 / n as f64);
    Ok(())
}

fn validate(model: &str, dump: &str) -> Result<()> {
    use inkling_core::npy;
    let dir = std::path::Path::new(dump);
    let toks = npy::read(dir.join("tokens.npy"))?;
    let ref_logits = npy::read(dir.join("logits.npy"))?;
    let t_n = toks.data.len();
    let t0 = Instant::now();
    let mut eng = inkling_engine::Engine::load(model, 4096)?;
    eng.use_graph = false;
    println!("loaded {:.2} GiB of weights in {:.1} s", eng.w.bytes as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64());
    let d = eng.cfg.n_embd;
    let n_slots = eng.cfg.n_slots();
    let refs: Vec<Option<Vec<f32>>> = (0..n_slots).map(|s| npy::read(dir.join(format!("l_out-{s}.npy"))).ok().map(|n| n.data)).collect();
    let nv = eng.cfg.n_vocab_unpadded;
    let n_vocab_ref = ref_logits.shape[1];

    let mut worst = vec![0f64; n_slots];
    let dbg_slot: Option<usize> = std::env::var("INKLING_DEBUG_SLOT").ok().and_then(|v| v.parse().ok());
    let dbg_t: usize = std::env::var("INKLING_DEBUG_T").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (mut kl_sum, mut agree) = (0f64, 0usize);
    let order: Vec<usize> = eng.cfg.schedule().iter().map(|p| p.slot).collect();
    for t in 0..t_n {
        let mut errs = vec![0f64; n_slots];
        let mut cb = |slot: usize, e: &inkling_engine::Engine| {
            if let Some(r) = &refs[slot] {
                let x = e.debug_buf("x").unwrap();
                errs[slot] = rel_err(&x, &r[t * d..(t + 1) * d]);
            }
            if t == dbg_t && Some(slot) == dbg_slot {
                for (ours, refname) in [("q", "Qcur"), ("k", "Kcur"), ("v", "Vcur"), ("r", "Rcur"), ("attn_out", "attn_out"),
                    ("rlog", "ffn_moe_logits"), ("wts", "ffn_moe_weights_scaled"), ("ffn_out", "ffn_out"), ("x", "l_out")] {
                    match npy::read(dir.join(format!("{refname}-{slot}.npy"))) {
                        Ok(r) => {
                            let v = e.debug_buf(ours).unwrap();
                            let n = v.len();
                            println!("  slot {slot} t={t} {ours:>8} vs {refname:<24} rel.err {:.5}   ours[..4]={:?} ref[..4]={:?}", rel_err(&v, &r.data[t * n..(t + 1) * n]), &v[..4], &r.data[t * n..t * n + 4]);
                        }
                        Err(_) => println!("  slot {slot}: no reference {refname}"),
                    }
                }
            }
        };
        let logits = eng.step(toks.data[t] as u32, t, Some(&mut cb))?;
        for s in 0..n_slots {
            worst[s] = worst[s].max(errs[s]);
        }
        let rl = &ref_logits.data[t * n_vocab_ref..t * n_vocab_ref + nv];
        let (kl, top1) = kl_top1(&logits, rl);
        kl_sum += kl;
        agree += top1 as usize;
        if t == 0 && std::env::var_os("INKLING_VERBOSE").is_some() {
            let l: Vec<String> = order.iter().map(|&s| format!("{s}:{:.4}", errs[s])).collect();
            println!("t=0 per-slot rel.err: {}", l.join(" "));
        }
        if t < 3 || t + 1 == t_n || kl > 0.02 || !top1 || std::env::var_os("INKLING_KL_ALL").is_some() {
            let first_bad = order.iter().find(|&&s| errs[s] > 0.05);
            println!("t={t:3}  KL={kl:.5}  top1={}  max layer rel.err={:.4}{}", if top1 { "same" } else { "DIFF" },
                errs.iter().cloned().fold(0.0, f64::max), first_bad.map(|s| format!("  (first >5% at slot {s})")).unwrap_or_default());
        }
    }
    println!("--- {t_n} tokens: mean KL {:.5}, top-1 agreement {}/{t_n}", kl_sum / t_n as f64, agree);
    let line: Vec<String> = order.iter().map(|&s| format!("{s}:{:.3}", worst[s])).collect();
    println!("worst rel.err per slot (execution order): {}", line.join(" "));
    Ok(())
}

/// Tokenize a file; prints comma-separated ids (same format as `llama-tokenize --ids`).
fn tokenize(model: &str, file: &str, special: bool) -> Result<()> {
    let g = inkling_core::Gguf::open(model)?;
    let t0 = Instant::now();
    let tok = inkling_core::Tokenizer::from_gguf(&g)?;
    let load = t0.elapsed();
    let text = std::fs::read_to_string(file)?;
    let t1 = Instant::now();
    let ids = tok.encode(&text, special)?;
    let enc = t1.elapsed();
    let s: Vec<String> = ids.iter().map(u32::to_string).collect();
    println!("[{}]", s.join(", "));
    eprintln!(
        "{} tokens | tokenizer load {:.0} ms | encode {:.1} ms | roundtrip {}",
        ids.len(),
        load.as_secs_f64() * 1e3,
        enc.as_secs_f64() * 1e3,
        if tok.decode(&ids, true) == text { "OK" } else { "MISMATCH" }
    );
    Ok(())
}

/// Parse the GGUF, print the config, the layer schedule and a weight-footprint breakdown.
fn inspect(path: &str) -> Result<()> {
    use std::collections::BTreeMap;
    let t = Instant::now();
    let g = inkling_core::Gguf::open(path)?;
    let cfg = inkling_core::Config::from_gguf(&g)?;
    println!("parsed GGUF v{} in {:.0} ms: {} tensors, {} metadata keys", g.version, t.elapsed().as_secs_f64() * 1e3, g.tensors.len(), g.kv.len());
    println!("{cfg:#?}");
    let sched = cfg.schedule();
    let full: Vec<usize> = sched.iter().filter(|p| !cfg.is_swa[p.phys]).map(|p| p.slot).collect();
    println!("{} passes per token; full-attention slots: {full:?}", sched.len());
    let line: Vec<String> = sched.iter().map(|p| format!("{}{}", p.phys, if p.pass > 0 { "'".repeat(p.pass) } else { String::new() })).collect();
    println!("schedule (phys, ' = repeated pass): {}", line.join(" "));

    // bytes read per token: core layers count n_passes times, experts only top-k of n_expert
    let mut by_type: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    let mut per_token = 0f64;
    for ti in &g.tensors {
        let visits = match ti.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok()) {
            Some(l) if (cfg.core_start..cfg.core_end).contains(&l) => cfg.n_passes as f64,
            _ => 1.0,
        };
        let frac = if ti.name.contains("_exps.weight") { cfg.n_expert_used as f64 / cfg.n_expert as f64 } else { 1.0 };
        let read = if ti.name == "token_embd.weight" { 0.0 } else { ti.n_bytes as f64 * visits * frac };
        per_token += read;
        let e = by_type.entry(format!("{:?}", ti.ty)).or_default();
        e.0 += ti.n_bytes;
        e.1 += read;
    }
    for (ty, (bytes, read)) in &by_type {
        println!("  {ty:>6}: {:>8.2} GiB stored, {:>7.1} MB read/token", *bytes as f64 / (1u64 << 30) as f64, read / 1e6);
    }
    println!("weights read per token ≈ {:.2} GB → roofline at 888 GB/s ≈ {:.0} tok/s", per_token / 1e9, 888e9 / per_token);
    Ok(())
}

/// Device info, a correctness check on a trivial kernel, and the achievable DRAM read bandwidth (decode roofline).
/// ink_lora_a / ink_lora_b against a CPU reference: y += scale * B (A x) for two segments and three tokens.
fn lora_check(gpu: &Gpu) -> Result<()> {
    use inkling_cuda::{Arg, LoraArgs, LoraSeg};
    let (k, r, t, scale) = (2304usize, 32usize, 3usize, 2.0f32);
    let ns = [1000usize, 300];
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
    };
    let f16 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| half::f16::from_f32(x).to_le_bytes()).collect() };
    let mut a = LoraArgs { k: k as i32, r: r as i32, scale, nseg: 2, ..Default::default() };
    let u = gpu.alloc(t * 4 * r * 4)?;
    a.u = u.ptr;
    let mut keep = Vec::new();
    let mut want = Vec::new();
    for (si, &n) in ns.iter().enumerate() {
        let am: Vec<f32> = (0..r * k).map(|_| rnd() * 0.05).collect();
        let bm: Vec<f32> = (0..n * r).map(|_| rnd() * 0.01).collect();
        let xq: Vec<i8> = (0..t * k).map(|_| (rnd() * 127.0) as i8).collect();
        let xd: Vec<f32> = (0..t * k / 32).map(|_| 0.01 + rnd().abs() * 0.02).collect();
        let y0: Vec<f32> = (0..t * n).map(|_| rnd()).collect();
        // B is uploaded transposed ([r][n]), as the engine stores it
        let bt: Vec<f32> = (0..r * n).map(|i| bm[(i % n) * r + i / n]).collect();
        let (da, db) = (gpu.upload(&f16(&am))?, gpu.upload(&f16(&bt))?);
        let dxq = gpu.upload(&xq.iter().map(|&v| v as u8).collect::<Vec<u8>>())?;
        let (dxd, dy) = (gpu.upload_f32(&xd)?, gpu.upload_f32(&y0)?);
        a.s[si] = LoraSeg { a: da.ptr, b: db.ptr, xq: dxq.ptr, xd: dxd.ptr, y: dy.ptr, n: n as i32, ldy: n as i32 };
        // CPU reference with the same F16-rounded A and B
        let h = |v: f32| half::f16::from_f32(v).to_f32();
        let mut y = y0.clone();
        for tt in 0..t {
            let uj: Vec<f32> = (0..r).map(|j| (0..k).map(|i| h(am[j * k + i]) * xq[tt * k + i] as f32 * xd[tt * k / 32 + i / 32]).sum()).collect();
            for row in 0..n {
                y[tt * n + row] += scale * (0..r).map(|j| h(bm[row * r + j]) * uj[j]).sum::<f32>();
            }
        }
        want.push((dy.ptr, y, y0));
        keep.extend([da, db, dxq, dxd, dy]);
    }
    gpu.launch3("ink_lora_a", (2, r as u32, t as u32), 128, &[Arg::Lora(a)])?;
    // both B kernels (long chains, then short ones) on top of each other: each adds the delta once
    gpu.launch3("ink_lora_b32", (ns[0].div_ceil(256) as u32, 2, t.div_ceil(16) as u32), 256, &[Arg::Lora(a), Arg::I32(t as i32)])?;
    gpu.launch3("ink_lora_b1", (ns[0].div_ceil(256) as u32, 2, t as u32), 256, &[Arg::Lora(a)])?;
    gpu.sync()?;
    for (ptr, y, y0) in &mut want {
        for i in 0..y.len() {
            y[i] += y[i] - y0[i];
        }
        let got = gpu.read_f32(*ptr, y.len())?;
        let (mut err, mut mag) = (0f32, 0f32);
        for i in 0..y.len() {
            err = err.max((got[i] - y[i]).abs());
            mag = mag.max((y[i] - y0[i]).abs());
        }
        ensure!(err <= 1e-3 * mag, "lora kernels: max error {err} for deltas up to {mag}");
    }
    Ok(())
}

fn smoke() -> Result<()> {
    let gpu = Gpu::new(0)?;
    let i = &gpu.info;
    println!(
        "GPU 0: {} | sm_{}{} | {} SMs | {:.1} GiB | L2 {} MiB",
        i.name,
        i.compute_capability.0,
        i.compute_capability.1,
        i.sm_count,
        i.total_mem as f64 / (1u64 << 30) as f64,
        i.l2_bytes >> 20
    );

    // axpy correctness
    let n = 1usize << 20;
    let x: Vec<f32> = (0..n).map(|k| k as f32 * 0.5).collect();
    let y: Vec<f32> = (0..n).map(|k| 1.0 - k as f32).collect();
    let dx = gpu.stream.clone_htod(&x)?;
    let mut dy = gpu.stream.clone_htod(&y)?;
    let f = gpu.func("ink_axpy_f32")?;
    let (a, n64) = (2.0f32, n as u64);
    let mut l = gpu.stream.launch_builder(&f);
    l.arg(&a).arg(&dx).arg(&mut dy).arg(&n64);
    unsafe { l.launch(LaunchConfig::for_num_elems(n as u32)) }?;
    let out = gpu.stream.clone_dtoh(&dy)?;
    let bad = (0..n).filter(|&k| (out[k] - (a * x[k] + y[k])).abs() > 1e-3).count();
    ensure!(bad == 0, "axpy mismatch in {bad} elements");
    println!("axpy: OK");
    lora_check(&gpu)?;
    println!("lora kernels: OK");

    // read bandwidth: 2 GiB buffer, best of several passes
    let bytes = 2usize << 30;
    let words = bytes / 16;
    let src = gpu.stream.alloc_zeros::<u8>(bytes)?;
    let sink = gpu.stream.alloc_zeros::<u32>(4096)?;
    let rb = gpu.func("ink_read_bw")?;
    let cfg = LaunchConfig { grid_dim: (i.sm_count as u32 * 8, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 };
    let words64 = words as u64;
    let mut best = f64::MAX;
    for _ in 0..6 {
        gpu.stream.synchronize()?;
        let t = Instant::now();
        let mut l = gpu.stream.launch_builder(&rb);
        l.arg(&src).arg(&words64).arg(&sink);
        unsafe { l.launch(cfg) }?;
        gpu.stream.synchronize()?;
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("DRAM read bandwidth: {:.0} GB/s (decode roofline)", bytes as f64 / best / 1e9);

    // per-kernel cost of streaming one slab (back-to-back launches over distinct slabs, so nothing hits L2)
    for mb in [1usize, 4, 12, 24, 48] {
        let slab = mb << 20;
        let n = (bytes / slab).min(64);
        let w = (slab / 16) as u64;
        let blocks = (slab / 16).div_ceil(512).min(i.sm_count as usize * 8) as u32;
        let cfg = LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 };
        let mut best = f64::MAX;
        for _ in 0..3 {
            gpu.stream.synchronize()?;
            let t = Instant::now();
            for k in 0..n {
                let s = src.slice(k * slab..(k + 1) * slab);
                let mut l = gpu.stream.launch_builder(&rb);
                l.arg(&s).arg(&w).arg(&sink);
                unsafe { l.launch(cfg) }?;
            }
            gpu.stream.synchronize()?;
            best = best.min(t.elapsed().as_secs_f64() / n as f64);
        }
        println!("  {mb:>2} MiB slab: {:.1} us/kernel = {:.0} GB/s", best * 1e6, slab as f64 / best / 1e9);
    }
    // the expert row-gather pattern over 24 MiB slabs, at several grid sizes
    let slab = 24usize << 20;
    let rows = (slab / 1152) as i32;
    let n = 64;
    for name in ["ink_pattern_bw8", "ink_pattern_bw4", "ink_pattern_bw2"] {
        let f = gpu.func(name)?;
        for bps in [2u32, 4, 6] {
            let cfg = LaunchConfig { grid_dim: (i.sm_count as u32 * bps, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut best = f64::MAX;
            for _ in 0..3 {
                gpu.stream.synchronize()?;
                let t = Instant::now();
                for k in 0..n {
                    let s = src.slice(k * slab..(k + 1) * slab);
                    let mut l = gpu.stream.launch_builder(&f);
                    l.arg(&s).arg(&rows).arg(&sink);
                    unsafe { l.launch(cfg) }?;
                }
                gpu.stream.synchronize()?;
                best = best.min(t.elapsed().as_secs_f64() / n as f64);
            }
            println!("  {name} {bps} blocks/SM: {:.1} us = {:.0} GB/s", best * 1e6, slab as f64 / best / 1e9);
        }
    }
    let f = gpu.func("ink_pattern_bw8s")?;
    for mode in [1i32, 2] {
        // rows sized so qs + scales = one 27 MiB slab (24 MiB of qs + 3 MiB of scales)
        let rows = (slab / 1152) as i32;
        let total = rows as usize * 1296;
        let cfg = LaunchConfig { grid_dim: (i.sm_count as u32 * 4, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let mut best = f64::MAX;
        for _ in 0..3 {
            gpu.stream.synchronize()?;
            let t = Instant::now();
            for k in 0..n {
                let s = src.slice(k * total..(k + 1) * total);
                let mut l = gpu.stream.launch_builder(&f);
                l.arg(&s).arg(&rows).arg(&sink).arg(&mode);
                unsafe { l.launch(cfg) }?;
            }
            gpu.stream.synchronize()?;
            best = best.min(t.elapsed().as_secs_f64() / n as f64);
        }
        println!("  ink_pattern_bw8s scales {}: {:.1} us = {:.0} GB/s", if mode == 1 { "separate" } else { "after row" }, best * 1e6, total as f64 / best / 1e9);
    }
    Ok(())
}

/// Decode attention microbenchmark on a synthetic cache (no model needed):
/// inkling attnbench <depth> [kv type: q6 | q8:q4 | ...] [iterations]. INKLING_WINDOW=1024 tests a sliding-window
/// ring. Compares ink_attn_mma against ink_attn_split on the same inputs, then times both.
fn attnbench(depth: usize, kv: &str, iters: usize) -> Result<()> {
    use inkling_cuda::Arg;
    let (k, v) = parse_kv_pair(kv)?;
    let window: usize = std::env::var("INKLING_WINDOW").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let gpu = Gpu::new(0)?;
    let cap = if window > 0 { window + 2048 } else { depth + 16 };
    let rows = depth.min(cap);
    let kc = gpu.alloc(cap * 8 * k.head_bytes())?;
    let vc = gpu.alloc(cap * 8 * v.head_bytes())?;
    gpu.launch("ink_kv_fill", (rows as u32, 8), 128, &[Arg::Ptr(kc.ptr), Arg::I32(k as i32), Arg::I32(cap as i32), Arg::I32(rows as i32), Arg::I32(1), Arg::F32(2.0)])?;
    gpu.launch("ink_kv_fill", (rows as u32, 8), 128, &[Arg::Ptr(vc.ptr), Arg::I32(v as i32), Arg::I32(cap as i32), Arg::I32(rows as i32), Arg::I32(2), Arg::F32(1.0)])?;
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut rnd = move |a: f32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    };
    // INKLING_ATTN_T = T query tokens at positions depth - T .. depth - 1 (a verify pass): the per-token kernel
    // (ink_attn_mma, grid.z = T) against the chain kernel, which reads the cache once for up to 5 tokens
    let nt: usize = std::env::var("INKLING_ATTN_T").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    if nt > 1 {
        return attnbench_chain(&gpu, depth, nt, window, cap, k, v, &kc, &vc, iters, &mut rnd);
    }
    let q: Vec<f32> = (0..24 * 128).map(|_| rnd(3.0)).collect();
    let r: Vec<f32> = (0..24 * 16).map(|_| rnd(0.5)).collect();
    let gate: Vec<f32> = (0..24 * 128).map(|_| rnd(2.0)).collect();
    let sink: Vec<f32> = (0..24).map(|_| rnd(2.0)).collect();
    let relbias: Vec<f32> = (0..1024 * 16).map(|_| rnd(0.5)).collect();
    let (qb, rb, gb, sb, relb) = (gpu.upload_f32(&q)?, gpu.upload_f32(&r)?, gpu.upload_f32(&gate)?, gpu.upload_f32(&sink)?, gpu.upload_f32(&relbias)?);
    let step = gpu.upload(inkling_cuda::as_bytes(&[0i32, depth as i32 - 1, 0, 0]))?;
    let out = gpu.alloc(24 * 128 * 4)?;
    let oq = gpu.alloc(24 * 128)?;
    let od = gpu.alloc(24 * 4 * 4)?;
    let part = gpu.alloc(8 * 64 * 3 * 130 * 4)?;
    let cnt = gpu.alloc(8 * 4)?;
    let fmt = k as i32 | (v as i32) << 4;
    let ns: u32 = std::env::var("INKLING_SPLITS").ok().and_then(|s| s.parse().ok()).unwrap_or(if depth <= 32768 { 32 } else { 64 });
    let launch = |name: &str| {
        gpu.launch(name, (8, ns), 128, &[
            Arg::Ptr(qb.ptr), Arg::Ptr(rb.ptr), Arg::Ptr(sb.ptr), Arg::Ptr(kc.ptr), Arg::Ptr(vc.ptr), Arg::Ptr(relb.ptr), Arg::Ptr(gb.ptr),
            Arg::Ptr(out.ptr), Arg::Ptr(oq.ptr), Arg::Ptr(od.ptr), Arg::Ptr(step.ptr), Arg::I32(cap as i32), Arg::I32(window as i32), Arg::I32(1024),
            Arg::Ptr(part.ptr), Arg::Ptr(cnt.ptr), Arg::I32(0), Arg::I32(0), Arg::I32(fmt), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0),
        ])
    };
    launch("ink_attn_split")?;
    let a = gpu.read_f32(out.ptr, 24 * 128)?;
    launch("ink_attn_mma")?;
    let b = gpu.read_f32(out.ptr, 24 * 128)?;
    let mag = a.iter().fold(0f32, |m, x| m.max(x.abs()));
    let err = a.iter().zip(&b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    let nan = b.iter().any(|x| !x.is_finite());
    println!("depth {depth}, K {} V {}, window {window}: max |mma - split| = {err:.2e} (max |out| {mag:.3}){}", k.name(), v.name(), if nan { "  NON-FINITE OUTPUT" } else { "" });
    let bytes = window.max(0).min(depth).max(if window > 0 { 0 } else { depth }) as f64 * 8.0 * (k.head_bytes() + v.head_bytes()) as f64;
    for name in ["ink_attn_split", "ink_attn_mma"] {
        for _ in 0..3 {
            launch(name)?;
        }
        gpu.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            launch(name)?;
        }
        gpu.sync()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("  {name:<15} {us:8.1} us  {:6.0} GB/s", bytes / us / 1e3);
    }
    Ok(())
}

/// attnbench with `nt` query tokens: ink_attn_mma per token vs ink_attn_chain, outputs compared and timed.
#[allow(clippy::too_many_arguments)]
fn attnbench_chain(gpu: &Gpu, depth: usize, nt: usize, window: usize, cap: usize, k: inkling_engine::KvType, v: inkling_engine::KvType,
                   kc: &inkling_cuda::DevBuf, vc: &inkling_cuda::DevBuf, iters: usize, rnd: &mut dyn FnMut(f32) -> f32) -> Result<()> {
    use inkling_cuda::Arg;
    let qstride = 2 * 24 * 128 + 24 * 16; // a qrg row: q | r | gate
    let qrg: Vec<f32> = (0..nt * qstride).map(|i| match i % qstride { j if j < 24 * 128 => rnd(3.0), j if j < 24 * 128 + 24 * 16 => rnd(0.5), _ => rnd(2.0) }).collect();
    let sink: Vec<f32> = (0..nt * 24).map(|_| rnd(2.0)).collect();
    let relbias: Vec<f32> = (0..1024 * 16).map(|_| rnd(0.5)).collect();
    let (qb, sb, relb) = (gpu.upload_f32(&qrg)?, gpu.upload_f32(&sink)?, gpu.upload_f32(&relbias)?);
    let step = gpu.upload(inkling_cuda::as_bytes(&[0i32, (depth - nt) as i32, 0, 0]))?;
    let out = gpu.alloc(nt * 24 * 128 * 4)?;
    let oq = gpu.alloc(nt * 24 * 128)?;
    let od = gpu.alloc(nt * 24 * 4 * 4)?;
    let part = gpu.alloc(nt * 8 * 64 * 3 * 130 * 4)?;
    let cnt = gpu.alloc(nt * 8 * 4)?;
    let fmt = k as i32 | (v as i32) << 4;
    let ns: u32 = std::env::var("INKLING_SPLITS").ok().and_then(|s| s.parse().ok()).unwrap_or(if depth <= 32768 { 32 } else { 64 });
    let launch = |name: &str| {
        let mut args = vec![
            Arg::Ptr(qb.ptr), Arg::Ptr(qb.ptr + 24 * 128 * 4), Arg::Ptr(sb.ptr), Arg::Ptr(kc.ptr), Arg::Ptr(vc.ptr), Arg::Ptr(relb.ptr),
            Arg::Ptr(qb.ptr + (24 * 128 + 24 * 16) * 4), Arg::Ptr(out.ptr), Arg::Ptr(oq.ptr), Arg::Ptr(od.ptr), Arg::Ptr(step.ptr),
            Arg::I32(cap as i32), Arg::I32(window as i32), Arg::I32(1024), Arg::Ptr(part.ptr), Arg::Ptr(cnt.ptr),
            Arg::I32(qstride as i32), Arg::I32(24), Arg::I32(fmt),
        ];
        if name == "ink_attn_chain" {
            args.push(Arg::I32(nt as i32));
            gpu.launch3(name, (8, ns, nt.div_ceil(5) as u32), 128, &args)
        } else {
            args.extend([Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0)]);
            gpu.launch3(name, (8, ns, nt as u32), 128, &args)
        }
    };
    launch("ink_attn_mma")?;
    let a = gpu.read_f32(out.ptr, nt * 24 * 128)?;
    gpu.write(out.ptr, &vec![0u8; nt * 24 * 128 * 4])?;
    launch("ink_attn_chain")?;
    let b = gpu.read_f32(out.ptr, nt * 24 * 128)?;
    let mag = a.iter().fold(0f32, |m, x| m.max(x.abs()));
    let err = a.iter().zip(&b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    let worst = (0..nt).map(|t| a[t * 3072..(t + 1) * 3072].iter().zip(&b[t * 3072..(t + 1) * 3072]).fold(0f32, |m, (x, y)| m.max((x - y).abs()))).collect::<Vec<_>>();
    let nan = b.iter().any(|x| !x.is_finite());
    println!("depth {depth}, {nt} tokens, K {} V {}, window {window}: max |chain - mma| = {err:.2e} (max |out| {mag:.3}), per token {}{}", k.name(), v.name(), worst.iter().map(|w| format!("{w:.1e}")).collect::<Vec<_>>().join(" "), if nan { "  NON-FINITE OUTPUT" } else { "" });
    for name in ["ink_attn_mma", "ink_attn_chain"] {
        for _ in 0..3 {
            launch(name)?;
        }
        gpu.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            launch(name)?;
        }
        gpu.sync()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("  {name:<15} {us:9.1} us");
    }
    Ok(())
}
