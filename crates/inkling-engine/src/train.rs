//! LoRA training on the GPU (`inkling train`): forward and backward passes over one sequence, mirroring
//! tools/train_oracle.py operation for operation (kernels in train_gemm.cu / train_ops.cu).
//!
//! - Matmuls: the weight (any format the engine loads) is dequantized to a bf16 scratch, then one batched bf16
//!   tensor-core GEMM (f32 accumulate). Experts run one at a time on the rows routed to them.
//! - Memory: the input of every visit is kept (the tape, plus its gradient); the backward pass goes over the visits
//!   in reverse, recomputing each visit's forward with the expert choices recorded in the forward pass (top-k
//!   near-ties must not flip between the passes), then running its backward.
//! - Attention materializes the probabilities of one visit ([H][T][T]), so sequences stay short (a few thousand).
//! - LoRA (llama.cpp layout) on attn_q / attn_k / attn_v / attn_output of every physical layer: y += s B (A x).

use anyhow::{Result, bail, ensure};
use inkling_cuda::{Arg, DevBuf, Gpu, Ptrs8};

use crate::Engine;
use crate::weights::{ExpM, ExpertFmt, Q8M};

const F32: usize = 4;
const BF: usize = 2;

/// A weight matrix as tr_deq reads it (kinds in train_gemm.cu).
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    kind: i32,
    fmt: i32,
    qs: u64,
    sc: u64,
    scale: u64,
    e: i32,
    row0: usize,
    pub rows: usize,
    pub k: usize,
}

impl Mat {
    fn q8m(m: Q8M, row0: usize, rows: usize, k: usize) -> Mat {
        if m.fmt == 0 {
            Mat { kind: 0, fmt: 0, qs: m.qs, sc: m.d, scale: 0, e: 0, row0, rows, k }
        } else {
            Mat { kind: 2, fmt: m.fmt, qs: m.qs, sc: 0, scale: 0, e: 0, row0, rows, k }
        }
    }
    fn plain(ptr: u64, kind: i32, rows: usize, k: usize) -> Mat {
        Mat { kind, fmt: 0, qs: ptr, sc: 0, scale: 0, e: 0, row0: 0, rows, k }
    }
    fn expert(m: &ExpM, e: usize, rows: usize, k: usize) -> Mat {
        let (kind, fmt) = match m.fmt {
            ExpertFmt::Q8_0 => (0, 0),
            ExpertFmt::Nvfp4 => (1, 0),
            ExpertFmt::Native(id) => (2, id as i32),
            ExpertFmt::Split(id) => (3, id as i32 + 64),
        };
        Mat { kind, fmt, qs: m.qs, sc: m.sc, scale: m.scale, e: e as i32, row0: e * rows, rows, k }
    }
}

/// LoRA targets per physical layer
pub const TARGETS: [&str; 4] = ["attn_q", "attn_k", "attn_v", "attn_output"];

/// Trainable LoRA adapter: f32 A [r][in] and B [out][r] per (layer, target), in one flat buffer.
pub struct Lora {
    pub rank: usize,
    pub alpha: f32,
    /// (offset of A, offset of B) in floats, per layer and target
    pub off: Vec<[(usize, usize); 4]>,
    pub dims: [(usize, usize); 4], // (in, out) per target
    pub n: usize,
    pub p: DevBuf,
    pub g: DevBuf,
    pub m: DevBuf,
    pub v: DevBuf,
}

impl Lora {
    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }
    pub fn new(gpu: &Gpu, cfg: &inkling_core::Config, rank: usize, alpha: f32) -> Result<Lora> {
        let (d, q, kv) = (cfg.n_embd, cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim);
        let dims = [(d, q), (d, kv), (d, kv), (q, d)];
        let mut off = Vec::new();
        let mut n = 0;
        for _ in 0..cfg.n_phys {
            let mut o = [(0, 0); 4];
            for (j, &(i, out)) in dims.iter().enumerate() {
                o[j] = (n, n + rank * i);
                n += rank * i + out * rank;
            }
            off.push(o);
        }
        Ok(Lora { rank, alpha, off, dims, n, p: gpu.alloc(n * F32)?, g: gpu.alloc(n * F32)?, m: gpu.alloc(n * F32)?, v: gpu.alloc(n * F32)? })
    }
    /// Set the parameters; zero the gradient and the optimizer state
    pub fn upload(&self, gpu: &Gpu, p: &[f32]) -> Result<()> {
        ensure!(p.len() == self.n);
        gpu.write(self.p.ptr, inkling_cuda::as_bytes(p))?;
        let z = vec![0f32; self.n];
        for b in [&self.g, &self.m, &self.v] {
            gpu.write(b.ptr, inkling_cuda::as_bytes(&z))?;
        }
        Ok(())
    }
    pub fn zero_grad(&self, gpu: &Gpu) -> Result<()> {
        gpu.launch("tr_fill", (self.n.div_ceil(256) as u32, 1), 256, &[Arg::Ptr(self.g.ptr), Arg::I64(self.n as i64), Arg::F32(0.0)])
    }
    /// Global gradient norm, clipped to `clip`, then one AdamW step (`step` counts from 1). Returns the norm before clipping.
    pub fn adamw(&self, gpu: &Gpu, scratch: &DevBuf, step: usize, lr: f32, wd: f32, clip: f32) -> Result<f32> {
        let n = self.n as i64;
        gpu.write(scratch.ptr, inkling_cuda::as_bytes(&[0f32]))?;
        gpu.launch("tr_sumsq", (256, 1), 256, &[Arg::Ptr(self.g.ptr), Arg::I64(n), Arg::Ptr(scratch.ptr)])?;
        let norm = gpu.read_f32(scratch.ptr, 1)?[0].sqrt();
        ensure!(norm.is_finite(), "the gradient is not finite (norm {norm})");
        let gscale = if norm > clip { clip / norm } else { 1.0 };
        let (b1, b2) = (0.9f32, 0.999f32);
        gpu.launch("tr_adamw", (self.n.div_ceil(256) as u32, 1), 256, &[
            Arg::Ptr(self.p.ptr), Arg::Ptr(self.g.ptr), Arg::Ptr(self.m.ptr), Arg::Ptr(self.v.ptr), Arg::I64(n), Arg::F32(lr), Arg::F32(b1), Arg::F32(b2),
            Arg::F32(1e-8), Arg::F32(wd), Arg::F32(1.0 - b1.powi(step as i32)), Arg::F32(1.0 - b2.powi(step as i32)), Arg::F32(gscale),
        ])?;
        Ok(norm)
    }
    pub fn download(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        gpu.read_f32(self.p.ptr, self.n)
    }
    pub fn a(&self, il: usize, t: usize) -> u64 {
        self.p.at(self.off[il][t].0 * F32)
    }
    pub fn b(&self, il: usize, t: usize) -> u64 {
        self.p.at(self.off[il][t].1 * F32)
    }
    pub fn ga(&self, il: usize, t: usize) -> u64 {
        self.g.at(self.off[il][t].0 * F32)
    }
    pub fn gb(&self, il: usize, t: usize) -> u64 {
        self.g.at(self.off[il][t].1 * F32)
    }
}

/// One visit of a physical layer in the loop schedule, with the tape ids of the tensors it reads.
#[derive(Clone, Debug)]
struct Visit {
    il: usize,
    ip: usize,
    slot: usize,
    input: usize,
    output: usize,
    /// blocks before the visit (attention depth mix); the FFN mix also sees `input` when the visit pushes it
    blocks: Vec<usize>,
    push: bool,
    /// passes >= 1: (bank tensors, bank output)
    msg: Option<(Vec<usize>, usize)>,
}

/// The visit list and the tensors the output head mixes.
fn schedule(cfg: &inkling_core::Config) -> (Vec<Visit>, Vec<usize>, usize) {
    let mut visits = Vec::new();
    let mut next = 1; // tape id 0 = the embedding
    let mut x = 0;
    let mut blocks: Vec<usize> = Vec::new();
    let mut run = |il: usize, ip: usize, slot: usize, x: &mut usize, blocks: &mut Vec<usize>, msg: Option<(Vec<usize>, usize)>| {
        let push = ip % cfg.attn_res_block == 0;
        visits.push(Visit { il, ip, slot, input: *x, output: next, blocks: blocks.clone(), push, msg });
        if push {
            blocks.push(*x);
        }
        *x = next;
        next += 1;
    };
    let (start, end) = (cfg.core_start, cfg.core_end);
    for il in 0..start {
        run(il, il, il, &mut x, &mut blocks, None);
    }
    let (prelude, prelude_blocks) = (x, blocks.clone());
    for p in 0..cfg.n_passes {
        let mut bank = None;
        if p > 0 {
            bank = Some((blocks[prelude_blocks.len() + 1..].to_vec(), x));
            x = prelude;
            blocks = prelude_blocks.clone();
        }
        for ip in start..end {
            let slot = if p == 0 { ip } else { cfg.n_phys + (p - 1) * (end - start) + (ip - start) };
            run(ip, ip, slot, &mut x, &mut blocks, bank.clone());
        }
    }
    for il in end..cfg.n_phys {
        run(il, il, il, &mut x, &mut blocks, None);
    }
    (visits, blocks, x)
}

pub struct Trainer<'e> {
    e: &'e Engine,
    pub tmax: usize,
    bufs: Vec<DevBuf>,
    visits: Vec<Visit>,
    final_blocks: Vec<usize>,
    final_x: usize,
    /// gradient tape: slot per tensor, tensors to zero before the head's / each visit's backward
    gslot: Vec<usize>,
    zero_head: Vec<usize>,
    zero_at: Vec<Vec<usize>>,
    // tape [n_tape][tmax][D] and the gradient slots [n_gs][tmax][D]
    xs: u64,
    gxs: u64,
    tokens: u64,
    tgt: u64,
    wt: u64,
    tau: u64,
    routes: u64, // i32 [slots][tmax][k]
    w: Ws,
    /// weight scratch (bf16), its size in elements
    wsc: u64,
    wsc_n: usize,
    pub lora: Option<Lora>,
    t: usize,
}

/// Per-visit workspace (pointers into `bufs`).
#[derive(Default)]
struct Ws {
    a: u64,
    ac: u64,
    an: u64,
    anb: u64, // bf16 [3][T][D]
    msgs: u64,
    cat: u64, // bf16 [T][2D]
    cg: u64,  // f32 [4][T][R]
    cgb: u64, // bf16 [T][R]
    zf: u64,  // [4][T][D]
    zg: u64,
    q: u64,
    r: u64,
    gt: u64,
    sink: u64, // [T][24 + 32 + 32]: sink | dynk | dynv
    kraw: u64,
    vraw: u64,
    kcv: u64,
    vcv: u64,
    qc: u64,
    kc: u64,
    vn: u64,
    rc: u64,
    qb: u64,
    kb: u64,
    vb: u64,
    s: u64,  // f32 [H][T][T]
    p: u64,  // bf16 [H][T][T]
    ps: u64, // [H][T]
    rb: u64,   // relative bias table / its gradient per distance, [h / hkv][T][ext]
    part: u64, // split-reduction slices [h / hkv * NSPLIT][T][dh]
    o: u64,
    og: u64,
    ogb: u64,
    proj: u64,
    attn: u64,
    xm: u64,
    fm: u64,
    fc: u64,
    fnm: u64,
    lg: u64,
    wts: u64,
    perm: u64,
    inv: u64,
    offs: u64,
    tiles: u64, // int2 [max tiles]: (expert, first row) of the grouped matmuls' row tiles
    xe: u64, // bf16 [kT][D]
    gu: u64, // f32 [kT][2F]
    h: u64,  // bf16 [kT][F]
    yp: u64, // f32 [kT][D]
    y: u64,
    lu: u64,  // LoRA A x: f32 [4][T][rank]
    lub: u64, // bf16 [T][rank]
    lab: u64, // bf16 A / B copies
    lbb: u64,
    bfx: u64, // general bf16 scratch [kT][2F]
    // backward
    g1: u64, // [T][D] scratch gradients
    g2: u64,
    g3: u64,
    gan: u64, // [3][T][D]
    gac: u64,
    gmsg: u64, // [4][T][D]
    gq: u64,
    gr: u64,
    ggt: u64,
    gsink: u64,
    gkc: u64,
    gvc: u64,
    gk2: u64,
    gv2: u64,
    go: u64,
    gog: u64,
    gyp: u64, // bf16 [kT][D]
    gw: u64,
    gl: u64,
    gh: u64,  // f32 [kT][F]
    ggu: u64, // bf16 [kT][2F]
    gxp: u64, // f32 [kT][D]
    gr2: u64,
    ga: u64,   // [3][T][D]
    gob: u64,  // bf16 [T][qd]
    cgzf: u64, // control backward scratch [T][D] x 2, [T][R], [T][2D]
    cgzg: u64,
    cgg: u64,
    cgcat: u64,
    lgu: u64,  // LoRA backward [T][rank] f32 / bf16
    lgub: u64,
    // head
    hout: u64,
    houtb: u64,
    hmix: u64,
    hz: u64, // [T][VC]
    hgz: u64,
    mx: u64,
    se: u64,
    zt: u64,
}

const VC: usize = 8192;
/// reduction splits of the attention's key / value gradients
const NSPLIT: usize = 4;
/// reduction splits of the thin weight matmuls (at most 64 outputs)
const QSPLIT: usize = 8;

impl<'e> Trainer<'e> {
    pub fn new(e: &'e Engine, tmax: usize, lora: Option<Lora>) -> Result<Self> {
        let (maj, _) = e.gpu.info.compute_capability;
        ensure!(maj >= 8, "training needs compute capability 8.0 or newer (RTX 30-series and later)");
        ensure!(e.w.cpu.iter().all(Option::is_none), "training needs every expert on the GPU (no --offload)");
        ensure!(e.cfg.n_rel == 16, "training: relative bias of 16 dimensions expected");
        let cfg = &e.cfg;
        let tmax = tmax.div_ceil(64) * 64;
        let (visits, final_blocks, final_x) = schedule(cfg);
        let n_tape = visits.len() + 1;
        let (gslot, zero_head, zero_at, n_gs) = grad_slots(&visits, &final_blocks, final_x, n_tape);
        let rank = lora.as_ref().map(|l| l.rank).unwrap_or(16);
        // everything in one allocation, sized first: refuse up front rather than run out of memory (or, on Windows,
        // have the driver move buffers to system memory, which makes training several times slower)
        let need = layout(cfg, tmax, rank, n_gs, 0)?.1;
        let free = e.gpu.free_vram()?;
        const MARGIN: usize = 640 << 20;
        if need + MARGIN > free {
            let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
            let fits = (1..tmax / 64).rev().map(|n| n * 64).find(|&t| layout(cfg, t, rank, n_gs, 0).map(|l| l.1 + MARGIN <= free).unwrap_or(false));
            bail!(
                "training on sequences of up to {tmax} tokens needs {:.1} GiB of GPU memory, and {:.1} GiB is free{}",
                gib(need + MARGIN),
                gib(free),
                match fits {
                    Some(t) if t >= 256 => format!(": use --max-len {t} or less (or close other programs that use the GPU)"),
                    _ => ": close other programs that use the GPU".into(),
                }
            );
        }
        let arena = e.gpu.alloc(need)?;
        let (l, _) = layout(cfg, tmax, rank, n_gs, arena.ptr)?;
        Ok(Trainer {
            e,
            tmax,
            bufs: vec![arena],
            visits,
            final_blocks,
            final_x,
            gslot,
            zero_head,
            zero_at,
            xs: l.xs,
            gxs: l.gxs,
            tokens: l.tokens,
            tgt: l.tgt,
            wt: l.wt,
            tau: l.tau,
            routes: l.routes,
            w: l.w,
            wsc: l.wsc,
            wsc_n: l.wsc_n,
            lora,
            t: 0,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.bufs.iter().map(|b| b.bytes).sum::<usize>() + self.lora.as_ref().map(|l| 4 * l.n * F32).unwrap_or(0)
    }

    fn g(&self) -> &Gpu {
        &self.e.gpu
    }
    fn cfg(&self) -> &inkling_core::Config {
        &self.e.cfg
    }
    fn x(&self, id: usize) -> u64 {
        self.xs + (id * self.tmax * self.cfg().n_embd * F32) as u64
    }
    fn gx(&self, id: usize) -> u64 {
        self.gxs + (self.gslot[id] * self.tmax * self.cfg().n_embd * F32) as u64
    }

    // ---- launch helpers ----
    fn grid1(n: usize) -> (u32, u32) {
        (n.div_ceil(256) as u32, 1)
    }
    fn fill(&self, p: u64, n: usize, v: f32) -> Result<()> {
        self.g().launch("tr_fill", Self::grid1(n), 256, &[Arg::Ptr(p), Arg::I64(n as i64), Arg::F32(v)])
    }
    fn add(&self, dst: u64, src: u64, n: usize, alpha: f32) -> Result<()> {
        self.g().launch("tr_add", Self::grid1(n), 256, &[Arg::Ptr(dst), Arg::Ptr(src), Arg::I64(n as i64), Arg::F32(alpha)])
    }
    fn copy2d(&self, src: u64, lds: usize, dst: u64, ldd: usize, rows: usize, n: usize, accum: bool) -> Result<()> {
        self.g().launch("tr_copy2d", Self::grid1(rows * n), 256, &[
            Arg::Ptr(src), Arg::I32(lds as i32), Arg::Ptr(dst), Arg::I32(ldd as i32), Arg::I32(rows as i32), Arg::I32(n as i32), Arg::I32(accum as i32),
        ])
    }
    fn cvt(&self, src: u64, lds: usize, dst: u64, ldd: usize, rows: usize, cols: usize) -> Result<()> {
        self.g().launch("tr_cvt", Self::grid1(rows * cols), 256, &[
            Arg::Ptr(src), Arg::I32(lds as i32), Arg::Ptr(dst), Arg::I32(ldd as i32), Arg::I32(rows as i32), Arg::I32(cols as i32),
        ])
    }
    fn deq(&self, m: &Mat, out: u64) -> Result<()> {
        ensure!(m.rows * m.k <= self.wsc_n || out != self.wsc, "weight scratch too small");
        let n = m.rows * (m.k / 32);
        self.g().launch("tr_deq", Self::grid1(n), 256, &[
            Arg::I32(m.kind), Arg::I32(m.fmt), Arg::Ptr(m.qs), Arg::Ptr(m.sc), Arg::Ptr(m.scale), Arg::I32(m.e), Arg::I32(m.row0 as i32),
            Arg::I32(m.rows as i32), Arg::I32(m.k as i32), Arg::Ptr(out),
        ])
    }
    /// C[z][m][n] = alpha sum_k A(m,k) B(n,k) + beta C (see tr_gemm_body)
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, ta: bool, tb: bool, a: u64, b: u64, c: u64, m: usize, n: usize, k: usize, lda: usize, ldb: usize, ldc: usize, alpha: f32, beta: f32) -> Result<()> {
        self.gemm_b(ta, tb, a, b, c, m, n, k, lda, ldb, ldc, 1, 0, 0, 0, 1, 1, alpha, beta, (0, 0, 1))
    }
    #[allow(clippy::too_many_arguments)]
    fn gemm_b(&self, ta: bool, tb: bool, a: u64, b: u64, c: u64, m: usize, n: usize, k: usize, lda: usize, ldb: usize, ldc: usize, batch: usize, sa: usize,
              sb: usize, sc: usize, adiv: usize, bdiv: usize, alpha: f32, beta: f32, attn: (i32, usize, usize)) -> Result<()> {
        // attn = (mode, sliding window, reduction splits): see tr_gemm_body
        if m == 0 || n == 0 {
            return Ok(());
        }
        let name = format!("tr_gemm{}{}", ta as u8, tb as u8);
        self.g().launch3(&name, (n.div_ceil(64) as u32, m.div_ceil(64) as u32, (batch * attn.2) as u32), 128, &[
            Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(c), Arg::I32(m as i32), Arg::I32(n as i32), Arg::I32(k as i32), Arg::I32(lda as i32), Arg::I32(ldb as i32),
            Arg::I32(ldc as i32), Arg::I64(sa as i64), Arg::I64(sb as i64), Arg::I64(sc as i64), Arg::I32(adiv as i32), Arg::I32(bdiv as i32),
            Arg::F32(alpha), Arg::F32(beta), Arg::I32(attn.0), Arg::I32(attn.1 as i32), Arg::I32(attn.2 as i32),
        ])
    }
    /// sliding window of a layer's attention (0: full)
    fn swa(&self, il: usize) -> usize {
        if self.e.w.layers[il].is_swa { self.cfg().n_swa } else { 0 }
    }
    /// y [T][rows] (=|+=) x [T][k] (bf16) . W^T
    fn lin_f(&self, xb: u64, m: &Mat, y: u64, ldy: usize, accum: bool) -> Result<()> {
        if m.k % 64 == 0 {
            return self.qgemm(m, false, 0, xb, m.k, y, ldy, 0, self.t, if accum { 1.0 } else { 0.0 });
        }
        self.deq(m, self.wsc)?;
        self.gemm(false, false, xb, self.wsc, y, self.t, m.rows, m.k, m.k, m.k, ldy, 1.0, if accum { 1.0 } else { 0.0 })
    }
    /// gx [T][k] (=|+=) gy [T][rows] (bf16) . W
    fn lin_b(&self, gyb: u64, m: &Mat, gx: u64, ldgx: usize, accum: bool) -> Result<()> {
        if m.k % 64 == 0 && m.rows % 8 == 0 {
            return self.qgemm(m, true, 0, gyb, m.rows, gx, ldgx, 0, self.t, if accum { 1.0 } else { 0.0 });
        }
        self.deq(m, self.wsc)?;
        self.gemm(false, true, gyb, self.wsc, gx, self.t, m.k, m.rows, m.rows, m.k, ldgx, 1.0, if accum { 1.0 } else { 0.0 })
    }
    /// Matmul with the weight decoded on the fly (tr_qgemm_*): tb = false: C = A W^T (A [M][m.k]); tb = true: C = A W
    /// (A [M][m.rows]). Grouped over experts when offs != 0 (groups of rows, expert z = rows z * erows ..).
    #[allow(clippy::too_many_arguments)]
    fn qgemm(&self, m: &Mat, tb: bool, erows: usize, a: u64, lda: usize, c: u64, ldc: usize, offs: u64, mrows: usize, beta: f32) -> Result<()> {
        ensure!(m.k % 64 == 0 && lda % 8 == 0, "qgemm shape: k {} lda {lda}", m.k);
        let (n, kred) = if tb { (m.k, m.rows) } else { (m.rows, m.k) };
        if offs == 0 && mrows == 0 {
            return Ok(());
        }
        let (bm, bn) = (64, 64);
        let name = if tb { "tr_qgemm_tb" } else { "tr_qgemm_nt" };
        // few outputs and a long reduction (sink, dynamic taps, control down): split the reduction for parallelism
        let split = offs == 0 && n <= 64 && kred >= 1024 && mrows <= self.tmax;
        let (nsplit, cc, ldcc) = if split { (QSPLIT, self.w.part, n) } else { (1, c, ldc) };
        // grouped: one block row per tile of the list tr_route_sort built (at most this many)
        let ytiles = if offs != 0 { self.max_tiles() } else { mrows.div_ceil(bm) };
        let ne = self.cfg().n_expert;
        let (tiles, ntiles) = if offs != 0 { (self.w.tiles, offs + ((ne + 1) * 4) as u64) } else { (0, 0) };
        self.g().launch3(name, (n.div_ceil(bn) as u32, ytiles as u32, nsplit as u32), 128, &[
            Arg::I32(m.kind), Arg::I32(m.fmt), Arg::Ptr(m.qs), Arg::Ptr(m.sc), Arg::Ptr(m.scale), Arg::I32(m.e), Arg::I32(m.row0 as i32), Arg::I32(erows as i32),
            Arg::I32(m.k as i32), Arg::Ptr(a), Arg::I32(lda as i32), Arg::Ptr(cc), Arg::I32(ldcc as i32), Arg::Ptr(offs), Arg::I32(mrows as i32), Arg::I32(n as i32),
            Arg::I32(kred as i32), Arg::F32(1.0), Arg::F32(if split { 0.0 } else { beta }), Arg::I32(nsplit as i32), Arg::Ptr(tiles), Arg::Ptr(ntiles),
        ])?;
        if split {
            self.g().launch("tr_sum_slices", Self::grid1(mrows * n), 256, &[
                Arg::Ptr(self.w.part), Arg::I32(nsplit as i32), Arg::I32(mrows as i32), Arg::I32(n as i32), Arg::Ptr(c), Arg::I32(ldc as i32), Arg::F32(beta),
            ])?;
        }
        Ok(())
    }
    /// most row tiles of 64 the experts' groups can need
    fn max_tiles(&self) -> usize {
        (self.t * self.cfg().n_expert_used).div_ceil(64) + self.cfg().n_expert
    }
    fn rmsw(&self, x: u64, ldx: usize, w: u64, y: u64, ldy: usize, rows: usize, n: usize) -> Result<()> {
        self.g().launch("tr_rmsw", (rows as u32, 1), 256, &[
            Arg::Ptr(x), Arg::I32(ldx as i32), Arg::Ptr(w), Arg::Ptr(y), Arg::I32(ldy as i32), Arg::I32(n as i32), Arg::F32(1e-6),
        ])
    }
    #[allow(clippy::too_many_arguments)]
    fn rmsw_b(&self, x: u64, ldx: usize, w: u64, gy: u64, ldg: usize, gx: u64, ldgx: usize, rows: usize, n: usize, accum: bool) -> Result<()> {
        self.g().launch("tr_rmsw_b", (rows as u32, 1), 256, &[
            Arg::Ptr(x), Arg::I32(ldx as i32), Arg::Ptr(w), Arg::Ptr(gy), Arg::I32(ldg as i32), Arg::Ptr(gx), Arg::I32(ldgx as i32), Arg::I32(n as i32),
            Arg::F32(1e-6), Arg::I32(accum as i32),
        ])
    }
    fn ptrs(v: &[u64]) -> Ptrs8 {
        let mut p = [0u64; 8];
        p[..v.len()].copy_from_slice(v);
        Ptrs8(p)
    }
    fn mix(&self, states: &[u64], q: u64, nq: usize, out: u64) -> Result<()> {
        ensure!(states.len() <= 8 && nq <= 4);
        self.g().launch("tr_mix_f", (self.t as u32, 1), 256, &[
            Arg::Ptrs(Self::ptrs(states)), Arg::I32(states.len() as i32), Arg::Ptr(q), Arg::I32(nq as i32), Arg::Ptr(out), Arg::I32(self.tmax as i32),
            Arg::I32(self.cfg().n_embd as i32),
        ])
    }
    fn mix_b(&self, states: &[u64], q: u64, nq: usize, gout: u64, gstates: &[u64]) -> Result<()> {
        self.g().launch("tr_mix_b", (self.t as u32, 1), 256, &[
            Arg::Ptrs(Self::ptrs(states)), Arg::I32(states.len() as i32), Arg::Ptr(q), Arg::I32(nq as i32), Arg::Ptr(gout), Arg::Ptrs(Self::ptrs(gstates)),
            Arg::I32(self.tmax as i32), Arg::I32(self.cfg().n_embd as i32),
        ])
    }
    #[allow(clippy::too_many_arguments)]
    fn conv(&self, x: u64, ldx: usize, w: u64, dyn_: u64, hkv: usize, y: u64, ch: usize) -> Result<()> {
        self.g().launch("tr_conv_f", (ch.div_ceil(256) as u32, self.t as u32), 256, &[
            Arg::Ptr(x), Arg::I32(ldx as i32), Arg::Ptr(w), Arg::Ptr(dyn_), Arg::I32(128), Arg::I32(hkv as i32), Arg::Ptr(y), Arg::I32(ch as i32),
            Arg::I32(self.t as i32), Arg::I32(ch as i32),
        ])
    }
    fn clip(&self, x: u64, s: u64, theta: f32, tau: u64, y: u64, nh: usize, d: usize) -> Result<()> {
        let rows = self.t * nh;
        self.g().launch("tr_clip_f", (rows.div_ceil(8) as u32, 1), 256, &[
            Arg::Ptr(x), Arg::Ptr(s), Arg::F32(theta), Arg::Ptr(tau), Arg::Ptr(y), Arg::I32(self.t as i32), Arg::I32(nh as i32), Arg::I32(d as i32),
        ])
    }

    fn layer_mats(&self, il: usize) -> LayerMats {
        let cfg = self.cfg();
        let lw = &self.e.w.layers[il];
        let (d, qd, rd) = (cfg.n_embd, cfg.n_head * cfg.head_dim, cfg.n_head * cfg.n_rel);
        let kvd = cfg.n_head_kv * cfg.head_dim;
        let (q, r, gate) = if lw.nqrg == 1 {
            (Mat::q8m(lw.wqrg[0], 0, qd, d), Mat::q8m(lw.wqrg[0], qd, rd, d), Mat::q8m(lw.wqrg[0], qd + rd, qd, d))
        } else {
            (Mat::q8m(lw.wqrg[0], 0, qd, d), Mat::q8m(lw.wqrg[1], 0, rd, d), Mat::q8m(lw.wqrg[2], 0, qd, d))
        };
        let small = if lw.small_f32 != 0 { 4 } else { 6 };
        LayerMats {
            q,
            r,
            gate,
            k: Mat::q8m(lw.wk, 0, kvd, d),
            v: Mat::q8m(lw.wv, 0, kvd, d),
            o: Mat::q8m(lw.wo, 0, d, qd),
            sink: Mat::plain(lw.wsink, small, cfg.n_head, d),
            kdyn: Mat::plain(lw.kconv_proj, small, cfg.n_head_kv * cfg.n_conv, d),
            vdyn: Mat::plain(lw.vconv_proj, small, cfg.n_head_kv * cfg.n_conv, d),
        }
    }
    fn ctrl_mats(&self, il: usize, j: usize) -> (Mat, Mat, Mat) {
        let cfg = self.cfg();
        let lp = self.e.w.layers[il].lp.as_ref().expect("loop weights");
        let kind = if lp.f16 { 5 } else { 4 };
        let (d, r) = (cfg.n_embd, cfg.gate_rank);
        (Mat::plain(lp.down[j], kind, r, 2 * d), Mat::plain(lp.gain[j], kind, d, r), Mat::plain(lp.forget[j], kind, d, r))
    }

    /// LoRA forward on target `tg` of layer il: y += s B (A x); input xb bf16 [T][in]; keeps A x in lu[tg]
    fn lora_f(&self, il: usize, tg: usize, xb: u64, y: u64, ldy: usize) -> Result<()> {
        let Some(l) = &self.lora else { return Ok(()) };
        let (i, o) = l.dims[tg];
        let r = l.rank;
        let t = self.t;
        let u = self.w.lu + (tg * self.tmax * r * F32) as u64;
        self.cvt(l.a(il, tg), i, self.w.lab, i, r, i)?;
        self.gemm(false, false, xb, self.w.lab, u, t, r, i, i, i, r, 1.0, 0.0)?;
        self.cvt(u, r, self.w.lub, r, t, r)?;
        self.cvt(l.b(il, tg), r, self.w.lbb, r, o, r)?;
        self.gemm(false, false, self.w.lub, self.w.lbb, y, t, o, r, r, r, ldy, l.scale(), 1.0)
    }

    /// One visit's forward pass into the workspace (everything the backward needs stays there); writes the
    /// output to the tape. `replay`: reuse the recorded expert choices.
    fn layer_f(&self, v: &Visit, replay: bool) -> Result<()> {
        let cfg = self.cfg();
        let e = self.e;
        let lw = &e.w.layers[v.il];
        let w = &self.w;
        let t = self.t;
        let (d, h, hkv, dh, nr) = (cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_rel);
        let (qd, kvd) = (h * dh, hkv * dh);
        let td = self.tmax * d;
        let sl = |base: u64, j: usize| base + (j * td * F32) as u64;
        let x = self.x(v.input);
        let swa = lw.is_swa;
        let lm = self.layer_mats(v.il);

        // messages (passes >= 1)
        if let Some((bank, bout)) = &v.msg {
            let mut st: Vec<u64> = bank.iter().map(|&b| self.x(b)).collect();
            st.push(self.x(*bout));
            self.mix(&st, e.w.layers[v.ip].lp.as_ref().unwrap().msg_query, 4, w.msgs)?;
        }
        // attention inputs
        let nq = if swa { 1 } else { 3 };
        if v.il > 0 {
            let mut st: Vec<u64> = v.blocks.iter().map(|&b| self.x(b)).collect();
            st.push(x);
            self.mix(&st, lw.attn_res_query, nq, w.a)?;
        } else {
            self.copy2d(x, d, w.a, d, t, d, false)?;
        }
        // a[j]: the mixed input (SWA: one for all three)
        let a_j = |j: usize| if swa || v.il == 0 { sl(w.a, 0) } else { sl(w.a, j) };
        let ac_j = |j: usize| if v.msg.is_some() { sl(w.ac, j) } else { a_j(j) };
        if v.msg.is_some() {
            for j in 0..3 {
                self.control_f(v.ip, j, a_j(j), sl(w.msgs, j), sl(w.ac, j))?;
            }
        }
        let norms = [if swa { lw.attn_norm } else { lw.q_norm }, if swa { lw.attn_norm } else { lw.k_norm }, if swa { lw.attn_norm } else { lw.v_norm }];
        let shared = swa && v.msg.is_none();
        for j in 0..3 {
            if shared && j > 0 {
                break;
            }
            self.rmsw(ac_j(j), d, norms[j], sl(w.an, j), d, t, d)?;
            self.cvt(sl(w.an, j), d, w.anb + (j * td * BF) as u64, d, t, d)?;
        }
        let anb = |j: usize| w.anb + ((if shared { 0 } else { j }) * td * BF) as u64;
        // projections
        self.lin_f(anb(0), &lm.q, w.q, qd, false)?;
        self.lora_f(v.il, 0, anb(0), w.q, qd)?;
        self.lin_f(anb(0), &lm.r, w.r, h * nr, false)?;
        self.lin_f(anb(0), &lm.gate, w.gt, qd, false)?;
        self.lin_f(anb(0), &lm.sink, w.sink, 128, false)?;
        self.lin_f(anb(1), &lm.k, w.kraw, kvd, false)?;
        self.lora_f(v.il, 1, anb(1), w.kraw, kvd)?;
        self.lin_f(anb(2), &lm.v, w.vraw, kvd, false)?;
        self.lora_f(v.il, 2, anb(2), w.vraw, kvd)?;
        let (dynk, dynv) = (w.sink + (h * F32) as u64, w.sink + ((h + 32) * F32) as u64);
        if !swa {
            self.lin_f(anb(1), &lm.kdyn, dynk, 128, false)?;
            self.lin_f(anb(2), &lm.vdyn, dynv, 128, false)?;
        }
        self.conv(w.kraw, kvd, lw.k_conv, if swa { 0 } else { dynk }, hkv, w.kcv, kvd)?;
        self.conv(w.vraw, kvd, lw.v_conv, if swa { 0 } else { dynv }, hkv, w.vcv, kvd)?;
        let tau = if swa { 0 } else { self.tau };
        self.clip(w.q, lw.q_clip, cfg.qk_clip, tau, w.qc, h, dh)?;
        self.clip(w.kcv, 0, cfg.qk_clip, 0, w.kc, hkv, dh)?;
        self.rmsw(w.vcv, dh, 0, w.vn, dh, t * hkv, dh)?;
        self.clip(w.r, lw.rel_clip, cfg.rel_clip, tau, w.rc, h, nr)?;
        // attention
        self.cvt(w.qc, qd, w.qb, qd, t, qd)?;
        self.cvt(w.kc, kvd, w.kb, kvd, t, kvd)?;
        self.cvt(w.vn, kvd, w.vb, kvd, t, kvd)?;
        let g = h / hkv;
        for z in 0..hkv {
            self.attn_probs(v.il, z)?;
            // o_h = P_h v_z for the group's heads
            self.gemm_b(false, true, w.p, w.vb + (z * dh * BF) as u64, w.o + (z * g * dh * F32) as u64, t, dh, t, t, kvd, qd, g, t * t, 0, dh, 1, 1, 1.0, 0.0,
                        (2, self.swa(v.il), 1))?;
        }
        let n = t * qd;
        self.g().launch("tr_gate_f", Self::grid1(n), 256, &[Arg::Ptr(w.o), Arg::Ptr(w.gt), Arg::Ptr(w.og), Arg::I64(n as i64)])?;
        self.cvt(w.og, qd, w.ogb, qd, t, qd)?;
        self.lin_f(w.ogb, &lm.o, w.proj, d, false)?;
        self.lora_f(v.il, 3, w.ogb, w.proj, d)?;
        self.conv(w.proj, d, lw.attn_post_conv, 0, 1, w.attn, d)?;
        // residual / new block
        if v.push {
            self.copy2d(w.attn, d, w.xm, d, t, d, false)?;
        } else {
            self.copy2d(x, d, w.xm, d, t, d, false)?;
            self.add(w.xm, w.attn, t * d, 1.0)?;
        }
        // FFN input
        let mut st: Vec<u64> = v.blocks.iter().map(|&b| self.x(b)).collect();
        if v.push {
            st.push(x);
        }
        st.push(w.xm);
        self.mix(&st, lw.ffn_res_query, 1, w.fm)?;
        let fc = if v.msg.is_some() {
            self.control_f(v.ip, 3, w.fm, sl(w.msgs, 3), w.fc)?;
            w.fc
        } else {
            w.fm
        };
        self.rmsw(fc, d, lw.ffn_norm, w.fnm, d, t, d)?;
        self.moe_f(v, replay)?;
        if replay {
            return Ok(()); // the output is on the tape already
        }
        // out = xm + conv(y)
        let out = self.x(v.output);
        self.conv(w.y, d, lw.ffn_post_conv, 0, 1, out, d)?;
        self.add(out, w.xm, t * d, 1.0)
    }

    /// Scores and probabilities (w.s, w.p) of the query heads of kv head z (attention inputs in qb / kb, rc, sink)
    fn attn_probs(&self, il: usize, z: usize) -> Result<()> {
        let cfg = self.cfg();
        let lw = &self.e.w.layers[il];
        let w = &self.w;
        let t = self.t;
        let (h, hkv, dh) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let (qd, kvd, g) = (h * dh, hkv * dh, h / hkv);
        // S_h = q_h k_z^T / sqrt(dh)
        let (swa, ext) = (self.swa(il), cfg.rel_extent);
        self.gemm_b(false, false, w.qb + (z * g * dh * BF) as u64, w.kb + (z * dh * BF) as u64, w.s, t, t, dh, qd, kvd, t, g, dh, 0, t * t, 1, 1,
                    1.0 / (dh as f32).sqrt(), 0.0, (1, swa, 1))?;
        self.g().launch("tr_relbias", (t as u32, g as u32), 128, &[
            Arg::Ptr(w.rc), Arg::Ptr(lw.rel_bias), Arg::I32((z * g) as i32), Arg::I32(h as i32), Arg::I32(swa as i32), Arg::I32(ext as i32), Arg::I32(t as i32),
            Arg::Ptr(w.rb),
        ])?;
        self.g().launch("tr_attn_soft", (t.div_ceil(8) as u32, g as u32), 256, &[
            Arg::Ptr(w.s), Arg::Ptr(w.rb), Arg::Ptr(w.sink), Arg::I32(128), Arg::I32(swa as i32), Arg::I32(ext as i32), Arg::I32(t as i32), Arg::I32(h as i32),
            Arg::Ptr(w.p), Arg::Ptr(w.ps), Arg::I32((z * g) as i32),
        ])
    }

    /// c' = c - tanh(Wf g) c + tanh(Wg g) m with g = Wd [rms(c); rms(m)]; keeps g, zf, zg of control j
    fn control_f(&self, ip: usize, j: usize, c: u64, m: u64, out: u64) -> Result<()> {
        let (d, r, t) = (self.cfg().n_embd, self.cfg().gate_rank, self.t);
        let w = &self.w;
        let (down, gain, forget) = self.ctrl_mats(ip, j);
        let td = self.tmax * d;
        // [rms(c); rms(m)] as bf16 via f32 rows in zf scratch
        let zf = w.zf + (j * td * F32) as u64;
        let zg = w.zg + (j * td * F32) as u64;
        let cg = w.cg + (j * self.tmax * r * F32) as u64;
        self.rmsw(c, d, 0, w.g1, d, t, d)?;
        self.cvt(w.g1, d, w.cat, 2 * d, t, d)?;
        self.rmsw(m, d, 0, w.g1, d, t, d)?;
        self.cvt(w.g1, d, w.cat + (d * BF) as u64, 2 * d, t, d)?;
        self.lin_f(w.cat, &down, cg, r, false)?;
        self.cvt(cg, r, w.cgb, r, t, r)?;
        self.lin_f(w.cgb, &forget, zf, d, false)?;
        self.lin_f(w.cgb, &gain, zg, d, false)?;
        let n = t * d;
        self.g().launch("tr_ctrl_f", Self::grid1(n), 256, &[Arg::Ptr(c), Arg::Ptr(m), Arg::Ptr(zf), Arg::Ptr(zg), Arg::Ptr(out), Arg::I64(n as i64)])
    }

    /// Router, top-k (recorded per slot, or replayed), experts on their rows, combined into w.y
    fn moe_f(&self, v: &Visit, replay: bool) -> Result<()> {
        let cfg = self.cfg();
        let lw = &self.e.w.layers[v.il];
        let w = &self.w;
        let (t, d, f, k, ne) = (self.t, cfg.n_embd, cfg.n_ff_exp, cfg.n_expert_used, cfg.n_expert);
        self.g().launch("tr_router_f", (t as u32, 1), 256, &[Arg::Ptr(w.fnm), Arg::Ptr(lw.router), Arg::Ptr(w.lg), Arg::I32(d as i32), Arg::I32(ne as i32)])?;
        let sel = self.routes + (v.slot * self.tmax * k * 4) as u64;
        self.g().launch("tr_topk", ((t as u32).div_ceil(8), 1), 256, &[
            Arg::Ptr(w.lg), Arg::Ptr(lw.probs_bias), Arg::Ptr(sel), Arg::Ptr(w.wts), Arg::I32(ne as i32), Arg::I32(k as i32),
            Arg::F32(cfg.expert_weights_scale), Arg::I32(replay as i32), Arg::I32(t as i32),
        ])?;
        self.g().launch("tr_route_sort", (1, 1), 1024, &[
            Arg::Ptr(sel), Arg::I32((t * k) as i32), Arg::I32(ne as i32), Arg::Ptr(w.perm), Arg::Ptr(w.inv), Arg::Ptr(w.offs), Arg::Ptr(w.tiles),
        ])?;
        // experts (one grouped launch each): gather rows, gate_up, SiTU, down
        let nr = t * k;
        self.g().launch("tr_gather", Self::grid1(nr * d), 256, &[Arg::Ptr(w.fnm), Arg::Ptr(w.perm), Arg::I32(k as i32), Arg::I32(nr as i32), Arg::I32(d as i32), Arg::Ptr(w.xe)])?;
        self.qgemm(&Mat::expert(&lw.gate_up, 0, 2 * f, d), false, 2 * f, w.xe, d, w.gu, 2 * f, w.offs, 0, 0.0)?;
        self.g().launch("tr_situ_f", Self::grid1(nr * f), 256, &[
            Arg::Ptr(w.gu), Arg::I32(f as i32), Arg::Ptr(w.h), Arg::F32(cfg.situ_beta), Arg::F32(cfg.situ_linear_beta), Arg::I64(nr as i64),
        ])?;
        if replay {
            return Ok(()); // the backward pass needs gu and h, not the experts' outputs
        }
        self.qgemm(&Mat::expert(&lw.down, 0, d, f), false, d, w.h, f, w.yp, d, w.offs, 0, 0.0)?;
        self.g().launch("tr_moe_comb", (t as u32, 1), 256, &[Arg::Ptr(w.yp), Arg::Ptr(w.inv), Arg::Ptr(w.wts), Arg::Ptr(w.y), Arg::I32(d as i32), Arg::I32(k as i32)])
    }

    /// Upload a sequence: tokens, targets (token t+1 where `train[t+1]`), loss weights 1 / norm (default: the number
    /// of targets, i.e. the mean over this sequence). Returns the number of targets.
    pub fn set_sequence(&mut self, tokens: &[u32], train: &[bool], norm: Option<f32>) -> Result<usize> {
        ensure!(!tokens.is_empty() && tokens.len() <= self.tmax, "sequence of {} tokens (at most {})", tokens.len(), self.tmax);
        let t = tokens.len();
        self.t = t;
        let tok: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
        let mut tgt = vec![-1i32; t];
        let mut n = 0;
        for i in 0..t - 1 {
            if train[i + 1] {
                tgt[i] = tokens[i + 1] as i32;
                n += 1;
            }
        }
        let norm = norm.unwrap_or(n.max(1) as f32);
        let wt: Vec<f32> = tgt.iter().map(|&g| if g >= 0 { 1.0 / norm } else { 0.0 }).collect();
        let cfg = self.cfg();
        let tau: Vec<f32> = (0..t).map(|p| 1.0 + cfg.log_scale_alpha * (((p + 1) as f32 / cfg.log_scale_floor).max(1.0)).ln()).collect();
        self.g().write(self.tokens, inkling_cuda::as_bytes(&tok))?;
        self.g().write(self.tgt, inkling_cuda::as_bytes(&tgt))?;
        self.g().write(self.wt, inkling_cuda::as_bytes(&wt))?;
        self.g().write(self.tau, inkling_cuda::as_bytes(&tau))?;
        Ok(n)
    }

    /// Embedding and every visit (expert choices recorded).
    pub fn forward(&self) -> Result<()> {
        let (d, t) = (self.cfg().n_embd, self.t);
        let e = &self.e.w;
        self.g().launch("tr_embed", (t as u32, 1), 128, &[Arg::Ptr(self.tokens), Arg::Ptr(e.token_embd), Arg::I32(e.token_embd_fmt), Arg::I32(d as i32), Arg::Ptr(self.w.g1)])?;
        self.rmsw(self.w.g1, d, e.token_embd_norm, self.x(0), d, t, d)?;
        for v in &self.visits {
            self.layer_f(v, false)?;
        }
        Ok(())
    }

    /// The normalized head input [T][D] into w.hout (and bf16 houtb)
    fn head_in(&self) -> Result<()> {
        let (d, t) = (self.cfg().n_embd, self.t);
        let mut st: Vec<u64> = self.final_blocks.iter().map(|&b| self.x(b)).collect();
        st.push(self.x(self.final_x));
        self.mix(&st, self.e.w.output_res_query, 1, self.w.hmix)?;
        self.rmsw(self.w.hmix, d, self.e.w.output_norm, self.w.hout, d, t, d)?;
        self.cvt(self.w.hout, d, self.w.houtb, d, t, d)
    }
    fn head_mat(&self, v0: usize, n: usize) -> Mat {
        Mat::q8m(self.e.w.output, v0, n, self.cfg().n_embd)
    }

    /// Capped logits for every position (validation): [T][vocab]
    pub fn logits(&self) -> Result<Vec<f32>> {
        self.head_in()?;
        let (t, v) = (self.t, self.cfg().n_vocab_unpadded);
        let cap = self.cfg().final_softcap;
        let mut out = vec![0f32; t * v];
        let mut v0 = 0;
        while v0 < v {
            let n = VC.min(v - v0);
            self.lin_f(self.w.houtb, &self.head_mat(v0, n), self.w.hz, VC, false)?;
            let z = self.g().read_f32(self.w.hz, t * VC)?;
            for i in 0..t {
                for j in 0..n {
                    out[i * v + v0 + j] = cap * (z[i * VC + j] / cap).tanh();
                }
            }
            v0 += n;
        }
        Ok(out)
    }
}

impl<'e> Trainer<'e> {
    fn bf(&self, src: u64, ld: usize, rows: usize, cols: usize) -> Result<u64> {
        self.cvt(src, ld, self.w.bfx, cols, rows, cols)?;
        Ok(self.w.bfx)
    }
    fn clip_b(&self, x: u64, s: u64, theta: f32, tau: u64, gy: u64, gx: u64, nh: usize, d: usize) -> Result<()> {
        let rows = self.t * nh;
        self.g().launch("tr_clip_b", (rows.div_ceil(8) as u32, 1), 256, &[
            Arg::Ptr(x), Arg::Ptr(s), Arg::F32(theta), Arg::Ptr(tau), Arg::Ptr(gy), Arg::Ptr(gx), Arg::I32(self.t as i32), Arg::I32(nh as i32), Arg::I32(d as i32),
        ])
    }
    fn conv_b(&self, w: u64, dyn_: u64, hkv: usize, gy: u64, gx: u64, ch: usize, accum: bool) -> Result<()> {
        self.g().launch("tr_conv_b", (ch.div_ceil(256) as u32, self.t as u32), 256, &[
            Arg::Ptr(w), Arg::Ptr(dyn_), Arg::I32(128), Arg::I32(hkv as i32), Arg::Ptr(gy), Arg::I32(ch as i32), Arg::Ptr(gx), Arg::I32(ch as i32),
            Arg::I32(self.t as i32), Arg::I32(ch as i32), Arg::I32(accum as i32),
        ])
    }

    /// LoRA backward of target tg: gA, gB accumulate; gx [T][in] += s A^T B^T gy
    fn lora_b(&self, il: usize, tg: usize, xb: u64, gyb: u64, gx: u64, ldgx: usize) -> Result<()> {
        let Some(l) = &self.lora else { return Ok(()) };
        let (i, o) = l.dims[tg];
        let (r, t, s) = (l.rank, self.t, l.scale());
        let w = &self.w;
        let u = w.lu + (tg * self.tmax * r * F32) as u64;
        self.cvt(u, r, w.lub, r, t, r)?;
        self.gemm(true, true, gyb, w.lub, l.gb(il, tg), o, r, t, o, r, r, s, 1.0)?;
        self.cvt(l.b(il, tg), r, w.lbb, r, o, r)?;
        self.gemm(false, true, gyb, w.lbb, w.lgu, t, r, o, o, r, r, s, 0.0)?;
        self.cvt(w.lgu, r, w.lgub, r, t, r)?;
        self.gemm(true, true, w.lgub, xb, l.ga(il, tg), r, i, t, r, i, i, 1.0, 1.0)?;
        self.cvt(l.a(il, tg), i, w.lab, i, r, i)?;
        self.gemm(false, true, w.lgub, w.lab, gx, t, i, r, r, i, ldgx, 1.0, 1.0)
    }

    /// Backward of control j: gc += dL/dc, gm += dL/dm for gout = dL/dc'
    fn control_b(&self, ip: usize, j: usize, c: u64, m: u64, gout: u64, gc: u64, gm: u64) -> Result<()> {
        let (d, r, t) = (self.cfg().n_embd, self.cfg().gate_rank, self.t);
        let w = &self.w;
        let (down, gain, forget) = self.ctrl_mats(ip, j);
        let td = self.tmax * d;
        let zf = w.zf + (j * td * F32) as u64;
        let zg = w.zg + (j * td * F32) as u64;
        let n = t * d;
        self.g().launch("tr_ctrl_b", Self::grid1(n), 256, &[
            Arg::Ptr(c), Arg::Ptr(m), Arg::Ptr(zf), Arg::Ptr(zg), Arg::Ptr(gout), Arg::Ptr(gc), Arg::Ptr(gm), Arg::Ptr(w.cgzf), Arg::Ptr(w.cgzg), Arg::I64(n as i64),
        ])?;
        let b = self.bf(w.cgzf, d, t, d)?;
        self.lin_b(b, &forget, w.cgg, r, false)?;
        let b = self.bf(w.cgzg, d, t, d)?;
        self.lin_b(b, &gain, w.cgg, r, true)?;
        let b = self.bf(w.cgg, r, t, r)?;
        self.lin_b(b, &down, w.cgcat, 2 * d, false)?;
        self.rmsw_b(c, d, 0, w.cgcat, 2 * d, gc, d, t, d, true)?;
        self.rmsw_b(m, d, 0, w.cgcat + (d * F32) as u64, 2 * d, gm, d, t, d, true)
    }

    /// MoE backward: gf = dL/d(normalized FFN input) for gy = dL/dy
    fn moe_b(&self, v: &Visit, gy: u64, gf: u64) -> Result<()> {
        let cfg = self.cfg();
        let lw = &self.e.w.layers[v.il];
        let w = &self.w;
        let (t, d, f, k, ne) = (self.t, cfg.n_embd, cfg.n_ff_exp, cfg.n_expert_used, cfg.n_expert);
        // y = sum_s w_s down(h_s): the rows get gy unweighted, ghu = down^T gy; then gw = ghu . h and gh = w ghu
        let nr = t * k;
        self.g().launch("tr_gather", Self::grid1(nr * d), 256, &[Arg::Ptr(gy), Arg::Ptr(w.perm), Arg::I32(k as i32), Arg::I32(nr as i32), Arg::I32(d as i32), Arg::Ptr(w.gyp)])?;
        self.qgemm(&Mat::expert(&lw.down, 0, d, f), true, d, w.gyp, d, w.gh, f, w.offs, 0, 0.0)?;
        self.g().launch("tr_moe_gw", (nr.div_ceil(8) as u32, 1), 256, &[Arg::Ptr(w.gh), Arg::Ptr(w.h), Arg::Ptr(w.perm), Arg::Ptr(w.gw), Arg::I32(f as i32), Arg::I32(nr as i32)])?;
        self.g().launch("tr_situ_b", Self::grid1(nr * f), 256, &[
            Arg::Ptr(w.gu), Arg::Ptr(w.gh), Arg::Ptr(w.perm), Arg::Ptr(w.wts), Arg::I32(f as i32), Arg::Ptr(w.ggu), Arg::F32(cfg.situ_beta),
            Arg::F32(cfg.situ_linear_beta), Arg::I64(nr as i64),
        ])?;
        self.qgemm(&Mat::expert(&lw.gate_up, 0, 2 * f, d), true, 2 * f, w.ggu, 2 * f, w.gxp, d, w.offs, 0, 0.0)?;
        self.fill(gf, t * d, 0.0)?;
        self.g().launch("tr_moe_gsum", (t as u32, 1), 256, &[Arg::Ptr(w.gxp), Arg::Ptr(w.inv), Arg::Ptr(gf), Arg::I32(d as i32), Arg::I32(k as i32)])?;
        let sel = self.routes + (v.slot * self.tmax * k * 4) as u64;
        self.g().launch("tr_topk_b", (t as u32, 1), 128, &[
            Arg::Ptr(w.lg), Arg::Ptr(sel), Arg::Ptr(w.gw), Arg::Ptr(w.gl), Arg::I32(ne as i32), Arg::I32(k as i32), Arg::F32(cfg.expert_weights_scale), Arg::I32(t as i32),
        ])?;
        self.g().launch("tr_router_b", (t as u32, 1), 256, &[Arg::Ptr(w.gl), Arg::Ptr(lw.router), Arg::Ptr(gf), Arg::I32(d as i32), Arg::I32(ne as i32)])
    }

    /// One visit's backward (after layer_f(v, true)): adds into the tape gradients of its inputs and the LoRA gradients
    fn layer_b(&self, v: &Visit) -> Result<()> {
        let cfg = self.cfg();
        let e = self.e;
        let lw = &e.w.layers[v.il];
        let w = &self.w;
        let t = self.t;
        let (d, h, hkv, dh, nr) = (cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_rel);
        let (qd, kvd) = (h * dh, hkv * dh);
        let td = self.tmax * d;
        let sl = |base: u64, j: usize| base + (j * td * F32) as u64;
        let swa = lw.is_swa;
        let lm = self.layer_mats(v.il);
        let x = self.x(v.input);
        let gxin = self.gx(v.input);
        let gout = self.gx(v.output);
        let g = h / hkv;

        // out = xm + conv(y)
        self.conv_b(lw.ffn_post_conv, 0, 1, gout, w.g2, d, false)?;
        self.moe_b(v, w.g2, w.g3)?;
        let fc = if v.msg.is_some() { w.fc } else { w.fm };
        self.rmsw_b(fc, d, lw.ffn_norm, w.g3, d, w.g2, d, t, d, false)?;
        if v.msg.is_some() {
            self.fill(w.gmsg, 4 * td, 0.0)?;
            self.fill(w.g3, t * d, 0.0)?;
            self.control_b(v.ip, 3, w.fm, sl(w.msgs, 3), w.g2, w.g3, sl(w.gmsg, 3))?;
        } else {
            self.copy2d(w.g2, d, w.g3, d, t, d, false)?;
        }
        // fm = mix(blocks [+ x] + [xm]); g1 = dL/dxm starts as the residual's share
        self.copy2d(gout, d, w.g1, d, t, d, false)?;
        let mut st: Vec<u64> = v.blocks.iter().map(|&b| self.x(b)).collect();
        let mut gs: Vec<u64> = v.blocks.iter().map(|&b| self.gx(b)).collect();
        if v.push {
            st.push(x);
            gs.push(gxin);
        }
        st.push(w.xm);
        gs.push(w.g1);
        self.mix_b(&st, lw.ffn_res_query, 1, w.g3, &gs)?;
        if !v.push {
            self.add(gxin, w.g1, t * d, 1.0)?;
        }
        // attn = conv(proj); proj = og Wo (+ LoRA)
        self.conv_b(lw.attn_post_conv, 0, 1, w.g1, w.g2, d, false)?;
        let b = self.bf(w.g2, d, t, d)?;
        self.lin_b(b, &lm.o, w.gog, qd, false)?;
        self.lora_b(v.il, 3, w.ogb, b, w.gog, qd)?;
        let n = t * qd;
        self.g().launch("tr_gate_b", Self::grid1(n), 256, &[Arg::Ptr(w.o), Arg::Ptr(w.gt), Arg::Ptr(w.gog), Arg::Ptr(w.go), Arg::Ptr(w.ggt), Arg::I64(n as i64)])?;
        // attention, one kv group at a time (the probabilities are recomputed)
        self.cvt(w.go, qd, w.gob, qd, t, qd)?;
        let (ext, wnd) = (cfg.rel_extent, self.swa(v.il));
        let sc = 1.0 / (dh as f32).sqrt();
        for z in 0..hkv {
            self.attn_probs(v.il, z)?;
            let (qz, kz, vz) = (w.qb + (z * g * dh * BF) as u64, w.kb + (z * dh * BF) as u64, w.vb + (z * dh * BF) as u64);
            let goz = w.gob + (z * g * dh * BF) as u64;
            // dL/dP = go_h v_z^T
            self.gemm_b(false, false, goz, vz, w.s, t, t, dh, qd, kvd, t, g, dh, 0, t * t, 1, 1, 1.0, 0.0, (1, wnd, 1))?;
            // dL/dv_z = sum over the group of P_h^T go_h (the reduction split for parallelism, slices summed)
            self.gemm_b(true, true, w.p, goz, w.part, t, dh, t, t, qd, dh, g, t * t, dh, t * dh, 1, 1, 1.0, 0.0, (3, wnd, NSPLIT))?;
            self.g().launch("tr_sum_slices", Self::grid1(t * dh), 256, &[
                Arg::Ptr(w.part), Arg::I32((g * NSPLIT) as i32), Arg::I32(t as i32), Arg::I32(dh as i32), Arg::Ptr(w.gv2 + (z * dh * F32) as u64), Arg::I32(kvd as i32), Arg::F32(0.0),
            ])?;
            self.g().launch("tr_attn_soft_b", (t.div_ceil(8) as u32, g as u32), 256, &[
                Arg::Ptr(w.p), Arg::Ptr(w.s), Arg::Ptr(w.ps), Arg::I32(wnd as i32), Arg::I32(ext as i32), Arg::I32(t as i32), Arg::I32(h as i32), Arg::Ptr(w.rb),
                Arg::Ptr(w.gsink), Arg::I32(128), Arg::I32((z * g) as i32),
            ])?;
            self.g().launch("tr_relbias_b", (t.div_ceil(8) as u32, g as u32), 256, &[
                Arg::Ptr(w.rb), Arg::Ptr(lw.rel_bias), Arg::I32((z * g) as i32), Arg::I32(h as i32), Arg::I32(wnd as i32), Arg::I32(ext as i32), Arg::I32(t as i32),
                Arg::Ptr(w.gr),
            ])?;
            // dL/dqc_h = dS_h k_z sc; dL/dkc_z = sum over the group of dS_h^T q_h sc
            self.gemm_b(false, true, w.p, kz, w.gog + (z * g * dh * F32) as u64, t, dh, t, t, kvd, qd, g, t * t, 0, dh, 1, 1, sc, 0.0, (2, wnd, 1))?;
            self.gemm_b(true, true, w.p, qz, w.part, t, dh, t, t, qd, dh, g, t * t, dh, t * dh, 1, 1, sc, 0.0, (3, wnd, NSPLIT))?;
            self.g().launch("tr_sum_slices", Self::grid1(t * dh), 256, &[
                Arg::Ptr(w.part), Arg::I32((g * NSPLIT) as i32), Arg::I32(t as i32), Arg::I32(dh as i32), Arg::Ptr(w.gk2 + (z * dh * F32) as u64), Arg::I32(kvd as i32), Arg::F32(0.0),
            ])?;
        }
        let tau = if swa { 0 } else { self.tau };
        self.clip_b(w.q, lw.q_clip, cfg.qk_clip, tau, w.gog, w.gq, h, dh)?;
        self.clip_b(w.r, lw.rel_clip, cfg.rel_clip, tau, w.gr, w.gr2, h, nr)?;
        self.clip_b(w.kcv, 0, cfg.qk_clip, 0, w.gk2, w.gkc, hkv, dh)?;
        self.rmsw_b(w.vcv, dh, 0, w.gv2, dh, w.gvc, dh, t * hkv, dh, false)?;
        let (dynk, dynv) = (w.sink + (h * F32) as u64, w.sink + ((h + 32) * F32) as u64);
        let (gdynk, gdynv) = (w.gsink + (h * F32) as u64, w.gsink + ((h + 32) * F32) as u64);
        self.conv_b(lw.k_conv, if swa { 0 } else { dynk }, hkv, w.gkc, w.gk2, kvd, false)?;
        self.conv_b(lw.v_conv, if swa { 0 } else { dynv }, hkv, w.gvc, w.gv2, kvd, false)?;
        if !swa {
            for (xr, gc, gd) in [(w.kraw, w.gkc, gdynk), (w.vraw, w.gvc, gdynv)] {
                self.g().launch("tr_conv_bdyn", (t as u32, hkv as u32), 128, &[
                    Arg::Ptr(xr), Arg::I32(kvd as i32), Arg::Ptr(gc), Arg::I32(kvd as i32), Arg::Ptr(gd), Arg::I32(128), Arg::I32(hkv as i32), Arg::I32(kvd as i32),
                ])?;
            }
        }
        // projections -> dL/d(normalized inputs)
        let shared = swa && v.msg.is_none();
        let gan = |j: usize| sl(w.gan, if shared { 0 } else { j });
        let anb = |j: usize| w.anb + ((if shared { 0 } else { j }) * td * BF) as u64;
        let b = self.bf(w.gq, qd, t, qd)?;
        self.lin_b(b, &lm.q, gan(0), d, false)?;
        self.lora_b(v.il, 0, anb(0), b, gan(0), d)?;
        let b = self.bf(w.gr2, h * nr, t, h * nr)?;
        self.lin_b(b, &lm.r, gan(0), d, true)?;
        let b = self.bf(w.ggt, qd, t, qd)?;
        self.lin_b(b, &lm.gate, gan(0), d, true)?;
        let b = self.bf(w.gsink, 128, t, h)?;
        self.lin_b(b, &lm.sink, gan(0), d, true)?;
        let b = self.bf(w.gk2, kvd, t, kvd)?;
        self.lin_b(b, &lm.k, gan(1), d, shared)?;
        self.lora_b(v.il, 1, anb(1), b, gan(1), d)?;
        let b = self.bf(w.gv2, kvd, t, kvd)?;
        self.lin_b(b, &lm.v, gan(2), d, shared)?;
        self.lora_b(v.il, 2, anb(2), b, gan(2), d)?;
        if !swa {
            let ncv = hkv * cfg.n_conv;
            let b = self.bf(gdynk, 128, t, ncv)?;
            self.lin_b(b, &lm.kdyn, gan(1), d, true)?;
            let b = self.bf(gdynv, 128, t, ncv)?;
            self.lin_b(b, &lm.vdyn, gan(2), d, true)?;
        }
        // norms
        let a_j = |j: usize| if swa || v.il == 0 { sl(w.a, 0) } else { sl(w.a, j) };
        let ac_j = |j: usize| if v.msg.is_some() { sl(w.ac, j) } else { a_j(j) };
        let norms = [if swa { lw.attn_norm } else { lw.q_norm }, if swa { lw.attn_norm } else { lw.k_norm }, if swa { lw.attn_norm } else { lw.v_norm }];
        let nj = if shared { 1 } else { 3 };
        for j in 0..nj {
            self.rmsw_b(ac_j(j), d, norms[j], gan(j), d, sl(w.gac, j), d, t, d, false)?;
        }
        // controls -> dL/da
        let ga = if v.msg.is_some() {
            self.fill(w.ga, 3 * td, 0.0)?;
            for j in 0..3 {
                self.control_b(v.ip, j, a_j(j), sl(w.msgs, j), sl(w.gac, j), sl(w.ga, j), sl(w.gmsg, j))?;
            }
            w.ga
        } else {
            w.gac
        };
        // the depth mix of the attention inputs (SWA: one query feeds all three)
        let one = swa || v.il == 0;
        if one {
            for j in 1..nj {
                self.add(sl(ga, 0), sl(ga, j), t * d, 1.0)?;
            }
        }
        if v.il > 0 {
            let mut st: Vec<u64> = v.blocks.iter().map(|&b| self.x(b)).collect();
            let mut gs: Vec<u64> = v.blocks.iter().map(|&b| self.gx(b)).collect();
            st.push(x);
            gs.push(gxin);
            self.mix_b(&st, lw.attn_res_query, if swa { 1 } else { 3 }, ga, &gs)?;
        } else {
            self.add(gxin, ga, t * d, 1.0)?;
        }
        // messages
        if let Some((bank, bout)) = &v.msg {
            let mut st: Vec<u64> = bank.iter().map(|&b| self.x(b)).collect();
            let mut gs: Vec<u64> = bank.iter().map(|&b| self.gx(b)).collect();
            st.push(self.x(*bout));
            gs.push(self.gx(*bout));
            self.mix_b(&st, e.w.layers[v.ip].lp.as_ref().unwrap().msg_query, 4, w.gmsg, &gs)?;
        }
        Ok(())
    }

    /// Loss over the trained positions and its gradient into the tape (final blocks and output)
    /// Weighted loss over the targets (after forward); the head input stays in w.hout / houtb
    fn loss_only(&self) -> Result<f32> {
        let (t, v) = (self.t, self.cfg().n_vocab_unpadded);
        let cap = self.cfg().final_softcap;
        let w = &self.w;
        self.head_in()?;
        self.fill(w.mx, t, f32::NEG_INFINITY)?;
        self.fill(w.se, t, 0.0)?;
        self.fill(w.zt, t, 0.0)?;
        for v0 in (0..v).step_by(VC) {
            let n = VC.min(v - v0);
            self.lin_f(w.houtb, &self.head_mat(v0, n), w.hz, VC, false)?;
            self.g().launch("tr_ce1", (t as u32, 1), 256, &[
                Arg::Ptr(w.hz), Arg::I32(VC as i32), Arg::I32(n as i32), Arg::I32(v0 as i32), Arg::F32(cap), Arg::Ptr(self.tgt), Arg::Ptr(w.mx), Arg::Ptr(w.se), Arg::Ptr(w.zt),
            ])?;
        }
        let (mx, se, zt, wt) = (self.g().read_f32(w.mx, t)?, self.g().read_f32(w.se, t)?, self.g().read_f32(w.zt, t)?, self.g().read_f32(self.wt, t)?);
        Ok((0..t).filter(|&i| wt[i] > 0.0).map(|i| wt[i] as f64 * (se[i].ln() as f64 + mx[i] as f64 - zt[i] as f64)).sum::<f64>() as f32)
    }

    /// Loss without gradients (evaluation)
    pub fn eval_loss(&self) -> Result<f32> {
        self.forward()?;
        self.loss_only()
    }

    fn head_loss_b(&self) -> Result<f32> {
        let (t, d, v) = (self.t, self.cfg().n_embd, self.cfg().n_vocab_unpadded);
        let cap = self.cfg().final_softcap;
        let w = &self.w;
        let loss = self.loss_only()?;
        let chunks: Vec<(usize, usize)> = (0..v).step_by(VC).map(|v0| (v0, VC.min(v - v0))).collect();
        self.fill(w.g1, t * d, 0.0)?;
        for &(v0, n) in &chunks {
            let m = self.head_mat(v0, n);
            self.lin_f(w.houtb, &m, w.hz, VC, false)?;
            self.g().launch("tr_ce2", (t as u32, 1), 256, &[
                Arg::Ptr(w.hz), Arg::I32(VC as i32), Arg::I32(n as i32), Arg::I32(v0 as i32), Arg::F32(cap), Arg::Ptr(self.tgt), Arg::Ptr(w.mx), Arg::Ptr(w.se),
                Arg::Ptr(self.wt), Arg::Ptr(w.hgz), Arg::I32(VC as i32),
            ])?;
            self.qgemm(&m, true, 0, w.hgz, VC, w.g1, d, 0, t, 1.0)?;
        }
        self.rmsw_b(w.hmix, d, self.e.w.output_norm, w.g1, d, w.g2, d, t, d, false)?;
        let mut st: Vec<u64> = self.final_blocks.iter().map(|&b| self.x(b)).collect();
        let mut gs: Vec<u64> = self.final_blocks.iter().map(|&b| self.gx(b)).collect();
        st.push(self.x(self.final_x));
        gs.push(self.gx(self.final_x));
        self.mix_b(&st, self.e.w.output_res_query, 1, w.g2, &gs)?;
        Ok(loss)
    }

    /// Forward and backward over the uploaded sequence: LoRA gradients accumulate into lora.g. Returns the loss.
    pub fn step(&self) -> Result<f32> {
        self.forward()?;
        let n = self.tmax * self.cfg().n_embd;
        for &id in &self.zero_head {
            self.fill(self.gx(id), n, 0.0)?;
        }
        let loss = self.head_loss_b()?;
        for (vi, v) in self.visits.iter().enumerate().rev() {
            self.layer_f(v, true)?;
            for &id in &self.zero_at[vi] {
                self.fill(self.gx(id), n, 0.0)?;
            }
            self.layer_b(v)?;
        }
        Ok(loss)
    }

    /// Time the weight GEMMs (developer check): experts of layer `il` (64 rows each over all experts) and its q
    /// projection, on the stored weights and on a bf16 copy (decode cost vs matmul cost). TFLOPS per case.
    pub fn bench_gemm(&mut self, il: usize) -> Result<()> {
        let cfg = self.cfg().clone();
        let (d, f, ne) = (cfg.n_embd, cfg.n_ff_exp, cfg.n_expert);
        let t = self.tmax;
        self.t = t;
        let per = (t * cfg.n_expert_used / ne).max(1);
        // rows for experts 0..8 only (the bf16 copy holds those)
        let n8 = 8.min(ne);
        let mut offs: Vec<i32> = (0..=ne).map(|e| (e.min(n8) * per) as i32).collect();
        let tiles: Vec<i32> = (0..n8).flat_map(|e| (0..per).step_by(64).flat_map(move |m| [e as i32, m as i32])).collect();
        offs.push((tiles.len() / 2) as i32);
        self.g().write(self.w.offs, inkling_cuda::as_bytes(&offs))?;
        self.g().write(self.w.tiles, inkling_cuda::as_bytes(&tiles))?;
        let lw = &self.e.w.layers[il];
        let gu = Mat::expert(&lw.gate_up, 0, 2 * f, d);
        // bf16 copy of experts 0..7
        let copy = self.g().alloc(n8 * 2 * f * d * BF)?;
        for e in 0..n8 {
            self.deq(&Mat::expert(&lw.gate_up, e, 2 * f, d), copy.ptr + (e * 2 * f * d * BF) as u64)?;
        }
        let gu_bf = Mat { kind: 6, fmt: 0, qs: copy.ptr, sc: 0, scale: 0, e: 0, row0: 0, rows: 2 * f, k: d };
        let lm = self.layer_mats(il);
        let qcopy = self.g().alloc(lm.q.rows * d * BF)?;
        self.deq(&lm.q, qcopy.ptr)?;
        let q_bf = Mat { kind: 6, fmt: 0, qs: qcopy.ptr, sc: 0, scale: 0, e: 0, row0: 0, rows: lm.q.rows, k: d };
        let time = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
            f()?;
            self.g().sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                f()?;
            }
            self.g().sync()?;
            Ok(t0.elapsed().as_secs_f64() / 20.0)
        };
        let w = &self.w;
        let ex_flops = (n8 * per * 2 * f * d * 2) as f64;
        for (name, m) in [("experts, stored format", &gu), ("experts, bf16 copy", &gu_bf)] {
            let nt = time(&|| self.qgemm(m, false, 2 * f, w.xe, d, w.gu, 2 * f, w.offs, 0, 0.0))?;
            let tb = time(&|| self.qgemm(m, true, 2 * f, w.ggu, 2 * f, w.gxp, d, w.offs, 0, 0.0))?;
            println!("{name:<24} {per} rows x 8 experts: forward {:.1} TFLOPS, backward {:.1} TFLOPS", ex_flops / nt / 1e12, ex_flops / tb / 1e12);
        }
        let q_flops = (t * lm.q.rows * d * 2) as f64;
        for (name, m) in [("q projection, stored", &lm.q), ("q projection, bf16 copy", &q_bf)] {
            let nt = time(&|| self.qgemm(m, false, 0, w.anb, d, w.q, m.rows, 0, t, 0.0))?;
            let tb = time(&|| self.qgemm(m, true, 0, w.qb, m.rows, w.g1, d, 0, t, 0.0))?;
            println!("{name:<24} {t} rows: forward {:.1} TFLOPS, backward {:.1} TFLOPS", q_flops / nt / 1e12, q_flops / tb / 1e12);
        }
        Ok(())
    }

    /// The recorded expert choices (i32 [slots][T][k]) for an external check
    pub fn routes(&self) -> Result<Vec<i32>> {
        let (k, t) = (self.cfg().n_expert_used, self.t);
        let mut out = Vec::new();
        for s in 0..self.cfg().n_slots() {
            let r = self.g().read_f32(self.routes + (s * self.tmax * k * 4) as u64, t * k)?;
            out.extend(r.iter().map(|x| x.to_bits() as i32));
        }
        Ok(out)
    }
}

struct Lay {
    xs: u64,
    gxs: u64,
    tokens: u64,
    tgt: u64,
    wt: u64,
    tau: u64,
    routes: u64,
    w: Ws,
    wsc: u64,
    wsc_n: usize,
}

/// The trainer's buffers as offsets from `base` in one allocation, and its size.
fn layout(cfg: &inkling_core::Config, tmax: usize, rank: usize, n_gs: usize, base: u64) -> Result<(Lay, usize)> {
    let tmax = tmax.div_ceil(64) * 64;
    let (d, h, hkv, dh, f, k, ne) = (cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_ff_exp, cfg.n_expert_used, cfg.n_expert);
    let n_tape = 1 + cfg.n_slots();
    let mut total = 0usize;
    let mut al = |bytes: usize| -> Result<u64> {
        let p = base + total as u64;
        total += bytes.div_ceil(256) * 256;
        Ok(p)
    };
    let t = tmax;
    let td = t * d * F32;
    let xs = al(n_tape * td)?;
    let gxs = al(n_gs * td)?;
    let tokens = al(t * 4)?;
    let tgt = al(t * 4)?;
    let wt = al(t * F32)?;
    let tau = al(t * F32)?;
    let routes = al(cfg.n_slots() * t * k * 4)?;
    let qd = h * dh;
    let mut w = Ws::default();
    w.a = al(3 * td)?;
    w.ac = al(3 * td)?;
    w.an = al(3 * td)?;
    w.anb = al(3 * t * d * BF)?;
    w.msgs = al(4 * td)?;
    w.cat = al(t * 2 * d * BF)?;
    w.cg = al(4 * t * cfg.gate_rank * F32)?;
    w.cgb = al(t * cfg.gate_rank * BF)?;
    w.zf = al(4 * td)?;
    w.zg = al(4 * td)?;
    w.q = al(t * qd * F32)?;
    w.r = al(t * h * cfg.n_rel * F32)?;
    w.gt = al(t * qd * F32)?;
    w.sink = al(t * 128 * F32)?;
    w.kraw = al(t * hkv * dh * F32)?;
    w.vraw = al(t * hkv * dh * F32)?;
    w.kcv = al(t * hkv * dh * F32)?;
    w.vcv = al(t * hkv * dh * F32)?;
    w.qc = al(t * qd * F32)?;
    w.kc = al(t * hkv * dh * F32)?;
    w.vn = al(t * hkv * dh * F32)?;
    w.rc = al(t * h * cfg.n_rel * F32)?;
    w.qb = al(t * qd * BF)?;
    w.kb = al(t * hkv * dh * BF)?;
    w.vb = al(t * hkv * dh * BF)?;
    // attention scores and probabilities of one kv group (h / hkv query heads)
    w.s = al((h / hkv) * t * t * F32)?;
    w.p = al((h / hkv) * t * t * BF)?;
    w.ps = al(h * t * F32)?;
    w.rb = al((h / hkv) * t * cfg.rel_extent * F32)?;
    w.part = al(((h / hkv) * NSPLIT * dh).max(QSPLIT * 64) * t * F32)?;
    w.o = al(t * qd * F32)?;
    w.og = al(t * qd * F32)?;
    w.ogb = al(t * qd * BF)?;
    w.proj = al(td)?;
    w.attn = al(td)?;
    w.xm = al(td)?;
    w.fm = al(td)?;
    w.fc = al(td)?;
    w.fnm = al(td)?;
    w.lg = al(t * ne * F32)?;
    w.wts = al(t * k * F32)?;
    w.perm = al(t * k * 4)?;
    w.inv = al(t * k * 4)?;
    w.offs = al((ne + 2) * 4)?;
    w.tiles = al(((t * k).div_ceil(64) + ne) * 8)?;
    w.xe = al((t * k * d * BF).max(t * k * f * F32))?;
    w.gu = al(t * k * 2 * f * F32)?;
    w.h = al(t * k * f * BF)?;
    w.yp = al(t * k * d * F32)?;
    w.y = al(td)?;
    w.lu = al(4 * t * rank * F32)?;
    w.lub = al(t * rank * BF)?;
    w.lab = al(rank * qd.max(d) * BF)?;
    w.lbb = al(rank * qd.max(d) * BF)?;
    w.bfx = al(t * qd.max(2 * d).max(h * cfg.n_rel) * BF)?;
    w.g1 = al(td)?;
    w.g2 = al(td)?;
    w.g3 = al(td)?;
    w.gan = al(3 * td)?;
    w.gac = al(3 * td)?;
    w.gmsg = al(4 * td)?;
    w.gq = al(t * qd * F32)?;
    w.gr = al(t * h * cfg.n_rel * F32)?;
    w.ggt = al(t * qd * F32)?;
    w.gsink = al(t * 128 * F32)?;
    w.gkc = al(t * hkv * dh * F32)?;
    w.gvc = al(t * hkv * dh * F32)?;
    w.gk2 = al(t * hkv * dh * F32)?;
    w.gv2 = al(t * hkv * dh * F32)?;
    w.go = al(t * qd * F32)?;
    w.gog = al(t * qd * F32)?;
    w.gyp = al(t * k * d.max(2 * f) * BF)?;
    w.gw = al(t * k * F32)?;
    w.gl = al(t * ne * F32)?;
    w.gh = w.xe; // xe is only read in the forward pass
    w.ggu = w.gyp; // gyp is consumed before tr_situ_b writes ggu
    w.gxp = w.yp; // yp is only written by the first forward pass, not the recompute
    w.gr2 = al(t * h * cfg.n_rel * F32)?;
    w.ga = al(3 * td)?;
    w.gob = al(t * qd * BF)?;
    w.cgzf = al(td)?;
    w.cgzg = al(td)?;
    w.cgg = al(t * cfg.gate_rank * F32)?;
    w.cgcat = al(t * 2 * d * F32)?;
    w.lgu = al(t * rank * F32)?;
    w.lgub = al(t * rank * BF)?;
    w.hout = al(td)?;
    w.houtb = al(t * d * BF)?;
    w.hmix = al(td)?;
    w.hz = al(t * VC * F32)?;
    w.hgz = al(t * VC * BF)?;
    w.mx = al(t * F32)?;
    w.se = al(t * F32)?;
    w.zt = al(t * F32)?;
    let wsc_n = (2 * f * d).max((2 * qd + h * cfg.n_rel) * d);
    let wsc = al(wsc_n * BF)?;
    Ok((Lay { xs, gxs, tokens, tgt, wt, tau, routes, w, wsc, wsc_n }, total))
}

/// Gradient tape slots: a tensor's gradient lives from the first visit (in backward order) that adds to it until the
/// backward of the visit that produced it. Returns the slot per tensor, the tensors to zero before the head's
/// backward and before each visit's backward, and the number of slots.
fn grad_slots(visits: &[Visit], final_blocks: &[usize], final_x: usize, n_tape: usize) -> (Vec<usize>, Vec<usize>, Vec<Vec<usize>>, usize) {
    let mut slot = vec![usize::MAX; n_tape];
    let (mut free, mut n) = (Vec::new(), 0usize);
    let mut live = |id: usize, slot: &mut Vec<usize>, free: &mut Vec<usize>, list: &mut Vec<usize>| {
        if slot[id] == usize::MAX {
            slot[id] = free.pop().unwrap_or_else(|| {
                n += 1;
                n - 1
            });
            list.push(id);
        }
    };
    let mut head = Vec::new();
    for &id in final_blocks.iter().chain([&final_x]) {
        live(id, &mut slot, &mut free, &mut head);
    }
    let mut at = vec![Vec::new(); visits.len()];
    for (vi, v) in visits.iter().enumerate().rev() {
        let mut list = Vec::new();
        let mut ids = vec![v.output, v.input];
        ids.extend(&v.blocks);
        if let Some((bank, bout)) = &v.msg {
            ids.extend(bank);
            ids.push(*bout);
        }
        for id in ids {
            live(id, &mut slot, &mut free, &mut list);
        }
        at[vi] = list;
        free.push(slot[v.output]);
    }
    (slot, head, at, n)
}

struct LayerMats {
    q: Mat,
    r: Mat,
    gate: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    sink: Mat,
    kdyn: Mat,
    vdyn: Mat,
}

