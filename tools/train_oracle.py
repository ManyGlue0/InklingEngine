"""Inkling 2 Mini in PyTorch (float32), for checking training gradients.

An independent implementation of docs/MODEL.md (ported from llama.cpp's inkling2.cpp / inkling2-loop.cpp) over a
whole sequence at once, with weights dequantized from the GGUF on the GPU (Q8_0, NVFP4, BF16, F32: the formats of
Unsloth's UD-Q4_K_XL), and optional LoRA adapters on the attention projections. Autograd gives the reference
gradients for the engine's backward pass. Expert weights are dequantized again in the backward pass instead of
being kept, so a forward and backward over ~512 tokens fits in a 24 GB card.

    python tools/train_oracle.py MODEL.gguf --check reference/dumps/long_q4kxl [--tokens 256]
        compares the logits with llama.cpp's (KL, top-1)
    python tools/train_oracle.py MODEL.gguf --grad [--tokens 64] [--rank 8]
        random LoRA on every attention projection: loss, gradient norms, and a finite-difference check
"""

import argparse
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F_

DEV = "cuda"


# ---- dequantization (raw GGUF bytes -> float32 on the GPU) ----

def _ue4m3_table():
    t = np.zeros(256, np.float32)
    for x in range(256):
        if x in (0, 0x7F):
            continue
        e, m = (x >> 3) & 15, x & 7
        t[x] = m * 2.0 ** -9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    return t


UE4M3 = None
E2M1 = None


def deq(raw: torch.Tensor, ty: str, cols: int) -> torch.Tensor:
    """raw: uint8 [..., bytes] on the GPU -> float32 [..., cols]."""
    global UE4M3, E2M1
    lead = raw.shape[:-1]
    if ty == "F32":
        return raw.contiguous().view(torch.float32).reshape(*lead, cols)
    if ty == "BF16":
        return raw.contiguous().view(torch.bfloat16).float().reshape(*lead, cols)
    if ty == "Q8_0":
        b = raw.reshape(*lead, cols // 32, 34)
        d = b[..., :2].contiguous().view(torch.float16).float()
        q = b[..., 2:].contiguous().view(torch.int8).float()
        return (d * q).reshape(*lead, cols)
    if ty == "NVFP4":
        if UE4M3 is None:
            UE4M3 = torch.tensor(_ue4m3_table(), device=DEV)
            E2M1 = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.float32, device=DEV)
        b = raw.reshape(*lead, cols // 64, 36)
        d = UE4M3[b[..., :4].long()]  # [..., nb, 4]
        qs = b[..., 4:].reshape(*lead, cols // 64, 4, 8).long()
        n = torch.cat([qs & 15, qs >> 4], dim=-1)  # [..., nb, 4, 16]: low nibbles are elements 0..7, high 8..15
        return (E2M1[n] * d.unsqueeze(-1) * 0.5).reshape(*lead, cols)
    raise ValueError(f"unsupported tensor type {ty} (the oracle reads Q8_0, NVFP4, BF16 and F32 files)")


class Model:
    def __init__(self, path):
        from gguf import GGUFReader

        self.r = GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}
        f = self.r.fields

        def kv(k):
            fld = f[k]
            v = fld.parts[fld.data[0]].tolist()
            return v[0] if isinstance(v, list) and len(v) == 1 else v

        a = "inkling2_loop"
        if f"{a}.block_count" not in f:
            raise SystemExit("the oracle reads the inkling2_loop layout (Unsloth's current GGUFs)")
        self.n_phys = kv(f"{a}.block_count")
        self.core = (kv(f"{a}.loop.start"), kv(f"{a}.loop.end"))
        self.passes = kv(f"{a}.loop.count")
        self.D = kv(f"{a}.embedding_length")
        self.H = kv(f"{a}.attention.head_count")
        self.Hkv = kv(f"{a}.attention.head_count_kv")
        self.dh = kv(f"{a}.attention.key_length")
        self.F = kv(f"{a}.expert_feed_forward_length")
        self.k = kv(f"{a}.expert_used_count")
        self.E = kv(f"{a}.expert_count")
        self.block = kv(f"{a}.attn_res.block_size")
        self.swa = kv(f"{a}.attention.sliding_window")
        pat = f[f"{a}.attention.sliding_window_pattern"]
        self.is_swa = [bool(pat.parts[i][0]) for i in pat.data]
        self.extent = kv(f"{a}.attention.relative_extent")
        self.qk_clip = kv(f"{a}.attention.qk_clip")
        self.rel_clip = kv(f"{a}.attention.relative_clip")
        self.tau_floor = kv(f"{a}.attention.log_scale_floor")
        self.tau_alpha = kv(f"{a}.attention.log_scale_alpha")
        self.cap = kv(f"{a}.final_logit_softcapping")
        self.ew_scale = kv(f"{a}.expert_weights_scale")
        self.beta = kv(f"{a}.activation.situ_beta")
        self.lbeta = kv(f"{a}.activation.situ_linear_beta")
        self.vocab = kv(f"{a}.vocab_size_unpadded")
        self.cache = {}
        self.exp_cache = {}
        # expert choices per visit, recorded on the first forward of a sequence and replayed afterwards (the
        # checkpoint recompute and finite-difference probes must route exactly like the forward did); clear per batch
        self.routes = {}

    def has(self, name):
        return name in self.t

    def w(self, name):
        """A dense tensor as float32 on the GPU, rows = output features (cached)."""
        if name not in self.cache:
            t = self.t[name]
            cols = int(t.shape[0])
            raw = torch.from_numpy(np.ascontiguousarray(t.data).view(np.uint8)).to(DEV)
            self.cache[name] = deq(raw, t.tensor_type.name, cols)
        return self.cache[name]

    def rows(self, name, idx):
        """Selected rows of a big matrix (the embedding)."""
        t = self.t[name]
        raw = torch.from_numpy(np.ascontiguousarray(t.data[np.asarray(idx)]).view(np.uint8)).to(DEV)
        return deq(raw, t.tensor_type.name, int(t.shape[0]))

    def experts_raw(self, il):
        """The layer's raw expert tensors on the GPU (the two most recent layers are kept)."""
        if il not in self.exp_cache:
            if len(self.exp_cache) >= 2:
                self.exp_cache.pop(next(iter(self.exp_cache)))
            out = {}
            for part in ("gate_up", "down"):
                t = self.t[f"blk.{il}.ffn_{part}_exps.weight"]
                raw = torch.from_numpy(np.ascontiguousarray(t.data).view(np.uint8)).to(DEV)
                sc = f"blk.{il}.ffn_{part}_exps.scale"
                scale = self.w(sc) if self.has(sc) else None
                out[part] = (raw, t.tensor_type.name, int(t.shape[0]), scale)
            self.exp_cache[il] = out
        return self.exp_cache[il]

    def expert(self, il, e):
        ex = self.experts_raw(il)
        gu, ty, cols, s_gu = ex["gate_up"]
        dn, ty2, cols2, s_dn = ex["down"]
        W_gu = deq(gu[e], ty, cols)
        W_dn = deq(dn[e], ty2, cols2)
        if s_gu is not None:
            W_gu = W_gu * s_gu[e]
        if s_dn is not None:
            W_dn = W_dn * s_dn[e]
        return W_gu, W_dn


# ---- primitives ----

def rms(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def clip(x, s, theta):
    if s is not None:
        x = x * s
    n = x.norm(dim=-1, keepdim=True) + 1e-6
    return x * torch.clamp(theta / n, 0.0, 1.0)


def mix(blocks, c, q):
    """Depth attention: blocks and c are [T, D]; q is [nq, D]; returns [T, nq, D]."""
    S = rms(torch.stack(blocks + [c], dim=1))  # [T, nS, D]
    p = torch.softmax(torch.einsum("tsd,qd->tqs", S, q) / math.sqrt(S.shape[-1]), dim=-1)
    return torch.einsum("tqs,tsd->tqd", p, S)


def conv(x, w, dyn=None, hkv=None):
    """Causal short conv from a zero state: x [T, ch], w [ch, C], dyn [T, hkv*C]."""
    T, ch = x.shape
    C = w.shape[1]
    xf = torch.cat([x.new_zeros(C - 1, ch), x], 0)
    y = sum(xf[j:j + T] * w[:, j] for j in range(C))
    if dyn is not None:
        taps = dyn.reshape(T, hkv, C)
        for lag in range(C):
            win = xf[C - 1 - lag:C - 1 - lag + T].reshape(T, hkv, ch // hkv)
            y = y + (win * taps[:, :, lag:lag + 1]).reshape(T, ch)
    m = 2 if dyn is not None else 1
    return (x + y) / math.sqrt(m * C + 1)


class ExpertMix(torch.autograd.Function):
    """y = sum_k w[t,k] * expert_{sel[t,k]}(f[t]); expert weights are dequantized again in backward."""

    @staticmethod
    def forward(ctx, f, w, sel, model, il):
        ctx.model, ctx.il = model, il
        ctx.save_for_backward(f, w, sel)
        y = torch.zeros_like(f)
        with torch.no_grad():
            for e in torch.unique(sel).tolist():
                t, kk = (sel == e).nonzero(as_tuple=True)
                y.index_add_(0, t, w[t, kk, None] * ExpertMix.ffn(model, il, e, f[t]))
        return y

    @staticmethod
    def ffn(model, il, e, x):
        W_gu, W_dn = model.expert(il, e)
        gu = x @ W_gu.T
        g, u = gu[:, :model.F], gu[:, model.F:]
        h = model.beta * torch.tanh(g / model.beta) * torch.sigmoid(g) * model.lbeta * torch.tanh(u / model.lbeta)
        return h @ W_dn.T

    @staticmethod
    def backward(ctx, gy):
        f, w, sel = ctx.saved_tensors
        gf = torch.zeros_like(f)
        gw = torch.zeros_like(w)
        for e in torch.unique(sel).tolist():
            t, kk = (sel == e).nonzero(as_tuple=True)
            with torch.enable_grad():
                x = f[t].detach().requires_grad_(True)
                y = ExpertMix.ffn(ctx.model, ctx.il, e, x)
                gwt = (gy[t] * y).sum(-1)
                (gx,) = torch.autograd.grad(y, x, gy[t] * w[t, kk, None])
            gf.index_add_(0, t, gx)
            gw[t, kk] = gwt.detach()
        return gf, gw, None, None, None


def moe(m, il, f, slot):
    logits = f @ m.w(f"blk.{il}.ffn_gate_inp.weight").T
    p = torch.sigmoid(logits)
    b = m.w(f"blk.{il}.exp_probs_b.bias")
    if slot in m.routes:
        sel = m.routes[slot]
    else:
        with torch.no_grad():  # not differentiated (and saves nothing, like the replay)
            sel = m.routes[slot] = torch.topk(p + b, m.k, dim=-1).indices
    ps = p.gather(1, sel)
    w = ps / torch.clamp(ps.sum(-1, keepdim=True), min=1e-20) * m.ew_scale
    return ExpertMix.apply(f, w, sel, m, il)


def lin(m, x, il, name, lora, key=None):
    y = x @ m.w(f"blk.{il}.{name}.weight").T
    if lora is not None and key is not None and (il, key) in lora:
        A, B, s = lora[(il, key)]
        y = y + s * ((x @ A.T) @ B.T)
    return y


def control(m, il, c, msg, which):
    g = torch.cat([rms(c), rms(msg)], -1) @ m.w(f"blk.{il}.loop_{which}_ctrl_down.weight").T
    forget = torch.tanh(g @ m.w(f"blk.{il}.loop_{which}_ctrl_forget.weight").T)
    gain = torch.tanh(g @ m.w(f"blk.{il}.loop_{which}_ctrl_gain.weight").T)
    return c - forget * c + gain * msg


def layer(m, il, ip, x, blocks, msgs, lora, pos, dump, slot):
    T, D = x.shape
    swa = m.is_swa[il]
    inpSA = x
    if il > 0:
        q = m.w(f"blk.{il}.attn_res_query.weight").reshape(-1, D)
        mixed = mix(blocks, x, q)
        a = [mixed[:, 0 if swa else j] for j in range(3)]
    else:
        a = [x, x, x]
    if msgs is not None:
        a = [control(m, il, a[j], msgs[:, j], ("q", "k", "v")[j]) for j in range(3)]
    if swa and msgs is not None:
        a = [rms(aj) * m.w(f"blk.{il}.attn_norm.weight") for aj in a]
    elif swa:
        a0 = rms(a[0]) * m.w(f"blk.{il}.attn_norm.weight")
        a = [a0, a0, a0]
    else:
        a = [rms(a[j]) * m.w(f"blk.{il}.attn_{n}_inp_norm.weight") for j, n in enumerate("qkv")]

    H, Hkv, dh = m.H, m.Hkv, m.dh
    q = lin(m, a[0], il, "attn_q", lora, "q")
    kin = lin(m, a[1], il, "attn_k", lora, "k")
    vin = lin(m, a[2], il, "attn_v", lora, "v")
    k = conv(kin, m.w(f"blk.{il}.attn_k_conv.weight"), None if swa else a[1] @ m.w(f"blk.{il}.attn_k_conv_proj.weight").T, Hkv)
    v = conv(vin, m.w(f"blk.{il}.attn_v_conv.weight"), None if swa else a[2] @ m.w(f"blk.{il}.attn_v_conv_proj.weight").T, Hkv)
    r = a[0] @ m.w(f"blk.{il}.attn_rel.weight").T

    q = clip(q.reshape(T, H, dh), m.w(f"blk.{il}.attn_q_clip.weight"), m.qk_clip)
    k = clip(k.reshape(T, Hkv, dh), None, m.qk_clip)
    v = rms(v.reshape(T, Hkv, dh))
    r = clip(r.reshape(T, H, -1), m.w(f"blk.{il}.attn_rel_clip.weight"), m.rel_clip)
    if not swa:
        tau = 1 + m.tau_alpha * torch.log(torch.clamp((pos + 1).float() / m.tau_floor, min=1.0))
        q = q * tau[:, None, None]
        r = r * tau[:, None, None]
    if dump is not None:
        dump[f"Qcur-{slot}"], dump[f"Kcur-{slot}"], dump[f"Vcur-{slot}"], dump[f"Rcur-{slot}"] = q, k, v, r
    sink = a[0] @ m.w(f"blk.{il}.attn_sink_proj.weight").T  # [T, H]

    # relative bias by distance d = i - j (0 beyond the table), causal and sliding-window mask
    table = torch.einsum("thr,dr->thd", r, m.w(f"blk.{il}.attn_rel_bias.weight"))  # [T, H, extent]
    d = pos[:, None] - pos[None, :]  # [T, T]
    ok = d >= 0
    if swa:
        ok = ok & (d < m.swa)
    dc = d.clamp(0, table.shape[-1] - 1)
    bias = torch.gather(table, 2, dc[:, None, :].expand(T, H, T))  # [T(i), H, T(j)]
    bias = torch.where((d < table.shape[-1])[:, None, :], bias, torch.zeros_like(bias))
    kx = k.repeat_interleave(H // Hkv, dim=1)  # head h uses kv head h // 3
    vx = v.repeat_interleave(H // Hkv, dim=1)
    logit = torch.einsum("ihd,jhd->ihj", q, kx) / math.sqrt(dh) + bias
    logit = logit.masked_fill(~ok[:, None, :], float("-inf"))
    full = torch.cat([logit, sink[:, :, None]], dim=-1)  # the sink: an extra logit with a zero value
    p = torch.softmax(full, dim=-1)[..., :-1]
    o = torch.einsum("ihj,jhd->ihd", p, vx).reshape(T, H * dh)
    o = o * torch.sigmoid(a[0] @ m.w(f"blk.{il}.attn_gate.weight").T)
    attn = conv(lin(m, o, il, "attn_output", lora, "o"), m.w(f"blk.{il}.attn_post_conv.weight"))
    if dump is not None:
        dump[f"attn_out-{slot}"] = attn

    if ip % m.block == 0:
        blocks.append(inpSA)
        x = attn
    else:
        x = inpSA + attn
    ffn_inp = x
    f = mix(blocks, x, m.w(f"blk.{il}.ffn_res_query.weight").reshape(1, D))[:, 0]
    if msgs is not None:
        f = control(m, il, f, msgs[:, 3], "ffn")
    f = rms(f) * m.w(f"blk.{il}.ffn_norm.weight")
    y = moe(m, il, f, slot)
    out = ffn_inp + conv(y, m.w(f"blk.{il}.ffn_post_conv.weight"))
    if dump is not None:
        dump[f"ffn_inp-{slot}"], dump[f"ffn_moe_out-{slot}"], dump[f"l_out-{slot}"] = ffn_inp, y, out
    return out


def forward(m, tokens, lora=None, dump=None, checkpoint=True):
    """Logits [T, vocab] for a token sequence starting at position 0."""
    T = len(tokens)
    if any(r.shape[0] != T for r in m.routes.values()):
        m.routes.clear()
    pos = torch.arange(T, device=DEV)
    x = rms(m.rows("token_embd.weight", tokens)) * m.w("token_embd_norm.weight")
    start, end = m.core
    n_core = end - start

    def run(il, ip, x, blocks, msgs, slot):
        if checkpoint and torch.is_grad_enabled():
            # recompute each visit in backward: only the visit inputs stay in memory
            def fn(x, msgs, *bl):
                return layer(m, il, ip, x, list(bl), msgs, lora, pos, None, slot)

            out = torch.utils.checkpoint.checkpoint(fn, x, msgs, *blocks, use_reentrant=False)
            if ip % m.block == 0:
                blocks.append(x)  # the pushed block is the visit input (inpSA)
            return out
        return layer(m, il, ip, x, blocks, msgs, lora, pos, dump, slot)

    blocks = []
    for il in range(start):
        x = run(il, il, x, blocks, None, il)
    prelude, prelude_blocks = x, list(blocks)
    for p in range(m.passes):
        if p > 0:
            bank = blocks[len(prelude_blocks) + 1:]
            bank_out = x
            x, blocks = prelude, list(prelude_blocks)
        for ip in range(start, end):
            slot = ip if p == 0 else m.n_phys + (p - 1) * n_core + (ip - start)
            msgs = None
            if p > 0:
                msgs = mix(bank, bank_out, m.w(f"blk.{ip}.loop_msg_query.weight").reshape(4, -1))
            x = run(ip, ip, x, blocks, msgs, slot)
    for il in range(end, m.n_phys):
        x = run(il, il, x, blocks, None, il)
    out = rms(mix(blocks, x, m.w("output_res_query.weight").reshape(1, -1))[:, 0]) * m.w("output_norm.weight")
    if dump is not None:
        dump["result_norm"] = out
    W = m.w("output.weight")[: m.vocab]
    return m.cap * torch.tanh((out @ W.T) / m.cap)


# ---- checks ----

def kl_top1(logits, ref):
    lp = torch.log_softmax(ref.double(), -1)
    lq = torch.log_softmax(logits.double(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top = (logits.argmax(-1) == ref.argmax(-1)).float()
    return kl, top


def check(m, dump_dir, n_tok):
    tokens = np.load(f"{dump_dir}/tokens.npy").astype(np.int64)[:n_tok]
    ref = torch.from_numpy(np.load(f"{dump_dir}/logits.npy")[: len(tokens)]).to(DEV)
    t0 = time.time()
    m.routes.clear()
    with torch.no_grad():
        inter = {}
        logits = forward(m, tokens.tolist(), dump=inter, checkpoint=False)
    kl, top = kl_top1(logits, ref)
    print(f"{len(tokens)} tokens in {time.time() - t0:.1f} s: KL mean {kl.mean():.5f} max {kl.max():.4f}, top-1 {top.mean() * 100:.1f}%")
    return inter


def grad(m, n_tok, rank, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokens = rng.integers(1000, 150000, n_tok).tolist()
    D, H, dh, Hkv = m.D, m.H, m.dh, m.Hkv
    shapes = {"q": (H * dh, D), "k": (Hkv * dh, D), "v": (Hkv * dh, D), "o": (D, H * dh)}
    lora = {}
    for il in range(m.n_phys):
        for key, (out_f, in_f) in shapes.items():
            A = (torch.randn(rank, in_f, device=DEV) / math.sqrt(in_f)).requires_grad_(True)
            B = (torch.randn(out_f, rank, device=DEV) * 0.01).requires_grad_(True)  # nonzero, so A gets gradient
            lora[(il, key)] = (A, B, 2.0)
    params = [t for (A, B, _) in lora.values() for t in (A, B)]
    tgt = torch.tensor(tokens[1:] + [tokens[0]], device=DEV)

    def loss_fn():
        logits = forward(m, tokens, lora=lora)
        return F_.cross_entropy(logits[:-1], tgt[:-1])

    t0 = time.time()
    loss = loss_fn()
    loss.backward()
    print(f"loss {loss.item():.5f}; forward + backward {time.time() - t0:.1f} s; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    for il in (0, 5, 6, 17, 23):
        s = "  ".join(f"{k}: |dA| {lora[(il, k)][0].grad.norm():.3e} |dB| {lora[(il, k)][1].grad.norm():.3e}" for k in "qkvo")
        print(f"  layer {il:2}  {s}")
    # finite differences along a random direction (float32: expect agreement to ~1e-2)
    g = [p.grad.clone() for p in params]
    dirs = [torch.randn_like(p) for p in params]
    dd = sum((gi * di).sum() for gi, di in zip(g, dirs)).item()
    for eps in (1e-2, 3e-3, 1e-3):
        with torch.no_grad():
            for p, di in zip(params, dirs):
                p += eps * di
            lp = loss_fn().item()
            for p, di in zip(params, dirs):
                p -= 2 * eps * di
            lm = loss_fn().item()
            for p, di in zip(params, dirs):
                p += eps * di
        fd = (lp - lm) / (2 * eps)
        print(f"  directional derivative: autograd {dd:.6f}  finite difference (eps {eps}) {fd:.6f}  ratio {fd / dd:.4f}")


def compare(m, d, own_routes=False):
    """LoRA gradients of `inkling traintest MODEL DUMP N DIR` against autograd (same adapter, tokens, expert choices)."""
    meta = json.load(open(f"{d}/meta.json"))
    rank, scale = meta["rank"], meta["scale"]
    tokens = np.fromfile(f"{d}/tokens.bin", dtype=np.int32).tolist()
    T = len(tokens)
    p = torch.from_numpy(np.fromfile(f"{d}/lora.bin", dtype=np.float32)).to(DEV)
    g_eng = torch.from_numpy(np.fromfile(f"{d}/grad.bin", dtype=np.float32)).to(DEV)
    D, H, dh, Hkv = m.D, m.H, m.dh, m.Hkv
    dims = {"q": (D, H * dh), "k": (D, Hkv * dh), "v": (D, Hkv * dh), "o": (H * dh, D)}  # (in, out)
    lora, spans, off = {}, {}, 0
    for il in range(m.n_phys):
        for key, (i, o) in dims.items():
            A = p[off : off + rank * i].view(rank, i).clone().requires_grad_(True)
            spans[(il, key, "A")] = (off, rank * i)
            off += rank * i
            B = p[off : off + o * rank].view(o, rank).clone().requires_grad_(True)
            spans[(il, key, "B")] = (off, o * rank)
            off += o * rank
            lora[(il, key)] = (A, B, scale)
    assert off == p.numel()
    m.routes.clear()
    if not own_routes:
        r = torch.from_numpy(np.fromfile(f"{d}/routes.bin", dtype=np.int32).astype(np.int64)).to(DEV).view(-1, T, m.k)
        for slot in range(r.shape[0]):
            m.routes[slot] = r[slot]
    tgt = torch.tensor(tokens[1:], device=DEV)
    t0 = time.time()
    loss = F_.cross_entropy(forward(m, tokens, lora=lora)[:-1], tgt)
    loss.backward()
    print(f"loss: oracle {loss.item():.5f}  engine {meta['loss']:.5f}  ({time.time() - t0:.1f} s)")
    worst = 1.0
    for il in range(m.n_phys):
        cells = []
        for key in "qkvo":
            for which, t in zip("AB", lora[(il, key)][:2]):
                o_, n_ = spans[(il, key, which)]
                a, b = t.grad.flatten(), g_eng[o_ : o_ + n_]
                cos = (a @ b / (a.norm() * b.norm() + 1e-30)).item()
                ratio = (b.norm() / (a.norm() + 1e-30)).item()
                worst = min(worst, cos)
                cells.append(f"{key}{which} {cos:.4f}/{ratio:.3f}")
        print(f"  layer {il:2}  " + "  ".join(cells))
    print(f"worst cosine {worst:.4f}  (cells: cosine / engine-to-oracle norm ratio)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--check", metavar="DUMP_DIR")
    ap.add_argument("--grad", action="store_true")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--compare", metavar="GRAD_DIR")
    ap.add_argument("--own-routes", action="store_true")
    a = ap.parse_args()
    m = Model(a.model)
    if a.check:
        check(m, a.check, a.tokens)
    if a.grad:
        grad(m, a.tokens, a.rank)
    if a.compare:
        compare(m, a.compare, a.own_routes)


if __name__ == "__main__":
    sys.exit(main())
