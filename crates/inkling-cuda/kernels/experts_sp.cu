// Tuned decode expert kernels for the low-bit formats in the split layout (codecs.cuh): gate_up for IQ2_XXS,
// IQ2_XS, IQ2_S, IQ1_S, IQ1_M, IQ3_XXS, IQ3_S and IQ4_XS, down for Q2_0. Same interface and the same results as ink_moe_gate_up_gen /
// ink_moe_down_gen: identical integer sums, the shared float tail g32_fin and the same accumulation order per lane.
//
// The generic kernels spend ~150 instructions per 32 weights and gather the codebooks from global memory (L1
// traffic 17x the DRAM bytes). Here the codebooks sit in shared memory as byte-permute selectors (codec_sel.cuh):
// one 32-bit gather per 8 values plus one for the signs, and two PRMTs build the 8 signed int8 values. Weight data
// comes in aligned 4/8-byte loads (split layout), activations are staged so the 16-byte loads hit every bank once.
#include "codecs.cuh"

namespace sp {
using namespace ex7;

// PRMT source bytes: IQ2 values {8, 25, 43} and their negations (selector nibble = code | sign << 2); IQ1_S {-1, 0, 1};
// IQ1_M 8 (grid + delta) for grid {-1, 0, 1}: delta +1/8 {-7, 1, 9}, delta -1/8 {-9, -1, 7} (nibble bit 2 = negative delta)
constexpr uint32_t IQ2_POS = 0x002B1908u, IQ2_NEG = 0x00D5E7F8u, IQ1_V = 0x000100FFu, IQ1M_P = 0x000901F9u, IQ1M_N = 0x0007FFF7u;

// IQ4_NL / IQ4_XS (MX: MXFP4): the 8 nibbles of v through kvalues_iq4nl (kvalues_fp4), held in four constant words;
// low nibbles (values b) -> lo, high nibbles (16 + b) -> hi
template <bool MX = false>
__device__ __forceinline__ void nl8(uint32_t v, int& lo, int& hi) {
    constexpr uint32_t T0 = MX ? 0x03020100u : 0xbfad9881u, T1 = MX ? 0x0c080604u : 0xf6eaddcfu;
    constexpr uint32_t T2 = MX ? 0xfdfeff00u : 0x26190d01u, T3 = MX ? 0xf4f8fafcu : 0x71594535u;
    const uint32_t s = v & 0x77777777u, hs = 0x32103210u | ((v & 0x88888888u) >> 1);
    const uint32_t a0 = __byte_perm(__byte_perm(T0, T1, s), __byte_perm(T2, T3, s), hs);
    const uint32_t a1 = __byte_perm(__byte_perm(T0, T1, s >> 16), __byte_perm(T2, T3, s >> 16), hs >> 16);
    lo = (int)__byte_perm(a0, a1, 0x6420);
    hi = (int)__byte_perm(a0, a1, 0x7531);
}


template <int FM>
struct Fmt;
template <>
struct Fmt<cdc::SPLIT + cdc::IQ2_XXS> {
    static constexpr int NG = 256, NS = 128;
    static __device__ const uint32_t* grid() { return cdc::iq2xxs_sel; }
    static __device__ const uint32_t* signs() { return cdc::ksign_sel; }
};
template <>
struct Fmt<cdc::SPLIT + cdc::IQ2_XS> {
    static constexpr int NG = 512, NS = 128;
    static __device__ const uint32_t* grid() { return cdc::iq2xs_sel; }
    static __device__ const uint32_t* signs() { return cdc::ksign_sel; }
};
template <>
struct Fmt<cdc::SPLIT + cdc::IQ2_S> {
    static constexpr int NG = 1024, NS = 256;
    static __device__ const uint32_t* grid() { return cdc::iq2s_sel; }
    static __device__ const uint32_t* signs() { return cdc::sign8_sel; }
};
template <>
struct Fmt<cdc::SPLIT + cdc::IQ3_XXS> {
    // the grid itself (magnitudes 4..62); signs computed (signw): a mask table measured 8% slower (gathers in the chain)
    static constexpr int NG = 256, NS = 0;
    static __device__ const uint32_t* grid() { return cdc::iq3xxs_grid; }
    static __device__ const uint32_t* signs() { return nullptr; }
};
template <>
struct Fmt<cdc::SPLIT + cdc::IQ3_S> {
    static constexpr int NG = 512, NS = 0;  // grid magnitudes; explicit sign bytes (signw)
    static __device__ const uint32_t* grid() { return cdc::iq3s_grid; }
    static __device__ const uint32_t* signs() { return nullptr; }
};
template <>
struct Fmt<cdc::SPLIT + cdc::IQ4_XS> {
    static constexpr int NG = 0, NS = 0;  // the 16-entry table sits in constant words (nl8)
    static __device__ const uint32_t* grid() { return nullptr; }
    static __device__ const uint32_t* signs() { return nullptr; }
};
template <>
struct Fmt<cdc::SPLIT + cdc::IQ1_M> {
    static constexpr int NG = 2048, NS = 0;
    static __device__ const uint32_t* grid() { return cdc::iq1s_sel; }
    static __device__ const uint32_t* signs() { return nullptr; }
};
template <>
struct Fmt<cdc::SPLIT + cdc::IQ1_S> {
    static constexpr int NG = 2048, NS = 0;
    static __device__ const uint32_t* grid() { return cdc::iq1s_sel; }
    static __device__ const uint32_t* signs() { return nullptr; }
};

// 8 values from a grid selector (with signs ORed in): w0 = values 0-3, w1 = values 4-7
template <int FM>
__device__ __forceinline__ void sel8(uint32_t s, int& w0, int& w1) {
    if constexpr (FM == cdc::SPLIT + cdc::IQ1_S) {
        w0 = (int)__byte_perm(IQ1_V, 0u, s);
        w1 = (int)__byte_perm(IQ1_V, 0u, s >> 16);
    } else {
        w0 = (int)__byte_perm(IQ2_POS, IQ2_NEG, s);
        w1 = (int)__byte_perm(IQ2_POS, IQ2_NEG, s >> 16);
    }
}

// Raw bytes of group (block i, j) of a split row, three words for every format (loaded ahead of the decode):
//   IQ2_XXS: a, b = the group's 8 bytes, c = d; IQ2_XS: a, b = 4 x u16, c = d | scale byte << 16;
//   IQ2_S: a = 4 index bytes, b = 4 sign bytes, c = d | qh << 16 | scale byte << 24; IQ1_S: a = 4 index bytes, b = qh, c = d;
//   IQ3_XXS: a, b = the group's 8 index bytes, c = signs + scale, e = d;
//   IQ3_S: a, b = 8 index bytes, c = 4 sign bytes, e = d, f = qh byte, g = the group's 4-bit scale;
//   IQ4_XS: a, b, c, e = 16 nibble bytes, f = d, g = the group's 6-bit scale; IQ1_M: a = 4 index bytes, b = qh,
//   c, e = the block's 4 scale words, f = the group's two 3-bit scales (fields a format leaves unset fold away)
struct Raw {
    uint32_t a, b, c, e, f, g;
};
template <int FM>
__device__ __forceinline__ Raw load(cdc::RowP p, int i, int j) {
    constexpr bool D2 = cdc::split_sc(FM - cdc::SPLIT) == 2;  // sc plane = one f16 d per block
    const uint32_t d = D2 ? cdc::ld16(p.d + 2 * i) : 0u;
    if constexpr (FM == cdc::SPLIT + cdc::IQ2_XXS) {
        const uint2 a = cdc::ld64(p.q + 64 * i + 8 * j);
        return {a.x, a.y, d, 0u, 0u, 0u};
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ2_XS) {
        const uint8_t* b = p.q + 72 * i;
        const uint2 a = cdc::ld64(b + 8 * j);
        return {a.x, a.y, d | cdc::ld8(b + 64 + j) << 16, 0u, 0u, 0u};
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ2_S) {
        const uint8_t* b = p.q + 80 * i;
        return {cdc::ld32(b + 4 * j), cdc::ld32(b + 32 + 4 * j), d | cdc::ld8(b + 64 + j) << 16 | cdc::ld8(b + 72 + j) << 24, 0u, 0u, 0u};
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ3_XXS) {
        const uint8_t* b = p.q + 96 * i;
        const uint2 a = cdc::ld64(b + 8 * j);
        return {a.x, a.y, cdc::ld32(b + 64 + 4 * j), d, 0u, 0u};
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ3_S) {
        const uint8_t* b = p.q + 96 * i;
        const uint8_t* h = p.d + 16 * i;
        const uint2 a = cdc::ld64(b + 8 * j);
        return {a.x, a.y, cdc::ld32(b + 64 + 4 * j), cdc::ld16(h), cdc::ld8(h + 2 + j), (cdc::ld8(h + 10 + (j >> 1)) >> (4 * (j & 1))) & 15};
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ4_XS) {
        const uint4 v = *reinterpret_cast<const uint4*>(p.q + 128 * i + 16 * j);
        const uint2 h = cdc::ld64(p.d + 8 * i);
        const uint32_t ls = ((h.y >> (8 * (j >> 1) + 4 * (j & 1))) & 15) | (((h.x >> (16 + 2 * j)) & 3) << 4);
        return {v.x, v.y, v.z, v.w, h.x & 0xffff, ls};
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ1_M) {
        const uint8_t* b = p.q + 48 * i;
        const uint2 h = cdc::ld64(p.d + 8 * i);
        const uint32_t sw = (j < 4 ? h.x : h.y) >> (16 * ((j >> 1) & 1));
        return {cdc::ld32(b + 4 * j), cdc::ld16(b + 32 + 2 * j), h.x, h.y, (sw >> (6 * (j & 1))) & 63, 0u};
    } else {
        const uint8_t* b = p.q + 48 * i;
        return {cdc::ld32(b + 4 * j), cdc::ld16(b + 32 + 2 * j), d, 0u, 0u, 0u};
    }
}

// IQ3_XXS: the 8 value words of a group (index bytes a, b; 7-bit sign fields in c) from the grid table
__device__ __forceinline__ void iq3w(const Raw& r, const uint32_t* gt, int (&q)[8]) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t w = l < 2 ? r.a : r.b, sh = 16 * (l & 1);
        const uint32_t v0 = gt[(w >> sh) & 255], v1 = gt[(w >> (sh + 8)) & 255];
        const uint32_t s = cdc::ksign((r.c >> (7 * l)) & 127);
        q[2 * l] = cdc::signw(v0, s);
        q[2 * l + 1] = cdc::signw(v1, s >> 4);
    }
}

// IQ3_S / IQ4_XS / IQ1_M: the 8 value words of a group and its scales (s1 = s0 except IQ1_M)
template <int FM>
__device__ __forceinline__ void xw(const Raw& r, const uint32_t* gt, int (&q)[8], float& s0, float& s1) {
    if constexpr (FM == cdc::SPLIT + cdc::IQ3_S) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t w = l < 2 ? r.a : r.b, sh = 16 * (l & 1);
            const uint32_t i1 = ((w >> sh) & 255) | ((r.f << (8 - 2 * l)) & 256), i2 = ((w >> (sh + 8)) & 255) | ((r.f << (7 - 2 * l)) & 256);
            const uint32_t sg = r.c >> (8 * l);
            q[2 * l] = cdc::signw(gt[i1], sg);
            q[2 * l + 1] = cdc::signw(gt[i2], sg >> 4);
        }
        s0 = s1 = cdc::h2f(r.e) * (float)(1 + 2 * (int)r.g);
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ4_XS) {
        nl8(r.a, q[0], q[4]);
        nl8(r.b, q[1], q[5]);
        nl8(r.c, q[2], q[6]);
        nl8(r.e, q[3], q[7]);
        s0 = s1 = cdc::h2f(r.f) * (float)((int)r.g - 32);
    } else {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t h = r.b >> (4 * l);
            const uint32_t sel = gt[((r.a >> (8 * l)) & 255) | ((h & 7) << 8)] | ((h & 8) ? 0x44444444u : 0u);
            q[2 * l] = (int)__byte_perm(IQ1M_P, IQ1M_N, sel);
            q[2 * l + 1] = (int)__byte_perm(IQ1M_P, IQ1M_N, sel >> 16);
        }
        const uint32_t s0w = r.c & 0xffff, s1w = r.c >> 16, s2w = r.e & 0xffff, s3w = r.e >> 16;
        const float d = cdc::h2f((uint16_t)((s0w >> 12) | ((s1w >> 8) & 0x00f0) | ((s2w >> 4) & 0x0f00) | (s3w & 0xf000)));
        s0 = d * (float)(2 * (int)(r.f & 7) + 1) * 0.125f;
        s1 = d * (float)(2 * (int)((r.f >> 3) & 7) + 1) * 0.125f;
    }
}
template <int FM>
constexpr bool XW = FM == cdc::SPLIT + cdc::IQ3_S || FM == cdc::SPLIT + cdc::IQ4_XS || FM == cdc::SPLIT + cdc::IQ1_M;

// A group against the activation words X (values 0-15 in X[0..3], 16-31 in X[4..7]); returns the float
// contribution exactly as g32_dot(g32x(...)) would.
template <int FM>
__device__ __forceinline__ float dot(const Raw& r, const int (&X)[8], float xa, int xs0, int xs1, const uint32_t* gt, const uint32_t* st) {
    int lo = 0, hi = 0;
    auto acc4 = [&](int l, uint32_t s) {
        int w0, w1;
        sel8<FM>(s, w0, w1);
        if (l < 2) {
            lo = __dp4a(w0, X[2 * l], lo);
            lo = __dp4a(w1, X[2 * l + 1], lo);
        } else {
            hi = __dp4a(w0, X[2 * l], hi);
            hi = __dp4a(w1, X[2 * l + 1], hi);
        }
    };
    const float d = cdc::h2f((FM == cdc::SPLIT + cdc::IQ3_XXS ? r.e : r.c) & 0xffff);
    if constexpr (XW<FM>) {
        int q[8];
        float s0, s1;
        xw<FM>(r, gt, q, s0, s1);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            lo = __dp4a(q[w], X[w], lo);
            hi = __dp4a(q[w + 4], X[w + 4], hi);
        }
        return cdc::g32_fin(lo, hi, 0, 0, s0, s1, 0.0f, xa, xa);
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ3_XXS) {
        int q[8];
        iq3w(r, gt, q);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            lo = __dp4a(q[w], X[w], lo);
            hi = __dp4a(q[w + 4], X[w + 4], hi);
        }
        const float s = d * (0.5f + (float)(r.c >> 28)) * 0.5f;
        return cdc::g32_fin(lo, hi, 0, 0, s, s, 0.0f, xa, xa);
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ2_XXS) {
#pragma unroll
        for (int l = 0; l < 4; ++l) acc4(l, gt[(r.a >> (8 * l)) & 255] | st[(r.b >> (7 * l)) & 127]);
        const float s = d * (0.5f + (float)(r.b >> 28)) * 0.25f;
        return cdc::g32_fin(lo, hi, 0, 0, s, s, 0.0f, xa, xa);
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ2_XS) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t v = ((l < 2 ? r.a : r.b) >> (16 * (l & 1))) & 0xffff;
            acc4(l, gt[v & 511] | st[v >> 9]);
        }
        const uint32_t sc = r.c >> 16;
        const float s0 = d * (0.5f + (float)(sc & 15)) * 0.25f, s1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        return cdc::g32_fin(lo, hi, 0, 0, s0, s1, 0.0f, xa, xa);
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ2_S) {
        const uint32_t qh = (r.c >> 16) & 0xff, sc = r.c >> 24;
#pragma unroll
        for (int l = 0; l < 4; ++l) acc4(l, gt[((r.a >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)] | st[(r.b >> (8 * l)) & 255]);
        const float s0 = d * (0.5f + (float)(sc & 15)) * 0.25f, s1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        return cdc::g32_fin(lo, hi, 0, 0, s0, s1, 0.0f, xa, xa);
    } else {
        const uint32_t qh = r.b;
#pragma unroll
        for (int l = 0; l < 4; ++l) acc4(l, gt[((r.a >> (8 * l)) & 255) | (((qh >> (3 * l)) & 7) << 8)]);
        const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
        const float m = -dl * ((qh & 0x8000) ? -0.125f : 0.125f);
        return cdc::g32_fin(lo, hi, xs0, xs1, dl, dl, m, xa, xa);
    }
}

// A group decoded from its raw words into the G32 of the generic codec g32x (same values, scales, offset): the
// short-chain kernels decode once and apply it to several tokens with g32_dot.
template <int FM>
__device__ __forceinline__ cdc::G32 g32r(const Raw& r, const uint32_t* gt, const uint32_t* st) {
    cdc::G32 q;
    const float d = cdc::h2f((FM == cdc::SPLIT + cdc::IQ3_XXS ? r.e : r.c) & 0xffff);
    q.m = 0.0f;
    if constexpr (XW<FM>) {
        xw<FM>(r, gt, q.q, q.s0, q.s1);
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ3_XXS) {
        iq3w(r, gt, q.q);
        q.s0 = q.s1 = d * (0.5f + (float)(r.c >> 28)) * 0.5f;
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ2_XXS) {
#pragma unroll
        for (int l = 0; l < 4; ++l) sel8<FM>(gt[(r.a >> (8 * l)) & 255] | st[(r.b >> (7 * l)) & 127], q.q[2 * l], q.q[2 * l + 1]);
        q.s0 = q.s1 = d * (0.5f + (float)(r.b >> 28)) * 0.25f;
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ2_XS) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t v = ((l < 2 ? r.a : r.b) >> (16 * (l & 1))) & 0xffff;
            sel8<FM>(gt[v & 511] | st[v >> 9], q.q[2 * l], q.q[2 * l + 1]);
        }
        const uint32_t sc = r.c >> 16;
        q.s0 = d * (0.5f + (float)(sc & 15)) * 0.25f;
        q.s1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    } else if constexpr (FM == cdc::SPLIT + cdc::IQ2_S) {
        const uint32_t qh = (r.c >> 16) & 0xff, sc = r.c >> 24;
#pragma unroll
        for (int l = 0; l < 4; ++l)
            sel8<FM>(gt[((r.a >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)] | st[(r.b >> (8 * l)) & 255], q.q[2 * l], q.q[2 * l + 1]);
        q.s0 = d * (0.5f + (float)(sc & 15)) * 0.25f;
        q.s1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    } else {
        const uint32_t qh = r.b;
#pragma unroll
        for (int l = 0; l < 4; ++l) sel8<FM>(gt[((r.a >> (8 * l)) & 255) | (((qh >> (3 * l)) & 7) << 8)], q.q[2 * l], q.q[2 * l + 1]);
        const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
        q.s0 = q.s1 = dl;
        q.m = -dl * ((qh & 0x8000) ? -0.125f : 0.125f);
    }
    return q;
}

// selector tables into shared memory, 16-byte copies by the first 128 threads
template <int FM>
__device__ __forceinline__ void stage_tabs(uint32_t* gt, uint32_t* st) {
    using F_ = Fmt<FM>;
    if (threadIdx.x >= 128) return;
    const uint4* gsrc = reinterpret_cast<const uint4*>(F_::grid());
#pragma unroll
    for (int i = threadIdx.x; i < F_::NG / 4; i += 128) reinterpret_cast<uint4*>(gt)[i] = gsrc[i];
    if constexpr (F_::NS > 0) {
        const uint4* ssrc = reinterpret_cast<const uint4*>(F_::signs());
#pragma unroll
        for (int i = threadIdx.x; i < F_::NS / 4; i += 128) reinterpret_cast<uint4*>(st)[i] = ssrc[i];
    }
}

// grid (F/16, k), 128 threads; warp w, lane group g = lane/8: feature f = 16 blockIdx.x + 4w + g, both its rows
// (gate, up); lane l8 takes groups u = l8 + 8i of the 72 (as ink_moe_gate_up_gen, so the sums match it).
template <int FM>
__device__ __forceinline__ void gate_up_sp(const ExpW& w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                           const int* __restrict__ sel, int8_t* __restrict__ hq, float* __restrict__ hd, float beta,
                                           float lb) {
    using F_ = Fmt<FM>;
    constexpr bool IQ1 = FM == cdc::SPLIT + cdc::IQ1_S;
    __shared__ __align__(16) int8_t xs[D];  // the two 16-byte halves of group u swapped when bit 2 of u is set
    __shared__ float xds[D / 32];
    __shared__ int xsum[IQ1 ? D / 16 : 1];
    __shared__ __align__(16) uint32_t gt[F_::NG > 0 ? F_::NG : 4];
    __shared__ __align__(16) uint32_t st[F_::NS > 0 ? F_::NS : 4];
    __shared__ float hv[16];
    const int t = blockIdx.y, e = sel[t];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, l8 = lane & 7, swz = (l8 >> 2) & 1;
    const int fl = 4 * warp + g, f = blockIdx.x * 16 + fl;
    const cdc::RowP pg = cdc::rowp(FM, w.qs, w.sc, (size_t)e * 2 * F + f, D);
    const cdc::RowP pu = cdc::rowp(FM, w.qs, w.sc, (size_t)e * 2 * F + F + f, D);
    // software pipeline: the loads of group i + PD go out before group i is decoded (the first PD before the
    // staging); all of them at once measured slower (no overlap of decode and memory within a warp)
    constexpr int NI = D / 32 / 8, PD = 3;
    Raw rg[NI], ru[NI];
#pragma unroll
    for (int i = 0; i < PD; ++i) {
        rg[i] = load<FM>(pg, i, l8);
        ru[i] = load<FM>(pu, i, l8);
    }
    for (int c = threadIdx.x; c < D / 16; c += blockDim.x) {
        const int4 v = reinterpret_cast<const int4*>(xq)[c];
        const int u = c >> 1;
        reinterpret_cast<int4*>(xs)[(u << 1) | ((c & 1) ^ ((u >> 2) & 1))] = v;
        if constexpr (IQ1) xsum[c] = __dp4a(v.w, 0x01010101, __dp4a(v.z, 0x01010101, __dp4a(v.y, 0x01010101, __dp4a(v.x, 0x01010101, 0))));
    }
    for (int i = threadIdx.x; i < D / 32; i += blockDim.x) xds[i] = xd[i];
    stage_tabs<FM>(gt, st);
    __syncthreads();
    float ag = 0.0f, au = 0.0f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        if (i + PD < NI) {
            rg[i + PD] = load<FM>(pg, i + PD, l8);
            ru[i + PD] = load<FM>(pu, i + PD, l8);
        }
        const int u = l8 + 8 * i;
        const int4* xp = reinterpret_cast<const int4*>(xs + 32 * u);
        const int4 a = xp[swz], b = xp[swz ^ 1];
        const int X[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        const float xa = xds[u];
        const int xs0 = IQ1 ? xsum[2 * u] : 0, xs1 = IQ1 ? xsum[2 * u + 1] : 0;
        ag += dot<FM>(rg[i], X, xa, xs0, xs1, gt, st);
        au += dot<FM>(ru[i], X, xa, xs0, xs1, gt, st);
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        ag += __shfl_xor_sync(0xffffffffu, ag, o);
        au += __shfl_xor_sync(0xffffffffu, au, o);
    }
    if (l8 == 0) {
        const float sc = w.scale ? w.scale[e] : 1.0f;
        const float gv = ag * sc, up = au * sc;
        const float a = beta * tanhf(gv / beta) * (1.0f / (1.0f + __expf(-gv)));
        hv[fl] = a * (lb * tanhf(up / lb));
    }
    __syncthreads();
    if (warp == 0) {
        const float v = hv[lane & 15];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax / 127.0f;
        if (lane < 16) hq[t * F + blockIdx.x * 16 + lane] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if (lane == 0) hd[t * (F / 16) + blockIdx.x] = d;
    }
}
}  // namespace sp

#define INK_GU_SP(NAME, FM)                                                                                         \
    extern "C" __global__ void __launch_bounds__(128) NAME(ExpW w, const int8_t* __restrict__ xq, const float* __restrict__ xd, \
                                                            const int* __restrict__ sel, int8_t* __restrict__ hq,  \
                                                            float* __restrict__ hd, float beta, float lb) {        \
        sp::gate_up_sp<FM>(w, xq, xd, sel, hq, hd, beta, lb);                                                       \
    }
INK_GU_SP(ink_moe_gate_up_sp16, cdc::SPLIT + cdc::IQ2_XXS)
INK_GU_SP(ink_moe_gate_up_sp17, cdc::SPLIT + cdc::IQ2_XS)
INK_GU_SP(ink_moe_gate_up_sp22, cdc::SPLIT + cdc::IQ2_S)
INK_GU_SP(ink_moe_gate_up_sp19, cdc::SPLIT + cdc::IQ1_S)
INK_GU_SP(ink_moe_gate_up_sp18, cdc::SPLIT + cdc::IQ3_XXS)
INK_GU_SP(ink_moe_gate_up_sp21, cdc::SPLIT + cdc::IQ3_S)
INK_GU_SP(ink_moe_gate_up_sp23, cdc::SPLIT + cdc::IQ4_XS)
INK_GU_SP(ink_moe_gate_up_sp29, cdc::SPLIT + cdc::IQ1_M)
#undef INK_GU_SP

// ---------------------------------------------------------------------------------------------------------------
// down for Q2_0, Q5_0, Q5_1, IQ4_NL and MXFP4 (split layout) and repacked NVFP4: grid D/8, 256 threads; warp w: output channel n = 8 blockIdx.x + w;
// lane group t = lane/4 is the t-th selected expert, lane l4 takes groups u = l4 + 4i of the 36 (as
// ink_moe_down_gen). Q2_0: a 32-bit word holds 16 values, value 4b + k in bits 2k of byte b, so
// (word >> 2k) & 0x03030303 are values {k, 4+k, 8+k, 12+k}: the hidden vectors are staged with every 16 values
// transposed 4 x 4 to match. Q2_0 (value q - 1) and Q5_0 (q - 16) fold the offset into the integer sums with the
// staged sums of every 16 hidden values. Q5_0's 5th bits are spread to bit 4 of the value bytes by a multiply,
// IQ4_NL's values from byte permutes of the 16-entry table held in four constant words.
namespace sp {
// raw words of group u of a split down row: v = value bytes (Q2_0: v.x, v.y), h = Q5_0 high bits, d = f16 scale
struct DRaw {
    uint4 v;
    uint32_t h, d;
};
constexpr int NV = 1;  // repacked NVFP4 (ExpertFmt::Nvfp4): qs [rows][F / 2], sc [rows][F / 16] (UE4M3 pairs)
template <int FM>
__device__ __forceinline__ cdc::RowP drow(const ExpW& w, size_t row) {
    if constexpr (FM == NV) return {w.qs + row * (F / 2), w.sc + row * (F / 16)};
    else return cdc::rowp(FM, w.qs, w.sc, row, F);
}
template <int FM>
__device__ __forceinline__ DRaw dload(cdc::RowP p, int u) {
    DRaw r;
    if constexpr (FM == NV) {
        r.v = *reinterpret_cast<const uint4*>(p.q + 16 * u);
        r.h = 0;
        r.d = cdc::ld16(p.d + 2 * u);
    } else if constexpr (FM == cdc::SPLIT + cdc::Q2_0) {
        const uint2 a = cdc::ld64(p.q + 8 * u);
        r.v = make_uint4(a.x, a.y, 0u, 0u);
        r.h = 0;
        r.d = cdc::ld16(p.d + 2 * (u >> 1));
    } else if constexpr (FM == cdc::SPLIT + cdc::Q5_0 || FM == cdc::SPLIT + cdc::Q5_1) {
        const uint8_t* b = p.q + 80 * (u >> 2);
        r.h = cdc::ld32(b + 64 + 4 * (u & 3));
        r.v = *reinterpret_cast<const uint4*>(b + 16 * (u & 3));
        r.d = FM == cdc::SPLIT + cdc::Q5_1 ? cdc::ld32(p.d + 4 * u) : cdc::ld16(p.d + 2 * u);
    } else if constexpr (FM == cdc::SPLIT + cdc::MXFP4) {
        r.v = *reinterpret_cast<const uint4*>(p.q + 16 * u);
        r.h = 0;
        r.d = cdc::ld8(p.d + u);
    } else {
        r.v = *reinterpret_cast<const uint4*>(p.q + 16 * u);
        r.h = 0;
        r.d = cdc::ld16(p.d + 2 * u);
    }
    return r;
}
// offset subtracted from every stored value (folded into the sums)
template <int FM>
__host__ __device__ constexpr int doff() {
    return FM == cdc::SPLIT + cdc::Q2_0 ? 1 : FM == cdc::SPLIT + cdc::Q5_0 ? 16 : 0;
}
// staged sums of every 16 hidden values: for the offset and for Q5_1's per-block minimum m
template <int FM>
__host__ __device__ constexpr bool dsum() {
    return doff<FM>() != 0 || FM == cdc::SPLIT + cdc::Q5_1;
}
// the 8 stored-value words of a group (Q2_0: in the transposed order of the staged hidden vector)
template <int FM>
__device__ __forceinline__ void ddec(const DRaw& r, int (&q)[8]) {
    if constexpr (FM == NV) {
        const uint32_t vv[4] = {r.v.x, r.v.y, r.v.z, r.v.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int2 v = e2m1x2_gather(vv[w]);
            q[2 * w] = v.x;
            q[2 * w + 1] = v.y;
        }
    } else if constexpr (FM == cdc::SPLIT + cdc::Q2_0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            q[k] = (int)((r.v.x >> (2 * k)) & 0x03030303u);
            q[k + 4] = (int)((r.v.y >> (2 * k)) & 0x03030303u);
        }
    } else if constexpr (FM == cdc::SPLIT + cdc::Q5_0 || FM == cdc::SPLIT + cdc::Q5_1) {
        // 4 qh bits -> 0x10 in each byte: bit k lands at bit 4 + 8k under the multiply (masked). A shared-memory
        // table (qh byte -> 2 words) measured 19% slower: its gathers sat in the latency chain.
        uint32_t mm[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) mm[w] = (((r.h >> (4 * w)) & 15u) * 0x02040810u) & 0x10101010u;
        const uint32_t vv[4] = {r.v.x, r.v.y, r.v.z, r.v.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            q[w] = (int)((vv[w] & 0x0F0F0F0Fu) | mm[w]);
            q[w + 4] = (int)(((vv[w] >> 4) & 0x0F0F0F0Fu) | mm[w + 4]);
        }
    } else {
        constexpr bool MX = FM == cdc::SPLIT + cdc::MXFP4;
        nl8<MX>(r.v.x, q[0], q[4]);
        nl8<MX>(r.v.y, q[1], q[5]);
        nl8<MX>(r.v.z, q[2], q[6]);
        nl8<MX>(r.v.w, q[3], q[7]);
    }
}
// one hidden vector (F int8, 16 bytes per thread step c) into shared memory: transposed for Q2_0, plus the sums
template <int FM>
__device__ __forceinline__ void dstage(int8_t* dst, int* sum, const int8_t* __restrict__ src, int c) {
    const int4 v = reinterpret_cast<const int4*>(src)[c];
    if constexpr (FM == cdc::SPLIT + cdc::Q2_0) {
        const uint32_t t0 = __byte_perm(v.x, v.y, 0x5140), t1 = __byte_perm(v.z, v.w, 0x5140);
        const uint32_t t2 = __byte_perm(v.x, v.y, 0x7362), t3 = __byte_perm(v.z, v.w, 0x7362);
        reinterpret_cast<int4*>(dst)[c] =
            make_int4(__byte_perm(t0, t1, 0x5410), __byte_perm(t0, t1, 0x7632), __byte_perm(t2, t3, 0x5410), __byte_perm(t2, t3, 0x7632));
    } else if constexpr (FM == NV) {
        reinterpret_cast<int4*>(dst)[c] = make_int4(v.x, v.z, v.y, v.w);  // the low / high nibble order of e2m1x2_gather
    } else {
        reinterpret_cast<int4*>(dst)[c] = v;
    }
    if constexpr (dsum<FM>()) sum[c] = __dp4a(v.w, 0x01010101, __dp4a(v.z, 0x01010101, __dp4a(v.y, 0x01010101, __dp4a(v.x, 0x01010101, 0))));
}
// a group against the staged hidden values h (32 at h, sums s0 / s1 of each 16, scales xa / xb) into acc: the float
// steps of ink_moe_down_gen (g32_fin) or, for NVFP4, of ink_moe_down7 / ink_moe_down_genb
template <int FM>
__device__ __forceinline__ void ddot(float& acc, const DRaw& r, const int8_t* h, int s0, int s1, float xa, float xb) {
    int q[8];
    ddec<FM>(r, q);
    const int4 x0 = *reinterpret_cast<const int4*>(h), x1 = *reinterpret_cast<const int4*>(h + 16);
    constexpr int OFF = doff<FM>();
    int lo = OFF ? -OFF * s0 : 0, hi = OFF ? -OFF * s1 : 0;
    lo = __dp4a(q[0], x0.x, lo);
    lo = __dp4a(q[1], x0.y, lo);
    lo = __dp4a(q[2], x0.z, lo);
    lo = __dp4a(q[3], x0.w, lo);
    hi = __dp4a(q[4], x1.x, hi);
    hi = __dp4a(q[5], x1.y, hi);
    hi = __dp4a(q[6], x1.z, hi);
    hi = __dp4a(q[7], x1.w, hi);
    if constexpr (FM == NV) {
        acc = fmaf((float)lo, ue4m3_fast(r.d & 0xff) * xa, acc);
        acc = fmaf((float)hi, ue4m3_fast(r.d >> 8) * xb, acc);
    } else if constexpr (FM == cdc::SPLIT + cdc::Q5_1) {
        const float d = cdc::h2f(r.d & 0xffff), m = -cdc::h2f(r.d >> 16);
        acc += cdc::g32_fin(lo, hi, s0, s1, d, d, m, xa, xb);
    } else {
        const float d = FM == cdc::SPLIT + cdc::MXFP4 ? __uint_as_float(r.d < 2 ? 0x00200000u << r.d : (r.d - 1) << 23) : cdc::h2f(r.d);
        acc += cdc::g32_fin(lo, hi, 0, 0, d, d, 0.0f, xa, xb);
    }
}

template <int FM>
__device__ __forceinline__ void down_sp(const ExpW& w, const int8_t* __restrict__ hq, const float* __restrict__ hd, const int* __restrict__ sel,
                                        const float* __restrict__ wts, const float* __restrict__ cw, float* __restrict__ state,
                                        float* __restrict__ x, float* __restrict__ dbg) {
    constexpr int K = 8, HS = F + 16, PER = F / 16;  // HS / 4 = 4 mod 32: the two experts of a quarter warp interleave banks
    constexpr bool OFF = dsum<FM>();  // sums staged
    __shared__ __align__(16) int8_t hs[K * HS];
    __shared__ float hds[K][PER];
    __shared__ int hsum[OFF ? K : 1][PER];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane >> 2, l4 = lane & 3;
    const int n = blockIdx.x * 8 + warp;
    const int e = sel[t];
    const cdc::RowP p = drow<FM>(w, (size_t)e * D + n);
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0, st0 = 0, st1 = 0, st2 = 0, xr = 0;
    if (lane == 0) {
        const float4 cv = *reinterpret_cast<const float4*>(cw + (size_t)n * 4);
        c0 = cv.x; c1 = cv.y; c2 = cv.z; c3 = cv.w;
        st0 = state[n]; st1 = state[D + n]; st2 = state[2 * D + n];
        xr = x[n];
    }
    const float sw = wts[t] * (w.scale ? w.scale[e] : 1.0f);
    // software pipeline as in gate_up_sp: groups i + PD load before group i decodes, the first PD before staging
    constexpr int NI = F / 32 / 4, PD = 3;
    DRaw r[NI];
#pragma unroll
    for (int i = 0; i < PD; ++i) r[i] = dload<FM>(p, l4 + 4 * i);
    for (int i = threadIdx.x; i < K * PER; i += blockDim.x) {
        const int j = i / PER, c = i - j * PER;
        dstage<FM>(hs + j * HS, hsum[OFF ? j : 0], hq + (size_t)j * F, c);
        hds[j][c] = hd[i];
    }
    __syncthreads();
    const int8_t* h = hs + t * HS;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        if (i + PD < NI) r[i + PD] = dload<FM>(p, l4 + 4 * (i + PD));
        const int u = l4 + 4 * i;
        ddot<FM>(acc, r[i], h + 32 * u, OFF ? hsum[OFF ? t : 0][2 * u] : 0, OFF ? hsum[OFF ? t : 0][2 * u + 1] : 0, hds[t][2 * u],
                        hds[t][2 * u + 1]);
    }
    acc *= sw;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        const float y = st0 * c0 + st1 * c1 + st2 * c2 + acc * c3;
        const float o = (acc + y) * rsqrtf(5.0f);
        state[n] = st1;
        state[D + n] = st2;
        state[2 * D + n] = acc;
        if (dbg) dbg[n] = o;
        x[n] = xr + o;
    }
}
}  // namespace sp

#define INK_DN_SP(NAME, FM)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256, 4) NAME(ExpW w, const int8_t* __restrict__ hq, const float* __restrict__ hd, \
                                                              const int* __restrict__ sel, const float* __restrict__ wts,         \
                                                              const float* __restrict__ cw, float* __restrict__ state,            \
                                                              float* __restrict__ x, float* __restrict__ dbg) {                   \
        sp::down_sp<FM>(w, hq, hd, sel, wts, cw, state, x, dbg);                                                                  \
    }
INK_DN_SP(ink_moe_down_sp42, cdc::SPLIT + cdc::Q2_0)
INK_DN_SP(ink_moe_down_sp6, cdc::SPLIT + cdc::Q5_0)
INK_DN_SP(ink_moe_down_sp7, cdc::SPLIT + cdc::Q5_1)
INK_DN_SP(ink_moe_down_sp20, cdc::SPLIT + cdc::IQ4_NL)
INK_DN_SP(ink_moe_down_sp39, cdc::SPLIT + cdc::MXFP4)
INK_DN_SP(ink_moe_down_nv, sp::NV)
#undef INK_DN_SP

// ---------------------------------------------------------------------------------------------------------------
// Short chain (genb, see experts_gen.cu) for the split formats: the rows and lanes of ink_moe_gate_up_genb /
// ink_moe_down_genb, each group decoded once as above and applied to every user of the union expert, so a batched
// row equals the same token decoded alone (ink_moe_gate_up_sp*, ink_moe_down_sp42).
namespace sp {
template <int FM>
__device__ __forceinline__ void gate_up_genb_sp(const ExpW& w, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                                                const genb::Union* __restrict__ un, int8_t* __restrict__ hq, float* __restrict__ hd,
                                                float beta, float lb) {
    using genb::TMAX;
    using F_ = Fmt<FM>;
    __shared__ __align__(16) int8_t xs[TMAX][D];
    __shared__ float xds[TMAX][D / 32];
    __shared__ float hv[TMAX][16];
    __shared__ __align__(16) uint32_t gt[F_::NG > 0 ? F_::NG : 4];
    __shared__ __align__(16) uint32_t st[F_::NS > 0 ? F_::NS : 4];
    const int ui = blockIdx.y;
    if (ui >= un->n) return;
    const int e = un->e[ui], nu = un->nu[ui];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 3, l8 = lane & 7;
    const int f = blockIdx.x * 16 + 2 * warp + (g >> 1);
    const cdc::RowP p = cdc::rowp(FM, w.qs, w.sc, (size_t)e * 2 * F + (g & 1) * F + f, D);
    constexpr int NI = D / 32 / 8, PD = 3;
    Raw r[NI];
#pragma unroll
    for (int i = 0; i < PD; ++i) r[i] = load<FM>(p, i, l8);
    for (int k = 0; k < nu; ++k) {
        const int t = un->uu[ui][k] >> 3;
        stage16(xs[k], xq + (size_t)t * D, D, false);
        for (int i = threadIdx.x; i < D / 32; i += blockDim.x) xds[k][i] = xd[(size_t)t * (D / 32) + i];
    }
    stage_tabs<FM>(gt, st);
    __syncthreads();
    float acc[TMAX];
#pragma unroll
    for (int k = 0; k < TMAX; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        if (i + PD < NI) r[i + PD] = load<FM>(p, i + PD, l8);
        const int u = l8 + 8 * i;
        const cdc::G32 q = g32r<FM>(r[i], gt, st);
#pragma unroll
        for (int k = 0; k < TMAX; ++k) {
            if (k < nu) {
                const int4 a = *reinterpret_cast<const int4*>(xs[k] + 32 * u), b = *reinterpret_cast<const int4*>(xs[k] + 32 * u + 16);
                const int x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                acc[k] += cdc::g32_dot(q, x, xds[k][u], xds[k][u]);
            }
        }
    }
    const float sc = w.scale ? w.scale[e] : 1.0f;
#pragma unroll
    for (int k = 0; k < TMAX; ++k) {
        if (k < nu) {
            float s = acc[k];
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            const float up = __shfl_sync(0xffffffffu, s, (lane & 16) | 8) * sc;
            if ((lane & 15) == 0) {
                const float gv = s * sc;
                const float a = beta * tanhf(gv / beta) * (1.0f / (1.0f + __expf(-gv)));
                hv[k][2 * warp + (lane >> 4)] = a * (lb * tanhf(up / lb));
            }
        }
    }
    __syncthreads();
    if (warp < nu) {
        const int a = un->uu[ui][warp];
        const float v = hv[warp][lane & 15];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax / 127.0f;
        if (lane < 16) hq[(size_t)a * F + blockIdx.x * 16 + lane] = amax == 0.0f ? 0 : (int8_t)roundf(v / d);
        if (lane == 0) hd[(size_t)a * (F / 16) + blockIdx.x] = d;
    }
}
}  // namespace sp

#define INK_GUB_SP(NAME, FM)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256) NAME(ExpW w, const int8_t* __restrict__ xq, const float* __restrict__ xd, \
                                                            const genb::Union* __restrict__ un, int8_t* __restrict__ hq,  \
                                                            float* __restrict__ hd, float beta, float lb) {         \
        sp::gate_up_genb_sp<FM>(w, xq, xd, un, hq, hd, beta, lb);                                                    \
    }
INK_GUB_SP(ink_moe_gate_up_genb_sp16, cdc::SPLIT + cdc::IQ2_XXS)
INK_GUB_SP(ink_moe_gate_up_genb_sp17, cdc::SPLIT + cdc::IQ2_XS)
INK_GUB_SP(ink_moe_gate_up_genb_sp22, cdc::SPLIT + cdc::IQ2_S)
INK_GUB_SP(ink_moe_gate_up_genb_sp19, cdc::SPLIT + cdc::IQ1_S)
INK_GUB_SP(ink_moe_gate_up_genb_sp18, cdc::SPLIT + cdc::IQ3_XXS)
INK_GUB_SP(ink_moe_gate_up_genb_sp21, cdc::SPLIT + cdc::IQ3_S)
INK_GUB_SP(ink_moe_gate_up_genb_sp23, cdc::SPLIT + cdc::IQ4_XS)
INK_GUB_SP(ink_moe_gate_up_genb_sp29, cdc::SPLIT + cdc::IQ1_M)
#undef INK_GUB_SP

// down, short chain (Q2_0, Q5_0, IQ4_NL split): grid (D/64, 8T); warp w: channels 64 blockIdx.x + 8w + c
// (c = lane/4), lane l4 groups u = l4 + 4i (as ink_moe_down_genb); hidden vectors staged as in down_sp.
namespace sp {
template <int FM>
__device__ __forceinline__ void down_genb_sp(const ExpW& w, const int8_t* __restrict__ hq, const float* __restrict__ hd,
                                             const genb::Union* __restrict__ un, float* __restrict__ part) {
    using genb::TMAX;
    constexpr int PER = F / 16;
    constexpr bool OFF = dsum<FM>();  // sums staged
    __shared__ __align__(16) int8_t hs[TMAX][F];
    __shared__ float hds[TMAX][PER];
    __shared__ int hsum[OFF ? TMAX : 1][PER];
    const int ui = blockIdx.y;
    if (ui >= un->n) return;
    const int e = un->e[ui], nu = un->nu[ui];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, l4 = lane & 3;
    const int n = blockIdx.x * 64 + warp * 8 + (lane >> 2);
    const cdc::RowP p = drow<FM>(w, (size_t)e * D + n);
    constexpr int NI = F / 32 / 4, PD = 3;
    DRaw r[NI];
#pragma unroll
    for (int i = 0; i < PD; ++i) r[i] = dload<FM>(p, l4 + 4 * i);
    for (int k = 0; k < nu; ++k) {
        const int a = un->uu[ui][k];
        for (int c = threadIdx.x; c < PER; c += blockDim.x) {
            dstage<FM>(hs[k], hsum[OFF ? k : 0], hq + (size_t)a * F, c);
            hds[k][c] = hd[(size_t)a * PER + c];
        }
    }
    __syncthreads();
    float acc[TMAX];
#pragma unroll
    for (int k = 0; k < TMAX; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        if (i + PD < NI) r[i + PD] = dload<FM>(p, l4 + 4 * (i + PD));
        const int u = l4 + 4 * i;
#pragma unroll
        for (int k = 0; k < TMAX; ++k) {
            if (k < nu)
                ddot<FM>(acc[k], r[i], hs[k] + 32 * u, OFF ? hsum[OFF ? k : 0][2 * u] : 0, OFF ? hsum[OFF ? k : 0][2 * u + 1] : 0,
                                   hds[k][2 * u], hds[k][2 * u + 1]);
        }
    }
#pragma unroll
    for (int k = 0; k < TMAX; ++k) {
        if (k < nu) part[((size_t)un->uu[ui][k] * D + n) * 4 + l4] = acc[k];
    }
}
}  // namespace sp

#define INK_DNB_SP(NAME, FM)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256) NAME(ExpW w, const int8_t* __restrict__ hq, const float* __restrict__ hd, \
                                                            const genb::Union* __restrict__ un, float* __restrict__ part) { \
        sp::down_genb_sp<FM>(w, hq, hd, un, part);                                                                   \
    }
INK_DNB_SP(ink_moe_down_genb_sp42, cdc::SPLIT + cdc::Q2_0)
INK_DNB_SP(ink_moe_down_genb_sp6, cdc::SPLIT + cdc::Q5_0)
INK_DNB_SP(ink_moe_down_genb_sp7, cdc::SPLIT + cdc::Q5_1)
INK_DNB_SP(ink_moe_down_genb_sp20, cdc::SPLIT + cdc::IQ4_NL)
INK_DNB_SP(ink_moe_down_genb_sp39, cdc::SPLIT + cdc::MXFP4)
INK_DNB_SP(ink_moe_down_genb_nv, sp::NV)
#undef INK_DNB_SP
