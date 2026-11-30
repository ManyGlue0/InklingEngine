// Chain attention: decode attention for up to CT consecutive query tokens of one stream in one block (speculative
// verify, short prefill chunks). Same split-K scheme, cache formats and tile loads as ink_attn_mma (decode_attn2.cu),
// but the score MMA's 16 A rows hold CT tokens x 3 heads instead of 3 heads, so the K/V cache is read once for all
// of them: at long context a verify pass costs about one decode step of attention instead of one per token.
//
// Rows r = 3 tt + h (token tt of the group, head h of the kv head's 3); thread (g, t) owns rows g and g + 8: the MMA's
// c0, c1 and c2, c3. Each row has its own position (pos0 + tt), causal mask and sliding window. O^T = V^T P^T uses two
// n-tiles of 8 rows (rows 0..7, 8..15). Warps merge through shared atomics into one buffer that first holds q and,
// in the last block of a kv head, the split partials (m, l), so shared memory stays as small as ink_attn_mma's.

namespace da2 {
constexpr int CT = 5, CR = CT * NQ;  // tokens per block, score rows (<= 16)

// int8 m16n8k32 with all 16 A rows: c0, c1 = row g, c2, c3 = row g + 8 (columns 2t, 2t + 1).
__device__ __forceinline__ void mma_s8_16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c[0]), "+r"(c[1]) : "r"(a2), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c[2]), "+r"(c[3]) : "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c[2]), "+r"(c[3]) : "r"(a3), "r"(b1));
#endif
}

template <int KF, int VF>
__device__ __forceinline__ void chain_body(const float* __restrict__ sink, const void* __restrict__ Kc, const void* __restrict__ Vc,
                                           const float* __restrict__ relbias, const float* __restrict__ gate, float* __restrict__ out,
                                           int8_t* __restrict__ oq, float* __restrict__ od, int pos0, int nt, int kv_cap, int window,
                                           int extent, float* __restrict__ part, unsigned int* __restrict__ counters, int qstride,
                                           int sstride, float* buf, const float (*rs)[16], float (*wm)[16], float (*wl)[16], int8_t (*q8)[HD],
                                           float (*qdq)[4], int (*qsq)[4], bool& last) {
    const int kvh = blockIdx.x, split = blockIdx.y, NS = gridDim.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int R = nt * NQ;
    const int plast = pos0 + nt - 1;
    const int j0 = window ? max(0, pos0 - window + 1) : 0;
    const int npos = plast - j0 + 1;
    const int span = max(4 * TILE, ((npos + NS - 1) / NS + TILE - 1) / TILE * TILE);
    const int s0 = j0 + split * span, s1 = min(plast + 1, s0 + span);
    const int nsplit = min(NS, (npos + span - 1) / span);
    const KvPlanes PK = kv_planes(Kc, KF, kv_cap, kvh), PV = kv_planes(Vc, VF, kv_cap, kvh);
    // this thread's two score rows: g and g + 8
    const int rw[2] = {g, g + 8};
    const bool hr[2] = {g < R, g + 8 < R};
    const int rpos[2] = {pos0 + g / NQ, pos0 + (g + 8) / NQ};
    const float (*qs)[HD] = reinterpret_cast<const float (*)[HD]>(buf);

    const float qscale = rsqrtf((float)HD) * LOG2E;
    uint32_t qa[KF == 0 ? 8 : 4][4];
    float qd[2][4];
    int qsum[2][4];
    if (KF == 0) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
#pragma unroll
            for (int ro = 0; ro < 2; ++ro) {
                const float* qq = hr[ro] ? &qs[rw[ro]][32 * t + 4 * c] : nullptr;
                qa[c][ro] = hr[ro] ? h2u(__floats2half2_rn(qq[0] * qscale, qq[1] * qscale)) : 0u;
                qa[c][2 + ro] = hr[ro] ? h2u(__floats2half2_rn(qq[2] * qscale, qq[3] * qscale)) : 0u;
            }
        }
    } else {
        // int8 q per (row, 32-channel group), one warp per (row, group) pair: lane = channel
        for (int pr = warp; pr < R * 4; pr += 4) {
            const int row = pr >> 2, G = pr & 3;
            const float x = qs[row][32 * G + lane];
            float amax = fabsf(x);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const int qi = (int)rintf(x * (amax > 0.0f ? 127.0f / amax : 0.0f));
            int sum = qi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            q8[row][32 * G + lane] = (int8_t)qi;
            if (lane == 0) {
                qdq[row][G] = amax / 127.0f * qscale;
                qsq[row][G] = sum * kv_off<KF>();
            }
        }
        __syncthreads();
#pragma unroll
        for (int G = 0; G < 4; ++G) {
#pragma unroll
            for (int ro = 0; ro < 2; ++ro) {
                qa[G][ro] = qa[G][2 + ro] = 0u;
                qd[ro][G] = 0.0f;
                qsum[ro][G] = 0;
                if (!hr[ro]) continue;
                const int8_t* qr = q8[rw[ro]] + 32 * G;
                qd[ro][G] = qdq[rw[ro]][G];
                qsum[ro][G] = qsq[rw[ro]][G];
                // byte order matching the K bytes: q8 channels 8t..8t+3 | 8t+4..; q4 / q6 even | odd channels
                uint32_t w0 = 0, w1 = 0;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int c0 = KF == 3 ? 8 * t + b : 8 * t + 2 * b, c1 = KF == 3 ? 8 * t + 4 + b : 8 * t + 2 * b + 1;
                    w0 |= (uint32_t)(uint8_t)qr[c0] << (8 * b);
                    w1 |= (uint32_t)(uint8_t)qr[c1] << (8 * b);
                }
                qa[G][ro] = w0;
                qa[G][2 + ro] = w1;
            }
        }
    }
    __syncthreads();  // q is read: buf becomes the warp-merge buffer below

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float acc[2][8][4];
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int mc = 0; mc < 8; ++mc) acc[n][mc][0] = acc[n][mc][1] = acc[n][mc][2] = acc[n][mc][3] = 0.0f;

    int t0 = split < nsplit ? s0 + warp * TILE : s1;
    Tile<KF, VF> cur, nxt;
    if (t0 < s1) load_tile(nxt, PK, PV, t0, kv_cap, g, t);
    for (; t0 < s1; t0 += 4 * TILE) {
        cur = nxt;
        if (t0 + 4 * TILE < s1) load_tile(nxt, PK, PV, t0 + 4 * TILE, kv_cap, g, t);

        // scores s[row][nb][i] at positions t0 + 8nb + 2t + i
        float s[2][2][2];
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            if (KF == 0) {
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int cc = 0; cc < 8; ++cc) mma_f16(c, qa[cc][0], qa[cc][1], qa[cc][2], qa[cc][3], cur.k[nb][2 * cc], cur.k[nb][2 * cc + 1]);
                s[0][nb][0] = c[0];
                s[0][nb][1] = c[1];
                s[1][nb][0] = c[2];
                s[1][nb][1] = c[3];
            } else {
                float a[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
                const __half* k0 = reinterpret_cast<const __half*>(&cur.ks[nb][0]);
                const __half* k1 = reinterpret_cast<const __half*>(&cur.ks[nb][1]);
#pragma unroll
                for (int G = 0; G < 4; ++G) {
                    uint32_t b0, b1;
                    if (KF == 3) {
                        b0 = cur.k[nb][2 * G];
                        b1 = cur.k[nb][2 * G + 1];
                    } else {
                        unpack_eo<KF>(KF == 1 || KF == 4 ? cur.k[nb][2 * G] : cur.k[nb][G],
                                      KF == 1 ? cur.k[nb][2 * G + 1] >> (4 * (t & 1)) : KF == 4 ? cur.k[nb][2 * G + 1] >> (8 * t) : 0u, b0, b1);
                    }
                    int c[4] = {0, 0, 0, 0};
                    mma_s8_16(c, qa[G][0], qa[G][1], qa[G][2], qa[G][3], b0, b1);
                    const float ka = __half2float(k0[G]), kb = __half2float(k1[G]);
#pragma unroll
                    for (int ro = 0; ro < 2; ++ro) {
                        const int zp = KF == 3 ? 0 : qsum[ro][G];
                        a[ro][0] = fmaf((float)(c[2 * ro] - zp) * qd[ro][G], ka, a[ro][0]);
                        a[ro][1] = fmaf((float)(c[2 * ro + 1] - zp) * qd[ro][G], kb, a[ro][1]);
                    }
                }
#pragma unroll
                for (int ro = 0; ro < 2; ++ro) {
                    s[ro][nb][0] = a[ro][0];
                    s[ro][nb][1] = a[ro][1];
                }
            }
        }
        // per row: relative-position bias, causal mask and window, online softmax
        float corr[2], p[2][2][2];
#pragma unroll
        for (int ro = 0; ro < 2; ++ro) {
            const int r = rw[ro];
            float tmax = -INFINITY;
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int j = t0 + 8 * nb + 2 * t + i;
                    const int dist = rpos[ro] - j;
                    const bool ok = hr[ro] && dist >= 0 && j < s1 && (window == 0 || dist < window);
                    float v = s[ro][nb][i];
                    if (ok && dist < extent) {
                        const float4* rb = reinterpret_cast<const float4*>(relbias + (size_t)dist * 16);
                        float b = 0.0f;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float4 x = __ldg(rb + k);
                            b = fmaf(rs[r][4 * k], x.x, fmaf(rs[r][4 * k + 1], x.y, fmaf(rs[r][4 * k + 2], x.z, fmaf(rs[r][4 * k + 3], x.w, b))));
                        }
                        v = fmaf(b, LOG2E, v);
                    }
                    v = ok ? v : -INFINITY;
                    s[ro][nb][i] = v;
                    tmax = fmaxf(tmax, v);
                }
            }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float mn = fmaxf(m[ro], tmax);
            corr[ro] = 1.0f;
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) p[ro][nb][0] = p[ro][nb][1] = 0.0f;
            if (mn != -INFINITY) {  // a row can have no valid position yet (an earlier token, a later window)
                corr[ro] = exp2f(m[ro] - mn);
#pragma unroll
                for (int nb = 0; nb < 2; ++nb)
#pragma unroll
                    for (int i = 0; i < 2; ++i) p[ro][nb][i] = exp2f(s[ro][nb][i] - mn);
                l[ro] = l[ro] * corr[ro] + (p[ro][0][0] + p[ro][0][1] + p[ro][1][0] + p[ro][1][1]);
                m[ro] = mn;
            }
        }
        uint32_t wa[8], wb[8], wc[8], wd[8];
        v_deq<VF>(cur.v[0], cur.vs[0], wa);
        v_deq<VF>(cur.v[1], cur.vs[1], wb);
        v_deq<VF>(cur.v[2], cur.vs[2], wc);
        v_deq<VF>(cur.v[3], cur.vs[3], wd);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            if (n == 1 && R <= 8) break;
            // columns 2t, 2t + 1 of n-tile n are rows 8n + 2t (+1), whose corrections live in lanes 8t, 8t + 4
            const float cA = __shfl_sync(0xffffffffu, corr[n], (8 * t) & 31), cB = __shfl_sync(0xffffffffu, corr[n], (8 * t + 4) & 31);
            const uint32_t pb0 = h2u(__floats2half2_rn(p[n][0][0], p[n][0][1])), pb1 = h2u(__floats2half2_rn(p[n][1][0], p[n][1][1]));
#pragma unroll
            for (int mc = 0; mc < 8; ++mc) {
                acc[n][mc][0] *= cA;
                acc[n][mc][1] *= cB;
                acc[n][mc][2] *= cA;
                acc[n][mc][3] *= cB;
                mma_f16(acc[n][mc], prmt(wa[mc], wb[mc], 0x5410), prmt(wa[mc], wb[mc], 0x7632), prmt(wc[mc], wd[mc], 0x5410),
                        prmt(wc[mc], wd[mc], 0x7632), pb0, pb1);
            }
        }
    }

    // merge the 4 warps: block max per row, then the warps add their rescaled O into buf in turn (plain stores: a
    // warp's lanes own distinct elements). Element (row r, channel c) sits at r * HD + swz(r, c): the swizzle keeps
    // the 32 lanes of a warp (8 channel blocks x 4 rows) and a reader warp (32 channels of one row) on 32 banks.
    auto swz = [](int r, int c) { return r * HD + (c ^ ((((r >> 1) & 3) << 2) | ((c >> 5) & 3))); };
#pragma unroll
    for (int ro = 0; ro < 2; ++ro) {
        l[ro] += __shfl_xor_sync(0xffffffffu, l[ro], 1);
        l[ro] += __shfl_xor_sync(0xffffffffu, l[ro], 2);
        if (t == 0) {
            wm[warp][rw[ro]] = m[ro];
            wl[warp][rw[ro]] = l[ro];
        }
    }
    for (int i = threadIdx.x; i < CR * HD; i += blockDim.x) buf[i] = 0.0f;
    __syncthreads();
    for (int w = 0; w < 4; ++w) {
        if (warp == w) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int cI = 0; cI < 2; ++cI) {
                    const int col = 8 * n + 2 * t + cI;
                    if (col >= R) continue;
                    const float mw = wm[warp][col];
                    if (mw == -INFINITY) continue;
                    const float M = fmaxf(fmaxf(wm[0][col], wm[1][col]), fmaxf(wm[2][col], wm[3][col]));
                    const float e = exp2f(mw - M);
#pragma unroll
                    for (int mc = 0; mc < 8; ++mc) {
                        buf[swz(col, 16 * g + 2 * mc)] += acc[n][mc][cI] * e;
                        buf[swz(col, 16 * g + 2 * mc + 1)] += acc[n][mc][2 + cI] * e;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (split >= nsplit) return;  // empty split (whole block): nothing to contribute
    const int dim = threadIdx.x;
    float bM[CR], bL[CR], bo[CR];
#pragma unroll
    for (int r = 0; r < CR; ++r) {
        bM[r] = -INFINITY;
        bL[r] = 0.0f;
        bo[r] = 0.0f;
        if (r >= R) continue;
        const float M = fmaxf(fmaxf(wm[0][r], wm[1][r]), fmaxf(wm[2][r], wm[3][r]));
        float L = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            if (wm[w][r] != -INFINITY) L += wl[w][r] * exp2f(wm[w][r] - M);
        bM[r] = M;
        bL[r] = L;
        bo[r] = buf[swz(r, dim)];
    }
    const size_t tstride = (size_t)gridDim.x * NS * (NQ * (HD + 2));  // part per token
    // sink, normalization, gate, outputs of every row (thread = dim); the gate and sink loads all go out first
    auto finish_all = [&](const float (&M)[CR], const float (&L)[CR], const float (&o)[CR]) {
        float gt[CR], sk[CR];
#pragma unroll
        for (int r = 0; r < CR; ++r) {
            const int tt = r / NQ, qh = kvh * NQ + r % NQ;
            gt[r] = r < R ? gate[(size_t)tt * qstride + qh * HD + dim] : 0.0f;
            sk[r] = r < R ? sink[(size_t)tt * sstride + qh] * LOG2E : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < CR; ++r) {
            if (r >= R) continue;
            const int tt = r / NQ, qh = kvh * NQ + r % NQ;
            const float Mx = fmaxf(M[r], sk[r]);
            const float e = M[r] == -INFINITY ? 0.0f : exp2f(M[r] - Mx);
            const float Lt = exp2f(sk[r] - Mx) + L[r] * e;
            const float y = o[r] * e / Lt * (1.0f / (1.0f + __expf(-gt[r])));
            out[(size_t)tt * 24 * HD + qh * HD + dim] = y;
            warp_quant32(y, oq + (size_t)tt * 24 * HD + qh * HD + warp * 32, od + (size_t)tt * 24 * (HD / 32) + qh * 4 + warp);
        }
    };
    if (nsplit == 1) {
        finish_all(bM, bL, bo);
        return;
    }
#pragma unroll
    for (int r = 0; r < CR; ++r) {
        if (r >= R) continue;
        float* pm = part + (r / NQ) * tstride + ((size_t)kvh * NS + split) * (NQ * (HD + 2));
        const int h = r % NQ;
        pm[NQ * 2 + h * HD + dim] = bo[r];
        if (dim == 0) { pm[2 * h] = bM[r]; pm[2 * h + 1] = bL[r]; }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&counters[kvh], 1u) == (unsigned)nsplit - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    // split partials (m, l) of every row: [sp][r][2] in buf (NS * CR * 2 <= CR * HD), then the weights
    // e = exp2(m - M) in place of m; rowM / rowL (the block-merge rows of wm / wl) take each row's M and L
    float (*ml)[CR][2] = reinterpret_cast<float (*)[CR][2]>(buf);
    float* rowM = wm[0];
    float* rowL = wl[0];
    for (int i = threadIdx.x; i < nsplit * R * 2; i += blockDim.x) {
        const int sp = i / (R * 2), r = (i / 2) % R, k = i & 1;
        ml[sp][r][k] = __ldcg(part + (r / NQ) * tstride + ((size_t)kvh * NS + sp) * (NQ * (HD + 2)) + 2 * (r % NQ) + k);
    }
    __syncthreads();
    if (threadIdx.x < R) {
        const int r = threadIdx.x;
        float M = -INFINITY;
        for (int sp = 0; sp < nsplit; ++sp) M = fmaxf(M, ml[sp][r][0]);
        float L = 0.0f;
        for (int sp = 0; sp < nsplit; ++sp) {
            const float e = ml[sp][r][0] == -INFINITY ? 0.0f : exp2f(ml[sp][r][0] - M);
            L += ml[sp][r][1] * e;
            ml[sp][r][0] = e;
        }
        rowM[r] = M;
        rowL[r] = L;
    }
    __syncthreads();
    // o of every row at once: splits outer, rows inner, so R * 4 loads are in flight per thread
    float fo[CR], fM[CR], fL[CR];
#pragma unroll
    for (int r = 0; r < CR; ++r) {
        fo[r] = 0.0f;
        fM[r] = r < R ? rowM[r] : -INFINITY;
        fL[r] = r < R ? rowL[r] : 0.0f;
    }
    const float* pb = part + (size_t)kvh * NS * (NQ * (HD + 2)) + NQ * 2 + dim;
#pragma unroll 4
    for (int sp = 0; sp < nsplit; ++sp) {
#pragma unroll
        for (int r = 0; r < CR; ++r)
            if (r < R) fo[r] = fmaf(__ldcg(pb + (r / NQ) * tstride + (size_t)sp * (NQ * (HD + 2)) + (r % NQ) * HD), ml[sp][r][0], fo[r]);
    }
    finish_all(fM, fL, fo);
    if (threadIdx.x == 0) counters[kvh] = 0;
}
}  // namespace da2

// Grid (8 kv heads, NS <= 64 splits, ceil(ntok / 5) token groups), 128 threads. Arguments as ink_attn_mma (single
// stream: no row table) plus the number of query tokens; token tq is at position step[1] + tq.
extern "C" __global__ void __launch_bounds__(128) ink_attn_chain(const float* __restrict__ q, const float* __restrict__ r,
                                                                 const float* __restrict__ sink, const void* __restrict__ Kc,
                                                                 const void* __restrict__ Vc, const float* __restrict__ relbias,
                                                                 const float* __restrict__ gate, float* __restrict__ out,
                                                                 int8_t* __restrict__ oq, float* __restrict__ od, const int* __restrict__ step,
                                                                 int kv_cap, int window, int extent, float* __restrict__ part,
                                                                 unsigned int* __restrict__ counters, int qstride, int sstride, int kvfmt,
                                                                 int ntok) {
    using namespace da2;
    __shared__ __align__(16) float buf[CR * HD];  // q rows, then the warp merge, then split (m, l)
    __shared__ float rs[CR][16];
    __shared__ float wm[4][16], wl[4][16];
    __shared__ __align__(16) int8_t q8[16][HD];  // int8 q rows and their group scales / sums (quantized K)
    __shared__ float qdq[16][4];
    __shared__ int qsq[16][4];
    __shared__ bool last;
    const int tq0 = blockIdx.z * CT, nt = min(CT, ntok - tq0);
    const int pos0 = step[1] + tq0;
    q += (size_t)tq0 * qstride;
    r += (size_t)tq0 * qstride;
    gate += (size_t)tq0 * qstride;
    sink += (size_t)tq0 * sstride;
    out += (size_t)tq0 * 24 * HD;
    oq += (size_t)tq0 * 24 * HD;
    od += (size_t)tq0 * 24 * (HD / 32);
    counters += (size_t)tq0 * gridDim.x;
    part += (size_t)tq0 * gridDim.x * gridDim.y * (NQ * (HD + 2));
    const int kvh = blockIdx.x;
    for (int i = threadIdx.x; i < CR * HD; i += blockDim.x) {
        const int row = i / HD, tt = row / NQ, h = row % NQ;
        buf[i] = row < nt * NQ ? q[(size_t)tt * qstride + (kvh * NQ + h) * HD + i % HD] : 0.0f;
    }
    for (int i = threadIdx.x; i < CR * 16; i += blockDim.x) {
        const int row = i / 16, tt = row / NQ, h = row % NQ;
        rs[row][i % 16] = row < nt * NQ ? r[(size_t)tt * qstride + (kvh * NQ + h) * 16 + i % 16] : 0.0f;
    }
    __syncthreads();
#define INK_CHAIN_CASE(KF, VF)                                                                                                       \
    case KF | (VF << 4):                                                                                                             \
        chain_body<KF, VF>(sink, Kc, Vc, relbias, gate, out, oq, od, pos0, nt, kv_cap, window, extent, part, counters, qstride,     \
                           sstride, buf, rs, wm, wl, q8, qdq, qsq, last);                                                                          \
        break;
    switch (kvfmt) {
        INK_CHAIN_CASE(0, 0) INK_CHAIN_CASE(1, 1) INK_CHAIN_CASE(2, 2) INK_CHAIN_CASE(3, 3)
        INK_CHAIN_CASE(0, 1) INK_CHAIN_CASE(0, 2) INK_CHAIN_CASE(0, 3)
        INK_CHAIN_CASE(1, 0) INK_CHAIN_CASE(1, 2) INK_CHAIN_CASE(1, 3)
        INK_CHAIN_CASE(2, 0) INK_CHAIN_CASE(2, 1) INK_CHAIN_CASE(2, 3)
        INK_CHAIN_CASE(3, 0) INK_CHAIN_CASE(3, 1) INK_CHAIN_CASE(3, 2)
        INK_CHAIN_CASE(4, 4) INK_CHAIN_CASE(0, 4) INK_CHAIN_CASE(1, 4) INK_CHAIN_CASE(2, 4) INK_CHAIN_CASE(3, 4)
        INK_CHAIN_CASE(4, 0) INK_CHAIN_CASE(4, 1) INK_CHAIN_CASE(4, 2) INK_CHAIN_CASE(4, 3)
        default: break;
    }
#undef INK_CHAIN_CASE
}
