// Training (inkling train): forward and backward of every operation besides the matmuls (train_gemm.cu), mirroring
// tools/train_oracle.py. Activations are f32, [T][width] row-major unless noted; "accum" outputs add into the
// destination (gradients from several consumers).
#include <cuda_bf16.h>

namespace trn {
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the result
__device__ __forceinline__ float bsum(float v) {
    __shared__ float sh[32];
    __syncthreads();
    v = wsum(v);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = lane < nw ? sh[lane] : 0.0f;
    r = wsum(r);
    return r;
}
__device__ __forceinline__ float bmax(float v) {
    __shared__ float sh[32];
    __syncthreads();
    v = wmax(v);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = lane < nw ? sh[lane] : -INFINITY;
    return wmax(r);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
}  // namespace trn

struct TrPtrs8 {
    float* p[8];
};

// ---- basic ----
extern "C" __global__ void tr_fill(float* x, long long n, float v) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}
// dst += alpha * src
extern "C" __global__ void tr_add(float* dst, const float* src, long long n, float alpha) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += alpha * src[i];
}
// copy rows: dst[r][0..n) (= or +=) src[r][0..n)
extern "C" __global__ void tr_copy2d(const float* src, int lds, float* dst, int ldd, int rows, int n, int accum) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * n) return;
    const int r = (int)(i / n), c = (int)(i % n);
    const float v = src[(size_t)r * lds + c];
    float* d = dst + (size_t)r * ldd + c;
    *d = accum ? *d + v : v;
}

// token embedding rows (any format with a generic decoder): out[t][0..K) = row tok[t]; block per token
extern "C" __global__ void tr_embed(const int* tok, const uint8_t* emb, int fmt, int K, float* out) {
    const int t = blockIdx.x;
    float v[32];
    for (int g = threadIdx.x; g < K / 32; g += blockDim.x) {
        trn::group32(trn::K_NATIVE, fmt, emb, nullptr, (size_t)tok[t], K, g, v);
#pragma unroll
        for (int i = 0; i < 32; ++i) out[(size_t)t * K + 32 * g + i] = v[i];
    }
}

// ---- RMS norm: y = x * rsqrt(mean(x^2) + eps) (* w); one block per row ----
extern "C" __global__ void tr_rmsw(const float* x, int ldx, const float* w, float* y, int ldy, int n, float eps) {
    const float* xr = x + (size_t)blockIdx.x * ldx;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    const float r = rsqrtf(trn::bsum(s) / n + eps);
    float* yr = y + (size_t)blockIdx.x * ldy;
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * (w ? w[i] : 1.0f);
}
// gx (=|+=) r * (g - x r^2 mean(g x)), g = gy * w
extern "C" __global__ void tr_rmsw_b(const float* x, int ldx, const float* w, const float* gy, int ldg, float* gx, int ldgx, int n, float eps, int accum) {
    const float* xr = x + (size_t)blockIdx.x * ldx;
    const float* gr = gy + (size_t)blockIdx.x * ldg;
    float s = 0.0f, d = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        s += xr[i] * xr[i];
        d += gr[i] * (w ? w[i] : 1.0f) * xr[i];
    }
    s = trn::bsum(s);
    d = trn::bsum(d);
    const float r = rsqrtf(s / n + eps), c = r * r * d / n;
    float* o = gx + (size_t)blockIdx.x * ldgx;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = r * (gr[i] * (w ? w[i] : 1.0f) - xr[i] * c);
        o[i] = accum ? o[i] + v : v;
    }
}

// ---- depth attention: states S_s ([T][D] each, s < ns <= 8), queries q [nq][D] (nq <= 4); out [nq][T][D] ----
namespace trn {
// sums of N per-thread values over the block (blockDim.x = 256), into res[N] (shared) for every thread
template <int N>
__device__ __forceinline__ void bsum_n(float* v, float* res) {
    __shared__ float sh[8][N];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float x = wsum(v[i]);
        if (lane == 0) sh[w][i] = x;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) a += sh[k][i];
        res[i] = a;
    }
    __syncthreads();
}
}  // namespace trn

// probabilities p[j][s] of the depth mix from the sums: r[s] = rsqrt(mean S_s^2), p = softmax_s(q_j . S_s r[s] / sqrt(D))
__device__ __forceinline__ void tr_mix_probs(const float* red, int ns, int nq, int D, float* r, float (*p)[8]) {
    if (threadIdx.x < 8) r[threadIdx.x] = threadIdx.x < ns ? rsqrtf(red[threadIdx.x] / D + 1e-6f) : 0.0f;
    // unused entries are 0 (the loops over 4 queries / 8 states multiply by them)
    if (threadIdx.x < 32) p[threadIdx.x >> 3][threadIdx.x & 7] = 0.0f;
    __syncthreads();
    if (threadIdx.x < nq) {
        const int j = threadIdx.x;
        float mx = -INFINITY;
        for (int s = 0; s < ns; ++s) {
            p[j][s] = red[8 + 8 * j + s] * r[s] * rsqrtf((float)D);
            mx = fmaxf(mx, p[j][s]);
        }
        float z = 0.0f;
        for (int s = 0; s < ns; ++s) {
            p[j][s] = __expf(p[j][s] - mx);
            z += p[j][s];
        }
        for (int s = 0; s < ns; ++s) p[j][s] /= z;
    }
    __syncthreads();
}

// block per token, 256 threads
extern "C" __global__ void tr_mix_f(TrPtrs8 S, int ns, const float* q, int nq, float* out, int T, int D) {
    const int t = blockIdx.x;
    __shared__ float red[40], r[8], p[4][8];
    float v[40];  // [0, 8): sum S_s^2; [8 + 8 j + s]: q_j . S_s
#pragma unroll
    for (int i = 0; i < 40; ++i) v[i] = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float qd[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) qd[j] = j < nq ? q[j * D + d] : 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < ns) {
                const float x = S.p[s][(size_t)t * D + d];
                v[s] += x * x;
#pragma unroll
                for (int j = 0; j < 4; ++j) v[8 + 8 * j + s] += x * qd[j];
            }
        }
    }
    trn::bsum_n<40>(v, red);
    tr_mix_probs(red, ns, nq, D, r, p);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float o[4] = {0, 0, 0, 0};
        for (int s = 0; s < ns; ++s) {
            const float x = S.p[s][(size_t)t * D + d] * r[s];
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] += p[j][s] * x;
        }
        for (int j = 0; j < nq; ++j) out[((size_t)j * T + t) * D + d] = o[j];
    }
}
// gS_s += d out / d S_s for gout [nq][T][D]
extern "C" __global__ void tr_mix_b(TrPtrs8 S, int ns, const float* q, int nq, const float* gout, TrPtrs8 gS, int T, int D) {
    const int t = blockIdx.x;
    __shared__ float red[72], r[8], p[4][8], ds[4][8], mean[8];
    float v[72];  // as in tr_mix_f, plus [40 + 8 j + s]: gout_j . S_s
#pragma unroll
    for (int i = 0; i < 72; ++i) v[i] = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float qd[4], g[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qd[j] = j < nq ? q[j * D + d] : 0.0f;
            g[j] = j < nq ? gout[((size_t)j * T + t) * D + d] : 0.0f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < ns) {
                const float x = S.p[s][(size_t)t * D + d];
                v[s] += x * x;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[8 + 8 * j + s] += x * qd[j];
                    v[40 + 8 * j + s] += x * g[j];
                }
            }
        }
    }
    trn::bsum_n<72>(v, red);
    tr_mix_probs(red, ns, nq, D, r, p);
    if (threadIdx.x >= 32 && threadIdx.x < 64) ds[(threadIdx.x - 32) >> 3][threadIdx.x & 7] = 0.0f;
    __syncthreads();
    if (threadIdx.x < nq) {
        const int j = threadIdx.x;
        float dot = 0.0f;
        for (int s = 0; s < ns; ++s) {
            ds[j][s] = red[40 + 8 * j + s] * r[s];  // gp_js = gout_j . Shat_s
            dot += p[j][s] * ds[j][s];
        }
        for (int s = 0; s < ns; ++s) ds[j][s] = p[j][s] * (ds[j][s] - dot) * rsqrtf((float)D);
    }
    __syncthreads();
    // gShat_s[d] = sum_j p_js gout_j[d] + ds_js q_j[d]; the rms backward needs mean(gShat_s * Shat_s)
    float m8[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) m8[s] = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float qd[4], g[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qd[j] = j < nq ? q[j * D + d] : 0.0f;
            g[j] = j < nq ? gout[((size_t)j * T + t) * D + d] : 0.0f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < ns) {
                float gh = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) gh += p[j][s] * g[j] + ds[j][s] * qd[j];
                m8[s] += gh * S.p[s][(size_t)t * D + d] * r[s];
            }
        }
    }
    trn::bsum_n<8>(m8, mean);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float qd[4], g[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qd[j] = j < nq ? q[j * D + d] : 0.0f;
            g[j] = j < nq ? gout[((size_t)j * T + t) * D + d] : 0.0f;
        }
        for (int s = 0; s < ns; ++s) {
            float gh = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) gh += p[j][s] * g[j] + ds[j][s] * qd[j];
            const float sh = S.p[s][(size_t)t * D + d] * r[s];
            gS.p[s][(size_t)t * D + d] += r[s] * (gh - sh * mean[s] / D);
        }
    }
}

// ---- loop control (elementwise part): out = c - tanh(zf) c + tanh(zg) m ----
extern "C" __global__ void tr_ctrl_f(const float* c, const float* m, const float* zf, const float* zg, float* out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = c[i] - tanhf(zf[i]) * c[i] + tanhf(zg[i]) * m[i];
}
extern "C" __global__ void tr_ctrl_b(const float* c, const float* m, const float* zf, const float* zg, const float* g, float* gc, float* gm, float* gzf,
                                     float* gzg, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float tf = tanhf(zf[i]), tg = tanhf(zg[i]);
    gc[i] += g[i] * (1.0f - tf);
    gm[i] += g[i] * tg;
    gzf[i] = -g[i] * c[i] * (1.0f - tf * tf);
    gzg[i] = g[i] * m[i] * (1.0f - tg * tg);
}

// ---- causal short conv from a zero state, C = 4 taps, optional dynamic taps dyn [T][hkv * 4] (index h * 4 + lag) ----
extern "C" __global__ void tr_conv_f(const float* x, int ldx, const float* w, const float* dyn, int lddyn, int hkv, float* y, int ldy, int T, int ch) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    float acc = x[(size_t)t * ldx + c];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int s = t + j - 3;
        if (s >= 0) acc += x[(size_t)s * ldx + c] * w[c * 4 + j];
    }
    float m = 1.0f;
    if (dyn) {
        m = 2.0f;
        const int h = c / (ch / hkv);
#pragma unroll
        for (int lag = 0; lag < 4; ++lag)
            if (t - lag >= 0) acc += x[(size_t)(t - lag) * ldx + c] * dyn[(size_t)t * lddyn + h * 4 + lag];
    }
    y[(size_t)t * ldy + c] = acc * rsqrtf(m * 4.0f + 1.0f);
}
extern "C" __global__ void tr_conv_b(const float* w, const float* dyn, int lddyn, int hkv, const float* gy, int ldg, float* gx, int ldgx, int T, int ch, int accum) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (c >= ch) return;
    const float sc = rsqrtf((dyn ? 2.0f : 1.0f) * 4.0f + 1.0f);
    float acc = gy[(size_t)i * ldg + c];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = i + 3 - j;
        if (t < T) acc += gy[(size_t)t * ldg + c] * w[c * 4 + j];
    }
    if (dyn) {
        const int h = c / (ch / hkv);
#pragma unroll
        for (int lag = 0; lag < 4; ++lag)
            if (i + lag < T) acc += gy[(size_t)(i + lag) * ldg + c] * dyn[(size_t)(i + lag) * lddyn + h * 4 + lag];
    }
    float* o = gx + (size_t)i * ldgx + c;
    *o = accum ? *o + acc * sc : acc * sc;
}
// gdyn[t][h * 4 + lag] = s * sum_{c in head h} gy[t][c] x[t - lag][c]; grid (T, hkv), block = channels per head
extern "C" __global__ void tr_conv_bdyn(const float* x, int ldx, const float* gy, int ldg, float* gdyn, int lddyn, int hkv, int ch) {
    const int t = blockIdx.x, h = blockIdx.y, per = ch / hkv;
    const float sc = rsqrtf(9.0f);
    float a[4] = {0, 0, 0, 0};
    for (int k = threadIdx.x; k < per; k += blockDim.x) {
        const int c = h * per + k;
        const float g = gy[(size_t)t * ldg + c];
#pragma unroll
        for (int lag = 0; lag < 4; ++lag)
            if (t - lag >= 0) a[lag] += g * x[(size_t)(t - lag) * ldx + c];
    }
#pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
        const float v = trn::bsum(a[lag]);
        if (threadIdx.x == 0) gdyn[(size_t)t * lddyn + h * 4 + lag] = v * sc;
    }
}

// ---- clip per row of d values (rows [T][H][d] contiguous): y = u * min(1, theta / (|u| + 1e-6)) * tau[t], u = x * s ----
extern "C" __global__ void tr_clip_f(const float* x, const float* s, float theta, const float* tau, float* y, int T, int H, int d) {
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= T * H) return;
    const int h = row % H, t = row / H;
    const float* xr = x + (size_t)row * d;
    float n2 = 0.0f;
    for (int i = lane; i < d; i += 32) {
        const float u = xr[i] * (s ? s[h * d + i] : 1.0f);
        n2 += u * u;
    }
    n2 = trn::wsum(n2);
    const float f = fminf(1.0f, theta / (sqrtf(n2) + 1e-6f)) * (tau ? tau[t] : 1.0f);
    for (int i = lane; i < d; i += 32) y[(size_t)row * d + i] = xr[i] * (s ? s[h * d + i] : 1.0f) * f;
}
extern "C" __global__ void tr_clip_b(const float* x, const float* s, float theta, const float* tau, const float* gy, float* gx, int T, int H, int d) {
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= T * H) return;
    const int h = row % H, t = row / H;
    const float* xr = x + (size_t)row * d;
    const float* gr = gy + (size_t)row * d;
    const float tf = tau ? tau[t] : 1.0f;
    float n2 = 0.0f, gu = 0.0f;
    for (int i = lane; i < d; i += 32) {
        const float u = xr[i] * (s ? s[h * d + i] : 1.0f);
        n2 += u * u;
        gu += gr[i] * u;
    }
    n2 = trn::wsum(n2);
    gu = trn::wsum(gu) * tf;
    const float n = sqrtf(n2), ne = n + 1e-6f;
    const bool clipped = theta / ne < 1.0f;
    for (int i = lane; i < d; i += 32) {
        const float sv = s ? s[h * d + i] : 1.0f;
        const float u = xr[i] * sv, g = gr[i] * tf;
        const float v = clipped ? theta / ne * (g - u * gu / (n * ne)) : g;
        gx[(size_t)row * d + i] = v * sv;
    }
}

// ---- attention softmax with relative bias, causal / sliding-window mask and a per-query sink logit ----
// Relative bias table of the query heads h0 .. h0 + gridDim.y: bt[hl][i][d] = r_i,h . relb[d] for the distances the mask
// lets through (d <= i, d < swa, d < ext; the rest is not written). r [T][H][16], relb [ext][16]. Block per (i, head).
extern "C" __global__ void tr_relbias(const float* r, const float* relb, int h0, int H, int swa, int ext, int T, float* bt) {
    const int i = blockIdx.x, hl = blockIdx.y;
    const float4* rr = reinterpret_cast<const float4*>(r + ((size_t)i * H + h0 + hl) * 16);
    const float4 r0 = rr[0], r1 = rr[1], r2 = rr[2], r3 = rr[3];
    const int dn = min(ext, swa > 0 ? min(i + 1, swa) : i + 1);
    float* out = bt + ((size_t)hl * T + i) * ext;
    for (int d = threadIdx.x; d < dn; d += blockDim.x) {
        const float4* b = reinterpret_cast<const float4*>(relb + (size_t)d * 16);
        const float4 b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
        out[d] = r0.x * b0.x + r0.y * b0.y + r0.z * b0.z + r0.w * b0.w + r1.x * b1.x + r1.y * b1.y + r1.z * b1.z + r1.w * b1.w + r2.x * b2.x +
                 r2.y * b2.y + r2.z * b2.z + r2.w * b2.w + r3.x * b3.x + r3.y * b3.y + r3.z * b3.z + r3.w * b3.w;
    }
}
// For the query heads h0 + hl: S f32 [heads][T][T] holds q.k / sqrt(dh) for j in the window (overwritten with the logits);
// bt as above; sink [T][ldsink] (first H). Writes P bf16 [heads][T][T] (0 outside the window) and the sink probability
// psink [H][T]. One warp per query row; grid (T / 8, heads), 256 threads.
extern "C" __global__ void tr_attn_soft(float* S, const float* bt, const float* sink, int ldsink, int swa, int ext, int T, int H, __nv_bfloat16* P,
                                        float* psink, int h0) {
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, hl = blockIdx.y, h = h0 + hl;
    if (i >= T) return;
    float* srow = S + ((size_t)hl * T + i) * T;
    const float* brow = bt + ((size_t)hl * T + i) * ext;
    const int j0 = swa > 0 ? max(0, i - swa + 1) : 0;
    const float sk = sink[(size_t)i * ldsink + h];
    float mx = sk;
    for (int j = j0 + lane; j <= i; j += 32) {
        const int d = i - j;
        const float l = srow[j] + (d < ext ? brow[d] : 0.0f);
        srow[j] = l;
        mx = fmaxf(mx, l);
    }
    mx = trn::wmax(mx);
    float z = 0.0f;
    for (int j = j0 + lane; j <= i; j += 32) z += __expf(srow[j] - mx);
    z = trn::wsum(z) + __expf(sk - mx);
    const float iz = 1.0f / z;
    __nv_bfloat16* prow = P + ((size_t)hl * T + i) * T;
    for (int j = lane; j < T; j += 32) prow[j] = __float2bfloat16(j >= j0 && j <= i ? __expf(srow[j] - mx) * iz : 0.0f);
    if (lane == 0) psink[(size_t)h * T + i] = __expf(sk - mx) * iz;
}
// In: P (bf16), G f32 [heads][T][T] = dL/dP. Out: P overwritten with dS = P (G - rowdot) (bf16, 0 outside the window), gd
// [heads][T][ext] = dS_i,i-d per distance (for tr_relbias_b), gsink [T][ldg] (first H). One warp per row; grid (T / 8, heads).
extern "C" __global__ void tr_attn_soft_b(__nv_bfloat16* P, const float* G, const float* psink, int swa, int ext, int T, int H, float* gd,
                                          float* gsink, int ldg, int h0) {
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, hl = blockIdx.y, h = h0 + hl;
    if (i >= T) return;
    __nv_bfloat16* prow = P + ((size_t)hl * T + i) * T;
    const float* grow = G + ((size_t)hl * T + i) * T;
    const int j0 = swa > 0 ? max(0, i - swa + 1) : 0;
    float dot = 0.0f;
    for (int j = j0 + lane; j <= i; j += 32) dot += __bfloat162float(prow[j]) * grow[j];
    dot = trn::wsum(dot);
    float* gdr = gd + ((size_t)hl * T + i) * ext;
    const int dn = min(ext, i - j0 + 1);  // distances in the window (tr_relbias_b reads no further)
    for (int d = lane; d < dn; d += 32) {
        const int j = i - d;
        gdr[d] = __bfloat162float(prow[j]) * (grow[j] - dot);
    }
    __syncwarp();
    for (int j = lane; j < T; j += 32) prow[j] = __float2bfloat16(j >= j0 && j <= i ? __bfloat162float(prow[j]) * (grow[j] - dot) : 0.0f);
    if (lane == 0) gsink[(size_t)i * ldg + h] = -psink[(size_t)h * T + i] * dot;
}
// gr [T][H][R] (heads h0 ..) = sum_d gd[hl][i][d] relb[d]; one warp per (i, head), R = 16; grid (T / 8, heads)
extern "C" __global__ void tr_relbias_b(const float* gd, const float* relb, int h0, int H, int swa, int ext, int T, float* gr) {
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, hl = blockIdx.y;
    if (i >= T) return;
    const float* g = gd + ((size_t)hl * T + i) * ext;
    const int dn = min(ext, swa > 0 ? min(i + 1, swa) : i + 1);
    float a[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = 0.0f;
    for (int d = lane; d < dn; d += 32) {
        const float v = g[d];
        const float4* rb = reinterpret_cast<const float4*>(relb + (size_t)d * 16);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 b = rb[q];
            a[4 * q] += v * b.x;
            a[4 * q + 1] += v * b.y;
            a[4 * q + 2] += v * b.z;
            a[4 * q + 3] += v * b.w;
        }
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) a[k] = trn::wsum(a[k]);
    if (lane < 16) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k)
            if (k == lane) v = a[k];
        gr[((size_t)i * H + h0 + hl) * 16 + lane] = v;
    }
}
// out[t][c] = sum_s part[s][t][c] (split-reduction slices [n][rows][cols]) into out (ld ldo)
extern "C" __global__ void tr_sum_slices(const float* part, int n, int rows, int cols, float* out, int ldo, float beta) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols) return;
    float a = 0.0f;
    for (int s = 0; s < n; ++s) a += part[(size_t)s * rows * cols + i];
    float* o = out + (size_t)(i / cols) * ldo + i % cols;
    *o = beta != 0.0f ? a + beta * *o : a;
}

// ---- output gate: out = o * sigmoid(z) ----
extern "C" __global__ void tr_gate_f(const float* o, const float* z, float* out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = o[i] * trn::sigm(z[i]);
}
extern "C" __global__ void tr_gate_b(const float* o, const float* z, const float* g, float* go, float* gz, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = trn::sigm(z[i]);
    go[i] = g[i] * s;
    gz[i] = g[i] * o[i] * s * (1.0f - s);
}

// ---- router (f32): logits [T][E] = f [T][D] . Wr [E][D]; block per token, warp per expert ----
extern "C" __global__ void tr_router_f(const float* f, const float* Wr, float* logits, int D, int E) {
    const int t = blockIdx.x, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int e = threadIdx.x >> 5; e < E; e += nw) {
        float a = 0.0f;
        for (int d = lane; d < D; d += 32) a += f[(size_t)t * D + d] * Wr[(size_t)e * D + d];
        a = trn::wsum(a);
        if (lane == 0) logits[(size_t)t * E + e] = a;
    }
}
// gf[t][d] += sum_e gl[t][e] Wr[e][d]
extern "C" __global__ void tr_router_b(const float* gl, const float* Wr, float* gf, int D, int E) {
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float a = 0.0f;
        for (int e = 0; e < E; ++e) a += gl[(size_t)t * E + e] * Wr[(size_t)e * D + d];
        gf[(size_t)t * D + d] += a;
    }
}
// top-k of sigmoid(logits) + bias (unless replay: sel given), weights w = p_sel / sum * scale; one warp per token
extern "C" __global__ void tr_topk(const float* logits, const float* bias, int* sel, float* w, int E, int k, float scale, int replay, int T) {
    const int t = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    const float* l = logits + (size_t)t * E;
    if (!replay) {
        unsigned taken[4] = {0, 0, 0, 0};  // E <= 128
        for (int kk = 0; kk < k; ++kk) {
            float best = -INFINITY;
            int bi = E;
            for (int e = lane; e < E; e += 32) {
                if (taken[e >> 5] >> (e & 31) & 1) continue;
                const float v = trn::sigm(l[e]) + (bias ? bias[e] : 0.0f);
                if (v > best || (v == best && e < bi)) { best = v; bi = e; }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffffu, best, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
            }
            taken[bi >> 5] |= 1u << (bi & 31);
            if (lane == 0) sel[t * k + kk] = bi;
        }
        __syncwarp();
    }
    if (lane == 0) {
        float s = 0.0f;
        for (int kk = 0; kk < k; ++kk) s += trn::sigm(l[sel[t * k + kk]]);
        s = fmaxf(s, 1e-20f);
        for (int kk = 0; kk < k; ++kk) w[t * k + kk] = trn::sigm(l[sel[t * k + kk]]) / s * scale;
    }
}
// gl [T][E] (written in full) from gw [T][k]
extern "C" __global__ void tr_topk_b(const float* logits, const int* sel, const float* gw, float* gl, int E, int k, float scale, int T) {
    const int t = blockIdx.x;
    for (int e = threadIdx.x; e < E; e += blockDim.x) gl[(size_t)t * E + e] = 0.0f;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f, gp = 0.0f;
        for (int kk = 0; kk < k; ++kk) {
            const float p = trn::sigm(logits[(size_t)t * E + sel[t * k + kk]]);
            s += p;
            gp += gw[t * k + kk] * p;
        }
        s = fmaxf(s, 1e-20f);
        for (int kk = 0; kk < k; ++kk) {
            const int e = sel[t * k + kk];
            const float p = trn::sigm(logits[(size_t)t * E + e]);
            const float g = scale / s * (gw[t * k + kk] - gp / s);
            gl[(size_t)t * E + e] = g * p * (1.0f - p);
        }
    }
}

// ---- experts ----
// Group the routed (token, slot) pairs sel [n] by expert (E <= 128): perm (pairs in expert order; the order within an
// expert does not matter, every row is computed on its own), inv (pair -> row), offs [E + 2] (row offsets, offs[E + 1] =
// number of tiles) and the row tiles of 64 (expert, first row) for the grouped matmuls. One block of 1024 threads.
extern "C" __global__ void tr_route_sort(const int* sel, int n, int E, int* perm, int* inv, int* offs, int2* tiles) {
    __shared__ int cnt[128], cur[128], tst[128];
    for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&cnt[sel[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int s = 0, ts = 0;
        for (int e = 0; e < E; ++e) {
            offs[e] = s;
            cur[e] = s;
            tst[e] = ts;
            s += cnt[e];
            ts += (cnt[e] + 63) / 64;
        }
        offs[E] = s;
        offs[E + 1] = ts;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int p = atomicAdd(&cur[sel[i]], 1);
        perm[p] = i;
        inv[i] = p;
    }
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        for (int m = 0; m < cnt[e]; m += 64) tiles[tst[e] + m / 64] = make_int2(e, m);
}
// out[r] = bf16(src[pair[r] / k]) for the rows routed to one expert (pair = t * k + slot)
extern "C" __global__ void tr_gather(const float* src, const int* pair, int k, int n, int D, __nv_bfloat16* out) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)n * D) return;
    const int r = (int)(i / D), d = (int)(i % D);
    out[i] = __float2bfloat16(src[(size_t)(pair[r] / k) * D + d]);
}
// h = beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb), gu [n][2F] (gate first)
extern "C" __global__ void tr_situ_f(const float* gu, int F, __nv_bfloat16* h, float beta, float lb, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * F) return;
    const long long r = i / F, c = i % F;
    const float g = gu[r * 2 * F + c], u = gu[r * 2 * F + F + c];
    h[i] = __float2bfloat16(beta * tanhf(g / beta) * trn::sigm(g) * lb * tanhf(u / lb));
}
// gh: gradient of h before the routing weight (row r carries pair perm[r], weight w[perm[r]])
extern "C" __global__ void tr_situ_b(const float* gu, const float* ghu, const int* perm, const float* wts, int F, __nv_bfloat16* ggu, float beta, float lb,
                                     long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * F) return;
    const long long r = i / F, c = i % F;
    const float wr = wts[perm[r]];
    const float* gh = ghu;
    const float g = gu[r * 2 * F + c], u = gu[r * 2 * F + F + c];
    const float tg = tanhf(g / beta), s = trn::sigm(g), tu = tanhf(u / lb);
    const float A = beta * tg * s, B = lb * tu;
    const float dA = (1.0f - tg * tg) * s + beta * tg * s * (1.0f - s), dB = 1.0f - tu * tu;
    ggu[r * 2 * F + c] = __float2bfloat16(wr * gh[i] * B * dA);
    ggu[r * 2 * F + F + c] = __float2bfloat16(wr * gh[i] * A * dB);
}
// routing weight gradient gw[perm[r]] = ghu[r] . h[r] (= gy . expert output); one warp per row
extern "C" __global__ void tr_moe_gw(const float* ghu, const __nv_bfloat16* h, const int* perm, float* gw, int F, int n) {
    const int r = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= n) return;
    float a = 0.0f;
    for (int c = lane; c < F; c += 32) a += ghu[(size_t)r * F + c] * __bfloat162float(h[(size_t)r * F + c]);
    a = trn::wsum(a);
    if (lane == 0) gw[perm[r]] = a;
}
// y[t] = sum_slot w[t][slot] Yp[inv[t * k + slot]]   (Yp rows in expert order)
extern "C" __global__ void tr_moe_comb(const float* Yp, const int* inv, const float* w, float* y, int D, int k) {
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < k; ++s) a += w[t * k + s] * Yp[(size_t)inv[t * k + s] * D + d];
        y[(size_t)t * D + d] = a;
    }
}
// gYp[inv[t k + s]] = bf16(w gy[t]); gw[t][s] = gy[t] . Yp[inv[t k + s]]
extern "C" __global__ void tr_moe_comb_b(const float* Yp, const int* inv, const float* w, const float* gy, __nv_bfloat16* gYp, float* gw, int D, int k) {
    const int t = blockIdx.x;
    for (int s = 0; s < k; ++s) {
        const size_t row = (size_t)inv[t * k + s];
        float a = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float g = gy[(size_t)t * D + d];
            a += g * Yp[row * D + d];
            gYp[row * D + d] = __float2bfloat16(w[t * k + s] * g);
        }
        a = trn::bsum(a);
        if (threadIdx.x == 0) gw[t * k + s] = a;
    }
}
// gf[t] += sum_s gXp[inv[t k + s]]
extern "C" __global__ void tr_moe_gsum(const float* gXp, const int* inv, float* gf, int D, int k) {
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < k; ++s) a += gXp[(size_t)inv[t * k + s] * D + d];
        gf[(size_t)t * D + d] += a;
    }
}

// ---- loss: logits c = cap tanh(z / cap) over vocabulary chunks; z [T][ldz], chunk columns [v0, v0 + n) ----
// pass 1: running max mx and sum se of exp(c - mx), target logit zt (rows with tgt < 0 skipped); block per row
extern "C" __global__ void tr_ce1(const float* z, int ldz, int n, int v0, float cap, const int* tgt, float* mx, float* se, float* zt) {
    const int t = blockIdx.x;
    if (tgt[t] < 0) return;
    const float* zr = z + (size_t)t * ldz;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, cap * tanhf(zr[j] / cap));
    m = trn::bmax(m);
    float s = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) s += __expf(cap * tanhf(zr[j] / cap) - m);
    s = trn::bsum(s);
    if (threadIdx.x == 0) {
        const float om = mx[t], nm = fmaxf(om, m);
        se[t] = se[t] * __expf(om - nm) + s * __expf(m - nm);
        mx[t] = nm;
        const int tg = tgt[t] - v0;
        if (tg >= 0 && tg < n) zt[t] = cap * tanhf(zr[tg] / cap);
    }
}
// pass 2: gz = wt (softmax - onehot) (1 - tanh^2(z / cap)) as bf16 [T][ldg]
extern "C" __global__ void tr_ce2(const float* z, int ldz, int n, int v0, float cap, const int* tgt, const float* mx, const float* se, const float* wt,
                                  __nv_bfloat16* gz, int ldg) {
    const int t = blockIdx.x;
    const float* zr = z + (size_t)t * ldz;
    __nv_bfloat16* gr = gz + (size_t)t * ldg;
    if (tgt[t] < 0) {
        for (int j = threadIdx.x; j < n; j += blockDim.x) gr[j] = __float2bfloat16(0.0f);
        return;
    }
    const float m = mx[t], is = 1.0f / se[t], w = wt[t];
    const int tg = tgt[t] - v0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float th = tanhf(zr[j] / cap);
        const float p = __expf(cap * th - m) * is - (j == tg ? 1.0f : 0.0f);
        gr[j] = __float2bfloat16(w * p * (1.0f - th * th));
    }
}

// ---- AdamW on a flat parameter array ----
extern "C" __global__ void tr_adamw(float* p, const float* g, float* m, float* v, long long n, float lr, float b1, float b2, float eps, float wd, float bc1,
                                    float bc2, float gscale) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = g[i] * gscale;
    m[i] = b1 * m[i] + (1.0f - b1) * gi;
    v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
    p[i] -= lr * ((m[i] / bc1) / (sqrtf(v[i] / bc2) + eps) + wd * p[i]);
}
// sum of squares (gradient norm): out[0] += sum x^2
extern "C" __global__ void tr_sumsq(const float* x, long long n, float* out) {
    float s = 0.0f;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) s += x[i] * x[i];
    s = trn::bsum(s);
    if (threadIdx.x == 0) atomicAdd(out, s);
}
