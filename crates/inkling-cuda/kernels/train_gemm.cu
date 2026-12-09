// Training (inkling train): weights dequantized to bf16 and one batched bf16 tensor-core GEMM for every matmul of
// the forward and backward passes. Needs compute capability 8.0+ (bf16 mma); on older GPUs the kernels do nothing
// and the host refuses to train.
#include "codecs.cuh"
#include <cuda_bf16.h>
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#include <mma.h>
#define TR_BF16_MMA 1
#endif

namespace trn {

// kind of a weight matrix for tr_deq
enum : int { K_Q8R = 0, K_NVFP4R = 1, K_NATIVE = 2, K_SPLIT = 3, K_F32 = 4, K_F16 = 5, K_BF16 = 6 };

__device__ __forceinline__ float ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 15, m = x & 7;
    return e == 0 ? m * 0.001953125f : (1.0f + m * 0.125f) * exp2f((float)(e - 7));
}
// ue4m3 scale times 0.5 (the e2m1 table above is doubled), without exp2f
__device__ __forceinline__ float ue4m3h(uint32_t x) {
    const uint32_t e = (x >> 3) & 15, m = x & 7;
    if (x == 0 || x == 0x7F) return 0.0f;
    return e == 0 ? m * 0.0009765625f : __uint_as_float(((e + 119) << 23) | (m << 20));
}
__constant__ float E2M1X2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// the 32 values of group g of row `row` (K values per row) into v
__device__ __forceinline__ void group32(int kind, int fmt, const uint8_t* qs, const uint8_t* sc, size_t row, int K, int g, float* v) {
    if (kind == K_Q8R) {
        const int8_t* q = reinterpret_cast<const int8_t*>(qs) + row * K + 32 * g;
        const float d = __half2float(reinterpret_cast<const __half*>(sc)[row * (K / 32) + g]);
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = d * q[i];
    } else if (kind == K_NVFP4R) {
        // block b = g / 2 (64 values): 32 qs bytes, 4 ue4m3 scales (one per 16); this group = sub-blocks 2h, 2h + 1.
        // e2m1 magnitudes x2 {0,1,2,3,4,6,8,12} by byte permute (a constant-memory table serializes divergent lanes)
        const int b = g >> 1, h = g & 1;
        const uint8_t* q = qs + (row * (K / 64) + b) * 32;
        const uint16_t s2 = *reinterpret_cast<const uint16_t*>(sc + (row * (K / 64) + b) * 4 + 2 * h);
#pragma unroll
        for (int ss = 0; ss < 2; ++ss) {
            const int sb = 2 * h + ss;
            const float d = ue4m3h((s2 >> (8 * ss)) & 255);
            const uint2 w = *reinterpret_cast<const uint2*>(q + 8 * sb);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t byte = ((j < 4 ? w.x : w.y) >> (8 * (j & 3))) & 255;
                const uint32_t lo = byte & 15, hi = byte >> 4;
                const float ml = (float)(__byte_perm(0x03020100u, 0x0C080604u, lo & 7) & 255);
                const float mh = (float)(__byte_perm(0x03020100u, 0x0C080604u, hi & 7) & 255);
                v[16 * ss + j] = (lo & 8 ? -ml : ml) * d;
                v[16 * ss + j + 8] = (hi & 8 ? -mh : mh) * d;
            }
        }
    } else if (kind == K_F32 || kind == K_F16 || kind == K_BF16) {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const size_t at = row * K + 32 * g + i;
            v[i] = kind == K_F32 ? reinterpret_cast<const float*>(qs)[at]
                 : kind == K_F16 ? __half2float(reinterpret_cast<const __half*>(qs)[at])
                                 : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(qs)[at]);
        }
    } else if (kind == K_NATIVE && fmt == 8) {
        // Q8_0 in its GGUF blocks (34 bytes: f16 d, 32 int8)
        const uint8_t* blk = qs + row * (size_t)(K / 32) * 34 + 34 * g;
        const float d = __half2float(__ushort_as_half((uint16_t)(blk[0] | (blk[1] << 8))));
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = d * (int8_t)blk[2 + i];
    } else {
        cdc::G32 r;
        if (kind == K_SPLIT) {
            r = cdc::g32x(fmt, cdc::rowp(fmt, qs, sc, row, K), g);
        } else {
            r = cdc::g32(fmt, qs + row * cdc::row_bytes(fmt, K), g);
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int q = (int)(int8_t)((r.q[i >> 2] >> (8 * (i & 3))) & 255);
            v[i] = (i < 16 ? r.s0 : r.s1) * q - r.m;
        }
    }
}
}  // namespace trn

// W rows [row0, row0 + rows) of a K-column matrix -> bf16 out[r][k] (ld K), times scale[e] when given (experts: the
// matrix is expert e of a [E][rows][K] tensor, row0 = e * rows). One thread per group of 32.
extern "C" __global__ void tr_deq(int kind, int fmt, const uint8_t* qs, const uint8_t* sc, const float* scale, int e, int row0, int rows,
                                  int K, __nv_bfloat16* out) {
    const int groups = K / 32;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * groups) return;
    const int r = (int)(i / groups), g = (int)(i % groups);
    float v[32];
    trn::group32(kind, fmt, qs, sc, (size_t)(row0 + r), K, g, v);
    const float s = scale ? scale[e] : 1.0f;
    __nv_bfloat16* o = out + (size_t)r * K + 32 * g;
#pragma unroll
    for (int j = 0; j < 32; ++j) o[j] = __float2bfloat16(v[j] * s);
}

// f32 [rows][cols] (ld lds) -> bf16 [rows][cols] (ld ldd)
extern "C" __global__ void tr_cvt(const float* src, int lds, __nv_bfloat16* dst, int ldd, int rows, int cols) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols) return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    dst[(size_t)r * ldd + c] = __float2bfloat16(src[(size_t)r * lds + c]);
}

// C[z][m][n] = alpha * sum_k A(m, k) B(n, k) + beta * C, with A(m, k) = TA ? A[k * lda + m] : A[m * lda + k] and B
// likewise; batch z: A + (z / adiv) * sa, B + (z / bdiv) * sb, C + z * sc. bf16 inputs, f32 accumulate and output.
// 64 x 64 tiles, 4 warps of 32 x 32, k-steps of 32.
// Attention shapes (causal, sliding window swa > 0) skip work that only meets masked entries:
//   mode 1: C[i][j] scores: tiles with every j > i (or every j outside the window) are not computed (left as they are);
//   mode 2: reduction over keys j for query rows i = m: k limited to the window of the tile's rows;
//   mode 3: reduction over queries i for key rows j = m: likewise.
// nsplit > 1 splits the reduction: blockIdx.z = batch * nsplit + split, and each split writes its own C slice
// (C + blockIdx.z * sc), to be summed afterwards.
template <bool TA, bool TB>
__device__ __forceinline__ void tr_gemm_body(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C, int M, int N, int K, int lda, int ldb,
                                             int ldc, long long sa, long long sb, long long sc, int adiv, int bdiv, float alpha, float beta, int mode,
                                             int swa, int nsplit) {
#ifdef TR_BF16_MMA
    using namespace nvcuda;
    constexpr int BM = 64, BN = 64, BK = 32, LD = BK + 8;
    __shared__ __align__(32) __nv_bfloat16 As[BM * LD];
    __shared__ __align__(32) __nv_bfloat16 Bs[BN * LD];
    __shared__ __align__(32) float Cs[BM * BN];
    const int z = blockIdx.z / nsplit, split = blockIdx.z % nsplit;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    if (mode == 1 && (n0 > m0 + BM - 1 || (swa > 0 && n0 + BN - 1 < m0 - swa + 1))) return;
    int kb = 0, ke = K;
    if (mode == 2) {
        ke = min(K, m0 + BM);
        if (swa > 0) kb = max(0, m0 - swa + 1);
    } else if (mode == 3) {
        kb = m0;
        if (swa > 0) ke = min(K, m0 + BM - 1 + swa);
    }
    kb = kb / BK * BK;
    if (nsplit > 1) {
        const int chunk = ((ke - kb + nsplit - 1) / nsplit + BK - 1) / BK * BK;
        kb = kb + split * chunk;
        ke = min(ke, kb + chunk);
    }
    A += (long long)(z / adiv) * sa;
    B += (long long)(z / bdiv) * sb;
    C += (long long)blockIdx.z * sc;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);
    for (int k0 = kb; k0 < ke; k0 += BK) {
        // stage the tiles: consecutive threads read consecutive addresses of either layout
#pragma unroll
        for (int it = 0; it < BM * BK / 128; ++it) {
            const int idx = tid + 128 * it;
            int m, k;
            if (TA) { k = idx / BM; m = idx % BM; } else { m = idx / BK; k = idx % BK; }
            const int gm = m0 + m, gk = k0 + k;
            As[m * LD + k] = (gm < M && gk < ke) ? (TA ? A[(long long)gk * lda + gm] : A[(long long)gm * lda + gk]) : zero;
        }
#pragma unroll
        for (int it = 0; it < BN * BK / 128; ++it) {
            const int idx = tid + 128 * it;
            int n, k;
            if (TB) { k = idx / BN; n = idx % BN; } else { n = idx / BK; k = idx % BK; }
            const int gn = n0 + n, gk = k0 + k;
            Bs[n * LD + k] = (gn < N && gk < ke) ? (TB ? B[(long long)gk * ldb + gn] : B[(long long)gn * ldb + gk]) : zero;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], As + (wm + 16 * i) * LD + kk, LD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], Bs + (wn + 16 * j) * LD + kk, LD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::store_matrix_sync(Cs + (wm + 16 * i) * BN + wn + 16 * j, acc[i][j], BN, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += 128) {
        const int m = idx / BN, n = idx % BN, gm = m0 + m, gn = n0 + n;
        if (gm < M && gn < N) {
            float* c = C + (long long)gm * ldc + gn;
            *c = alpha * Cs[idx] + (beta != 0.0f ? beta * *c : 0.0f);
        }
    }
#endif
}

#define TR_GEMM(name, ta, tb)                                                                                                        \
    extern "C" __global__ void __launch_bounds__(128) name(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C, int M, int N, int K,     \
                                                           int lda, int ldb, int ldc, long long sa, long long sb, long long sc, int adiv, \
                                                           int bdiv, float alpha, float beta, int mode, int swa, int nsplit) {                                         \
        tr_gemm_body<ta, tb>(A, B, C, M, N, K, lda, ldb, ldc, sa, sb, sc, adiv, bdiv, alpha, beta, mode, swa, nsplit);                                 \
    }
TR_GEMM(tr_gemm00, false, false)
TR_GEMM(tr_gemm01, false, true)
TR_GEMM(tr_gemm10, true, false)
TR_GEMM(tr_gemm11, true, true)

// Matmul with a quantized weight decoded while staging (no bf16 copy of the weight), grouped over experts:
//   TB = 0:  C[m][n] = alpha sum_k A[m][k] W[n][k] + beta C      (forward: x W^T; reduction over the K columns of W)
//   TB = 1:  C[m][n] = alpha sum_k A[m][k] W[k][n] + beta C      (backward: g W; reduction over the rows of W)
// W rows start at row0 + z * erows for group z (expert z of [E][erows][wk]); the rows of A and C of group z are
// [offs[z], offs[z + 1]) (offs null: one group of M rows). wk (the row length of W) must be a multiple of 64; A and C
// row-major bf16 / f32 with lda a multiple of 8. scale (per expert) multiplies W. Kred = reduction length, N = outputs.
// Tile BM x BN (BM * BN = 4096: 4 warps of 32 x 32), k-steps of 64. Raw weight loads are issued before the matrix
// multiplies of the current step and decoded after them, into the other of two staging buffers.
template <bool TB, int BM, int BN>
__device__ __forceinline__ void tr_qgemm_body(int kind, int fmt, const uint8_t* qs, const uint8_t* sc, const float* scale, int e0, int row0, int erows,
                                              int wk, const __nv_bfloat16* A, int lda, float* C, int ldc, const int* offs, int M, int N, int Kred,
                                              float alpha, float beta, int nsplit, const int2* tiles, const int* ntiles) {
#ifdef TR_BF16_MMA
    using namespace nvcuda;
    constexpr int BK = 64, LD = BK + 8;
    constexpr int LDB = TB ? BN + 8 : LD;                 // Bs is [BN][k] (NT) or [k][BN] (TB)
    constexpr int BS = TB ? BK * LDB : BN * LDB;
    constexpr int NA = BM * BK / 8 / 128;                 // 8-wide A loads per thread
    constexpr int NG = BN * BK / 32 / 128;                // groups of 32 weights decoded per thread
    constexpr int WN = BN / 32;                           // warps along n
    constexpr int STAGE = BM * LD + BS, EPI = BM * BN * 4;
    // two staging buffers (decode into one while the tensor cores read the other); the epilogue's f32 tile reuses them
    __shared__ __align__(32) unsigned char smem[4 * STAGE > EPI ? 4 * STAGE : EPI];
    __nv_bfloat16* const stage0 = reinterpret_cast<__nv_bfloat16*>(smem);
    float* Cs = reinterpret_cast<float*>(smem);
    // nsplit > 1 (one group only): blockIdx.z = split of the reduction, writing C slice z of [nsplit][M][ldc].
    // tiles (grouped): blockIdx.y picks (group, first row) from the list tr_route_sort built, *ntiles entries
    int z = nsplit > 1 ? 0 : blockIdx.z, m0 = blockIdx.y * BM;
    if (tiles) {
        if ((int)blockIdx.y >= *ntiles) return;
        const int2 tl = tiles[blockIdx.y];
        z = tl.x;
        m0 = tl.y;
    }
    int kb = 0, ke = Kred;
    if (nsplit > 1) {
        const int chunk = (Kred / 64 + nsplit - 1) / nsplit * 64;
        kb = blockIdx.z * chunk;
        ke = min(Kred, kb + chunk);
        C += (long long)blockIdx.z * M * ldc;
    }
    int mbase = 0, mcount = M;
    if (offs) {
        mbase = offs[z];
        mcount = offs[z + 1] - mbase;
    }
    const int n0 = blockIdx.x * BN;
    if (m0 >= mcount) return;
    const int rbase = row0 + z * erows;
    const float wsc = scale ? scale[offs ? z : e0] : 1.0f;
    A += (long long)mbase * lda;
    C += (long long)mbase * ldc;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int wm = (warp / WN) * 32, wn = (warp % WN) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    uint4 ra[NA];
    // raw weights of a group: Q8R 32 bytes + f16 scale, NVFP4R 16 bytes + 2 scales, other formats decoded at load time
    uint4 raw[NG][4];
    uint32_t rs[NG];
    bool rok[NG];
    // group gi of the W tile: NT: row gi / 2 (n), column half gi % 2; TB: row gi / (BN / 32) (k), column group gi % (BN / 32)
    auto grow = [&](int gi) { return TB ? gi / (BN / 32) : gi >> 1; };
    auto gcol = [&](int gi) { return TB ? gi % (BN / 32) : gi & 1; };
    // issue the global loads of the tile at k0 (no use of the data yet, so they overlap the matrix multiplies)
    auto load = [&](int k0) {
#pragma unroll
        for (int it = 0; it < NA; ++it) {
            const int idx = tid + 128 * it, m = idx >> 3, kc = (idx & 7) * 8;
            const int gm = m0 + m, gk = k0 + kc;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (gm < mcount) {
                const __nv_bfloat16* src = A + (long long)gm * lda + gk;
                if (gk + 8 <= Kred) {
                    v = *reinterpret_cast<const uint4*>(src);
                } else {
                    __nv_bfloat16 t[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) t[i] = gk + i < Kred ? src[i] : __float2bfloat16(0.0f);
                    v = *reinterpret_cast<uint4*>(t);
                }
            }
            ra[it] = v;
        }
#pragma unroll
        for (int it = 0; it < NG; ++it) {
            const int gi = tid + 128 * it, r = grow(gi), c = gcol(gi);
            size_t row;
            int g;
            if (!TB) {
                rok[it] = n0 + r < N && k0 + 32 * c < Kred;
                row = (size_t)(rbase + n0 + r);
                g = (k0 >> 5) + c;
            } else {
                rok[it] = k0 + r < Kred && n0 + 32 * c < N;
                row = (size_t)(rbase + k0 + r);
                g = (n0 >> 5) + c;
            }
            if (!rok[it]) continue;
            if (kind == trn::K_Q8R) {
                const uint4* q = reinterpret_cast<const uint4*>(qs + row * wk + 32 * g);
                raw[it][0] = q[0];
                raw[it][1] = q[1];
                rs[it] = reinterpret_cast<const uint16_t*>(sc)[row * (wk / 32) + g];
            } else if (kind == trn::K_NVFP4R) {
                const size_t blk = row * (wk / 64) + (g >> 1);
                raw[it][0] = *reinterpret_cast<const uint4*>(qs + blk * 32 + 16 * (g & 1));
                rs[it] = *reinterpret_cast<const uint16_t*>(sc + blk * 4 + 2 * (g & 1));
            } else {
                float v[32];
                trn::group32(kind, fmt, qs, sc, row, wk, g, v);
                __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(raw[it]);
#pragma unroll
                for (int i = 0; i < 16; ++i) o[i] = __floats2bfloat162_rn(v[2 * i] * wsc, v[2 * i + 1] * wsc);
            }
        }
    };
    // registers -> staging buffer `st` (decoding the weights)
    auto store = [&](__nv_bfloat16* st) {
        __nv_bfloat16* as = st;
        __nv_bfloat16* bs = st + BM * LD;
#pragma unroll
        for (int it = 0; it < NA; ++it) {
            const int idx = tid + 128 * it;
            *reinterpret_cast<uint4*>(as + (idx >> 3) * LD + (idx & 7) * 8) = ra[it];
        }
#pragma unroll
        for (int it = 0; it < NG; ++it) {
            const int gi = tid + 128 * it;
            uint4* dst = reinterpret_cast<uint4*>(bs + grow(gi) * LDB + 32 * gcol(gi));
            __nv_bfloat162 o[16];
            if (!rok[it]) {
#pragma unroll
                for (int i = 0; i < 16; ++i) o[i] = __floats2bfloat162_rn(0.0f, 0.0f);
            } else if (kind == trn::K_Q8R) {
                const float d = __half2float(__ushort_as_half((uint16_t)rs[it])) * wsc;
                const uint32_t* w = reinterpret_cast<const uint32_t*>(raw[it]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t x = w[i];
                    o[2 * i] = __floats2bfloat162_rn((float)(int8_t)(x & 255) * d, (float)(int8_t)((x >> 8) & 255) * d);
                    o[2 * i + 1] = __floats2bfloat162_rn((float)(int8_t)((x >> 16) & 255) * d, (float)(int8_t)(x >> 24) * d);
                }
            } else if (kind == trn::K_NVFP4R) {
                const uint32_t* w = reinterpret_cast<const uint32_t*>(raw[it]);
#pragma unroll
                for (int ss = 0; ss < 2; ++ss) {
                    const float d = trn::ue4m3h((rs[it] >> (8 * ss)) & 255) * wsc;
                    float v[16];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t byte = (w[2 * ss + (j >> 2)] >> (8 * (j & 3))) & 255;
                        const uint32_t lo = byte & 15, hi = byte >> 4;
                        const float ml = (float)(__byte_perm(0x03020100u, 0x0C080604u, lo & 7) & 255);
                        const float mh = (float)(__byte_perm(0x03020100u, 0x0C080604u, hi & 7) & 255);
                        v[j] = (lo & 8 ? -ml : ml) * d;
                        v[j + 8] = (hi & 8 ? -mh : mh) * d;
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[8 * ss + i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
                }
            } else {
                const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(raw[it]);
#pragma unroll
                for (int i = 0; i < 16; ++i) o[i] = src[i];
            }
            const uint4* ov = reinterpret_cast<const uint4*>(o);
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[i] = ov[i];
        }
    };
    load(kb);
    store(stage0);
    __syncthreads();
    int cur = 0;
    for (int k0 = kb; k0 < ke; k0 += BK) {
        const bool next = k0 + BK < ke;
        if (next) load(k0 + BK);
        const __nv_bfloat16* As = stage0 + cur * STAGE;
        const __nv_bfloat16* Bs = As + BM * LD;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], As + (wm + 16 * i) * LD + kk, LD);
            if (!TB) {  // Bs[n][k]
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], Bs + (wn + 16 * j) * LDB + kk, LDB);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
            } else {  // Bs[k][n]
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fb[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], Bs + kk * LDB + wn + 16 * j, LDB);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
            }
        }
        if (next) store(stage0 + (cur ^ 1) * STAGE);
        __syncthreads();
        cur ^= 1;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::store_matrix_sync(Cs + (wm + 16 * i) * BN + wn + 16 * j, acc[i][j], BN, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < BM * BN; idx += 128) {
        const int m = idx / BN, n = idx % BN, gm = m0 + m, gn = n0 + n;
        if (gm < mcount && gn < N) {
            float* c = C + (long long)gm * ldc + gn;
            *c = alpha * Cs[idx] + (beta != 0.0f ? beta * *c : 0.0f);
        }
    }
#endif
}

#define TR_QGEMM(name, tb, bm, bn)                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(128)                                                                                               \
        name(int kind, int fmt, const uint8_t* qs, const uint8_t* sc, const float* scale, int e0, int row0, int erows, int wk,                     \
             const __nv_bfloat16* A, int lda, float* C, int ldc, const int* offs, int M, int N, int Kred, float alpha, float beta, int nsplit,     \
             const int2* tiles, const int* ntiles) {     \
        tr_qgemm_body<tb, bm, bn>(kind, fmt, qs, sc, scale, e0, row0, erows, wk, A, lda, C, ldc, offs, M, N, Kred, alpha, beta, nsplit, tiles, ntiles);           \
    }
TR_QGEMM(tr_qgemm_nt, false, 64, 64)
TR_QGEMM(tr_qgemm_tb, true, 64, 64)
