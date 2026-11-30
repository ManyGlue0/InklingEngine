// LoRA adapters applied at runtime (--lora): y += scale * B (A x) on top of a projection the matvec / GEMM already
// wrote. x is the projection's own q8_1 input, so the adapter sees exactly what the base matrix sees. A merge into
// the quantized weights would not work: the adapters' deltas are a few percent of one Q8_0 step and round away.

#include "common.cuh"

struct LoraSeg {
    const __half* a;   // [r][K]
    const __half* b;   // B transposed: [r][n]
    const int8_t* xq;  // [T][K]
    const float* xd;   // [T][K/32]
    float* y;          // y[t * ldy + row]
    int n;
    int ldy;
};
struct LoraArgs {
    LoraSeg s[4];
    float* u;  // scratch [T][4][r]
    int nseg;
    int K;
    int r;
    float scale;
};

// u[t][seg][j] = A_seg[j] . x_seg[t]. Grid (nseg, r, T), 128 threads: a block per row, the 4 warps split K, so a
// lane makes one or two 16-value loads (latency, not bandwidth, is what these tiny products cost).
INK_EXTERN void __launch_bounds__(128) ink_lora_a(LoraArgs a) {
    __shared__ float part[4];
    const LoraSeg& s = a.s[blockIdx.x];
    const int j = blockIdx.y, t = blockIdx.z, K = a.K, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int8_t* xq = s.xq + (size_t)t * K;
    const float* xd = s.xd + (size_t)t * (K / 32);
    const uint4* ar = reinterpret_cast<const uint4*>(s.a + (size_t)j * K);
    float acc = 0.0f;
#pragma unroll 2
    for (int c = threadIdx.x; c < K / 16; c += 128) {
        const int4 x = *reinterpret_cast<const int4*>(xq + 16 * c);
        const uint4 w0 = __ldcs(ar + 2 * c), w1 = __ldcs(ar + 2 * c + 1);  // streaming: keep L2 for the model
        const int8_t* xb = reinterpret_cast<const int8_t*>(&x);
        const __half2* h0 = reinterpret_cast<const __half2*>(&w0);
        const __half2* h1 = reinterpret_cast<const __half2*>(&w1);
        float p = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 a0 = __half22float2(h0[e]), a1 = __half22float2(h1[e]);
            p = fmaf(a0.x, xb[2 * e], fmaf(a0.y, xb[2 * e + 1], p));
            p = fmaf(a1.x, xb[8 + 2 * e], fmaf(a1.y, xb[8 + 2 * e + 1], p));
        }
        acc = fmaf(p, xd[c >> 1], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) part[w] = acc;
    __syncthreads();
    if (threadIdx.x == 0) a.u[((size_t)t * 4 + blockIdx.x) * a.r + j] = part[0] + part[1] + part[2] + part[3];
}

// y[t][row] += scale * B_seg[row] . u[t][seg] for T tokens. Grid (ceil(max n / 256), nseg, ceil(T / 16)), 256
// threads: a thread per row keeps its B row (R = 32 or 64 values, zero past r; B is stored transposed, so the warp's
// loads are coalesced and all in flight together) in registers for a tile of up to 16 tokens.
template <int R>
__device__ __forceinline__ void lora_b(const LoraArgs& a, int T) {
    constexpr int TT = 16;
    __shared__ float us[TT][R];
    const LoraSeg& s = a.s[blockIdx.y];
    const int t0 = blockIdx.z * TT, nt = min(TT, T - t0), r = a.r;
    // zeros past r: the products below run over all R (0 * uninitialized could be NaN)
    for (int i = threadIdx.x; i < nt * R; i += 256) {
        const int tt = i / R, j = i % R;
        us[tt][j] = j < r ? a.u[((size_t)(t0 + tt) * 4 + blockIdx.y) * r + j] : 0.0f;
    }
    __syncthreads();
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (row >= s.n) return;
    float b[R];
#pragma unroll
    for (int j = 0; j < R; ++j) b[j] = j < r ? __half2float(s.b[(size_t)j * s.n + row]) : 0.0f;
    for (int tt = 0; tt < nt; ++tt) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < R; ++j) acc = fmaf(b[j], us[tt][j], acc);
        s.y[(size_t)(t0 + tt) * s.ldy + row] += a.scale * acc;
    }
}
INK_EXTERN void __launch_bounds__(256) ink_lora_b32(LoraArgs a, int T) { lora_b<32>(a, T); }
INK_EXTERN void __launch_bounds__(256) ink_lora_b64(LoraArgs a, int T) { lora_b<64>(a, T); }

// Short chains (decode, verify): y[t][row] += scale * B_seg[row] . u[t][seg], a thread per row and token.
// Grid (ceil(max n / 256), nseg, T), 256 threads.
INK_EXTERN void __launch_bounds__(256) ink_lora_b1(LoraArgs a) {
    __shared__ float us[64];
    const LoraSeg& s = a.s[blockIdx.y];
    const int t = blockIdx.z;
    if (threadIdx.x < a.r) us[threadIdx.x] = a.u[((size_t)t * 4 + blockIdx.y) * a.r + threadIdx.x];
    __syncthreads();
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (row >= s.n) return;
    float acc = 0.0f;
#pragma unroll 32
    for (int j = 0; j < a.r; ++j) acc = fmaf(__half2float(s.b[(size_t)j * s.n + row]), us[j], acc);
    s.y[(size_t)t * s.ldy + row] += a.scale * acc;
}
