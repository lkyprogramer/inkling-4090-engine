// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//
// Qwen4-35B-A3B (`qwen4_moe` text model) operations that the Qwen3.5 kernels (qwen.cu) do not cover:
// the four-stream gated residual (Q4-05), the PLE layer (Q4-05), the sigmoid-gated GDN norm
// (Q4-06), the QSA indexer and the attention over its kept positions (Q4-07), and the MoE
// router, expert plumbing and combine (Q4-08). Maths follows crates/model/src/qwen4/*_ref.rs,
// which transcribe transformers 4906c77. Every activation is f32 and every reduction
// accumulates in f32 (profile Q4-W4A16-REF: weights are dequantised exactly by the GEMV, the
// activations are not rounded). Buffers are token-major ([t][...]); T tokens per launch. RMSNorm
// weights arrive with the model's 1 + w already applied. Parameter lists are mirrored by
// crates/kernels/src/qwen4.rs.

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;\n griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT() do {} while (0)
#endif

typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// Sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the total.
__device__ float block_sum(float v) {
    __shared__ float part[32];
    __shared__ float total;
    v = warp_sum(v);
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = lane < (blockDim.x >> 5) ? part[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) total = t;
    }
    __syncthreads();
    return total;
}
__device__ __forceinline__ float bf16f(u16 b) { return __uint_as_float((unsigned)b << 16); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// KV-3 (ASTRAL_Q4_LAZY): the rows table of a verify whose rows may belong to several conversations: RowT[8], then SegT[4] (one per
// conversation, unused ones all 0). Every conversation's state has the same layout, so a kernel gets a state buffer as its offset from
// the state's base and the base from the row. New rows: r0 .. r0 + n at positions pos ..; the rows kept of the verify before, whose
// updates of the recurrent state are still to be made: k0 .. k0 + k of that verify's record.
struct RowT { u64 base; unsigned pos, seg; };
struct SegT { u64 base; unsigned pos, r0, n, k0, k, pad; };
#define KV3_ROWS 8
__device__ __forceinline__ const SegT& seg_at(const void* tab, unsigned s) {
    return reinterpret_cast<const SegT*>(reinterpret_cast<const RowT*>(tab) + KV3_ROWS)[s];
}
// The position of row t and a state buffer of its conversation: TB, from the table (in the place of the position word), else pos_p[0] + t.
template <bool TB> __device__ __forceinline__ unsigned row_pos(const int* pos_p, unsigned t) {
    return TB ? reinterpret_cast<const RowT*>(pos_p)[t].pos : (unsigned)pos_p[0] + t;
}
template <bool TB, class T> __device__ __forceinline__ T* row_ptr(T* p, const int* pos_p, unsigned t) {
    return TB ? reinterpret_cast<T*>(reinterpret_cast<const RowT*>(pos_p)[t].base + reinterpret_cast<u64>(p)) : p;
}
// E4M3FN (bias 7, 3 mantissa bits, no infinities, 0x7F / 0xFF NaN).
__device__ __forceinline__ float e4m3fn(u8 b) {
    const unsigned e = (b >> 3) & 15u, m = b & 7u;
    float v;
    if (e == 15u && m == 7u) v = __int_as_float(0x7fc00000);
    else if (e == 0u) v = (float)m * 0.001953125f;   // m / 8 * 2^-6
    else v = ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
    return (b & 0x80u) ? -v : v;
}

// x += y over n values.
extern "C" __global__ void astral_q4_add(float* __restrict__ x, const float* __restrict__ y, u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) x[i] += y[i];
}

// L4 (ASTRAL_Q4_SNAP_BATCH=1): copies a list of chunks, one per block; desc holds [chunk][dst, src, 16-byte units]. The speculative
// snapshot / restore of the GDN and PLE state in one launch instead of one cuMemcpyDtoDAsync per buffer (the same bytes).
extern "C" __global__ void __launch_bounds__(256) astral_q4_copy_chunks(const u64* __restrict__ desc) { PDL_WAIT();
    const u64 b = blockIdx.x;
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(desc[3 * b]);
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(desc[3 * b + 1]);
    const unsigned n = (unsigned)desc[3 * b + 2];
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

// x *= sigmoid(g) over n values (the QSA output gate).
extern "C" __global__ void astral_q4_mul_sigmoid(float* __restrict__ x, const float* __restrict__ g, u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) x[i] *= sigm(g[i]);
}

// Q4-21 (opt-in ASTRAL_Q4_PREQ=1): x sigmoid(g) quantised as astral_quantize_x_q8 would quantise it (one warp per 32 values) into the
// int8 activations of the next dense int8 GEMM; x is not updated. The same values, so the same bits. groups = n / 32.
extern "C" __global__ void __launch_bounds__(256) astral_q4_mul_sigmoid_q8(const float* __restrict__ x, const float* __restrict__ g,
                                                                           signed char* __restrict__ xq, float* __restrict__ xd,
                                                                           unsigned groups) { PDL_WAIT();
    const unsigned b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (b >= groups) return;
    const u64 i = (u64)b * 32u + lane;
    float v = x[i];
    v *= sigm(g[i]);
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a * (1.0f / 127.0f);
    xq[i] = (signed char)(a == 0.0f ? 0 : __float2int_rn(v / d));
    if (lane == 0u) xd[b] = d;
}

// Embedding rows (BF16, gathered on the host) repeated into every stream: x[t][s][i] = e[t][i].
// grid = (ceil(hidden / 256), T).
extern "C" __global__ void astral_q4_embed_streams(const u16* __restrict__ e, float* __restrict__ x, unsigned hidden, unsigned streams) { PDL_WAIT();
    const unsigned t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float v = bf16f(e[(u64)t * hidden + i]);
    for (unsigned s = 0; s < streams; ++s) x[((u64)t * streams + s) * hidden + i] = v;
}

// RMSNorm of each group of `group` values: y[t][g group + i] = x * rsqrt(mean(x^2) + eps) * w[(g group + i) % w_period].
// grid = (groups per row, T), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_q4_rms_groups(const float* __restrict__ x, unsigned x_stride, const float* __restrict__ w,
                                                                       unsigned w_period, float* __restrict__ y, unsigned y_stride,
                                                                       unsigned group, float eps) { PDL_WAIT();
    const unsigned g = blockIdx.x, t = blockIdx.y;
    const float* xr = x + (u64)t * x_stride + (u64)g * group;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) ss = fmaf(xr[i], xr[i], ss);
    const float inv = rsqrtf(block_sum(ss) / (float)group + eps);
    float* yr = y + (u64)t * y_stride + (u64)g * group;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) yr[i] = xr[i] * inv * w[((u64)g * group + i) % w_period];
}

// ---------------------------------------------------------------------------------------------
// Gated residual (Q4-05). n: normalised streams [t][S H]; dz: [t][R (down) | S (inject)] rows
// dz_stride apart, the GEMV of [input_mix_weight_down; block_inject_weight] with n. up: BF16
// [S H][R]. Sub-layer input: in[t][i] = sum_k sigmoid(up[k H + i] . silu(dz[0..R] / S)) n[k][i] / S;
// inject scales inj[t][k] = 2 sigmoid(dz[R + k] / S) (skipped when inj is null: the final mixer).
// grid = (H / 8, T), 256 threads: warp w owns column i = 8 blockIdx.x + w, lanes split R.
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_mix(const float* __restrict__ n, const float* __restrict__ dz, unsigned dz_stride,
                                                                   const u16* __restrict__ up, unsigned R, float* __restrict__ in,
                                                                   float* __restrict__ inj, unsigned S, unsigned H) { PDL_WAIT();
    extern __shared__ float a[];   // [R]
    const unsigned t = blockIdx.y, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const float* d = dz + (u64)t * dz_stride;
    const float inv_s = 1.0f / (float)S;
    for (unsigned r = threadIdx.x; r < R; r += blockDim.x) a[r] = silu(d[r] * inv_s);
    if (inj && blockIdx.x == 0 && threadIdx.x < S) inj[(u64)t * S + threadIdx.x] = 2.0f * sigm(d[R + threadIdx.x] * inv_s);
    __syncthreads();
    const unsigned i = blockIdx.x * 8u + warp;
    if (i >= H) return;
    float acc = 0.0f;
    for (unsigned k = 0; k < S; ++k) {
        const u16* row = up + ((u64)k * H + i) * R;
        float dot = 0.0f;
        for (unsigned r = lane; r < R; r += 32u) dot = fmaf(bf16f(row[r]), a[r], dot);
        dot = warp_sum(dot);
        acc = fmaf(sigm(dot), n[((u64)t * S + k) * H + i], acc);
    }
    if (lane == 0) in[(u64)t * H + i] = acc * inv_s;
}

// Q4-14e: astral_q4_hc_mix over HC_TT tokens per block, for prefill launches; each warp owns two columns. A block
// loads its tokens' SiLU inputs into shared memory once; a warp reads its columns' up rows once per group of HC_TG
// tokens instead of once per token (the per-token grid re-read 4 MiB of up per token from L2), forms the lanes' partial
// dot products (each activation read from shared memory serves both columns) and reduces the group's HC_TG sums
// together: at lane distances 16, 8, ... each lane keeps the half of its values whose bit matches its own and adds the
// partner's (the steps that remain add as warp_sum does), so with groups of 16 lanes 2 m and 2 m + 1 end with token
// m's sum after 16 shuffles instead of 80. Each sum is the same tree as warp_sum's xor butterfly (pairs at distance 16, then 8, 4, 2,
// 1; float addition commutes), and every output is computed as astral_q4_hc_mix computes it (lane partial sums over
// r = lane + 32 j in order, then the streams k in order), so the results are the same bit for bit. The group loop
// stays rolled: fully unrolled 32-token bodies ran several times slower than their instruction and memory counts
// (instruction fetch); groups of 16 measured fastest (8 and 4 slower). R <= 32 HC_RJ, H a multiple of 16. grid = (H / 16, ceil(T / HC_TT)), 256
// threads, shared HC_TT R floats.
#define HC_TT 32u
#define HC_TG 16u
#define HC_RJ 8u
// One halving step at lane distance D over values (m, m + HS), m < HS: keep the one whose bit D matches the lane's.
template <unsigned D, unsigned HS>
__device__ __forceinline__ void hc_half_step(float (&v)[HC_TG], unsigned lane) {
    const bool hi = (lane & D) != 0u;
#pragma unroll
    for (unsigned m = 0; m < HS; ++m) {
        const float keep = hi ? v[m + HS] : v[m];
        const float send = hi ? v[m] : v[m + HS];
        v[m] = keep + __shfl_xor_sync(0xffffffffu, send, D);
    }
}
// v[m] for m < HC_TG on every lane -> v[0] on the lanes l with (l >> HC_TGS) % HC_TG = m: the xor-butterfly sum of value m.
#if HC_TG == 16
#define HC_TGS 1u
__device__ __forceinline__ void hc_group_sum(float (&v)[HC_TG], unsigned lane) {
    hc_half_step<16, 8>(v, lane);
    hc_half_step<8, 4>(v, lane);
    hc_half_step<4, 2>(v, lane);
    hc_half_step<2, 1>(v, lane);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
}
#elif HC_TG == 8
#define HC_TGS 2u
__device__ __forceinline__ void hc_group_sum(float (&v)[HC_TG], unsigned lane) {
    hc_half_step<16, 4>(v, lane);
    hc_half_step<8, 2>(v, lane);
    hc_half_step<4, 1>(v, lane);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
}
#elif HC_TG == 4
#define HC_TGS 3u
__device__ __forceinline__ void hc_group_sum(float (&v)[HC_TG], unsigned lane) {
    hc_half_step<16, 2>(v, lane);
    hc_half_step<8, 1>(v, lane);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 4);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
}
#endif
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_mix_tiled(const float* __restrict__ n, const float* __restrict__ dz, unsigned dz_stride,
                                                                         const u16* __restrict__ up, unsigned R, float* __restrict__ in,
                                                                         float* __restrict__ inj, unsigned S, unsigned H, unsigned T) { PDL_WAIT();
    extern __shared__ float a[];   // [HC_TT][R]; rows past the launch's last token are not written and their sums not used
    const unsigned t0 = blockIdx.y * HC_TT, nt = min(HC_TT, T - t0), lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const float inv_s = 1.0f / (float)S;
    for (unsigned r = threadIdx.x; r < R; r += blockDim.x) {   // all of this thread's loads first, then the SiLUs
        float x[HC_TT];
#pragma unroll
        for (unsigned tt = 0; tt < HC_TT; ++tt) x[tt] = tt < nt ? dz[(u64)(t0 + tt) * dz_stride + r] : 0.0f;
#pragma unroll
        for (unsigned tt = 0; tt < HC_TT; ++tt)
            if (tt < nt) a[tt * R + r] = silu(x[tt] * inv_s);
    }
    if (inj && blockIdx.x == 0 && threadIdx.x < S)
        for (unsigned tt = 0; tt < nt; ++tt) inj[(u64)(t0 + tt) * S + threadIdx.x] = 2.0f * sigm(dz[(u64)(t0 + tt) * dz_stride + R + threadIdx.x] * inv_s);
    __syncthreads();
    const unsigned i0 = blockIdx.x * 16u + 2u * warp, i1 = i0 + 1u;
    if (i0 >= H) return;
    const unsigned nj = lane < R ? (R - lane + 31u) / 32u : 0u;   // this lane's terms r = lane + 32 j < R
    const unsigned m = (lane >> HC_TGS) & (HC_TG - 1u);            // the group token whose sum this lane ends with
#pragma unroll 1
    for (unsigned g = 0; g < HC_TT && g < nt; g += HC_TG) {
        const unsigned tt = g + m;
        const bool own = tt < nt;
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (unsigned k = 0; k < S; ++k) {
            const u16* row0 = up + ((u64)k * H + i0) * R;
            float w0[HC_RJ], w1[HC_RJ], v0[HC_TG], v1[HC_TG];
#pragma unroll
            for (unsigned j = 0; j < HC_RJ; ++j) {
                w0[j] = j < nj ? bf16f(row0[lane + 32u * j]) : 0.0f;
                w1[j] = j < nj ? bf16f(row0[R + lane + 32u * j]) : 0.0f;
            }
            const float n0 = own ? n[((u64)(t0 + tt) * S + k) * H + i0] : 0.0f;
            const float n1 = own ? n[((u64)(t0 + tt) * S + k) * H + i1] : 0.0f;
#pragma unroll
            for (unsigned q = 0; q < HC_TG; ++q) {
                const float* at = a + (g + q) * R;
                float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                for (unsigned j = 0; j < HC_RJ; ++j)
                    if (j < nj) {
                        const float x = at[lane + 32u * j];
                        d0 = fmaf(w0[j], x, d0);
                        d1 = fmaf(w1[j], x, d1);
                    }
                v0[q] = d0;
                v1[q] = d1;
            }
            hc_group_sum(v0, lane);
            hc_group_sum(v1, lane);
            acc0 = fmaf(sigm(v0[0]), n0, acc0);
            acc1 = fmaf(sigm(v1[0]), n1, acc1);
        }
        if (own && (lane & ((1u << HC_TGS) - 1u)) == 0u) {
            in[(u64)(t0 + tt) * H + i0] = acc0 * inv_s;
            in[(u64)(t0 + tt) * H + i1] = acc1 * inv_s;
        }
    }
}

// x[t][k][i] += y[t][i] * inj[t][k]. grid = (ceil(S H / 256), T).
extern "C" __global__ void astral_q4_hc_inject(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, unsigned S, unsigned H) { PDL_WAIT();
    const unsigned t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= S * H) return;
    x[(u64)t * S * H + c] = fmaf(y[(u64)t * H + c % H], inj[(u64)t * S + c / H], x[(u64)t * S * H + c]);
}

// ---------------------------------------------------------------------------------------------
// PLE (Q4-05). FP8 E4M3 table rows (gathered on the host) to f32: out[i] = e4m3(rows[i]) * scale.
extern "C" __global__ void astral_q4_fp8_rows(const u8* __restrict__ rows, float* __restrict__ out, float scale, u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) out[i] = e4m3fn(rows[i]) * scale;
}

// Per token and stream k: key = rms(key[t][k]) nk, query = rms(x[t][k]) nq, dot = key . query / sqrt(H),
// g = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))); gated[t][k][i] = g value[t][i] (the PLE output
// before the conv term) and line[t][k][i] = rms(gated[t][k]) nc (the conv input).
// grid = (S, T), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_q4_ple_gate(const float* __restrict__ key, const float* __restrict__ x,
                                                                     const float* __restrict__ value, const float* __restrict__ nk,
                                                                     const float* __restrict__ nq, const float* __restrict__ nc,
                                                                     float* __restrict__ gated, float* __restrict__ line,
                                                                     unsigned S, unsigned H, float eps) { PDL_WAIT();
    const unsigned k = blockIdx.x, t = blockIdx.y;
    const u64 base = ((u64)t * S + k) * H;
    const float* kr = key + base;
    const float* xr = x + base;
    const float* vr = value + (u64)t * H;
    float sk = 0.0f, sq = 0.0f, sv = 0.0f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) {
        sk = fmaf(kr[i], kr[i], sk);
        sq = fmaf(xr[i], xr[i], sq);
        sv = fmaf(vr[i], vr[i], sv);
    }
    const float ik = rsqrtf(block_sum(sk) / (float)H + eps), iq = rsqrtf(block_sum(sq) / (float)H + eps);
    const float mv = block_sum(sv) / (float)H;
    float dot = 0.0f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) dot = fmaf(kr[i] * ik * nk[(u64)k * H + i], xr[i] * iq * nq[(u64)k * H + i], dot);
    dot = block_sum(dot) / sqrtf((float)H);
    const float sign = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);   // torch.sign(0) = 0
    const float g = sigm(sqrtf(fmaxf(fabsf(dot), 1e-6f)) * sign);
    const float ig = rsqrtf(g * g * mv + eps);
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = g * vr[i];
        gated[base + i] = v;
        line[base + i] = v * ig * nc[(u64)k * H + i];
    }
}

// Dilated causal depthwise conv over the conv inputs (state rows [hist][C], oldest first, then
// line [t][C]) plus SiLU, added to out: out[t][c] += silu(sum_j w[c][j] L(t + hist - (K - 1 - j) dil)).
// grid = (ceil(C / 256), T).
extern "C" __global__ void astral_q4_ple_conv(float* __restrict__ out, const float* __restrict__ line, const float* __restrict__ state,
                                              const float* __restrict__ w, unsigned C, unsigned K, unsigned dil, unsigned hist) { PDL_WAIT();
    const unsigned t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float acc = 0.0f;
    for (unsigned j = 0; j < K; ++j) {
        const int r = (int)(t + hist) - (int)((K - 1 - j) * dil);
        const float v = r < (int)hist ? state[(u64)r * C + c] : line[(u64)(r - (int)hist) * C + c];
        acc = fmaf(w[(u64)c * K + j], v, acc);
    }
    out[(u64)t * C + c] += silu(acc);
}

// state = the last hist rows of [state; line[0..ntok)]. One thread per channel, rows in order
// (a row is read before it is overwritten). grid = ceil(C / 256).
extern "C" __global__ void astral_q4_ple_conv_state(const float* __restrict__ line, float* __restrict__ state, unsigned C, unsigned hist, unsigned ntok) { PDL_WAIT();
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (unsigned r = 0; r < hist; ++r) {
        const unsigned j = ntok + r;
        state[(u64)r * C + c] = j < hist ? state[(u64)j * C + c] : line[(u64)(j - hist) * C + c];
    }
}

// ---------------------------------------------------------------------------------------------
// GDN output norm (Q4-06): y = rms(x_h) * w * gate(z_h) per value head, gate = sigmoid (kind 1,
// Qwen4) or silu (kind 0). x, y: [t][vh][dv]; z rows z_stride apart. grid = (vh, T), dv threads.
extern "C" __global__ void astral_q4_gated_norm(const float* __restrict__ x, const float* __restrict__ z, unsigned z_stride,
                                                const float* __restrict__ w, float* __restrict__ y, unsigned vh, unsigned dv,
                                                float eps, unsigned kind) { PDL_WAIT();
    const unsigned h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const u64 base = ((u64)t * vh + h) * dv;
    const float v = i < dv ? x[base + i] : 0.0f;
    const float inv = rsqrtf(block_sum(v * v) / (float)dv + eps);
    if (i >= dv) return;
    const float zv = z[(u64)t * z_stride + (u64)h * dv + i];
    y[base + i] = v * inv * w[i] * (kind == 1u ? sigm(zv) : silu(zv));
}

// Q4-21 (opt-in ASTRAL_Q4_PREQ=1): astral_q4_gated_norm quantised as astral_quantize_x_q8 would quantise its output (one warp per
// 32 values: d = amax / 127, q = rn(y / d)), into the int8 activations of the next dense int8 GEMM; y itself is not stored. The
// same values, so the same bits as the two launches. dv threads (dv % 32 == 0); xq [t][vh dv], xd [t][vh dv / 32].
extern "C" __global__ void astral_q4_gated_norm_q8(const float* __restrict__ x, const float* __restrict__ z, unsigned z_stride,
                                                   const float* __restrict__ w, signed char* __restrict__ xq, float* __restrict__ xd,
                                                   unsigned vh, unsigned dv, float eps, unsigned kind) { PDL_WAIT();
    const unsigned h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const u64 base = ((u64)t * vh + h) * dv;
    const float v = x[base + i];
    const float inv = rsqrtf(block_sum(v * v) / (float)dv + eps);
    const float zv = z[(u64)t * z_stride + (u64)h * dv + i];
    const float yv = v * inv * w[i] * (kind == 1u ? sigm(zv) : silu(zv));
    float a = fabsf(yv);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a * (1.0f / 127.0f);
    xq[base + i] = (signed char)(a == 0.0f ? 0 : __float2int_rn(yv / d));
    if ((i & 31u) == 0u) xd[(base + i) >> 5] = d;
}

// ---------------------------------------------------------------------------------------------
// QSA indexer (Q4-07). rope_half: rotate-half on the first rot dims at position pos, inverse
// frequencies as in qwen.cu (theta^(-2i/rot), f32), the half partner read from shared memory.
__device__ __forceinline__ float rope_at(const float* xs, unsigned i, unsigned rot, unsigned pos, float theta) {
    if (i >= rot) return xs[i];
    const unsigned half = rot / 2u, f = i % half;
    const float inv_freq = powf(theta, -2.0f * (float)f / (float)rot);
    float sn, cs;
    sincosf((float)pos * inv_freq, &sn, &cs);
    return i < half ? xs[i] * cs - xs[i + half] * sn : xs[i] * cs + xs[i - half] * sn;
}

// Per token at position p = pos[0] + t: indexer query heads (rms * qn, rope at p) to qi
// [t][ih][idim]; the raw indexer key (row offset off + ih idim) to raw[p % ring][idim]. raw is a
// ring of `ring` rows: it only has to hold the c - 1 positions of the block still open before
// this launch and the launch's own T (ring >= T + c - 1, or ring = capacity).
// grid = (ih + 1, T), idim threads (128).
template <bool TB>
__device__ __forceinline__ void astral_q4_idx_store_b(const float* __restrict__ qk, unsigned row_stride, unsigned off, const float* __restrict__ qn, float* __restrict__ qi, float* __restrict__ raw, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned rot, float theta, float eps, unsigned capacity, unsigned ring) {
    __shared__ float xs[256];
    const unsigned job = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const unsigned pos = min(row_pos<TB>(pos_p, t), capacity - 1u);
    const float x = qk[(u64)t * row_stride + off + (u64)job * idim + i];
    if (job == ih) {
        row_ptr<TB>(raw, pos_p, t)[(u64)(pos % ring) * idim + i] = x;
        return;
    }
    const float inv = rsqrtf(block_sum(x * x) / (float)idim + eps);
    xs[i] = x * inv * qn[i];
    __syncthreads();
    qi[((u64)t * ih + job) * idim + i] = rope_at(xs, i, rot, pos, theta);
}
extern "C" __global__ void astral_q4_idx_store(const float* __restrict__ qk, unsigned row_stride, unsigned off, const float* __restrict__ qn, float* __restrict__ qi, float* __restrict__ raw, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned rot, float theta, float eps, unsigned capacity, unsigned ring) { PDL_WAIT();
    astral_q4_idx_store_b<false>(qk, row_stride, off, qn, qi, raw, pos_p, ih, idim, rot, theta, eps, capacity, ring);
}
// KV-3: rows of a rows table.
extern "C" __global__ void astral_q4_idx_store_l(const float* __restrict__ qk, unsigned row_stride, unsigned off, const float* __restrict__ qn, float* __restrict__ qi, float* __restrict__ raw, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned rot, float theta, float eps, unsigned capacity, unsigned ring) { PDL_WAIT();
    astral_q4_idx_store_b<true>(qk, row_stride, off, qn, qi, raw, pos_p, ih, idim, rot, theta, eps, capacity, ring);
}

// Block keys of the blocks completed by this launch: block b (positions [b c, b c + c)) is
// complete once p = b c + c - 1 has been stored. key = rope(rms(mean of the c raw keys) * kn, b c).
// The raw keys are read from the ring (row = position % ring, see astral_q4_idx_store).
// grid = (T / c + 1), idim threads; block j handles b = pos[0] / c + j.
template <bool TB>
__device__ __forceinline__ void astral_q4_idx_blocks_b(const float* __restrict__ raw, float* __restrict__ bkeys, const float* __restrict__ kn, const int* __restrict__ pos_p, unsigned ntok, unsigned c, unsigned idim, unsigned rot, float theta, float eps, unsigned ring) {
    __shared__ float xs[256];
    const unsigned p0 = TB ? seg_at(pos_p, blockIdx.y).pos : (unsigned)pos_p[0], i = threadIdx.x;
    if (TB) {
        const SegT& sg = seg_at(pos_p, blockIdx.y);
        ntok = sg.n;
        raw = reinterpret_cast<const float*>(sg.base + reinterpret_cast<u64>(raw));
        bkeys = reinterpret_cast<float*>(sg.base + reinterpret_cast<u64>(bkeys));
    }
    const unsigned b = p0 / c + blockIdx.x;
    if ((u64)b * c + c > (u64)p0 + ntok) return;   // not complete yet
    float m = 0.0f;
    for (unsigned r = 0; r < c; ++r) m += raw[(u64)((b * c + r) % ring) * idim + i];
    m /= (float)c;
    const float inv = rsqrtf(block_sum(m * m) / (float)idim + eps);
    xs[i] = m * inv * kn[i];
    __syncthreads();
    bkeys[(u64)b * idim + i] = rope_at(xs, i, rot, b * c, theta);
}
extern "C" __global__ void astral_q4_idx_blocks(const float* __restrict__ raw, float* __restrict__ bkeys, const float* __restrict__ kn, const int* __restrict__ pos_p, unsigned ntok, unsigned c, unsigned idim, unsigned rot, float theta, float eps, unsigned ring) { PDL_WAIT();
    astral_q4_idx_blocks_b<false>(raw, bkeys, kn, pos_p, ntok, c, idim, rot, theta, eps, ring);
}
// KV-3: rows of a rows table.
extern "C" __global__ void astral_q4_idx_blocks_l(const float* __restrict__ raw, float* __restrict__ bkeys, const float* __restrict__ kn, const int* __restrict__ pos_p, unsigned ntok, unsigned c, unsigned idim, unsigned rot, float theta, float eps, unsigned ring) { PDL_WAIT();
    astral_q4_idx_blocks_b<true>(raw, bkeys, kn, pos_p, ntok, c, idim, rot, theta, eps, ring);
}

// L4 (v3.0.448, ASTRAL_Q4_IDX_K16=1, B class): astral_q4_idx_blocks storing each block key rounded to f16 (__float2half_rn),
// half the bytes the decode / verify scores read (window 55: 26.5 MB a layer at 204,800, about 740 GB/s). The prefill scores
// (astral_q4_idx_score_mma) already round the keys to f16 the same way, so their bits stay.
extern "C" __global__ void astral_q4_idx_blocks16(const float* __restrict__ raw, __half* __restrict__ bkeys, const float* __restrict__ kn,
                                                const int* __restrict__ pos_p, unsigned ntok, unsigned c, unsigned idim, unsigned rot,
                                                float theta, float eps, unsigned ring) { PDL_WAIT();
    __shared__ float xs[256];
    const unsigned p0 = (unsigned)pos_p[0], i = threadIdx.x;
    const unsigned b = p0 / c + blockIdx.x;
    if ((u64)b * c + c > (u64)p0 + ntok) return;   // not complete yet
    float m = 0.0f;
    for (unsigned r = 0; r < c; ++r) m += raw[(u64)((b * c + r) % ring) * idim + i];
    m /= (float)c;
    const float inv = rsqrtf(block_sum(m * m) / (float)idim + eps);
    xs[i] = m * inv * kn[i];
    __syncthreads();
    bkeys[(u64)b * idim + i] = __float2half_rn(rope_at(xs, i, rot, b * c, theta));
}

// scores[t][b] = sum_h relu(qi[t0 + t][h] . bkeys[b]) / sqrt(idim) for the complete blocks b < (p + 1) / c
// of query t0 + t (p = pos[0] + t0 + t): one group of queries, scores holding the group only
// (its byte cap is the caller's; every score is computed as without groups).
// grid = (ceil(nbmax / 8), group size), 256 threads: one warp per block, lanes split idim (idim = 128).
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score(const float* __restrict__ qi, const float* __restrict__ bkeys,
                                                                      float* __restrict__ scores, const int* __restrict__ pos_p,
                                                                      unsigned ih, unsigned idim, unsigned c, unsigned nbmax,
                                                                      unsigned t0) { PDL_WAIT();
    const unsigned t = blockIdx.y, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned b = blockIdx.x * 8u + warp;
    const unsigned nb = ((unsigned)pos_p[0] + t0 + t + 1u) / c;
    if (b >= nb || b >= nbmax) return;
    const float* kb = bkeys + (u64)b * idim;
    float acc = 0.0f;
    for (unsigned h = 0; h < ih; ++h) {
        const float* q = qi + ((u64)(t0 + t) * ih + h) * idim;
        float d = 0.0f;
        for (unsigned j = lane; j < idim; j += 32u) d = fmaf(q[j], kb[j], d);
        acc += fmaxf(warp_sum(d), 0.0f);
    }
    if (lane == 0) scores[(u64)t * nbmax + b] = acc / sqrtf((float)idim);
}

// M4-B: reduce-scatter of 32 per-lane sums over the warp. Each level is a level of warp_sum's xor butterfly (offsets
// 16, 8, 4, 2, 1, the lane's own value first) but sends only the half of the sums the lane does not keep, so 31
// shuffles finish 32 sums (warp_sum: 5 per sum). Every sum is added in warp_sum's tree, so it has warp_sum's bits;
// lane l ends with sum l in v[0].
template <int O>
__device__ __forceinline__ void rs_level(float (&v)[32], unsigned lane) {
    const bool hi = (lane & (unsigned)O) != 0u;
#pragma unroll
    for (int j = 0; j < O; ++j) {
        const float send = hi ? v[j] : v[j + O];
        const float keep = hi ? v[j + O] : v[j];
        v[j] = keep + __shfl_xor_sync(0xffffffffu, send, O);
    }
}

// M4-B: astral_q4_idx_score over a tile of rt query rows (queries in shared memory) and 8 block keys per warp (in
// registers; 64 per block). A pass of a warp makes 32 dot products (4 / ih rows x ih heads x 8 keys), each the lane's
// fmaf chain of astral_q4_idx_score (j = lane + 32 i, i ascending), finishes them with one reduce-scatter (rs_level),
// then adds the heads in order as there and divides by sqrt(idim): every score is bit for bit astral_q4_idx_score's.
// idim 128 (IDX_NJ x 32), ih 1, 2 or 4. grid = (ceil(nbmax / 64), ceil(rows / rt)), 256 threads, dynamic shared memory
// rt x ih x 128 floats.
#define IDX_NJ 4
#define IDX_KW 8
// SP (with TB): the grid holds a block for every tile of 64 keys the capacity has, of which a short conversation fills a few; its rows are
// split among so many blocks a tile as fit into the grid (every block then makes fewer passes; the scores do not change).
template <bool TB, bool SP = false>
__device__ __forceinline__ void astral_q4_idx_score_rt_b(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows, unsigned rt) {
    extern __shared__ float qs[];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    unsigned r0 = blockIdx.y * rt, rn = min(rt, rows - r0), p0 = (unsigned)pos_p[0] + t0;
    if (TB) {   // a tile per conversation: its rows, its keys
        const SegT& sg = seg_at(pos_p, blockIdx.y);
        if (sg.n == 0u) return;
        r0 = sg.r0;
        rn = sg.n;
        p0 = sg.pos - sg.r0;
        bkeys = reinterpret_cast<const float*>(sg.base + reinterpret_cast<u64>(bkeys));
    }
    // The tile's last row sees the most blocks: a block of warps past all of them has nothing to score.
    unsigned bx = blockIdx.x;
    if (SP) {
        const unsigned tiles = (min((p0 + r0 + rn) / c, nbmax) + 8u * IDX_KW - 1u) / (8u * IDX_KW);
        if (tiles == 0u) return;
        const unsigned rp = 4u / ih, np = (rn + rp - 1u) / rp, parts = min(gridDim.x / tiles, np), y = bx / tiles;
        if (y >= parts) return;
        bx -= y * tiles;
        const unsigned from = np * y / parts * rp, to = min(np * (y + 1u) / parts * rp, rn);
        r0 += from;
        rn = to - from;
    }
    if (bx * 8u * IDX_KW >= min((p0 + r0 + rn) / c, nbmax)) return;
    const unsigned w = ih * idim;
    for (unsigned i = threadIdx.x; i < rn * w; i += blockDim.x) qs[i] = qi[(u64)(t0 + r0) * w + i];
    __syncthreads();
    const unsigned b0 = (bx * 8u + warp) * IDX_KW;
    float k[IDX_KW][IDX_NJ];
#pragma unroll
    for (unsigned kk = 0; kk < IDX_KW; ++kk)
#pragma unroll
        for (unsigned i = 0; i < IDX_NJ; ++i) k[kk][i] = b0 + kk < nbmax ? bkeys[(u64)(b0 + kk) * idim + lane + 32u * i] : 0.0f;
    // After the reduce-scatter lane l holds dot product a = l / 8 (row a / ih of the pass, head a % ih), key b0 + l % 8.
    const unsigned rg = 4u / ih, la = lane / IDX_KW, kk = lane % IDX_KW, rr = la / ih, h = la - rr * ih, src = rr * ih * IDX_KW + kk;
    const float scale = sqrtf((float)idim);
    for (unsigned g0 = 0; g0 < rn; g0 += rg) {
        // The pass's last row sees the most blocks.
        if (b0 >= min((p0 + r0 + min(g0 + rg, rn)) / c, nbmax)) continue;
        float v[32];
#pragma unroll
        for (unsigned a = 0; a < 4u; ++a) {   // a = row of the pass x ih + head: query row g0 x ih + a of the tile
            const bool live = g0 * ih + a < rn * ih;
            float q[IDX_NJ];
#pragma unroll
            for (unsigned i = 0; i < IDX_NJ; ++i) q[i] = live ? qs[(g0 * ih + a) * idim + lane + 32u * i] : 0.0f;
#pragma unroll
            for (unsigned j = 0; j < IDX_KW; ++j) {
                float d = 0.0f;
#pragma unroll
                for (unsigned i = 0; i < IDX_NJ; ++i) d = fmaf(q[i], k[j][i], d);
                v[a * IDX_KW + j] = d;
            }
        }
        rs_level<16>(v, lane);
        rs_level<8>(v, lane);
        rs_level<4>(v, lane);
        rs_level<2>(v, lane);
        rs_level<1>(v, lane);
        const float m = fmaxf(v[0], 0.0f);
        float acc = 0.0f;
        for (unsigned hh = 0; hh < ih; ++hh) acc += __shfl_sync(0xffffffffu, m, src + hh * IDX_KW);
        const unsigned t = r0 + g0 + rr, b = b0 + kk;
        if (h == 0u && g0 + rr < rn && b < nbmax && b < (p0 + t + 1u) / c) scores[(u64)t * nbmax + b] = acc / scale;
    }
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_rt(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows, unsigned rt) { PDL_WAIT();
    astral_q4_idx_score_rt_b<false>(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, rows, rt);
}
// KV-3: rows of a rows table.
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_rt_l(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows, unsigned rt) { PDL_WAIT();
    astral_q4_idx_score_rt_b<true>(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, rows, rt);
}
// ASTRAL_Q4_IDX_FUSE=1: the same scores from the whole grid. The grid must have a block for every tile of 64 of nbmax.
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_sp_l(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows, unsigned rt) { PDL_WAIT();
    astral_q4_idx_score_rt_b<true, true>(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, rows, rt);
}

// L4 (v3.0.448, ASTRAL_Q4_IDX_K16=1): astral_q4_idx_score_rt over f16 block keys (astral_q4_idx_blocks16), each widened to f32:
// astral_q4_idx_score_rt's scores on the f16-rounded keys, bit for bit.
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_rt16(const float* __restrict__ qi, const __half* __restrict__ bkeys,
                                                                         float* __restrict__ scores, const int* __restrict__ pos_p,
                                                                         unsigned ih, unsigned idim, unsigned c, unsigned nbmax,
                                                                         unsigned t0, unsigned rows, unsigned rt) { PDL_WAIT();
    extern __shared__ float qs[];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned r0 = blockIdx.y * rt, rn = min(rt, rows - r0);
    const unsigned p0 = (unsigned)pos_p[0] + t0;
    // The tile's last row sees the most blocks: a block of warps past all of them has nothing to score.
    if (blockIdx.x * 8u * IDX_KW >= min((p0 + r0 + rn) / c, nbmax)) return;
    const unsigned w = ih * idim;
    for (unsigned i = threadIdx.x; i < rn * w; i += blockDim.x) qs[i] = qi[(u64)(t0 + r0) * w + i];
    __syncthreads();
    const unsigned b0 = (blockIdx.x * 8u + warp) * IDX_KW;
    float k[IDX_KW][IDX_NJ];
#pragma unroll
    for (unsigned kk = 0; kk < IDX_KW; ++kk)
#pragma unroll
        for (unsigned i = 0; i < IDX_NJ; ++i) k[kk][i] = b0 + kk < nbmax ? __half2float(bkeys[(u64)(b0 + kk) * idim + lane + 32u * i]) : 0.0f;
    // After the reduce-scatter lane l holds dot product a = l / 8 (row a / ih of the pass, head a % ih), key b0 + l % 8.
    const unsigned rg = 4u / ih, la = lane / IDX_KW, kk = lane % IDX_KW, rr = la / ih, h = la - rr * ih, src = rr * ih * IDX_KW + kk;
    const float scale = sqrtf((float)idim);
    for (unsigned g0 = 0; g0 < rn; g0 += rg) {
        // The pass's last row sees the most blocks.
        if (b0 >= min((p0 + r0 + min(g0 + rg, rn)) / c, nbmax)) continue;
        float v[32];
#pragma unroll
        for (unsigned a = 0; a < 4u; ++a) {   // a = row of the pass x ih + head: query row g0 x ih + a of the tile
            const bool live = g0 * ih + a < rn * ih;
            float q[IDX_NJ];
#pragma unroll
            for (unsigned i = 0; i < IDX_NJ; ++i) q[i] = live ? qs[(g0 * ih + a) * idim + lane + 32u * i] : 0.0f;
#pragma unroll
            for (unsigned j = 0; j < IDX_KW; ++j) {
                float d = 0.0f;
#pragma unroll
                for (unsigned i = 0; i < IDX_NJ; ++i) d = fmaf(q[i], k[j][i], d);
                v[a * IDX_KW + j] = d;
            }
        }
        rs_level<16>(v, lane);
        rs_level<8>(v, lane);
        rs_level<4>(v, lane);
        rs_level<2>(v, lane);
        rs_level<1>(v, lane);
        const float m = fmaxf(v[0], 0.0f);
        float acc = 0.0f;
        for (unsigned hh = 0; hh < ih; ++hh) acc += __shfl_sync(0xffffffffu, m, src + hh * IDX_KW);
        const unsigned t = r0 + g0 + rr, b = b0 + kk;
        if (h == 0u && g0 + rr < rn && b < nbmax && b < (p0 + t + 1u) / c) scores[(u64)t * nbmax + b] = acc / scale;
    }
}

// Inclusive scan of v over the block (1024 threads); also returns the block total.
__device__ unsigned block_scan(unsigned v, unsigned* total) {
    __shared__ unsigned ws[32];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= (unsigned)o) v += u;
    }
    __syncthreads();
    if (lane == 31u) ws[warp] = v;
    __syncthreads();
    if (warp == 0) {
        unsigned w = lane < (blockDim.x >> 5) ? ws[lane] : 0u;
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned u = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= (unsigned)o) w += u;
        }
        ws[lane] = w;
    }
    __syncthreads();
    const unsigned r = v + (warp ? ws[warp - 1] : 0u);
    *total = ws[(blockDim.x >> 5) - 1];
    __syncthreads();
    return r;
}

__device__ __forceinline__ unsigned score_key(float s) {
    const unsigned u = __float_as_uint(s);
    return u == 0x80000000u ? 0u : u;   // scores are >= 0: their bits order like the values; -0 is 0
}

// Kept blocks of each query, ascending: all b < nb when nb <= K, else the K highest scores, the
// lower block first among equal scores (radix select of the K-th largest key, then one ordered
// pass). One group of queries t0 + t (scores: the group's rows, as astral_q4_idx_score).
// kept: [t][K], nkept[t] over all queries. grid = group size, 1024 threads.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ kept,
                                                                      int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c,
                                                                      unsigned K, unsigned t0) { PDL_WAIT();
    __shared__ unsigned hist[256];
    __shared__ unsigned sel_bin, sel_above;
    const unsigned t = blockIdx.x, tid = threadIdx.x, tq = t0 + t;
    const unsigned nb = min(((unsigned)pos_p[0] + tq + 1u) / c, nbmax);
    const float* sc = scores + (u64)t * nbmax;
    int* out = kept + (u64)tq * K;
    if (nb <= K) {
        for (unsigned b = tid; b < nb; b += blockDim.x) out[b] = (int)b;
        if (tid == 0) nkept[tq] = (int)nb;
        return;
    }
    unsigned prefix = 0u, mask = 0u, remaining = K;
    for (int d = 24; d >= 0; d -= 8) {
        for (unsigned j = tid; j < 256u; j += blockDim.x) hist[j] = 0u;
        __syncthreads();
        for (unsigned b = tid; b < nb; b += blockDim.x) {
            const unsigned u = score_key(sc[b]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> d) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned above = 0u;
            int bin = 255;
            for (; bin > 0; --bin) {
                if (above + hist[bin] >= remaining) break;
                above += hist[bin];
            }
            sel_bin = (unsigned)bin;
            sel_above = above;
        }
        __syncthreads();
        prefix |= sel_bin << d;
        mask |= 255u << d;
        remaining -= sel_above;
        __syncthreads();
    }
    // prefix is the K-th largest key; remaining = how many of the keys equal to it are kept.
    unsigned eq_carry = 0u, sel_carry = 0u;
    for (unsigned base = 0; base < nb; base += blockDim.x) {
        const unsigned b = base + tid;
        const unsigned u = b < nb ? score_key(sc[b]) : 0u;
        const unsigned gt = (b < nb && u > prefix) ? 1u : 0u, eq = (b < nb && u == prefix) ? 1u : 0u;
        unsigned eq_tot, sel_tot;
        const unsigned eq_rank = block_scan(eq, &eq_tot) - eq + eq_carry;
        const unsigned take = gt | (eq & (eq_rank < remaining ? 1u : 0u));
        const unsigned at = block_scan(take, &sel_tot) - take + sel_carry;
        if (take) out[at] = (int)b;
        eq_carry += eq_tot;
        sel_carry += sel_tot;
    }
    if (tid == 0) nkept[tq] = (int)K;
}

// Q4-21 (opt-in ASTRAL_Q4_TOPK2=1): astral_q4_idx_topk with the same output (integer counts only, the same selection and
// order). The radix histograms add once per warp per distinct bin (__match_any_sync: similar scores share their top bytes,
// so per-lane shared atomics serialise on a few bins); the bin search runs on one warp (8 bins per lane, a shuffle scan)
// instead of a 256-step loop on one thread; the ordered pass ranks by warp ballots and one scan of the 32 warp counts.
// grid = group size, 1024 threads (32 warps).
__device__ __forceinline__ unsigned topk2_warp_excl(unsigned* wc, unsigned v, unsigned warp, unsigned lane, unsigned* total) {
    // wc[warp] = v (one lane per warp wrote it, synced by the caller); returns the sum over warps before `warp`.
    unsigned x = lane < 32u ? wc[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= (unsigned)o) x += u;
    }
    *total = __shfl_sync(0xffffffffu, x, 31);
    const unsigned incl = __shfl_sync(0xffffffffu, x, warp);
    return incl - v;
}
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk2(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ kept,
                                                                       int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c,
                                                                       unsigned K, unsigned t0) { PDL_WAIT();
    __shared__ unsigned hist[256];
    __shared__ unsigned wq[32], wt[32];
    __shared__ unsigned sel_bin, sel_above;
    const unsigned t = blockIdx.x, tid = threadIdx.x, tq = t0 + t, lane = tid & 31u, warp = tid >> 5;
    const unsigned nb = min(((unsigned)pos_p[0] + tq + 1u) / c, nbmax);
    const float* sc = scores + (u64)t * nbmax;
    int* out = kept + (u64)tq * K;
    if (nb <= K) {
        for (unsigned b = tid; b < nb; b += blockDim.x) out[b] = (int)b;
        if (tid == 0) nkept[tq] = (int)nb;
        return;
    }
    const unsigned lt = (1u << lane) - 1u;
    unsigned prefix = 0u, mask = 0u, remaining = K;
    for (int d = 24; d >= 0; d -= 8) {
        if (tid < 256u) hist[tid] = 0u;
        __syncthreads();
        for (unsigned base = 0; base < nb; base += blockDim.x) {
            const unsigned b = base + tid;
            const unsigned u = b < nb ? score_key(sc[b]) : 0u;
            const bool in = b < nb && (u & mask) == prefix;
            const unsigned bin = in ? (u >> d) & 255u : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (in && (peers & lt) == 0u) atomicAdd(&hist[bin], __popc(peers));
        }
        __syncthreads();
        if (warp == 0) {
            // lane l holds bins 255 - 8l down to 248 - 8l; the first bin (from the top) whose running count reaches
            // `remaining` is selected, bin 0 when none before it does (as the one-thread loop).
            unsigned hb[8], s = 0u;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) { hb[j] = hist[255u - 8u * lane - j]; s += hb[j]; }
            unsigned x = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= (unsigned)o) x += u;
            }
            const unsigned excl = x - s;
            const unsigned hit = __ballot_sync(0xffffffffu, x >= remaining);
            const unsigned owner = hit ? (unsigned)(__ffs(hit) - 1) : 31u;
            if (lane == owner) {
                unsigned above = excl;
                int bin = (int)(255u - 8u * lane - 7u);
#pragma unroll
                for (unsigned j = 0; j < 8u; ++j) {
                    const int bj = (int)(255u - 8u * lane - j);
                    if (bj == 0 || above + hb[j] >= remaining) { bin = bj; break; }
                    above += hb[j];
                }
                sel_bin = (unsigned)bin;
                sel_above = above;
            }
        }
        __syncthreads();
        prefix |= sel_bin << d;
        mask |= 255u << d;
        remaining -= sel_above;
        __syncthreads();
    }
    // prefix is the K-th largest key; remaining = how many of the keys equal to it are kept.
    unsigned eq_carry = 0u, sel_carry = 0u;
    for (unsigned base = 0; base < nb; base += blockDim.x) {
        const unsigned b = base + tid;
        const unsigned u = b < nb ? score_key(sc[b]) : 0u;
        const bool gt = b < nb && u > prefix, eq = b < nb && u == prefix;
        const unsigned eb = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wq[warp] = __popc(eb);
        __syncthreads();
        unsigned eq_tot;
        const unsigned eq_rank = eq_carry + topk2_warp_excl(wq, __popc(eb), warp, lane, &eq_tot) + __popc(eb & lt);
        const bool take = gt || (eq && eq_rank < remaining);
        const unsigned tb = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wt[warp] = __popc(tb);
        __syncthreads();
        unsigned sel_tot;
        const unsigned at = sel_carry + topk2_warp_excl(wt, __popc(tb), warp, lane, &sel_tot) + __popc(tb & lt);
        if (take) out[at] = (int)b;
        eq_carry += eq_tot;
        sel_carry += sel_tot;
        __syncthreads();   // wq / wt are rewritten by the next round
    }
    if (tid == 0) nkept[tq] = (int)K;
}

// Q4-21 (opt-in ASTRAL_Q4_TOPK3=1): astral_q4_idx_topk2 with the same output (integer counts only, the same selection and
// order) and fewer, wider passes: each thread loads 4 consecutive scores at a time (one float4 when the row is 16-byte aligned);
// the second radix pass also copies the keys of the selected top byte into shared memory when they fit (TOPK3_CAP), so the last
// two passes read those instead of the row; the ordered pass ranks with one block scan of packed (greater, equal) counts per
// 4,096 scores. ncu6: topk2 at 204,800 issued every 3 cycles, stalled on its one load per thread and on the shared atomics.
// grid = group size, 1024 threads (32 warps).
#define TOPK3_CAP 8192u
// The body of astral_q4_idx_topk3 for one row of nb scores (`sc`): the kept indexes into `out` (ascending) and their count into
// *nk. Shared by the row kernel and the segment pass of astral_q4_idx_topk_seg (1024 threads).
__device__ __forceinline__ void topk3_row(const float* __restrict__ sc, unsigned nb, unsigned K, int* __restrict__ out, int* __restrict__ nk) {
    __shared__ unsigned hist[256];
    __shared__ unsigned wsum[32];
    __shared__ unsigned sel_bin, sel_above, sel_cnt, ncand;
    __shared__ unsigned cand[TOPK3_CAP];
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if (nb <= K) {
        for (unsigned b = tid; b < nb; b += blockDim.x) out[b] = (int)b;
        if (tid == 0) *nk = (int)nb;
        return;
    }
    const unsigned lt = (1u << lane) - 1u;
    const bool v4 = (reinterpret_cast<size_t>(sc) & 15u) == 0u;
    auto load4 = [&](unsigned b0, unsigned (&u)[4]) {
        if (v4 && b0 + 3u < nb) {
            const float4 f = *reinterpret_cast<const float4*>(sc + b0);
            u[0] = score_key(f.x); u[1] = score_key(f.y); u[2] = score_key(f.z); u[3] = score_key(f.w);
        } else {
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) u[j] = b0 + j < nb ? score_key(sc[b0 + j]) : 0u;
        }
    };
    auto hadd = [&](bool in, unsigned bin) {   // all 32 lanes
        const unsigned peers = __match_any_sync(0xffffffffu, in ? bin : 256u);
        if (in && (peers & lt) == 0u) atomicAdd(&hist[bin], __popc(peers));
    };
    unsigned prefix = 0u, mask = 0u, remaining = K, cnt_sel = 0xffffffffu, nc = 0u;
    bool use_c = false;
    for (int d = 24; d >= 0; d -= 8) {
        if (tid < 256u) hist[tid] = 0u;
        if (tid == 0) ncand = 0u;
        __syncthreads();
        const bool compact = d == 16 && cnt_sel <= TOPK3_CAP;
        if (!use_c) {
            for (unsigned base = 0; base < nb; base += 4096u) {
                const unsigned b0 = base + 4u * tid;
                unsigned u[4];
                load4(b0, u);
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    const bool in = b0 + j < nb && (u[j] & mask) == prefix;
                    hadd(in, (u[j] >> d) & 255u);
                    if (compact) {
                        const unsigned bal = __ballot_sync(0xffffffffu, in);
                        if (bal) {
                            unsigned off = 0u;
                            if (lane == 0) off = atomicAdd(&ncand, (unsigned)__popc(bal));
                            off = __shfl_sync(0xffffffffu, off, 0);
                            if (in) cand[off + __popc(bal & lt)] = u[j];
                        }
                    }
                }
            }
        } else {
            for (unsigned i0 = 0; i0 < nc; i0 += 1024u) {
                const unsigned i = i0 + tid;
                const unsigned u = i < nc ? cand[i] : 0u;
                hadd(i < nc && (u & mask) == prefix, (u >> d) & 255u);
            }
        }
        __syncthreads();
        if (warp == 0) {   // as astral_q4_idx_topk2, also keeping the selected bin's count
            unsigned hb[8], s = 0u;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) { hb[j] = hist[255u - 8u * lane - j]; s += hb[j]; }
            unsigned x = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= (unsigned)o) x += u;
            }
            const unsigned excl = x - s;
            const unsigned hit = __ballot_sync(0xffffffffu, x >= remaining);
            const unsigned owner = hit ? (unsigned)(__ffs(hit) - 1) : 31u;
            if (lane == owner) {
                unsigned above = excl, cnt = hb[7];
                int bin = (int)(255u - 8u * lane - 7u);
#pragma unroll
                for (unsigned j = 0; j < 8u; ++j) {
                    const int bj = (int)(255u - 8u * lane - j);
                    if (bj == 0 || above + hb[j] >= remaining) { bin = bj; cnt = hb[j]; break; }
                    above += hb[j];
                }
                sel_bin = (unsigned)bin;
                sel_above = above;
                sel_cnt = cnt;
            }
        }
        __syncthreads();
        prefix |= sel_bin << d;
        mask |= 255u << d;
        remaining -= sel_above;
        cnt_sel = sel_cnt;
        if (compact) { use_c = true; nc = ncand; }
        __syncthreads();
    }
    // prefix is the K-th largest key; remaining = how many of the keys equal to it are kept. Element positions: the taken
    // greater keys before it plus min(equal keys before it, remaining).
    unsigned gcar = 0u, ecar = 0u;
    for (unsigned base = 0; base < nb; base += 4096u) {
        const unsigned b0 = base + 4u * tid;
        unsigned u[4], gm = 0u, em = 0u;
        load4(b0, u);
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (b0 + j < nb && u[j] > prefix) gm |= 1u << j;
            if (b0 + j < nb && u[j] == prefix) em |= 1u << j;
        }
        const unsigned cnt = (unsigned)__popc(gm) | ((unsigned)__popc(em) << 16);
        unsigned x = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned v = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= (unsigned)o) x += v;
        }
        if (lane == 31u) wsum[warp] = x;
        __syncthreads();
        const unsigned wv = wsum[lane];
        unsigned y = wv;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned v = __shfl_up_sync(0xffffffffu, y, o);
            if (lane >= (unsigned)o) y += v;
        }
        const unsigned tot = __shfl_sync(0xffffffffu, y, 31);
        const unsigned wex = __shfl_sync(0xffffffffu, y - wv, warp);
        const unsigned ex = wex + x - cnt;
        unsigned G = gcar + (ex & 0xffffu), E = ecar + (ex >> 16);
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (gm & (1u << j)) {
                out[G + min(E, remaining)] = (int)(b0 + j);
                ++G;
            } else if (em & (1u << j)) {
                if (E < remaining) out[G + E] = (int)(b0 + j);
                ++E;
            }
        }
        gcar += tot & 0xffffu;
        ecar += tot >> 16;
        __syncthreads();   // wsum is rewritten by the next round
    }
    if (tid == 0) *nk = (int)K;
}
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk3(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ kept,
                                                                       int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c,
                                                                       unsigned K, unsigned t0) { PDL_WAIT();
    const unsigned t = blockIdx.x, tq = t0 + t;
    const unsigned nb = min(((unsigned)pos_p[0] + tq + 1u) / c, nbmax);
    topk3_row(scores + (u64)t * nbmax, nb, K, kept + (u64)tq * K, nkept + tq);
}

// L4 (opt-in ASTRAL_Q4_TOPK4=1, with TOPK3): astral_q4_idx_topk3's output (the same kept blocks in the same order, the same counts)
// from fewer reads of the row. topk3's first pass bins the keys' top byte, which for scores >= 0 is the exponent's top 7 bits: at
// 204,800 nearly every score of a row falls into two or three bins, so its next passes read the whole row again before the keys
// fit its shared memory (five reads in all). topk4 bins the top 13 bits (exponent and 4 mantissa bits) in its first read, then
// copies the keys at or above the selected bin with their indexes, in index order, into shared memory (K plus that bin's keys,
// at most TOPK4_CAP), resolves the low 19 bits there (10 + 9) and writes the kept blocks from the copy: two reads of the row. A row
// whose copy would not fit resolves them and writes over the row (four reads). The K-th largest key and the ties taken among the
// keys equal to it are topk3's, and the kept blocks are written in index order: the same output. grid = group size, 1024 threads,
// TOPK4_SMEM bytes of dynamic shared memory (one block per SM, as topk3).
#define TOPK4_BINS 8192u
#define TOPK4_CAP 8192u
// Inclusive scan of v over the block (1024 threads); *total = the block's sum. Ends with a barrier (wsum may be reused).
__device__ __forceinline__ unsigned topk4_scan(unsigned v, unsigned* wsum, unsigned lane, unsigned warp, unsigned* total) {
    unsigned x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= (unsigned)o) x += u;
    }
    if (lane == 31u) wsum[warp] = x;
    __syncthreads();
    const unsigned wv = wsum[lane];
    unsigned y = wv;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, y, o);
        if (lane >= (unsigned)o) y += u;
    }
    *total = __shfl_sync(0xffffffffu, y, 31);
    const unsigned wex = __shfl_sync(0xffffffffu, y - wv, warp);
    __syncthreads();
    return wex + x;
}
// The bin of the remaining-th largest key counted in hist[0, nbins), as topk3 picks it (bins descending, the first where the keys
// above it plus its own reach `remaining`, else bin 0): sel = {bin, keys in higher bins, keys in the bin}. All 1024 threads; ends
// with a barrier.
__device__ __forceinline__ void topk4_select(const unsigned* hist, unsigned nbins, unsigned remaining, unsigned* wsum, unsigned* sel,
                                             unsigned tid, unsigned lane, unsigned warp) {
    const unsigned w = (nbins + 1023u) / 1024u;
    unsigned s = 0u;
    for (unsigned j = 0; j < w; ++j) {
        const unsigned r = w * tid + j;
        if (r < nbins) s += hist[nbins - 1u - r];
    }
    unsigned tot;
    const unsigned incl = topk4_scan(s, wsum, lane, warp, &tot);
    unsigned above = incl - s;
    const bool owner = (above < remaining && remaining <= incl) || (tot < remaining && w * tid < nbins && w * (tid + 1u) >= nbins);
    if (owner) {
        for (unsigned j = 0; j < w; ++j) {
            const unsigned r = w * tid + j;
            if (r >= nbins) break;
            const unsigned b = nbins - 1u - r, h = hist[b];
            if (b == 0u || above + h >= remaining) {
                sel[0] = b;
                sel[1] = above;
                sel[2] = h;
                break;
            }
            above += h;
        }
    }
    __syncthreads();
}
template <bool SAMPLE>
__device__ __forceinline__ void topk4_body(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ kept, int* __restrict__ nkept,
                                           const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0) {
    extern __shared__ __align__(16) unsigned topk4_sm[];
    unsigned* hist = topk4_sm;                 // TOPK4_BINS
    unsigned* ckey = hist + TOPK4_BINS;        // TOPK4_CAP
    unsigned* cidx = ckey + TOPK4_CAP;         // TOPK4_CAP
    __shared__ unsigned wsum[32];
    __shared__ unsigned sel[3];
    const unsigned t = blockIdx.x, tq = t0 + t;
    const unsigned nb = min(((unsigned)pos_p[0] + tq + 1u) / c, nbmax);
    const float* __restrict__ sc = scores + (u64)t * nbmax;
    int* __restrict__ out = kept + (u64)tq * K;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if (nb <= K) {
        for (unsigned b = tid; b < nb; b += blockDim.x) out[b] = (int)b;
        if (tid == 0) nkept[tq] = (int)nb;
        return;
    }
    const unsigned lt = (1u << lane) - 1u;
    const bool v4 = (reinterpret_cast<size_t>(sc) & 15u) == 0u;
    auto load4 = [&](unsigned b0, unsigned* u) {
        if (v4 && b0 + 3u < nb) {
            const float4 f = *reinterpret_cast<const float4*>(sc + b0);
            u[0] = score_key(f.x); u[1] = score_key(f.y); u[2] = score_key(f.z); u[3] = score_key(f.w);
        } else {
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) u[j] = b0 + j < nb ? score_key(sc[b0 + j]) : 0u;
        }
    };
    auto hadd = [&](bool in, unsigned bin) {   // all 32 lanes
        const unsigned peers = __match_any_sync(0xffffffffu, in ? bin : 0xffffffffu);
        if (in && (peers & lt) == 0u) atomicAdd(&hist[bin], __popc(peers));
    };
    // The keys at or above bin lo (top 13 bits) and their indexes, in index order, into the copy (the first TOPK4_CAP of them):
    // returns how many there are.
    auto copy_from = [&](unsigned lo) {
        unsigned n = 0u;
        for (unsigned base = 0; base < nb; base += 4096u) {
            const unsigned b0 = base + 4u * tid;
            unsigned u[4], m = 0u;
            load4(b0, u);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
                if (b0 + j < nb && (u[j] >> 19) >= lo) m |= 1u << j;
            unsigned tot;
            unsigned at = n + topk4_scan((unsigned)__popc(m), wsum, lane, warp, &tot) - (unsigned)__popc(m);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
                if (m & (1u << j)) {
                    if (at < TOPK4_CAP) {
                        ckey[at] = u[j];
                        cidx[at] = b0 + j;
                    }
                    ++at;
                }
            n += tot;
        }
        return n;
    };
    unsigned prefix = 0u, mask = 0u, remaining = K, nc = 0u;
    bool fit = false;
    if (SAMPLE) {
        // topk5: a lower bound from a sample (the first 8 keys of every 64): the bin of the sample's (K / 4)-th largest key. When
        // the keys at or above it number at least K and fit the copy, the K-th largest key is among them: one read of the row
        // (the copy) instead of the histogram and the copy; else the topk4 steps below.
        for (unsigned i = tid; i < TOPK4_BINS; i += 1024u) hist[i] = 0u;
        __syncthreads();
        for (unsigned s0 = 0; s0 < nb; s0 += 65536u) {
            const unsigned b0 = s0 + 64u * tid;
            unsigned u[8];
            load4(b0, u);
            load4(b0 + 4u, u + 4);
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) hadd(b0 + j < nb, u[j] >> 19);
        }
        __syncthreads();
        const unsigned ns = (nb / 64u) * 8u + min(8u, nb % 64u), rs = max(1u, K / 4u);
        if (ns >= rs) {
            topk4_select(hist, TOPK4_BINS, rs, wsum, sel, tid, lane, warp);
            nc = copy_from(sel[0]);
            fit = nc >= K && nc <= TOPK4_CAP;
            if (fit) {   // the top 13 bits over the copy
                for (unsigned i = tid; i < TOPK4_BINS; i += 1024u) hist[i] = 0u;
                __syncthreads();
                for (unsigned i0 = 0; i0 < nc; i0 += 1024u) {
                    const unsigned i = i0 + tid;
                    hadd(i < nc, i < nc ? ckey[i] >> 19 : 0u);
                }
                __syncthreads();
                topk4_select(hist, TOPK4_BINS, K, wsum, sel, tid, lane, warp);
                prefix = sel[0] << 19;
                mask = 0xfff80000u;
                remaining = K - sel[1];
            } else {
                nc = 0u;
            }
        }
    }
    if (!fit) {
        // First read: the top 13 bits.
        for (unsigned i = tid; i < TOPK4_BINS; i += 1024u) hist[i] = 0u;
        __syncthreads();
        for (unsigned base = 0; base < nb; base += 8192u) {
            unsigned u[8];
            load4(base + 4u * tid, u);
            load4(base + 4096u + 4u * tid, u + 4);
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) hadd(base + (j >> 2) * 4096u + 4u * tid + (j & 3u) < nb, u[j] >> 19);
        }
        __syncthreads();
        topk4_select(hist, TOPK4_BINS, K, wsum, sel, tid, lane, warp);
        const unsigned b1 = sel[0];
        prefix = b1 << 19;
        mask = 0xfff80000u;
        remaining = K - sel[1];
        fit = sel[1] + sel[2] <= TOPK4_CAP;
        if (fit) nc = copy_from(b1);   // second read
    }
    // The low 19 bits: 10, then 9.
#pragma unroll
    for (unsigned lvl = 0; lvl < 2u; ++lvl) {
        const unsigned d = lvl == 0u ? 9u : 0u, nbin = lvl == 0u ? 1024u : 512u, bm = nbin - 1u;
        for (unsigned i = tid; i < nbin; i += 1024u) hist[i] = 0u;
        __syncthreads();
        if (fit) {
            for (unsigned i0 = 0; i0 < nc; i0 += 1024u) {
                const unsigned i = i0 + tid;
                const unsigned u = i < nc ? ckey[i] : 0u;
                hadd(i < nc && (u & mask) == prefix, (u >> d) & bm);
            }
        } else {
            for (unsigned base = 0; base < nb; base += 4096u) {
                const unsigned b0 = base + 4u * tid;
                unsigned u[4];
                load4(b0, u);
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) hadd(b0 + j < nb && (u[j] & mask) == prefix, (u[j] >> d) & bm);
            }
        }
        __syncthreads();
        topk4_select(hist, nbin, remaining, wsum, sel, tid, lane, warp);
        prefix |= sel[0] << d;
        mask |= bm << d;
        remaining -= sel[1];
    }
    // prefix is the K-th largest key; remaining = how many of the keys equal to it are kept. Element positions as topk3: the taken
    // greater keys before it plus min(equal keys before it, remaining), over the copy (index order) or the row.
    const unsigned n_src = fit ? nc : nb;
    unsigned gcar = 0u, ecar = 0u;
    for (unsigned base = 0; base < n_src; base += 4096u) {
        const unsigned i0 = base + 4u * tid;
        unsigned u[4], ix[4], gm = 0u, em = 0u;
        if (fit) {
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                u[j] = i0 + j < nc ? ckey[i0 + j] : 0u;
                ix[j] = i0 + j < nc ? cidx[i0 + j] : 0u;
            }
        } else {
            load4(i0, u);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) ix[j] = i0 + j;
        }
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (i0 + j < n_src && u[j] > prefix) gm |= 1u << j;
            if (i0 + j < n_src && u[j] == prefix) em |= 1u << j;
        }
        const unsigned cnt = (unsigned)__popc(gm) | ((unsigned)__popc(em) << 16);
        unsigned tot;
        const unsigned ex = topk4_scan(cnt, wsum, lane, warp, &tot) - cnt;
        unsigned G = gcar + (ex & 0xffffu), E = ecar + (ex >> 16);
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (gm & (1u << j)) {
                out[G + min(E, remaining)] = (int)ix[j];
                ++G;
            } else if (em & (1u << j)) {
                if (E < remaining) out[G + E] = (int)ix[j];
                ++E;
            }
        }
        gcar += tot & 0xffffu;
        ecar += tot >> 16;
    }
    if (tid == 0) nkept[tq] = (int)K;
}

extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk4(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ kept,
                                                                       int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c,
                                                                       unsigned K, unsigned t0) { PDL_WAIT();
    topk4_body<false>(scores, nbmax, kept, nkept, pos_p, c, K, t0);
}
// L4 (opt-in ASTRAL_Q4_TOPK5=1, with TOPK3): astral_q4_idx_topk4 that first bounds the K-th largest key from a sample of the row
// (ncu11: topk4's first read waits on __match_any_sync for every key); the same output. Grid and shared memory as topk4.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk5(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ kept,
                                                                       int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c,
                                                                       unsigned K, unsigned t0) { PDL_WAIT();
    topk4_body<true>(scores, nbmax, kept, nkept, pos_p, c, K, t0);
}

// Q4-21 (opt-in ASTRAL_Q4_TOPK_SEG=1, with TOPK3; small groups: decode and verify): the kept blocks of a row in two launches
// instead of one block over the whole row. astral_q4_idx_topk_seg: block (p, t) keeps the top K of segment p (S scores) of row t
// by topk3_row into ws_i[t][p][..] (segment-local indexes, ascending) and its count into ws_n[t][p]. astral_q4_idx_topk_merge:
// one block per row compacts the candidates (segment order: ascending block index) with their keys into shared memory and
// selects K of them as topk3 does (the K-th largest key; of the keys equal to it, the first in index order), writing them in
// ascending order. The row's top K (key descending, then index ascending) are each in its segment's top K, and the K-th largest
// key and the ties among the candidates are those of the row: the same kept blocks and counts as astral_q4_idx_topk3.
template <bool TB>
__device__ __forceinline__ void astral_q4_idx_topk_seg_b(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ ws_i, int* __restrict__ ws_n, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) {
    const unsigned p = blockIdx.x, t = blockIdx.y, tq = t0 + t;
    const unsigned nb = min((row_pos<TB>(pos_p, tq) + 1u) / c, nbmax), s0 = p * S;
    const unsigned len = nb > s0 ? min(S, nb - s0) : 0u;
    topk3_row(scores + (u64)t * nbmax + s0, len, K, ws_i + ((u64)t * P + p) * K, ws_n + (u64)t * P + p);
}
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk_seg(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ ws_i, int* __restrict__ ws_n, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) { PDL_WAIT();
    astral_q4_idx_topk_seg_b<false>(scores, nbmax, ws_i, ws_n, pos_p, c, K, t0, S, P);
}
// KV-3: rows of a rows table.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk_seg_l(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ ws_i, int* __restrict__ ws_n, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) { PDL_WAIT();
    astral_q4_idx_topk_seg_b<true>(scores, nbmax, ws_i, ws_n, pos_p, c, K, t0, S, P);
}
// The merge of one row (`sc`: its scores, wi / wn: its P segments' candidates and counts, more than K in all). CG: the candidates are
// read through L2: other blocks of this launch wrote them.
template <bool CG>
__device__ __forceinline__ void topk_merge_row(const float* __restrict__ sc, const int* __restrict__ wi, const int* __restrict__ wn, unsigned K, unsigned S, unsigned P, int* __restrict__ out, int* __restrict__ nk) {
    extern __shared__ unsigned tm_smem[];   // keys [P K], then block indexes [P K]
    __shared__ unsigned hist[256], soff[33], wq[32], wt[32];
    __shared__ unsigned sel_bin, sel_above;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    unsigned* keys = tm_smem;
    unsigned* sidx = tm_smem + P * K;
    if (tid == 0) {
        unsigned o = 0u;
        for (unsigned p = 0; p < P; ++p) { soff[p] = o; o += (unsigned)(CG ? __ldcg(wn + p) : wn[p]); }
        soff[P] = o;
    }
    __syncthreads();
    for (unsigned i = tid; i < P * K; i += blockDim.x) {
        const unsigned p = i / K, j = i - p * K;
        if (j < soff[p + 1u] - soff[p]) {
            const int* w = wi + (u64)p * K + j;
            const unsigned b = p * S + (unsigned)(CG ? __ldcg(w) : *w);
            sidx[soff[p] + j] = b;
            keys[soff[p] + j] = score_key(sc[b]);
        }
    }
    __syncthreads();
    const unsigned n = soff[P], lt = (1u << lane) - 1u;
    unsigned prefix = 0u, mask = 0u, remaining = K;
    for (int d = 24; d >= 0; d -= 8) {   // as astral_q4_idx_topk2, over the candidates
        if (tid < 256u) hist[tid] = 0u;
        __syncthreads();
        for (unsigned i0 = 0; i0 < n; i0 += blockDim.x) {
            const unsigned i = i0 + tid;
            const unsigned u = i < n ? keys[i] : 0u;
            const bool in = i < n && (u & mask) == prefix;
            const unsigned bin = in ? (u >> d) & 255u : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (in && (peers & lt) == 0u) atomicAdd(&hist[bin], __popc(peers));
        }
        __syncthreads();
        if (warp == 0) {
            unsigned hb[8], s = 0u;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) { hb[j] = hist[255u - 8u * lane - j]; s += hb[j]; }
            unsigned x = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= (unsigned)o) x += u;
            }
            const unsigned excl = x - s;
            const unsigned hit = __ballot_sync(0xffffffffu, x >= remaining);
            const unsigned owner = hit ? (unsigned)(__ffs(hit) - 1) : 31u;
            if (lane == owner) {
                unsigned above = excl;
                int bin = (int)(255u - 8u * lane - 7u);
#pragma unroll
                for (unsigned j = 0; j < 8u; ++j) {
                    const int bj = (int)(255u - 8u * lane - j);
                    if (bj == 0 || above + hb[j] >= remaining) { bin = bj; break; }
                    above += hb[j];
                }
                sel_bin = (unsigned)bin;
                sel_above = above;
            }
        }
        __syncthreads();
        prefix |= sel_bin << d;
        mask |= 255u << d;
        remaining -= sel_above;
        __syncthreads();
    }
    unsigned eq_carry = 0u, sel_carry = 0u;
    for (unsigned i0 = 0; i0 < n; i0 += blockDim.x) {
        const unsigned i = i0 + tid;
        const unsigned u = i < n ? keys[i] : 0u;
        const bool gt = i < n && u > prefix, eq = i < n && u == prefix;
        const unsigned eb = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wq[warp] = __popc(eb);
        __syncthreads();
        unsigned eq_tot;
        const unsigned eq_rank = eq_carry + topk2_warp_excl(wq, __popc(eb), warp, lane, &eq_tot) + __popc(eb & lt);
        const bool take = gt || (eq && eq_rank < remaining);
        const unsigned tb = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wt[warp] = __popc(tb);
        __syncthreads();
        unsigned sel_tot;
        const unsigned at = sel_carry + topk2_warp_excl(wt, __popc(tb), warp, lane, &sel_tot) + __popc(tb & lt);
        if (take) out[at] = (int)sidx[i];
        eq_carry += eq_tot;
        sel_carry += sel_tot;
        __syncthreads();
    }
    if (tid == 0) *nk = (int)K;
}
template <bool TB>
__device__ __forceinline__ void astral_q4_idx_topk_merge_b(const float* __restrict__ scores, unsigned nbmax, const int* __restrict__ ws_i, const int* __restrict__ ws_n, int* __restrict__ kept, int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) {
    const unsigned t = blockIdx.x, tid = threadIdx.x, tq = t0 + t;
    const unsigned nb = min((row_pos<TB>(pos_p, tq) + 1u) / c, nbmax);
    int* out = kept + (u64)tq * K;
    if (nb <= K) {
        for (unsigned b = tid; b < nb; b += blockDim.x) out[b] = (int)b;
        if (tid == 0) nkept[tq] = (int)nb;
        return;
    }
    topk_merge_row<false>(scores + (u64)t * nbmax, ws_i + (u64)t * P * K, ws_n + (u64)t * P, K, S, P, out, nkept + tq);
}
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk_merge(const float* __restrict__ scores, unsigned nbmax, const int* __restrict__ ws_i, const int* __restrict__ ws_n, int* __restrict__ kept, int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) { PDL_WAIT();
    astral_q4_idx_topk_merge_b<false>(scores, nbmax, ws_i, ws_n, kept, nkept, pos_p, c, K, t0, S, P);
}
// KV-3: rows of a rows table.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk_merge_l(const float* __restrict__ scores, unsigned nbmax, const int* __restrict__ ws_i, const int* __restrict__ ws_n, int* __restrict__ kept, int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) { PDL_WAIT();
    astral_q4_idx_topk_merge_b<true>(scores, nbmax, ws_i, ws_n, kept, nkept, pos_p, c, K, t0, S, P);
}
// ASTRAL_Q4_IDX_FUSE=1: astral_q4_idx_topk_seg_l and _merge_l in one launch, the same kept blocks and counts. A row of at most `solo`
// scores is one segment (block 0 writes its result; nothing to merge). Of a longer one the block that ends last (cnt[t], back at 0
// afterwards) merges the segments that hold scores. grid = (P, rows), 1024 threads, dynamic shared memory P x K x 8 bytes, solo >= K.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk_fused_l(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ ws_i, int* __restrict__ ws_n, int* __restrict__ kept, int* __restrict__ nkept, unsigned* __restrict__ cnt, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned S, unsigned P, unsigned solo) { PDL_WAIT();
    __shared__ unsigned last;
    const unsigned p = blockIdx.x, t = blockIdx.y;
    const unsigned nb = min((row_pos<true>(pos_p, t) + 1u) / c, nbmax);
    const bool one = nb <= solo;
    const unsigned live = one ? 1u : (nb + S - 1u) / S;
    if (p >= live) return;
    const float* sc = scores + (u64)t * nbmax;
    int* wi = ws_i + (u64)t * P * K;
    int* wn = ws_n + (u64)t * P;
    int* out = kept + (u64)t * K;
    topk3_row(sc + p * S, one ? nb : min(S, nb - p * S), K, one ? out : wi + (u64)p * K, one ? nkept + t : wn + p);
    if (one) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt + t, 1u) == live - 1u ? 1u : 0u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    topk_merge_row<true>(sc, wi, wn, K, S, live, out, nkept + t);
    if (threadIdx.x == 0) cnt[t] = 0u;
}

// Attention over the kept positions (head_dim 256): the kept blocks' c positions each, then the
// tail [nb c, p]. Splits of SPARSE_SB kept blocks (SPARSE_SB c positions); the split after the
// last block split holds the tail. grid = (heads, max_splits, T), 4 warps, one warp per key at a
// time (lane = 8 dims), online softmax per warp, merged per block into
// part[t][h][split] = {m, l, acc[256]}; astral_q4_attn_sparse_merge combines the splits.
#define Q4_HD 256
#define SPARSE_SB 16
__device__ __forceinline__ unsigned sparse_splits(unsigned nk, unsigned nb, unsigned c, unsigned pos) {
    return (nk + SPARSE_SB - 1u) / SPARSE_SB + ((pos + 1u > nb * c) ? 1u : 0u);
}
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse(const float* __restrict__ q, const __half* __restrict__ kc,
                                                                        const __half* __restrict__ vc, float* __restrict__ part,
                                                                        const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                        unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                        unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                        unsigned max_splits) { PDL_WAIT();
    const unsigned h = blockIdx.x, sp = blockIdx.y, z = blockIdx.z;
    const unsigned g = h / (heads / kvh);
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    if (sp >= sparse_splits(nk, nb, c, pos) || sp >= max_splits) return;
    const int* kb = kept + (u64)z * K;
    // Slots of this split: kept blocks [sp SB, sp SB + SB) x c positions, or the tail.
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned width = kvh * Q4_HD;
    const float* qh = q + ((u64)z * heads + h) * Q4_HD + lane * 8u;
    float qv[8];
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) qv[d] = qh[d];
    float m = -INFINITY, l = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned s = warp; s < nslot; s += 4u) {
        const unsigned j = tail ? nb * c + s : (unsigned)kb[sp * SPARSE_SB + s / c] * c + s % c;
        const uint4 kr = *reinterpret_cast<const uint4*>(kc + (u64)j * width + (u64)g * Q4_HD + lane * 8u);
        const uint4 vr = *reinterpret_cast<const uint4*>(vc + (u64)j * width + (u64)g * Q4_HD + lane * 8u);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&kr);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vr);
        float sc = 0.0f;
#pragma unroll
        for (unsigned d = 0; d < 4; ++d) {
            const float2 kk = __half22float2(kh2[d]);
            sc = fmaf(qv[2 * d], kk.x, sc);
            sc = fmaf(qv[2 * d + 1], kk.y, sc);
        }
        sc = warp_sum(sc) * scale;
        const float mx = fmaxf(m, sc);
        const float cf = expf(m - mx), p = expf(sc - mx);
        l = l * cf + p;
#pragma unroll
        for (unsigned d = 0; d < 4; ++d) {
            const float2 vv = __half22float2(vh2[d]);
            acc[2 * d] = fmaf(p, vv.x, acc[2 * d] * cf);
            acc[2 * d + 1] = fmaf(p, vv.y, acc[2 * d + 1] * cf);
        }
        m = mx;
    }
    __shared__ float wm[4], wl[4], wacc[4][Q4_HD];
    if (lane == 0) { wm[warp] = m; wl[warp] = l; }
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) wacc[warp][lane * 8u + d] = acc[d];
    __syncthreads();
    const float M = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    float* out = part + (((u64)z * heads + h) * max_splits + sp) * (Q4_HD + 2);
    for (unsigned d = threadIdx.x; d < Q4_HD; d += blockDim.x) {
        float a = 0.0f;
        for (unsigned w = 0; w < 4; ++w) a = fmaf(wacc[w][d], wm[w] == -INFINITY ? 0.0f : expf(wm[w] - M), a);
        out[2 + d] = a;
    }
    if (threadIdx.x == 0) {
        float L = 0.0f;
        for (unsigned w = 0; w < 4; ++w) L = fmaf(wl[w], wm[w] == -INFINITY ? 0.0f : expf(wm[w] - M), L);
        out[0] = M;
        out[1] = L;
    }
}
// Q4-17b (opt-in ASTRAL_Q4_KV=fp8): QSA K / V in FP8 E4M3 with one f32 scale per (position, kv head) = amax / 448 of
// that row's head (Inkling's KV8 rule, so nothing saturates): bytes [capacity][kvh][256], scales [capacity][kvh].
__device__ float block_absmax(float v) {
    __shared__ float part[32];
    __shared__ float total;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = lane < (blockDim.x >> 5) ? part[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (lane == 0) total = t;
    }
    __syncthreads();
    return total;
}
// Four e4m3 (byte i = element i) to f32, exactly (through cvt.rn.f16x2.e4m3x2).
__device__ __forceinline__ float4 q4_e4m3x4(unsigned w) {
    const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3)));
    const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16), __NV_E4M3)));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
// astral_qw_attn_prep with the K and V rows stored in FP8: q and gate as there (bit for bit); a K or V row of a head is
// divided by its scale and rounded to e4m3 (satfinite, nearest).
template <bool TB>
__device__ __forceinline__ void astral_q4_attn_prep8_b(const float* __restrict__ qg, const float* __restrict__ k, const float* __restrict__ v, unsigned row_stride, const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ q_out, float* __restrict__ gate_out, u8* __restrict__ kc, u8* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, unsigned hd, unsigned rot, float theta, float eps, unsigned capacity) {
    const unsigned job = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const unsigned pos = min(row_pos<TB>(pos_p, t), capacity - 1u);
    __shared__ float xs[512];
    const bool is_v = job >= heads + kvh;
    unsigned h;
    float r;
    if (is_v) {
        h = job - heads - kvh;
        r = v[(u64)t * row_stride + (u64)h * hd + i];
    } else {
        const bool is_k = job >= heads;
        h = is_k ? job - heads : job;
        const float x = is_k ? k[(u64)t * row_stride + (u64)h * hd + i] : qg[(u64)t * row_stride + (u64)h * 2u * hd + i];
        if (!is_k) gate_out[((u64)t * heads + h) * hd + i] = qg[(u64)t * row_stride + (u64)h * 2u * hd + hd + i];
        const float inv = rsqrtf(block_sum(x * x) / (float)hd + eps);
        const float y = x * inv * (is_k ? kn[i] : qn[i]);
        xs[i] = y;
        __syncthreads();
        r = y;
        if (i < rot) {
            const unsigned half = rot / 2u, f = i % half;
            const float inv_freq = powf(theta, -2.0f * (float)f / (float)rot);
            float sn, cs;
            sincosf((float)pos * inv_freq, &sn, &cs);
            r = i < half ? y * cs - xs[i + half] * sn : y * cs + xs[i - half] * sn;
        }
        if (!is_k) {
            q_out[((u64)t * heads + h) * hd + i] = r;
            return;
        }
    }
    const float amax = block_absmax(fabsf(r));
    const float inv_s = amax > 0.0f ? 448.0f / amax : 0.0f;
    const u64 row = (u64)pos * kvh + h;
    row_ptr<TB>(is_v ? vc : kc, pos_p, t)[row * hd + i] = (u8)__nv_cvt_float_to_fp8(r * inv_s, __NV_SATFINITE, __NV_E4M3);
    if (i == 0) row_ptr<TB>(is_v ? vs : ks, pos_p, t)[row] = amax / 448.0f;
}
extern "C" __global__ void astral_q4_attn_prep8(const float* __restrict__ qg, const float* __restrict__ k, const float* __restrict__ v, unsigned row_stride, const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ q_out, float* __restrict__ gate_out, u8* __restrict__ kc, u8* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, unsigned hd, unsigned rot, float theta, float eps, unsigned capacity) { PDL_WAIT();
    astral_q4_attn_prep8_b<false>(qg, k, v, row_stride, qn, kn, q_out, gate_out, kc, vc, ks, vs, pos_p, heads, kvh, hd, rot, theta, eps, capacity);
}
// KV-3: rows of a rows table.
extern "C" __global__ void astral_q4_attn_prep8_l(const float* __restrict__ qg, const float* __restrict__ k, const float* __restrict__ v, unsigned row_stride, const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ q_out, float* __restrict__ gate_out, u8* __restrict__ kc, u8* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, unsigned hd, unsigned rot, float theta, float eps, unsigned capacity) { PDL_WAIT();
    astral_q4_attn_prep8_b<true>(qg, k, v, row_stride, qn, kn, q_out, gate_out, kc, vc, ks, vs, pos_p, heads, kvh, hd, rot, theta, eps, capacity);
}
// astral_q4_attn_sparse on FP8 K / V: a lane reads 8 bytes of K and of V; a key's score is the dot product with the
// decoded bytes times the row's K scale (then the softmax scale), and its weight on V is p times the row's V scale.
// With power-of-two scales and values exact in f16 the outputs equal astral_q4_attn_sparse's bit for bit.
template <bool TB>
__device__ __forceinline__ void astral_q4_attn_sparse8_b(const float* __restrict__ q, const u8* __restrict__ kc, const u8* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs, float* __restrict__ part, const int* __restrict__ kept, const int* __restrict__ nkept, unsigned K, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, float scale, unsigned c, unsigned capacity, unsigned max_splits) {
    const unsigned h = blockIdx.x, sp = blockIdx.y, z = blockIdx.z;
    const unsigned g = h / (heads / kvh);
    const unsigned pos = min(row_pos<TB>(pos_p, z), capacity - 1u);
    if (TB) {
        kc = row_ptr<TB>(kc, pos_p, z);
        vc = row_ptr<TB>(vc, pos_p, z);
        ks = row_ptr<TB>(ks, pos_p, z);
        vs = row_ptr<TB>(vs, pos_p, z);
    }
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    if (sp >= sparse_splits(nk, nb, c, pos) || sp >= max_splits) return;
    const int* kb = kept + (u64)z * K;
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const float* qh = q + ((u64)z * heads + h) * Q4_HD + lane * 8u;
    float qv[8];
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) qv[d] = qh[d];
    float m = -INFINITY, l = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned s = warp; s < nslot; s += 4u) {
        const unsigned j = tail ? nb * c + s : (unsigned)kb[sp * SPARSE_SB + s / c] * c + s % c;
        const u64 row = (u64)j * kvh + g;
        const uint2 kr = *reinterpret_cast<const uint2*>(kc + row * Q4_HD + lane * 8u);
        const uint2 vr = *reinterpret_cast<const uint2*>(vc + row * Q4_HD + lane * 8u);
        const float4 k0 = q4_e4m3x4(kr.x), k1 = q4_e4m3x4(kr.y);
        const float kk[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        float sc = 0.0f;
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) sc = fmaf(qv[d], kk[d], sc);
        sc = warp_sum(sc) * ks[row] * scale;
        const float mx = fmaxf(m, sc);
        const float cf = expf(m - mx), p = expf(sc - mx);
        l = l * cf + p;
        const float pv = p * vs[row];
        const float4 v0 = q4_e4m3x4(vr.x), v1 = q4_e4m3x4(vr.y);
        const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) acc[d] = fmaf(pv, vv[d], acc[d] * cf);
        m = mx;
    }
    __shared__ float wm[4], wl[4], wacc[4][Q4_HD];
    if (lane == 0) { wm[warp] = m; wl[warp] = l; }
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) wacc[warp][lane * 8u + d] = acc[d];
    __syncthreads();
    const float M = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    float* out = part + (((u64)z * heads + h) * max_splits + sp) * (Q4_HD + 2);
    for (unsigned d = threadIdx.x; d < Q4_HD; d += blockDim.x) {
        float a = 0.0f;
        for (unsigned w = 0; w < 4; ++w) a = fmaf(wacc[w][d], wm[w] == -INFINITY ? 0.0f : expf(wm[w] - M), a);
        out[2 + d] = a;
    }
    if (threadIdx.x == 0) {
        float L = 0.0f;
        for (unsigned w = 0; w < 4; ++w) L = fmaf(wl[w], wm[w] == -INFINITY ? 0.0f : expf(wm[w] - M), L);
        out[0] = M;
        out[1] = L;
    }
}
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8(const float* __restrict__ q, const u8* __restrict__ kc, const u8* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs, float* __restrict__ part, const int* __restrict__ kept, const int* __restrict__ nkept, unsigned K, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, float scale, unsigned c, unsigned capacity, unsigned max_splits) { PDL_WAIT();
    astral_q4_attn_sparse8_b<false>(q, kc, vc, ks, vs, part, kept, nkept, K, pos_p, heads, kvh, scale, c, capacity, max_splits);
}
// KV-3: rows of a rows table.
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8_l(const float* __restrict__ q, const u8* __restrict__ kc, const u8* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs, float* __restrict__ part, const int* __restrict__ kept, const int* __restrict__ nkept, unsigned K, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, float scale, unsigned c, unsigned capacity, unsigned max_splits) { PDL_WAIT();
    astral_q4_attn_sparse8_b<true>(q, kc, vc, ks, vs, part, kept, nkept, K, pos_p, heads, kvh, scale, c, capacity, max_splits);
}
// M4-D: astral_q4_attn_sparse8 for all the heads of one KV head (at most 8, c at most 4). grid = (kvh, max_splits, T),
// 128 x (heads / kvh) threads. The split's K / V bytes and scales are staged in shared memory once; warp 4 hh + w then
// does exactly what warp w of astral_q4_attn_sparse8's block for head g (heads / kvh) + hh does (slots w, w + 4, ...,
// the same operations in the same order), reading the bytes from shared memory, and the head's 128 threads merge its 4
// warps as there. The outputs are bit for bit astral_q4_attn_sparse8's; each KV row is read from L2 once per KV head
// instead of once per head.
#define SPARSE_HG 8
extern "C" __global__ void __launch_bounds__(1024) astral_q4_attn_sparse8_g(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                           const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                           const float* __restrict__ vs, float* __restrict__ part,
                                                                           const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                           unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                           unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                           unsigned max_splits) { PDL_WAIT();
    // K bytes then V bytes of up to SPARSE_SB x 4 slots; after the slots are read, the warps' accumulators.
    __shared__ __align__(16) float sm[SPARSE_HG * 4 * Q4_HD];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wm[SPARSE_HG][4], wl[SPARSE_HG][4];
    const unsigned g = blockIdx.x, sp = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    if (sp >= sparse_splits(nk, nb, c, pos) || sp >= max_splits) return;
    const int* kb = kept + (u64)z * K;
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    u8* kbuf = reinterpret_cast<u8*>(sm);
    u8* vbuf = kbuf + SPARSE_SB * 4u * Q4_HD;
    for (unsigned i = threadIdx.x; i < nslot * 64u; i += blockDim.x) {   // per slot: 32 8-byte words of K, then 32 of V
        const unsigned s = i >> 6, isv = (i >> 5) & 1u, wd = i & 31u;
        const unsigned j = tail ? nb * c + s : (unsigned)kb[sp * SPARSE_SB + s / c] * c + s % c;
        const u64 row = (u64)j * kvh + g;
        *reinterpret_cast<uint2*>((isv ? vbuf : kbuf) + s * Q4_HD + wd * 8u) = *reinterpret_cast<const uint2*>((isv ? vc : kc) + row * Q4_HD + wd * 8u);
        if (wd == 0u) (isv ? vss : kss)[s] = (isv ? vs : ks)[row];
    }
    __syncthreads();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, w = warp & 3u, hh = warp >> 2;
    const unsigned h = g * hg + hh;
    const float* qh = q + ((u64)z * heads + h) * Q4_HD + lane * 8u;
    float qv[8];
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) qv[d] = qh[d];
    float m = -INFINITY, l = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned s = w; s < nslot; s += 4u) {
        const uint2 kr = *reinterpret_cast<const uint2*>(kbuf + s * Q4_HD + lane * 8u);
        const uint2 vr = *reinterpret_cast<const uint2*>(vbuf + s * Q4_HD + lane * 8u);
        const float4 k0 = q4_e4m3x4(kr.x), k1 = q4_e4m3x4(kr.y);
        const float kk[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        float sc = 0.0f;
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) sc = fmaf(qv[d], kk[d], sc);
        sc = warp_sum(sc) * kss[s] * scale;
        const float mx = fmaxf(m, sc);
        const float cf = expf(m - mx), p = expf(sc - mx);
        l = l * cf + p;
        const float pv = p * vss[s];
        const float4 v0 = q4_e4m3x4(vr.x), v1 = q4_e4m3x4(vr.y);
        const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) acc[d] = fmaf(pv, vv[d], acc[d] * cf);
        m = mx;
    }
    __syncthreads();   // every warp is done with the K / V bytes: sm now holds the accumulators [hh][w][256]
    float* wacc = sm + hh * 4u * Q4_HD;
    if (lane == 0) { wm[hh][w] = m; wl[hh][w] = l; }
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) wacc[w * Q4_HD + lane * 8u + d] = acc[d];
    __syncthreads();
    const unsigned ti = threadIdx.x & 127u;
    const float M = fmaxf(fmaxf(wm[hh][0], wm[hh][1]), fmaxf(wm[hh][2], wm[hh][3]));
    float* out = part + (((u64)z * heads + h) * max_splits + sp) * (Q4_HD + 2);
    for (unsigned d = ti; d < Q4_HD; d += 128u) {
        float a = 0.0f;
        for (unsigned u = 0; u < 4; ++u) a = fmaf(wacc[u * Q4_HD + d], wm[hh][u] == -INFINITY ? 0.0f : expf(wm[hh][u] - M), a);
        out[2 + d] = a;
    }
    if (ti == 0) {
        float L = 0.0f;
        for (unsigned u = 0; u < 4; ++u) L = fmaf(wl[hh][u], wm[hh][u] == -INFINITY ? 0.0f : expf(wm[hh][u] - M), L);
        out[0] = M;
        out[1] = L;
    }
}
// Q4-21 (opt-in ASTRAL_Q4_ATTN_MMA=1, launches of more than 16 tokens): astral_q4_attn_sparse8_g on tensor cores (P1: the
// partials differ). One block of 4 warps per (KV head, split, token) stages the split's up to 64 slots (K bytes by slot, V
// bytes by dim, zero past the split); warp w scores slots [16 w, 16 w + 16) of all the group's heads with
// mma.m16n8k16 (K bytes exact in f16, the queries rounded to f16, f32 sums), times the K scale and the softmax scale. The
// split's max per head M and p = exp(s - M) rounded to f16 (L sums the rounded p) feed the second product: warp w makes
// dims [64 w, 64 w + 64) of sum over slots of p V (V bytes times the V scale in f32, then rounded to f16). The partials
// {M, L, acc} go where astral_q4_attn_sparse8_g puts them (heads per KV head at most 8, c at most 4).
#define SPARSE_KST 272
#define SPARSE_VST 72
__device__ __forceinline__ unsigned q4_h2u(__half2 h) { return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ unsigned q4_e4m3x2_h(unsigned short v) {
    return q4_h2u(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v, __NV_E4M3)));
}
__device__ __forceinline__ unsigned q4_e4m3x2_scaled(unsigned short v, float s0, float s1) {
    const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v, __NV_E4M3)));
    return q4_h2u(__floats2half2_rn(f.x * s0, f.y * s1));
}
__device__ __forceinline__ void q4_mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8_mma(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_splits) { PDL_WAIT();
    __shared__ __align__(16) u8 kb[SPARSE_SB * 4 * SPARSE_KST];
    __shared__ __align__(16) u8 vt[Q4_HD * SPARSE_VST];
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, sp = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    if (sp >= sparse_splits(nk, nb, c, pos) || sp >= max_splits) return;
    const int* kbl = kept + (u64)z * K;
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8], vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one; V: word (w 8 + i) % 16 of 32 slots.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)], rv = rows[(tk >> 4) * 32u + l];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = kr[i];
            const u8* b = reinterpret_cast<const u8*>(&vr[i]);
            const unsigned sv = (tk >> 4) * 32u + l, d0 = (tk & 15u) * 16u;
#pragma unroll
            for (unsigned e = 0; e < 16u; ++e) vt[(d0 + e) * SPARSE_VST + sv] = b[e];
        }
    }
    __syncthreads();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll 4
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned d0 = kk * 16u + t4 * 2u;
            const unsigned a[4] = {q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0 + 8u)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0 + 8u))};
            unsigned b0 = 0u, b1 = 0u;
            if (live) {
                const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
                b0 = q4_h2u(__floats2half2_rn(x.x, x.y));
                b1 = q4_h2u(__floats2half2_rn(y.x, y.y));
            }
            q4_mma16816(sc, a, b0, b1);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) mh[threadIdx.x] = fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x]));
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima) and has written its p
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned a[4] = {q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl + 8u), v8, v9),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl + 8u), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_splits + sp) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_splits + sp) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]);
    }
}

// Q4-21 (opt-in ASTRAL_Q4_ATTN_NS=n, with ASTRAL_Q4_ATTN_MMA): astral_q4_attn_sparse8_mma over `ns` consecutive splits per block with
// an online softmax (running max per head; p = exp(s - running max) rounded to f16, the accumulators and L rescaled when the max
// moves), so a block writes one partial per group of splits and astral_q4_attn_sparse_merge_g reads ns times fewer. Same products
// as sparse8_mma; the combination differs in rounding. grid = (kvh, ceil(max_splits / ns), T).
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8_mma_g(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    __shared__ __align__(16) u8 kb[SPARSE_SB * 4 * SPARSE_KST];
    __shared__ __align__(16) u8 vt[Q4_HD * SPARSE_VST];
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8], vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one; V: word (w 8 + i) % 16 of 32 slots.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)], rv = rows[(tk >> 4) * 32u + l];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = kr[i];
            const u8* b = reinterpret_cast<const u8*>(&vr[i]);
            const unsigned sv = (tk >> 4) * 32u + l, d0 = (tk & 15u) * 16u;
#pragma unroll
            for (unsigned e = 0; e < 16u; ++e) vt[(d0 + e) * SPARSE_VST + sv] = b[e];
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll 4
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned d0 = kk * 16u + t4 * 2u;
            const unsigned a[4] = {q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0 + 8u)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0 + 8u))};
            unsigned b0 = 0u, b1 = 0u;
            if (live) {
                const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
                b0 = q4_h2u(__floats2half2_rn(x.x, x.y));
                b1 = q4_h2u(__floats2half2_rn(y.x, y.y));
            }
            q4_mma16816(sc, a, b0, b1);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima) and has written its p
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned a[4] = {q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl + 8u), v8, v9),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl + 8u), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 (opt-in ASTRAL_Q4_ATTN_KV1=1, with ATTN_NS > 1): astral_q4_attn_sparse8_mma_g with one shared buffer for a split's K and then
// its transposed V (V is read once every warp is past its QK): about 21 KB of shared memory instead of 38, so four blocks per SM
// instead of two (ncu1: latency-bound, 0.29 eligible warps per scheduler). The same products in the same order: the same bits.
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8_mma_g1(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = kr[i];
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll 4
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned d0 = kk * 16u + t4 * 2u;
            const unsigned a[4] = {q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0 + 8u)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0 + 8u))};
            unsigned b0 = 0u, b1 = 0u;
            if (live) {
                const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
                b0 = q4_h2u(__floats2half2_rn(x.x, x.y));
                b1 = q4_h2u(__floats2half2_rn(y.x, y.y));
            }
            q4_mma16816(sc, a, b0, b1);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            const u64 rv = rows[(tk >> 4) * 32u + l];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            const u8* b = reinterpret_cast<const u8*>(&vr[i]);
            const unsigned sv = (tk >> 4) * 32u + l, d0 = (tk & 15u) * 16u;
#pragma unroll
            for (unsigned e = 0; e < 16u; ++e) vt[(d0 + e) * SPARSE_VST + sv] = b[e];
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned a[4] = {q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl + 8u), v8, v9),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl + 8u), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 (opt-in ASTRAL_Q4_ATTN_VT=1, with ATTN_KV1): astral_q4_attn_sparse8_mma_g1 with (a) the queries' f16 B fragments made once
// per block in registers instead of re-read and re-rounded every split, and (b) V transposed in registers (3 shuffles over each
// 4 lanes, then __byte_perm) and stored as 4 words instead of 16 bytes per 16-byte load (ncu5: MIO throttle). The same shared
// bytes and products in the same order: the same bits. Four blocks per SM (at most 128 registers).
extern "C" __global__ void __launch_bounds__(128, 4) astral_q4_attn_sparse8_mma_g1t(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    unsigned qf[2u * (Q4_HD / 16u)];
#pragma unroll
    for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
        const unsigned d0 = kk * 16u + t4 * 2u;
        qf[2u * kk] = qf[2u * kk + 1u] = 0u;
        if (live) {
            const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
            qf[2u * kk] = q4_h2u(__floats2half2_rn(x.x, x.y));
            qf[2u * kk + 1u] = q4_h2u(__floats2half2_rn(y.x, y.y));
        }
    }
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = kr[i];
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned d0 = kk * 16u + t4 * 2u;
            const unsigned a[4] = {q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0 + 8u)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0 + 8u))};
            q4_mma16816(sc, a, qf[2u * kk], qf[2u * kk + 1u]);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            const u64 rv = rows[(tk >> 4) * 32u + l];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
        // Lanes 4 q .. 4 q + 3 hold slots 4 q .. + 3 (of 32); lane 4 q + r collects word r (dims 4 r .. + 3 of the 16) of the four
        // and stores, per dim, the four slots' bytes as one word.
        const unsigned r = l & 3u, lb = l & ~3u;
        auto pick = [](const uint4& v, unsigned j) { return j == 0u ? v.x : j == 1u ? v.y : j == 2u ? v.z : v.w; };
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            unsigned x[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                // Round k: send word (r - k) & 3 (what lane (r - k) & 3 wants), take word r of lane (r + k) & 3.
                const unsigned got = __shfl_sync(0xffffffffu, pick(vr[i], (r - k) & 3u), lb | ((r + k) & 3u));
                const unsigned s = (r + k) & 3u;
                x[0] = s == 0u ? got : x[0];
                x[1] = s == 1u ? got : x[1];
                x[2] = s == 2u ? got : x[2];
                x[3] = s == 3u ? got : x[3];
            }
            const unsigned lo01 = __byte_perm(x[0], x[1], 0x5140u), lo23 = __byte_perm(x[2], x[3], 0x5140u);
            const unsigned hi01 = __byte_perm(x[0], x[1], 0x7362u), hi23 = __byte_perm(x[2], x[3], 0x7362u);
            const unsigned sv = (tk >> 4) * 32u + lb, d0 = (tk & 15u) * 16u + 4u * r;
            *reinterpret_cast<unsigned*>(vt + (d0 + 0u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x7632u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 2u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 3u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x7632u);
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned a[4] = {q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl + 8u), v8, v9),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl + 8u), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 (ASTRAL_Q4_ATTN_VT=2, with ATTN_KV1): astral_q4_attn_sparse8_mma_g1t with the split's V loads issued right after its K loads
// (held in registers through QK and the softmax, ncu5: long-scoreboard stalls), stored transposed once every warp is past QK.
// The same bits.
extern "C" __global__ void __launch_bounds__(128, 4) astral_q4_attn_sparse8_mma_g1p(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    unsigned qf[2u * (Q4_HD / 16u)];
#pragma unroll
    for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
        const unsigned d0 = kk * 16u + t4 * 2u;
        qf[2u * kk] = qf[2u * kk + 1u] = 0u;
        if (live) {
            const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
            qf[2u * kk] = q4_h2u(__floats2half2_rn(x.x, x.y));
            qf[2u * kk + 1u] = q4_h2u(__floats2half2_rn(y.x, y.y));
        }
    }
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = kr[i];
        }
    }
    uint4 vr[8];   // the split's V words (stored transposed after QK)
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            const u64 rv = rows[(tk >> 4) * 32u + l];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned d0 = kk * 16u + t4 * 2u;
            const unsigned a[4] = {q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0 + 8u)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0 + 8u))};
            q4_mma16816(sc, a, qf[2u * kk], qf[2u * kk + 1u]);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        // Lanes 4 q .. 4 q + 3 hold slots 4 q .. + 3 (of 32); lane 4 q + r collects word r (dims 4 r .. + 3 of the 16) of the four
        // and stores, per dim, the four slots' bytes as one word.
        const unsigned r = l & 3u, lb = l & ~3u;
        auto pick = [](const uint4& v, unsigned j) { return j == 0u ? v.x : j == 1u ? v.y : j == 2u ? v.z : v.w; };
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            unsigned x[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                // Round k: send word (r - k) & 3 (what lane (r - k) & 3 wants), take word r of lane (r + k) & 3.
                const unsigned got = __shfl_sync(0xffffffffu, pick(vr[i], (r - k) & 3u), lb | ((r + k) & 3u));
                const unsigned s = (r + k) & 3u;
                x[0] = s == 0u ? got : x[0];
                x[1] = s == 1u ? got : x[1];
                x[2] = s == 2u ? got : x[2];
                x[3] = s == 3u ? got : x[3];
            }
            const unsigned lo01 = __byte_perm(x[0], x[1], 0x5140u), lo23 = __byte_perm(x[2], x[3], 0x5140u);
            const unsigned hi01 = __byte_perm(x[0], x[1], 0x7362u), hi23 = __byte_perm(x[2], x[3], 0x7362u);
            const unsigned sv = (tk >> 4) * 32u + lb, d0 = (tk & 15u) * 16u + 4u * r;
            *reinterpret_cast<unsigned*>(vt + (d0 + 0u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x7632u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 2u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 3u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x7632u);
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned a[4] = {q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl + 8u), v8, v9),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl + 8u), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 (ASTRAL_Q4_ATTN_VT=3, with ATTN_KV1): astral_q4_attn_sparse8_mma_g1t with K's dims and V's slots stored in the order
// 0 1 8 9 2 3 10 11 4 5 12 13 6 7 14 15 within each 16 (K by __byte_perm, V by which lane loads which slot), so a thread's two
// fp8 pairs of an mma fragment row (k 2 t4 and 2 t4 + 8) are one 32-bit shared load instead of two 16-bit ones. The same values
// in the same products: the same bits.
__device__ __forceinline__ uint4 q4_perm16(uint4 v) {
    return make_uint4(__byte_perm(v.x, v.z, 0x5410u), __byte_perm(v.x, v.z, 0x7632u), __byte_perm(v.y, v.w, 0x5410u), __byte_perm(v.y, v.w, 0x7632u));
}
extern "C" __global__ void __launch_bounds__(128, 4) astral_q4_attn_sparse8_mma_g1u(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    unsigned qf[2u * (Q4_HD / 16u)];
#pragma unroll
    for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
        const unsigned d0 = kk * 16u + t4 * 2u;
        qf[2u * kk] = qf[2u * kk + 1u] = 0u;
        if (live) {
            const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
            qf[2u * kk] = q4_h2u(__floats2half2_rn(x.x, x.y));
            qf[2u * kk + 1u] = q4_h2u(__floats2half2_rn(y.x, y.y));
        }
    }
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = q4_perm16(kr[i]);
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned w0 = *reinterpret_cast<const unsigned*>(r0 + kk * 16u + t4 * 4u), w1 = *reinterpret_cast<const unsigned*>(r1 + kk * 16u + t4 * 4u);
            const unsigned a[4] = {q4_e4m3x2_h((unsigned short)w0), q4_e4m3x2_h((unsigned short)w1), q4_e4m3x2_h((unsigned short)(w0 >> 16)),
                                   q4_e4m3x2_h((unsigned short)(w1 >> 16))};
            q4_mma16816(sc, a, qf[2u * kk], qf[2u * kk + 1u]);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            // Lane l loads slot 2 t + (l & 1) + 8 ((l >> 1) & 1) of its 16 (t = (l >> 2) & 3): the transposed words hold the slots in
            // the permuted order.
            const u64 rv = rows[(tk >> 4) * 32u + (l & 16u) + 2u * ((l >> 2) & 3u) + (l & 1u) + 8u * ((l >> 1) & 1u)];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
        // Lanes 4 q .. 4 q + 3 hold slots 4 q .. + 3 (of 32); lane 4 q + r collects word r (dims 4 r .. + 3 of the 16) of the four
        // and stores, per dim, the four slots' bytes as one word.
        const unsigned r = l & 3u, lb = l & ~3u;
        auto pick = [](const uint4& v, unsigned j) { return j == 0u ? v.x : j == 1u ? v.y : j == 2u ? v.z : v.w; };
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            unsigned x[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                // Round k: send word (r - k) & 3 (what lane (r - k) & 3 wants), take word r of lane (r + k) & 3.
                const unsigned got = __shfl_sync(0xffffffffu, pick(vr[i], (r - k) & 3u), lb | ((r + k) & 3u));
                const unsigned s = (r + k) & 3u;
                x[0] = s == 0u ? got : x[0];
                x[1] = s == 1u ? got : x[1];
                x[2] = s == 2u ? got : x[2];
                x[3] = s == 3u ? got : x[3];
            }
            const unsigned lo01 = __byte_perm(x[0], x[1], 0x5140u), lo23 = __byte_perm(x[2], x[3], 0x5140u);
            const unsigned hi01 = __byte_perm(x[0], x[1], 0x7362u), hi23 = __byte_perm(x[2], x[3], 0x7362u);
            const unsigned sv = (tk >> 4) * 32u + lb, d0 = (tk & 15u) * 16u + 4u * r;
            *reinterpret_cast<unsigned*>(vt + (d0 + 0u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x7632u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 2u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 3u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x7632u);
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned w0 = *reinterpret_cast<const unsigned*>(r0 + kq * 16u + t4 * 4u), w1 = *reinterpret_cast<const unsigned*>(r1 + kq * 16u + t4 * 4u);
            const unsigned a[4] = {q4_e4m3x2_scaled((unsigned short)w0, v0, v1), q4_e4m3x2_scaled((unsigned short)w1, v0, v1),
                                   q4_e4m3x2_scaled((unsigned short)(w0 >> 16), v8, v9), q4_e4m3x2_scaled((unsigned short)(w1 >> 16), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 DIAGNOSTIC ONLY (ASTRAL_Q4_ATTN_VT=8 / 9; wrong results, never for inference): astral_q4_attn_sparse8_mma_g1u without its QK
// products (_dq: constant scores) or without its PV products (_dp), to time each phase's share of the kernel (selftest timing).
extern "C" __global__ void __launch_bounds__(128, 4) astral_q4_attn_sparse8_mma_g1u_dq(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    unsigned qf[2u * (Q4_HD / 16u)];
#pragma unroll
    for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
        const unsigned d0 = kk * 16u + t4 * 2u;
        qf[2u * kk] = qf[2u * kk + 1u] = 0u;
        if (live) {
            const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
            qf[2u * kk] = q4_h2u(__floats2half2_rn(x.x, x.y));
            qf[2u * kk + 1u] = q4_h2u(__floats2half2_rn(y.x, y.y));
        }
    }
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = q4_perm16(kr[i]);
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
        sc[0] = sc[1] = sc[2] = sc[3] = (float)(warp + 1u) * 1e-3f;   // diagnostic: no QK
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            // Lane l loads slot 2 t + (l & 1) + 8 ((l >> 1) & 1) of its 16 (t = (l >> 2) & 3): the transposed words hold the slots in
            // the permuted order.
            const u64 rv = rows[(tk >> 4) * 32u + (l & 16u) + 2u * ((l >> 2) & 3u) + (l & 1u) + 8u * ((l >> 1) & 1u)];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
        // Lanes 4 q .. 4 q + 3 hold slots 4 q .. + 3 (of 32); lane 4 q + r collects word r (dims 4 r .. + 3 of the 16) of the four
        // and stores, per dim, the four slots' bytes as one word.
        const unsigned r = l & 3u, lb = l & ~3u;
        auto pick = [](const uint4& v, unsigned j) { return j == 0u ? v.x : j == 1u ? v.y : j == 2u ? v.z : v.w; };
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            unsigned x[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                // Round k: send word (r - k) & 3 (what lane (r - k) & 3 wants), take word r of lane (r + k) & 3.
                const unsigned got = __shfl_sync(0xffffffffu, pick(vr[i], (r - k) & 3u), lb | ((r + k) & 3u));
                const unsigned s = (r + k) & 3u;
                x[0] = s == 0u ? got : x[0];
                x[1] = s == 1u ? got : x[1];
                x[2] = s == 2u ? got : x[2];
                x[3] = s == 3u ? got : x[3];
            }
            const unsigned lo01 = __byte_perm(x[0], x[1], 0x5140u), lo23 = __byte_perm(x[2], x[3], 0x5140u);
            const unsigned hi01 = __byte_perm(x[0], x[1], 0x7362u), hi23 = __byte_perm(x[2], x[3], 0x7362u);
            const unsigned sv = (tk >> 4) * 32u + lb, d0 = (tk & 15u) * 16u + 4u * r;
            *reinterpret_cast<unsigned*>(vt + (d0 + 0u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x7632u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 2u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 3u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x7632u);
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned w0 = *reinterpret_cast<const unsigned*>(r0 + kq * 16u + t4 * 4u), w1 = *reinterpret_cast<const unsigned*>(r1 + kq * 16u + t4 * 4u);
            const unsigned a[4] = {q4_e4m3x2_scaled((unsigned short)w0, v0, v1), q4_e4m3x2_scaled((unsigned short)w1, v0, v1),
                                   q4_e4m3x2_scaled((unsigned short)(w0 >> 16), v8, v9), q4_e4m3x2_scaled((unsigned short)(w1 >> 16), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}


extern "C" __global__ void __launch_bounds__(128, 4) astral_q4_attn_sparse8_mma_g1u_dp(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    unsigned qf[2u * (Q4_HD / 16u)];
#pragma unroll
    for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
        const unsigned d0 = kk * 16u + t4 * 2u;
        qf[2u * kk] = qf[2u * kk + 1u] = 0u;
        if (live) {
            const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
            qf[2u * kk] = q4_h2u(__floats2half2_rn(x.x, x.y));
            qf[2u * kk + 1u] = q4_h2u(__floats2half2_rn(y.x, y.y));
        }
    }
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = q4_perm16(kr[i]);
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned w0 = *reinterpret_cast<const unsigned*>(r0 + kk * 16u + t4 * 4u), w1 = *reinterpret_cast<const unsigned*>(r1 + kk * 16u + t4 * 4u);
            const unsigned a[4] = {q4_e4m3x2_h((unsigned short)w0), q4_e4m3x2_h((unsigned short)w1), q4_e4m3x2_h((unsigned short)(w0 >> 16)),
                                   q4_e4m3x2_h((unsigned short)(w1 >> 16))};
            q4_mma16816(sc, a, qf[2u * kk], qf[2u * kk + 1u]);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            // Lane l loads slot 2 t + (l & 1) + 8 ((l >> 1) & 1) of its 16 (t = (l >> 2) & 3): the transposed words hold the slots in
            // the permuted order.
            const u64 rv = rows[(tk >> 4) * 32u + (l & 16u) + 2u * ((l >> 2) & 3u) + (l & 1u) + 8u * ((l >> 1) & 1u)];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
        // Lanes 4 q .. 4 q + 3 hold slots 4 q .. + 3 (of 32); lane 4 q + r collects word r (dims 4 r .. + 3 of the 16) of the four
        // and stores, per dim, the four slots' bytes as one word.
        const unsigned r = l & 3u, lb = l & ~3u;
        auto pick = [](const uint4& v, unsigned j) { return j == 0u ? v.x : j == 1u ? v.y : j == 2u ? v.z : v.w; };
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            unsigned x[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                // Round k: send word (r - k) & 3 (what lane (r - k) & 3 wants), take word r of lane (r + k) & 3.
                const unsigned got = __shfl_sync(0xffffffffu, pick(vr[i], (r - k) & 3u), lb | ((r + k) & 3u));
                const unsigned s = (r + k) & 3u;
                x[0] = s == 0u ? got : x[0];
                x[1] = s == 1u ? got : x[1];
                x[2] = s == 2u ? got : x[2];
                x[3] = s == 3u ? got : x[3];
            }
            const unsigned lo01 = __byte_perm(x[0], x[1], 0x5140u), lo23 = __byte_perm(x[2], x[3], 0x5140u);
            const unsigned hi01 = __byte_perm(x[0], x[1], 0x7362u), hi23 = __byte_perm(x[2], x[3], 0x7362u);
            const unsigned sv = (tk >> 4) * 32u + lb, d0 = (tk & 15u) * 16u + 4u * r;
            *reinterpret_cast<unsigned*>(vt + (d0 + 0u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x7632u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 2u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 3u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x7632u);
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
    // diagnostic: no PV
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 (ASTRAL_Q4_ATTN_NS): astral_q4_attn_sparse_merge over the groups of ns splits astral_q4_attn_sparse8_mma_g leaves.
// grid = (heads, T), 256 threads.
extern "C" __global__ void astral_q4_attn_sparse_merge_g(const float* __restrict__ part, float* __restrict__ out, const int* __restrict__ nkept,
                                                         const int* __restrict__ pos_p, unsigned c, unsigned capacity, unsigned max_groups,
                                                         unsigned ns) { PDL_WAIT();
    const unsigned h = blockIdx.x, z = blockIdx.y, heads = gridDim.x;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned n_g = min((sparse_splits((unsigned)nkept[z], (pos + 1u) / c, c, pos) + ns - 1u) / ns, max_groups);
    const float* p = part + ((u64)z * heads + h) * max_groups * (Q4_HD + 2);
    float M = -INFINITY;
    for (unsigned s = 0; s < n_g; ++s) M = fmaxf(M, p[(u64)s * (Q4_HD + 2)]);
    for (unsigned d = threadIdx.x; d < Q4_HD; d += blockDim.x) {
        float L = 0.0f, acc = 0.0f;
        for (unsigned s = 0; s < n_g; ++s) {
            const float* ps = p + (u64)s * (Q4_HD + 2);
            const float f = ps[0] == -INFINITY ? 0.0f : expf(ps[0] - M);
            L = fmaf(ps[1], f, L);
            acc = fmaf(ps[2 + d], f, acc);
        }
        out[((u64)z * heads + h) * Q4_HD + d] = acc / L;
    }
}
// Q4-21 (opt-in ASTRAL_Q4_IDX_MMA=1, launches of more than 16 tokens; P1): astral_q4_idx_score on tensor cores. A block scores
// 64 query rows of the group against 64 block keys: per index head the 64 x 64 dot products by mma.m16n8k16 (queries and keys
// rounded to f16, f32 sums), relu, summed over the heads in order, then divided by sqrt(idim). idim 128. Each thread issues all
// its loads of a tile before it stores any. grid = (ceil(nbmax / 64), ceil(rows / 64)), 128 threads.
#define IDXM_LD 136
extern "C" __global__ void __launch_bounds__(128) astral_q4_idx_score_mma(const float* __restrict__ qi, const float* __restrict__ bkeys,
                                                                          float* __restrict__ scores, const int* __restrict__ pos_p,
                                                                          unsigned ih, unsigned idim, unsigned c, unsigned nbmax,
                                                                          unsigned t0, unsigned rows) { PDL_WAIT();
    __shared__ __align__(16) __half qs[64 * IDXM_LD];
    __shared__ __align__(16) __half ksm[64 * IDXM_LD];
    const unsigned r0 = blockIdx.y * 64u, b0 = blockIdx.x * 64u;
    if (r0 >= rows) return;
    const unsigned rn = min(64u, rows - r0);
    const unsigned p0 = (unsigned)pos_p[0] + t0;
    // The tile's last row sees the most blocks.
    if (b0 >= min((p0 + r0 + rn) / c, nbmax)) return;
    {
        float4 v[16];
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 128u * i, key = idx >> 5, c4 = idx & 31u;
            v[i] = b0 + key < nbmax ? *reinterpret_cast<const float4*>(bkeys + (u64)(b0 + key) * 128u + c4 * 4u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 128u * i, key = idx >> 5, c4 = idx & 31u;
            __half2* d = reinterpret_cast<__half2*>(ksm + key * IDXM_LD + c4 * 4u);
            d[0] = __floats2half2_rn(v[i].x, v[i].y);
            d[1] = __floats2half2_rn(v[i].z, v[i].w);
        }
    }
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    float sum[8][4];
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.0f;
    for (unsigned h = 0; h < ih; ++h) {
        __syncthreads();   // the previous head's queries are consumed
        {
            float4 v[16];
#pragma unroll
            for (unsigned i = 0; i < 16u; ++i) {
                const unsigned idx = threadIdx.x + 128u * i, row = idx >> 5, c4 = idx & 31u;
                v[i] = row < rn ? *reinterpret_cast<const float4*>(qi + ((u64)(t0 + r0 + row) * ih + h) * 128u + c4 * 4u) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (unsigned i = 0; i < 16u; ++i) {
                const unsigned idx = threadIdx.x + 128u * i, row = idx >> 5, c4 = idx & 31u;
                __half2* d = reinterpret_cast<__half2*>(qs + row * IDXM_LD + c4 * 4u);
                d[0] = __floats2half2_rn(v[i].x, v[i].y);
                d[1] = __floats2half2_rn(v[i].z, v[i].w);
            }
        }
        __syncthreads();
        float acc[8][4];
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
#pragma unroll
        for (unsigned k0 = 0; k0 < 128u; k0 += 16u) {
            const __half* qa = qs + (warp * 16u + gq) * IDXM_LD + k0 + t4 * 2u;
            const unsigned a[4] = {*reinterpret_cast<const unsigned*>(qa), *reinterpret_cast<const unsigned*>(qa + 8u * IDXM_LD),
                                   *reinterpret_cast<const unsigned*>(qa + 8u), *reinterpret_cast<const unsigned*>(qa + 8u * IDXM_LD + 8u)};
#pragma unroll
            for (unsigned n = 0; n < 8u; ++n) {
                const __half* kb = ksm + (n * 8u + gq) * IDXM_LD + k0 + t4 * 2u;
                q4_mma16816(acc[n], a, *reinterpret_cast<const unsigned*>(kb), *reinterpret_cast<const unsigned*>(kb + 8u));
            }
        }
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e) sum[n][e] += fmaxf(acc[n][e], 0.0f);
    }
    const float scale = sqrtf((float)idim);
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
        for (unsigned e = 0; e < 4u; ++e) {
            const unsigned row = warp * 16u + gq + (e >> 1) * 8u, b = b0 + n * 8u + t4 * 2u + (e & 1u), t = r0 + row;
            if (row < rn && b < nbmax && b < (p0 + t + 1u) / c) scores[(u64)t * nbmax + b] = sum[n][e] / scale;
        }
}

// L4 (v3.0.448, ASTRAL_Q4_IDX_K16=1): astral_q4_idx_score_mma over f16 block keys (astral_q4_idx_blocks16): the same f16 key
// tile, so the same bits as astral_q4_idx_score_mma on the f32 keys they were rounded from.
extern "C" __global__ void __launch_bounds__(128) astral_q4_idx_score_mma16(const float* __restrict__ qi, const __half* __restrict__ bkeys,
                                                                          float* __restrict__ scores, const int* __restrict__ pos_p,
                                                                          unsigned ih, unsigned idim, unsigned c, unsigned nbmax,
                                                                          unsigned t0, unsigned rows) { PDL_WAIT();
    __shared__ __align__(16) __half qs[64 * IDXM_LD];
    __shared__ __align__(16) __half ksm[64 * IDXM_LD];
    const unsigned r0 = blockIdx.y * 64u, b0 = blockIdx.x * 64u;
    if (r0 >= rows) return;
    const unsigned rn = min(64u, rows - r0);
    const unsigned p0 = (unsigned)pos_p[0] + t0;
    // The tile's last row sees the most blocks.
    if (b0 >= min((p0 + r0 + rn) / c, nbmax)) return;
    {
        uint2 v[16];   // 4 f16 keys values each, already rounded as astral_q4_idx_score_mma rounds its f32 keys
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 128u * i, key = idx >> 5, c4 = idx & 31u;
            v[i] = b0 + key < nbmax ? *reinterpret_cast<const uint2*>(bkeys + (u64)(b0 + key) * 128u + c4 * 4u) : make_uint2(0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 128u * i, key = idx >> 5, c4 = idx & 31u;
            *reinterpret_cast<uint2*>(ksm + key * IDXM_LD + c4 * 4u) = v[i];
        }
    }
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    float sum[8][4];
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.0f;
    for (unsigned h = 0; h < ih; ++h) {
        __syncthreads();   // the previous head's queries are consumed
        {
            float4 v[16];
#pragma unroll
            for (unsigned i = 0; i < 16u; ++i) {
                const unsigned idx = threadIdx.x + 128u * i, row = idx >> 5, c4 = idx & 31u;
                v[i] = row < rn ? *reinterpret_cast<const float4*>(qi + ((u64)(t0 + r0 + row) * ih + h) * 128u + c4 * 4u) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (unsigned i = 0; i < 16u; ++i) {
                const unsigned idx = threadIdx.x + 128u * i, row = idx >> 5, c4 = idx & 31u;
                __half2* d = reinterpret_cast<__half2*>(qs + row * IDXM_LD + c4 * 4u);
                d[0] = __floats2half2_rn(v[i].x, v[i].y);
                d[1] = __floats2half2_rn(v[i].z, v[i].w);
            }
        }
        __syncthreads();
        float acc[8][4];
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
#pragma unroll
        for (unsigned k0 = 0; k0 < 128u; k0 += 16u) {
            const __half* qa = qs + (warp * 16u + gq) * IDXM_LD + k0 + t4 * 2u;
            const unsigned a[4] = {*reinterpret_cast<const unsigned*>(qa), *reinterpret_cast<const unsigned*>(qa + 8u * IDXM_LD),
                                   *reinterpret_cast<const unsigned*>(qa + 8u), *reinterpret_cast<const unsigned*>(qa + 8u * IDXM_LD + 8u)};
#pragma unroll
            for (unsigned n = 0; n < 8u; ++n) {
                const __half* kb = ksm + (n * 8u + gq) * IDXM_LD + k0 + t4 * 2u;
                q4_mma16816(acc[n], a, *reinterpret_cast<const unsigned*>(kb), *reinterpret_cast<const unsigned*>(kb + 8u));
            }
        }
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e) sum[n][e] += fmaxf(acc[n][e], 0.0f);
    }
    const float scale = sqrtf((float)idim);
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
        for (unsigned e = 0; e < 4u; ++e) {
            const unsigned row = warp * 16u + gq + (e >> 1) * 8u, b = b0 + n * 8u + t4 * 2u + (e & 1u), t = r0 + row;
            if (row < rn && b < nbmax && b < (p0 + t + 1u) / c) scores[(u64)t * nbmax + b] = sum[n][e] / scale;
        }
}

// L4 (opt-in ASTRAL_Q4_IDX_MMA3=1, with IDX_MMA): astral_q4_idx_score_mma with each warp's query fragments loaded from global memory
// straight into registers (each value rounded to f16 as there, in the same fragment slot), so only the block keys go through shared
// memory: no barrier between the heads (each warp takes its 16 rows through the heads on its own) and half the shared memory per
// block (ncu7: 2 blocks per SM, stalled on the query loads between the barriers). The same products in the same order: the same
// bits. grid = (ceil(nbmax / 64), ceil(rows / 64)), 128 threads.
extern "C" __global__ void __launch_bounds__(128) astral_q4_idx_score_mma3(const float* __restrict__ qi, const float* __restrict__ bkeys,
                                                                           float* __restrict__ scores, const int* __restrict__ pos_p,
                                                                           unsigned ih, unsigned idim, unsigned c, unsigned nbmax,
                                                                           unsigned t0, unsigned rows) { PDL_WAIT();
    __shared__ __align__(16) __half ksm[64 * IDXM_LD];
    const unsigned r0 = blockIdx.y * 64u, b0 = blockIdx.x * 64u;
    if (r0 >= rows) return;
    const unsigned rn = min(64u, rows - r0);
    const unsigned p0 = (unsigned)pos_p[0] + t0;
    if (b0 >= min((p0 + r0 + rn) / c, nbmax)) return;
    {
        float4 v[16];
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 128u * i, key = idx >> 5, c4 = idx & 31u;
            v[i] = b0 + key < nbmax ? *reinterpret_cast<const float4*>(bkeys + (u64)(b0 + key) * 128u + c4 * 4u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 128u * i, key = idx >> 5, c4 = idx & 31u;
            __half2* d = reinterpret_cast<__half2*>(ksm + key * IDXM_LD + c4 * 4u);
            d[0] = __floats2half2_rn(v[i].x, v[i].y);
            d[1] = __floats2half2_rn(v[i].z, v[i].w);
        }
    }
    __syncthreads();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const unsigned ra = warp * 16u + gq, rb = ra + 8u;
    if (warp * 16u >= rn) return;   // all of this warp's rows are past the tile (their scores are not stored)
    float sum[8][4];
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.0f;
    auto h2u = [](float2 f) {
        const __half2 h = __floats2half2_rn(f.x, f.y);
        return *reinterpret_cast<const unsigned*>(&h);
    };
    for (unsigned h = 0; h < ih; ++h) {
        // Fragment slots of astral_q4_idx_score_mma: a[0] row ra, columns k0 + 2 t4 (+1); a[1] row rb; a[2] / a[3] 8 columns on.
        const float* qa = qi + ((u64)(t0 + r0 + ra) * ih + h) * 128u + 2u * t4;
        const float* qb = qi + ((u64)(t0 + r0 + rb) * ih + h) * 128u + 2u * t4;
        const bool va = ra < rn, vb = rb < rn;
        float2 fa[16], fb[16];
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            fa[i] = va ? *reinterpret_cast<const float2*>(qa + 8u * i) : make_float2(0.f, 0.f);
            fb[i] = vb ? *reinterpret_cast<const float2*>(qb + 8u * i) : make_float2(0.f, 0.f);
        }
        float acc[8][4];
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
#pragma unroll
        for (unsigned ks = 0; ks < 8u; ++ks) {
            const unsigned a[4] = {h2u(fa[2u * ks]), h2u(fb[2u * ks]), h2u(fa[2u * ks + 1u]), h2u(fb[2u * ks + 1u])};
#pragma unroll
            for (unsigned n = 0; n < 8u; ++n) {
                const __half* kb = ksm + (n * 8u + gq) * IDXM_LD + ks * 16u + t4 * 2u;
                q4_mma16816(acc[n], a, *reinterpret_cast<const unsigned*>(kb), *reinterpret_cast<const unsigned*>(kb + 8u));
            }
        }
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e) sum[n][e] += fmaxf(acc[n][e], 0.0f);
    }
    const float scale = sqrtf((float)idim);
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
        for (unsigned e = 0; e < 4u; ++e) {
            const unsigned row = warp * 16u + gq + (e >> 1) * 8u, b = b0 + n * 8u + t4 * 2u + (e & 1u), t = r0 + row;
            if (row < rn && b < nbmax && b < (p0 + t + 1u) / c) scores[(u64)t * nbmax + b] = sum[n][e] / scale;
        }
}

// Q4-21 (opt-in ASTRAL_Q4_IDX_PF=1, with IDX_MMA): astral_q4_idx_score_mma with head h + 1's queries loaded into registers while
// head h's products run (ncu7: 2 blocks per SM, issue every 5 cycles, stalled on the query loads between the barriers). The same
// steps per score: the same bits. grid = (ceil(nbmax / 64), ceil(rows / 64)), 128 threads.
extern "C" __global__ void __launch_bounds__(128) astral_q4_idx_score_mma_pf(const float* __restrict__ qi, const float* __restrict__ bkeys,
                                                                          float* __restrict__ scores, const int* __restrict__ pos_p,
                                                                          unsigned ih, unsigned idim, unsigned c, unsigned nbmax,
                                                                          unsigned t0, unsigned rows) { PDL_WAIT();
    __shared__ __align__(16) __half qs[64 * IDXM_LD];
    __shared__ __align__(16) __half ksm[64 * IDXM_LD];
    const unsigned r0 = blockIdx.y * 64u, b0 = blockIdx.x * 64u;
    if (r0 >= rows) return;
    const unsigned rn = min(64u, rows - r0);
    const unsigned p0 = (unsigned)pos_p[0] + t0;
    // The tile's last row sees the most blocks.
    if (b0 >= min((p0 + r0 + rn) / c, nbmax)) return;
    {
        float4 v[16];
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 128u * i, key = idx >> 5, c4 = idx & 31u;
            v[i] = b0 + key < nbmax ? *reinterpret_cast<const float4*>(bkeys + (u64)(b0 + key) * 128u + c4 * 4u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 128u * i, key = idx >> 5, c4 = idx & 31u;
            __half2* d = reinterpret_cast<__half2*>(ksm + key * IDXM_LD + c4 * 4u);
            d[0] = __floats2half2_rn(v[i].x, v[i].y);
            d[1] = __floats2half2_rn(v[i].z, v[i].w);
        }
    }
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    float sum[8][4];
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.0f;
    float4 v[16];   // head h's queries, loaded during head h - 1's products
    auto load_q = [&](unsigned h) {
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 128u * i, row = idx >> 5, c4 = idx & 31u;
            v[i] = row < rn ? *reinterpret_cast<const float4*>(qi + ((u64)(t0 + r0 + row) * ih + h) * 128u + c4 * 4u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    load_q(0u);
    for (unsigned h = 0; h < ih; ++h) {
        __syncthreads();   // the previous head's queries are consumed
        {
#pragma unroll
            for (unsigned i = 0; i < 16u; ++i) {
                const unsigned idx = threadIdx.x + 128u * i, row = idx >> 5, c4 = idx & 31u;
                __half2* d = reinterpret_cast<__half2*>(qs + row * IDXM_LD + c4 * 4u);
                d[0] = __floats2half2_rn(v[i].x, v[i].y);
                d[1] = __floats2half2_rn(v[i].z, v[i].w);
            }
        }
        __syncthreads();
        if (h + 1u < ih) load_q(h + 1u);
        float acc[8][4];
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
#pragma unroll
        for (unsigned k0 = 0; k0 < 128u; k0 += 16u) {
            const __half* qa = qs + (warp * 16u + gq) * IDXM_LD + k0 + t4 * 2u;
            const unsigned a[4] = {*reinterpret_cast<const unsigned*>(qa), *reinterpret_cast<const unsigned*>(qa + 8u * IDXM_LD),
                                   *reinterpret_cast<const unsigned*>(qa + 8u), *reinterpret_cast<const unsigned*>(qa + 8u * IDXM_LD + 8u)};
#pragma unroll
            for (unsigned n = 0; n < 8u; ++n) {
                const __half* kb = ksm + (n * 8u + gq) * IDXM_LD + k0 + t4 * 2u;
                q4_mma16816(acc[n], a, *reinterpret_cast<const unsigned*>(kb), *reinterpret_cast<const unsigned*>(kb + 8u));
            }
        }
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e) sum[n][e] += fmaxf(acc[n][e], 0.0f);
    }
    const float scale = sqrtf((float)idim);
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
        for (unsigned e = 0; e < 4u; ++e) {
            const unsigned row = warp * 16u + gq + (e >> 1) * 8u, b = b0 + n * 8u + t4 * 2u + (e & 1u), t = r0 + row;
            if (row < rn && b < nbmax && b < (p0 + t + 1u) / c) scores[(u64)t * nbmax + b] = sum[n][e] / scale;
        }
}

// Q4-21 (opt-in ASTRAL_Q4_IDX_MMA2=1, with IDX_MMA): astral_q4_idx_score_mma over 128 block keys per block, 8 warps: warps w
// and w + 4 share the 16 query rows of w % 4 and take keys 0 - 63 / 64 - 127. Each head's queries are loaded once per 128 keys
// instead of per 64 (about 24 instead of 40 L2 bytes per score). Every score is the same sequence of steps: the same bits.
// grid = (ceil(nbmax / 128), ceil(rows / 64)), 256 threads, IDXM2_SMEM bytes of dynamic shared memory.
#define IDXM2_SMEM ((64u + 128u) * IDXM_LD * 2u)
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_mma2(const float* __restrict__ qi, const float* __restrict__ bkeys,
                                                                           float* __restrict__ scores, const int* __restrict__ pos_p,
                                                                           unsigned ih, unsigned idim, unsigned c, unsigned nbmax,
                                                                           unsigned t0, unsigned rows) { PDL_WAIT();
    extern __shared__ __align__(16) unsigned char idxm2_smem[];
    __half* qs = reinterpret_cast<__half*>(idxm2_smem);                     // 64 x IDXM_LD
    __half* ksm = reinterpret_cast<__half*>(idxm2_smem) + 64u * IDXM_LD;   // 128 x IDXM_LD
    const unsigned r0 = blockIdx.y * 64u, b0 = blockIdx.x * 128u;
    if (r0 >= rows) return;
    const unsigned rn = min(64u, rows - r0);
    const unsigned p0 = (unsigned)pos_p[0] + t0;
    if (b0 >= min((p0 + r0 + rn) / c, nbmax)) return;
    {
        float4 v[16];
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 256u * i, key = idx >> 5, c4 = idx & 31u;
            v[i] = b0 + key < nbmax ? *reinterpret_cast<const float4*>(bkeys + (u64)(b0 + key) * 128u + c4 * 4u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 256u * i, key = idx >> 5, c4 = idx & 31u;
            __half2* d = reinterpret_cast<__half2*>(ksm + key * IDXM_LD + c4 * 4u);
            d[0] = __floats2half2_rn(v[i].x, v[i].y);
            d[1] = __floats2half2_rn(v[i].z, v[i].w);
        }
    }
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const unsigned wr = warp & 3u, kh = (warp >> 2) * 64u;
    float sum[8][4];
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.0f;
    for (unsigned h = 0; h < ih; ++h) {
        __syncthreads();   // the previous head's queries are consumed
        {
            float4 v[8];
#pragma unroll
            for (unsigned i = 0; i < 8u; ++i) {
                const unsigned idx = threadIdx.x + 256u * i, row = idx >> 5, c4 = idx & 31u;
                v[i] = row < rn ? *reinterpret_cast<const float4*>(qi + ((u64)(t0 + r0 + row) * ih + h) * 128u + c4 * 4u) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (unsigned i = 0; i < 8u; ++i) {
                const unsigned idx = threadIdx.x + 256u * i, row = idx >> 5, c4 = idx & 31u;
                __half2* d = reinterpret_cast<__half2*>(qs + row * IDXM_LD + c4 * 4u);
                d[0] = __floats2half2_rn(v[i].x, v[i].y);
                d[1] = __floats2half2_rn(v[i].z, v[i].w);
            }
        }
        __syncthreads();
        float acc[8][4];
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
#pragma unroll
        for (unsigned k0 = 0; k0 < 128u; k0 += 16u) {
            const __half* qa = qs + (wr * 16u + gq) * IDXM_LD + k0 + t4 * 2u;
            const unsigned a[4] = {*reinterpret_cast<const unsigned*>(qa), *reinterpret_cast<const unsigned*>(qa + 8u * IDXM_LD),
                                   *reinterpret_cast<const unsigned*>(qa + 8u), *reinterpret_cast<const unsigned*>(qa + 8u * IDXM_LD + 8u)};
#pragma unroll
            for (unsigned n = 0; n < 8u; ++n) {
                const __half* kb = ksm + (kh + n * 8u + gq) * IDXM_LD + k0 + t4 * 2u;
                q4_mma16816(acc[n], a, *reinterpret_cast<const unsigned*>(kb), *reinterpret_cast<const unsigned*>(kb + 8u));
            }
        }
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e) sum[n][e] += fmaxf(acc[n][e], 0.0f);
    }
    const float scale = sqrtf((float)idim);
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
        for (unsigned e = 0; e < 4u; ++e) {
            const unsigned row = wr * 16u + gq + (e >> 1) * 8u, b = b0 + kh + n * 8u + t4 * 2u + (e & 1u), t = r0 + row;
            if (row < rn && b < nbmax && b < (p0 + t + 1u) / c) scores[(u64)t * nbmax + b] = sum[n][e] / scale;
        }
}

// grid = (heads, T), 256 threads.
template <bool TB>
__device__ __forceinline__ void astral_q4_attn_sparse_merge_b(const float* __restrict__ part, float* __restrict__ out, const int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned capacity, unsigned max_splits) {
    const unsigned h = blockIdx.x, z = blockIdx.y, heads = gridDim.x;
    const unsigned pos = min(row_pos<TB>(pos_p, z), capacity - 1u);
    const unsigned n_splits = min(sparse_splits((unsigned)nkept[z], (pos + 1u) / c, c, pos), max_splits);
    const float* p = part + ((u64)z * heads + h) * max_splits * (Q4_HD + 2);
    float M = -INFINITY;
    for (unsigned s = 0; s < n_splits; ++s) M = fmaxf(M, p[(u64)s * (Q4_HD + 2)]);
    for (unsigned d = threadIdx.x; d < Q4_HD; d += blockDim.x) {
        float L = 0.0f, acc = 0.0f;
        for (unsigned s = 0; s < n_splits; ++s) {
            const float* ps = p + (u64)s * (Q4_HD + 2);
            const float f = ps[0] == -INFINITY ? 0.0f : expf(ps[0] - M);
            L = fmaf(ps[1], f, L);
            acc = fmaf(ps[2 + d], f, acc);
        }
        out[((u64)z * heads + h) * Q4_HD + d] = acc / L;
    }
}
extern "C" __global__ void astral_q4_attn_sparse_merge(const float* __restrict__ part, float* __restrict__ out, const int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned capacity, unsigned max_splits) { PDL_WAIT();
    astral_q4_attn_sparse_merge_b<false>(part, out, nkept, pos_p, c, capacity, max_splits);
}
// KV-3: rows of a rows table.
extern "C" __global__ void astral_q4_attn_sparse_merge_l(const float* __restrict__ part, float* __restrict__ out, const int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned capacity, unsigned max_splits) { PDL_WAIT();
    astral_q4_attn_sparse_merge_b<true>(part, out, nkept, pos_p, c, capacity, max_splits);
}
// ASTRAL_Q4_ATTN_FUSE=1: astral_q4_attn_sparse8_l, _sparse_merge_l and astral_q4_mul_sigmoid (gate: the rows' gates) in one launch, the same
// bits: of a head's splits the one that ends last (cnt[z heads + h], back at 0 afterwards) merges them, reading them through L2.
// grid = (heads, max_splits, T), 128 threads, max_splits <= 64.
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8_fused_l(const float* __restrict__ q, const u8* __restrict__ kc, const u8* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs, float* __restrict__ part, const int* __restrict__ kept, const int* __restrict__ nkept, unsigned K, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, float scale, unsigned c, unsigned capacity, unsigned max_splits, float* __restrict__ out, const float* __restrict__ gate, unsigned* __restrict__ cnt) { PDL_WAIT();
    __shared__ unsigned last;
    __shared__ float ms[64], ls[64];
    const unsigned h = blockIdx.x, z = blockIdx.z, tid = threadIdx.x;
    const unsigned pos = min(row_pos<true>(pos_p, z), capacity - 1u);
    const unsigned n = min(sparse_splits((unsigned)nkept[z], (pos + 1u) / c, c, pos), max_splits);
    if (blockIdx.y >= n) return;
    astral_q4_attn_sparse8_b<true>(q, kc, vc, ks, vs, part, kept, nkept, K, pos_p, heads, kvh, scale, c, capacity, max_splits);
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(cnt + z * heads + h, 1u) == n - 1u ? 1u : 0u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float* p = part + ((u64)z * heads + h) * max_splits * (Q4_HD + 2);
    if (tid < n) { ms[tid] = __ldcg(p + (u64)tid * (Q4_HD + 2)); ls[tid] = __ldcg(p + (u64)tid * (Q4_HD + 2) + 1); }
    __syncthreads();
    float M = -INFINITY;
    for (unsigned s = 0; s < n; ++s) M = fmaxf(M, ms[s]);
    float L = 0.0f, acc[2] = {0.0f, 0.0f};
    for (unsigned s = 0; s < n; ++s) {
        const float f = ms[s] == -INFINITY ? 0.0f : expf(ms[s] - M);
        const float* ps = p + (u64)s * (Q4_HD + 2) + 2 + tid;
        L = fmaf(ls[s], f, L);
        acc[0] = fmaf(__ldcg(ps), f, acc[0]);
        acc[1] = fmaf(__ldcg(ps + 128), f, acc[1]);
    }
    const u64 at = ((u64)z * heads + h) * Q4_HD + tid;
    out[at] = acc[0] / L * sigm(gate[at]);
    out[at + 128] = acc[1] / L * sigm(gate[at + 128]);
    if (tid == 0) cnt[z * heads + h] = 0u;
}

// ---------------------------------------------------------------------------------------------
// MoE (Q4-08). Router: softmax over E logits (f32), the top k (higher probability first, the
// lower expert on ties), weights renormalised over the k when norm != 0. One warp per token,
// E <= 1024. ids, w: [t][k].
extern "C" __global__ void astral_q4_router(const float* __restrict__ logits, unsigned E, unsigned k, unsigned norm, int* __restrict__ ids,
                                            float* __restrict__ w) { PDL_WAIT();
    const unsigned t = blockIdx.x, lane = threadIdx.x;
    const float* l = logits + (u64)t * E;
    float mx = -INFINITY;
    for (unsigned e = lane; e < E; e += 32u) mx = fmaxf(mx, l[e]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float z = 0.0f;
    for (unsigned e = lane; e < E; e += 32u) z += expf(l[e] - mx);
    z = warp_sum(z);
    unsigned taken = 0u;   // bit j: this lane's expert lane + 32 j is already picked (E <= 1024)
    float wsum = 0.0f, wv[16];
    int iv[16];
    for (unsigned r = 0; r < k && r < 16u; ++r) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (unsigned e = lane, j = 0; e < E; e += 32u, ++j) {
            if (taken & (1u << j)) continue;
            const float v = l[e];
            if (v > bv || (v == bv && (int)e < bi)) { bv = v; bi = (int)e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((unsigned)bi % 32u == lane) taken |= 1u << ((unsigned)bi / 32u);
        const float p = expf(bv - mx) / z;
        wv[r] = p;
        iv[r] = bi;
        wsum += p;
    }
    if (lane == 0) {
        for (unsigned r = 0; r < k && r < 16u; ++r) {
            ids[(u64)t * k + r] = iv[r];
            w[(u64)t * k + r] = norm ? wv[r] / wsum : wv[r];
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Q4-19 (ASTRAL_Q4_FAST_SMALL=1): small decode kernels with their loads issued ahead. Each computes every value
// with the same operations in the same order as the kernel it replaces, so the outputs are the same bits.

// astral_q4_rms_groups for group == 2048 and 256 threads: each thread's 8 values (i = tid + 256 j) and weights are
// loaded once into registers; ss sums them in the same order (j = 0..7), y the same products.
extern "C" __global__ void __launch_bounds__(256) astral_q4_rms_groups_2048(const float* __restrict__ x, unsigned x_stride, const float* __restrict__ w,
                                                                            unsigned w_period, float* __restrict__ y, unsigned y_stride,
                                                                            unsigned group, float eps) { PDL_WAIT();
    const unsigned g = blockIdx.x, t = blockIdx.y;
    const float* xr = x + (u64)t * x_stride + (u64)g * group;
    float v[8], wv[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) v[j] = xr[threadIdx.x + 256u * j];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) wv[j] = w[((u64)g * group + threadIdx.x + 256u * j) % w_period];
    float ss = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) ss = fmaf(v[j], v[j], ss);
    const float inv = rsqrtf(block_sum(ss) / (float)group + eps);
    float* yr = y + (u64)t * y_stride + (u64)g * group;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) yr[threadIdx.x + 256u * j] = v[j] * inv * wv[j];
}

// Q4-21 (ASTRAL_Q4_HC_IRMS=1): astral_q4_hc_inject of row t (x[t][g][i] += y[t][i] inj[t][g]) and astral_q4_rms_groups_2048 of
// the updated stream g into n in one pass: the same fmaf per value, the same sum order, so the same bits as the two launches.
// x and n are [T][S][2048]; w period w_period. grid = (S, T), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_inject_rms_2048(float* __restrict__ x, const float* __restrict__ y,
                                                                               const float* __restrict__ inj, const float* __restrict__ w,
                                                                               unsigned w_period, float* __restrict__ n, unsigned S,
                                                                               float eps) { PDL_WAIT();
    const unsigned g = blockIdx.x, t = blockIdx.y;
    float* xr = x + ((u64)t * S + g) * 2048u;
    const float* yr = y + (u64)t * 2048u;
    const float sj = inj[(u64)t * S + g];
    float v[8], wv[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) {
        v[j] = fmaf(yr[threadIdx.x + 256u * j], sj, xr[threadIdx.x + 256u * j]);
        xr[threadIdx.x + 256u * j] = v[j];
    }
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) wv[j] = w[((u64)g * 2048u + threadIdx.x + 256u * j) % w_period];
    float ss = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) ss = fmaf(v[j], v[j], ss);
    const float inv = rsqrtf(block_sum(ss) / 2048.0f + eps);
    float* nr = n + ((u64)t * S + g) * 2048u;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) nr[threadIdx.x + 256u * j] = v[j] * inv * wv[j];
}

// Q4-21 (opt-in ASTRAL_Q4_HC_LAZY=1): astral_q4_hc_inject_rms_2048 without the normalised streams: it stores x and each row's
// 1 / rms (inv[t][g], the value hc_inject_rms_2048 scales by), and the next step's consumers normalise x as they read it.
// grid = (S, T), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_inject_inv_2048(float* __restrict__ x, const float* __restrict__ y,
                                                                               const float* __restrict__ inj, float* __restrict__ inv,
                                                                               unsigned S, float eps) { PDL_WAIT();
    const unsigned g = blockIdx.x, t = blockIdx.y;
    float* xr = x + ((u64)t * S + g) * 2048u;
    const float* yr = y + (u64)t * 2048u;
    const float sj = inj[(u64)t * S + g];
    float v[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) {
        v[j] = fmaf(yr[threadIdx.x + 256u * j], sj, xr[threadIdx.x + 256u * j]);
        xr[threadIdx.x + 256u * j] = v[j];
    }
    float ss = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) ss = fmaf(v[j], v[j], ss);
    const float r = rsqrtf(block_sum(ss) / 2048.0f + eps);
    if (threadIdx.x == 0) inv[(u64)t * S + g] = r;
}

// Q4-21 (opt-in ASTRAL_Q4_COMB_INJ=1, with HC_LAZY): astral_q4_moe_combine of row t (k routed rows in route order, then the gated
// shared row) kept in registers, then astral_q4_hc_inject_inv_2048 of each of the S streams: the same fmaf chains and sums, so the
// same bits, without the combined row in memory. grid = T, 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_q4_moe_combine_inject_inv_2048(
    float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w, unsigned k, const float* __restrict__ sy,
    const float* __restrict__ sg, unsigned sg_stride, const float* __restrict__ inj, float* __restrict__ inv, unsigned S, float eps) { PDL_WAIT();
    const unsigned t = blockIdx.x;
    float o[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) o[j] = 0.0f;
    for (unsigned e = 0; e < k; ++e) {
        const float we = w[(u64)t * k + e];
        const float* yr = y + ((u64)t * k + e) * 2048u;
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) o[j] = fmaf(we, yr[threadIdx.x + 256u * j], o[j]);
    }
    const float gs = sigm(sg[(u64)t * sg_stride]);
    const float* sr = sy + (u64)t * 2048u;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) o[j] = fmaf(gs, sr[threadIdx.x + 256u * j], o[j]);
    for (unsigned g = 0; g < S; ++g) {
        float* xr = x + ((u64)t * S + g) * 2048u;
        const float sj = inj[(u64)t * S + g];
        float v[8];
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            v[j] = fmaf(o[j], sj, xr[threadIdx.x + 256u * j]);
            xr[threadIdx.x + 256u * j] = v[j];
        }
        float ss = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) ss = fmaf(v[j], v[j], ss);
        const float r = rsqrtf(block_sum(ss) / 2048.0f + eps);
        if (threadIdx.x == 0) inv[(u64)t * S + g] = r;
    }
}

// astral_q4_hc_mix for S == 4 and R == 256: a warp's 32 up values (4 streams x 8 per lane) and 4 stream inputs are
// loaded before the SiLU table is built; the dot products, sums and the mix are those of astral_q4_hc_mix.
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_mix_s4r256(const float* __restrict__ n, const float* __restrict__ dz, unsigned dz_stride,
                                                                          const u16* __restrict__ up, unsigned R, float* __restrict__ in,
                                                                          float* __restrict__ inj, unsigned S, unsigned H) { PDL_WAIT();
    extern __shared__ float a[];   // [R]
    const unsigned t = blockIdx.y, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned i = blockIdx.x * 8u + warp;
    unsigned short wv[4][8];
    float nv[4];
    if (i < H) {
#pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            const u16* row = up + ((u64)k * H + i) * 256u;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) wv[k][j] = __ldg(row + lane + 32u * j);
            nv[k] = n[((u64)t * 4u + k) * H + i];
        }
    }
    const float* d = dz + (u64)t * dz_stride;
    const float inv_s = 1.0f / (float)S;
    for (unsigned r = threadIdx.x; r < R; r += blockDim.x) a[r] = silu(d[r] * inv_s);
    if (inj && blockIdx.x == 0 && threadIdx.x < S) inj[(u64)t * S + threadIdx.x] = 2.0f * sigm(d[R + threadIdx.x] * inv_s);
    __syncthreads();
    if (i >= H) return;
    float acc = 0.0f;
#pragma unroll
    for (unsigned k = 0; k < 4u; ++k) {
        float dot = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) dot = fmaf(bf16f(wv[k][j]), a[lane + 32u * j], dot);
        dot = warp_sum(dot);
        acc = fmaf(sigm(dot), nv[k], acc);
    }
    if (lane == 0) in[(u64)t * H + i] = acc * inv_s;
}

// L1 (v3.0.421, ASTRAL_Q4_HC_MIX_MT=1): astral_q4_hc_mix_s4r256 for up to 8 tokens a block, grid (H / 8, ceil(T / 8)): each
// warp's 32 up values are loaded once for all of the block's tokens (the per-token launch re-reads them per token); per token
// the SiLU table, the dot products, sums and the mix of astral_q4_hc_mix_s4r256, so the same bits. 8 R floats of shared memory.
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_mix_s4r256_mt(const float* __restrict__ n, const float* __restrict__ dz, unsigned dz_stride,
                                                                             const u16* __restrict__ up, unsigned R, float* __restrict__ in,
                                                                             float* __restrict__ inj, unsigned S, unsigned H, unsigned T) { PDL_WAIT();
    extern __shared__ float a[];   // [8][R]
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned i = blockIdx.x * 8u + warp;
    const unsigned t0 = blockIdx.y * 8u, nt = min(8u, T - t0);
    unsigned short wv[4][8];
    if (i < H) {
#pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            const u16* row = up + ((u64)k * H + i) * 256u;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) wv[k][j] = __ldg(row + lane + 32u * j);
        }
    }
    const float inv_s = 1.0f / (float)S;
    for (unsigned tt = 0; tt < nt; ++tt) {
        const float* d = dz + (u64)(t0 + tt) * dz_stride;
        for (unsigned r = threadIdx.x; r < R; r += blockDim.x) a[tt * R + r] = silu(d[r] * inv_s);
        if (inj && blockIdx.x == 0 && threadIdx.x < S) inj[(u64)(t0 + tt) * S + threadIdx.x] = 2.0f * sigm(d[R + threadIdx.x] * inv_s);
    }
    __syncthreads();
    if (i >= H) return;
    for (unsigned tt = 0; tt < nt; ++tt) {
        const unsigned t = t0 + tt;
        float acc = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            const float nv = n[((u64)t * 4u + k) * H + i];
            float dot = 0.0f;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) dot = fmaf(bf16f(wv[k][j]), a[tt * R + lane + 32u * j], dot);
            dot = warp_sum(dot);
            acc = fmaf(sigm(dot), nv, acc);
        }
        if (lane == 0) in[(u64)t * H + i] = acc * inv_s;
    }
}

// L4 (v3.0.444, B class, ASTRAL_Q4_HC_MIX_TC=m): astral_q4_hc_mix_s4r256 for T <= 8 tokens on tensor cores. The dot products
// up[k H + i] . silu(dz[t][0..256] / 4) are an m16n8k16 GEMM: a block takes 16 rows i of all 4 streams; warp w = 2 k + h multiplies
// stream k's 16 x 128 slice h of up (bf16, exact in f16) by the f16 SiLU table (8 tokens x 256 in shared memory; zero past T), f32
// sums. Then per (i, t): dot = half 0 + half 1, in[t][i] = sum over k in order of sigm(dot) n[t][k][i], / 4, as the per-token
// kernel; the inject scales are its own. A token's outputs do not depend on T. grid (H / 16), 256 threads; H % 16 == 0.
__device__ __forceinline__ void hc_mma16816(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned hc_bf2h2(unsigned v) {   // two bf16 (low first) to f16x2
    const __half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
    return *reinterpret_cast<const unsigned*>(&h);
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_mix_s4r256_tc(const float* __restrict__ n, const float* __restrict__ dz, unsigned dz_stride,
                                                                             const u16* __restrict__ up, unsigned R, float* __restrict__ in,
                                                                             float* __restrict__ inj, unsigned S, unsigned H, unsigned T) { PDL_WAIT();
    __shared__ __align__(16) __half at[8][264];   // SiLU table, token-major (264: conflict-free fragment reads)
    __shared__ float dot[2][4][16][8];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned i0 = blockIdx.x * 16u;
    const float inv_s = 1.0f / (float)S;
    for (unsigned c = threadIdx.x; c < 8u * 256u; c += 256u) {
        const unsigned tt = c >> 8, r = c & 255u;
        at[tt][r] = __float2half_rn(tt < T ? silu(dz[(u64)tt * dz_stride + r] * inv_s) : 0.0f);
    }
    if (inj && blockIdx.x == 0 && threadIdx.x < 32u) {
        const unsigned tt = threadIdx.x >> 2, k = threadIdx.x & 3u;
        if (tt < T) inj[(u64)tt * S + k] = 2.0f * sigm(dz[(u64)tt * dz_stride + R + k] * inv_s);
    }
    __syncthreads();
    const unsigned k = warp >> 1, h = warp & 1u;
    const u16* ra = up + ((u64)k * H + i0 + g) * 256u + 128u * h;
    const u16* rb = ra + 8u * 256u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (unsigned s = 0; s < 8u; ++s) {
        const unsigned c = 16u * s + 2u * t4, cb = 128u * h + c;
        const unsigned a[4] = {hc_bf2h2(__ldg(reinterpret_cast<const unsigned*>(ra + c))), hc_bf2h2(__ldg(reinterpret_cast<const unsigned*>(rb + c))),
                               hc_bf2h2(__ldg(reinterpret_cast<const unsigned*>(ra + c + 8u))), hc_bf2h2(__ldg(reinterpret_cast<const unsigned*>(rb + c + 8u)))};
        hc_mma16816(acc, a, *reinterpret_cast<const unsigned*>(&at[g][cb]), *reinterpret_cast<const unsigned*>(&at[g][cb + 8u]));
    }
    // C fragment: rows g (0, 1) and g + 8 (2, 3), tokens 2 t4 (0, 2) and 2 t4 + 1 (1, 3).
    dot[h][k][g][2u * t4] = acc[0];
    dot[h][k][g][2u * t4 + 1u] = acc[1];
    dot[h][k][g + 8u][2u * t4] = acc[2];
    dot[h][k][g + 8u][2u * t4 + 1u] = acc[3];
    __syncthreads();
    if (threadIdx.x < 128u) {
        const unsigned r = threadIdx.x >> 3, t = threadIdx.x & 7u;
        if (t < T) {
            float o = 0.0f;
#pragma unroll
            for (unsigned kk = 0; kk < 4u; ++kk) o = fmaf(sigm(dot[0][kk][r][t] + dot[1][kk][r][t]), n[((u64)t * 4u + kk) * H + i0 + r], o);
            in[(u64)t * H + i0 + r] = o * inv_s;
        }
    }
}

// astral_q4_router for E == 32 J: each lane's J logits (e = lane + 32 j) are loaded once into registers; the max, the
// sum, the k picks (same ties) and the weights are those of astral_q4_router.
// Token t in the warp of lane "lane"; CG: the logits are read through L2 (ld.global.cg), for astral_q4_router_fused_r<J>.
template <unsigned J, bool CG = false, bool SEL = false>
__device__ __forceinline__ void router_reg(const float* __restrict__ logits, unsigned E, unsigned k, unsigned norm, int* __restrict__ ids,
                                           float* __restrict__ w, unsigned t, unsigned lane) {
    const float* l = logits + (u64)t * E;
    float lv[J];
#pragma unroll
    for (unsigned j = 0; j < J; ++j) lv[j] = CG ? __ldcg(l + lane + 32u * j) : l[lane + 32u * j];
    float mx = -INFINITY;
#pragma unroll
    for (unsigned j = 0; j < J; ++j) mx = fmaxf(mx, lv[j]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float z = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < J; ++j) z += expf(lv[j] - mx);
    z = warp_sum(z);
    float wsum = 0.0f, wv[16];
    int iv[16];
    if constexpr (SEL) {
        // L1 (v3.0.425, ASTRAL_Q4_ROUTER_FUSE=2): each round's pick by two warp reductions (redux.sync) on order-preserving
        // keys instead of five shuffle rounds of (value, index): the largest value, then of the elements holding it the smallest
        // index e = lane + 32 j, as the comparisons below (-0 and +0 compare equal, so both take +0's key; a NaN never wins).
        unsigned key[J];
#pragma unroll
        for (unsigned j = 0; j < J; ++j) {
            const unsigned f = lv[j] == 0.0f ? 0u : __float_as_uint(lv[j]);
            key[j] = lv[j] != lv[j] ? 0u : (f & 0x80000000u) ? ~f : (f | 0x80000000u);
        }
        for (unsigned r = 0; r < k && r < 16u; ++r) {
            unsigned lk = 0u, lj = 0u;
#pragma unroll
            for (unsigned j = 0; j < J; ++j) lk = max(lk, key[j]);
#pragma unroll
            for (unsigned j = J; j-- > 0;) if (key[j] == lk) lj = j;
            const unsigned mk = __reduce_max_sync(0xffffffffu, lk);
            const unsigned me = __reduce_min_sync(0xffffffffu, mk != 0u && lk == mk ? lane + 32u * lj : 0xffffffffu);
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            if (mk != 0u) {
                bi = (int)me;
                bv = __uint_as_float((mk & 0x80000000u) ? (mk & 0x7fffffffu) : ~mk);
#pragma unroll
                for (unsigned j = 0; j < J; ++j) if ((me & 31u) == lane && (me >> 5) == j) key[j] = 0u;
            }
            const float p = expf(bv - mx) / z;
            wv[r] = p;
            iv[r] = bi;
            wsum += p;
        }
    } else {
        unsigned taken = 0u;
        for (unsigned r = 0; r < k && r < 16u; ++r) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
    #pragma unroll
            for (unsigned j = 0; j < J; ++j) {
                if (taken & (1u << j)) continue;
                const float v = lv[j];
                const int e = (int)(lane + 32u * j);
                if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
            }
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((unsigned)bi % 32u == lane) taken |= 1u << ((unsigned)bi / 32u);
            const float p = expf(bv - mx) / z;
            wv[r] = p;
            iv[r] = bi;
            wsum += p;
        }
    }
    if (lane == 0) {
        for (unsigned r = 0; r < k && r < 16u; ++r) {
            ids[(u64)t * k + r] = iv[r];
            w[(u64)t * k + r] = norm ? wv[r] / wsum : wv[r];
        }
    }
}
#define ROUTER_REG(J)                                                                                                     \
    extern "C" __global__ void astral_q4_router_r##J(const float* __restrict__ logits, unsigned E, unsigned k, unsigned norm, \
                                                     int* __restrict__ ids, float* __restrict__ w) { PDL_WAIT();             \
        router_reg<J>(logits, E, k, norm, ids, w, blockIdx.x, threadIdx.x);                                                   \
    }
ROUTER_REG(4)
ROUTER_REG(8)
ROUTER_REG(16)

// L1 (v3.0.425, opt-in ASTRAL_Q4_ROUTER_FUSE=1, with FAST_SMALL): the router of a launch of up to 8 tokens in one kernel instead
// of astral_gemv_bf16 + astral_q4_router_r<J> (+ astral_quantize_x_q8 of the same rows under ASTRAL_Q4_IQ_DQ). Block (b, s):
// warp w computes logit 8 b + w of token s with astral_gemv_bf16's fmaf chain and shuffle sum (the same bits) and, with xq,
// quantises 32-value group w gridDim.x + b of token s as astral_quantize_x_q8 does. The last block to arrive (a device counter
// that this block sets back to 0) runs astral_q4_router_r<J> on token w in warp w, reading the logits through L2: the same ids
// and weights. grid = (E / 8, T), 256 threads, T <= 8, K / 32 <= E.
template <unsigned J, bool SEL>
__device__ __forceinline__ void router_fused(const u16* __restrict__ wr, const float* __restrict__ x, unsigned x_stride, float* __restrict__ logits,
                                             unsigned E, unsigned K, unsigned k, unsigned norm, int* __restrict__ ids, float* __restrict__ w,
                                             unsigned* __restrict__ cnt, signed char* __restrict__ xq, float* __restrict__ xd, __half* __restrict__ xh) {
    __shared__ unsigned last;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, s = blockIdx.y;
    const unsigned n = blockIdx.x * 8u + warp;
    const float* xs = x + (u64)s * x_stride;
    if (n < E) {
        const uint2* wv = reinterpret_cast<const uint2*>(wr + (u64)n * K);
        const float4* xv = reinterpret_cast<const float4*>(xs);
        float acc = 0.0f;
        for (unsigned i = lane; i < (K >> 2); i += 32u) {
            const uint2 a = __ldg(wv + i);
            const float4 b = __ldg(xv + i);
            acc = fmaf(bf16f((u16)(a.x & 0xffffu)), b.x, acc); acc = fmaf(bf16f((u16)(a.x >> 16)), b.y, acc);
            acc = fmaf(bf16f((u16)(a.y & 0xffffu)), b.z, acc); acc = fmaf(bf16f((u16)(a.y >> 16)), b.w, acc);
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) logits[(u64)s * E + n] = acc;
    }
    if (xq) {
        const unsigned per = K >> 5, kb = warp * gridDim.x + blockIdx.x;
        if (kb < per) {
            const float v = xs[kb * 32u + lane];
            float a = fabsf(v);
            for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const float d = a * (1.0f / 127.0f);
            const int q = a == 0.0f ? 0 : __float2int_rn(v / d);
            xq[(u64)s * K + kb * 32u + lane] = (signed char)q;
            if (lane == 0) xd[(u64)s * per + kb] = d;
            if (xh) xh[(u64)s * K + kb * 32u + lane] = __float2half_rn(v);
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == gridDim.x * gridDim.y - 1u ? 1u : 0u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (warp < gridDim.y) router_reg<J, true, SEL>(logits, E, k, norm, ids, w, warp, lane);
    if (threadIdx.x == 0) *cnt = 0u;
}
#define ROUTER_FUSED(NAME, J, SEL)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                                     \
        const u16* __restrict__ wr, const float* __restrict__ x, unsigned x_stride, float* __restrict__ logits, unsigned E,     \
        unsigned K, unsigned k, unsigned norm, int* __restrict__ ids, float* __restrict__ w, unsigned* __restrict__ cnt,       \
        signed char* __restrict__ xq, float* __restrict__ xd, __half* __restrict__ xh) { PDL_WAIT();                           \
        router_fused<J, SEL>(wr, x, x_stride, logits, E, K, k, norm, ids, w, cnt, xq, xd, xh);                                  \
    }
ROUTER_FUSED(astral_q4_router_fused_r4, 4, false)
ROUTER_FUSED(astral_q4_router_fused_r8, 8, false)
ROUTER_FUSED(astral_q4_router_fused_r16, 16, false)
// L1 (v3.0.425, ASTRAL_Q4_ROUTER_FUSE=2): the same kernels with the redux.sync picks (the same ids and weights).
ROUTER_FUSED(astral_q4_router_fused_x4, 4, true)
ROUTER_FUSED(astral_q4_router_fused_x8, 8, true)
ROUTER_FUSED(astral_q4_router_fused_x16, 16, true)

// Q4-14 greedy choice on the device: out[r] = the first index of the largest of row r's n logits (rows
// stride apart), as the host's argmax (a NaN never wins; a row with nothing above -inf gives 0). One block
// per row, blockDim.x a multiple of 32 (<= 1024): each thread keeps the first largest of its stride, then
// (value, lower index) wins through the warps and the block.
__device__ __forceinline__ void argmax_merge(float& bv, unsigned& bi, float ov, unsigned oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}
extern "C" __global__ void astral_q4_argmax_rows(const float* __restrict__ x, unsigned n, unsigned stride, int* __restrict__ out) { PDL_WAIT();
    __shared__ float sv[32];
    __shared__ unsigned si[32];
    const float* l = x + (u64)blockIdx.x * stride;
    float bv = -INFINITY;
    unsigned bi = 0u;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = l[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
    const unsigned w = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    if (lane == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w != 0) return;
    const unsigned nw = blockDim.x >> 5;
    bv = lane < nw ? sv[lane] : -INFINITY;
    bi = lane < nw ? si[lane] : 0u;
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
    if (lane == 0) out[blockIdx.x] = (int)bi;
}

// Q4-21 (opt-in ASTRAL_Q4_ARGMAX_MB=1): astral_q4_argmax_rows over many blocks, the same choice. astral_q4_argmax_part:
// block (p, r) keeps the first largest of chunk p of row r (P chunks of ceil(n / P)) as part[r][p] = {value bits, index},
// {-inf, ~0} when nothing in the chunk is above -inf; astral_q4_argmax_fin merges a row's P partials (value, then the lower
// index) and gives 0 when nothing is above -inf. A row's first largest is its chunk's first largest, so the merge finds it.
__device__ __forceinline__ void argmax_block(float& bv, unsigned& bi, float* sv, unsigned* si) {
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
    const unsigned w = threadIdx.x >> 5, lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    if (lane == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    bv = lane < nw ? sv[lane] : -INFINITY;
    bi = lane < nw ? si[lane] : 0xffffffffu;
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_argmax_part(const float* __restrict__ x, unsigned n, unsigned stride, unsigned* __restrict__ part) { PDL_WAIT();
    __shared__ float sv[32];
    __shared__ unsigned si[32];
    const unsigned p = blockIdx.x, P = gridDim.x, r = blockIdx.y;
    const unsigned chunk = (n + P - 1u) / P, lo = min(p * chunk, n), hi = min(lo + chunk, n);
    const float* l = x + (u64)r * stride;
    float bv = -INFINITY;
    unsigned bi = 0xffffffffu;
    for (unsigned i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const float v = l[i];
        if (v > bv) { bv = v; bi = i; }
    }
    argmax_block(bv, bi, sv, si);
    if (threadIdx.x == 0) {
        part[((u64)r * P + p) * 2u] = __float_as_uint(bv);
        part[((u64)r * P + p) * 2u + 1u] = bi;
    }
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_argmax_fin(const unsigned* __restrict__ part, unsigned P, int* __restrict__ out) { PDL_WAIT();
    __shared__ float sv[32];
    __shared__ unsigned si[32];
    const unsigned r = blockIdx.x;
    float bv = -INFINITY;
    unsigned bi = 0xffffffffu;
    for (unsigned p = threadIdx.x; p < P; p += blockDim.x)
        argmax_merge(bv, bi, __uint_as_float(part[((u64)r * P + p) * 2u]), part[((u64)r * P + p) * 2u + 1u]);
    argmax_block(bv, bi, sv, si);
    if (threadIdx.x == 0) out[r] = bv == -INFINITY ? 0 : (int)bi;
}

// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): a sampled row's candidates, so that the host reads a few hundred values, not the vocabulary.
// One block per row r (rows stride apart, R = gridDim.x rows; a row with spans[r] < 0 is skipped): out[2r] = the bits of the
// row's largest finite logit m (-inf when none), out[2r + 1] = how many finite logits lie in [m - spans[r], m] (it can pass C);
// the first min(count, C) of them as {index, logit bits} pairs at out + 2R + 2Cr, in no fixed order (the host orders them).
// The host computes lo = m - span in f32 as here, so a row read whole gives the same set.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_sample_cand(const float* __restrict__ x, unsigned n, unsigned stride, const float* __restrict__ spans,
                                                                       unsigned C, unsigned* __restrict__ out) { PDL_WAIT();
    __shared__ float sv[32];
    __shared__ unsigned cnt;
    const unsigned r = blockIdx.x, R = gridDim.x;
    const float span = spans[r];
    if (!(span >= 0.0f)) return;
    const float* l = x + (u64)r * stride;
    unsigned* body = out + 2u * R + 2u * (u64)C * r;
    float m = -INFINITY;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = l[i];
        if (isfinite(v)) m = fmaxf(m, v);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const unsigned w = threadIdx.x >> 5, lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    if (lane == 0) sv[w] = m;
    if (threadIdx.x == 0) cnt = 0u;
    __syncthreads();
    m = lane < nw ? sv[lane] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (m != -INFINITY) {
        const float lo = m - span;
        for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = l[i];
            if (isfinite(v) && v >= lo) {
                const unsigned k = atomicAdd(&cnt, 1u);
                if (k < C) { body[2u * k] = i; body[2u * k + 1u] = __float_as_uint(v); }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { out[2u * r] = __float_as_uint(m); out[2u * r + 1u] = cnt; }
}

// S4-a (opt-in ASTRAL_Q4_SAMPLE_SEL=1): what astral_q4_sample_cand and the host's top_k bisection in Session::cand_rows give,
// in one host round trip. Grid (B, R), 256 threads: block b of row r reads chunk b (of ceil(n / B)) of row r. One span and one
// k for every row. Scratch sel (u32): pmax[R][B] (partial maxima), pcnt[R][B] (finite logits >= lo = m - span), pcnt2[R][B]
// (finite logits >= the row's threshold), hist[R][4][256] (radix histograms of the ordered keys of the finite logits >= lo,
// a byte per pass from the top) and st[R][4][4] (st[r][j - 1] = {key prefix of j bytes, rank left} after selection j;
// st[r][3] = {m bits, threshold bits, more than C}). A row with more than C logits in its span and 0 < k <= C keeps every
// finite logit >= its k-th largest (they lie in the span); other rows keep the span (lo, as astral_q4_sample_cand). The host
// orders candidates by (logit, index) and keeps top_k, so this gives the bisection's distribution: both sets hold every
// logit at or above the k-th largest. out: R heads {m bits (-inf when none), count (~0 when more than C: the host reads the
// row whole), offset}, then the rows' {index, logit bits} pairs in row order from out + 3R, unordered within a row.
__device__ __forceinline__ unsigned sel_key(float v) {
    const unsigned u = __float_as_uint(v);
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}
__device__ __forceinline__ float sel_unkey(unsigned k) { return __uint_as_float(k ^ ((k >> 31) ? 0x80000000u : 0xffffffffu)); }
struct SelRow {
    const float* l;
    unsigned lo, hi;
    unsigned *pmax, *pcnt, *pcnt2, *hist, *st;
};
__device__ __forceinline__ SelRow sel_row(const float* x, unsigned n, unsigned stride, unsigned* sel, unsigned r) {
    const unsigned b = blockIdx.x, B = gridDim.x, R = gridDim.y;
    const unsigned chunk = (n + B - 1u) / B;
    SelRow s;
    s.l = x + (u64)r * stride;
    s.lo = min(b * chunk, n);
    s.hi = min(s.lo + chunk, n);
    s.pmax = sel + (u64)r * B;
    s.pcnt = sel + (u64)R * B + (u64)r * B;
    s.pcnt2 = sel + 2ull * R * B + (u64)r * B;
    s.hist = sel + 3ull * R * B + 1024ull * r;
    s.st = sel + 3ull * R * B + 1024ull * R + 16ull * r;
    return s;
}
// Block reductions (blockDim.x = 256); every thread gets the result.
__device__ float sel_max_all(float m, float* sv) {
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    if ((threadIdx.x & 31u) == 0) sv[threadIdx.x >> 5] = m;
    __syncthreads();
    m = sv[0];
    for (unsigned w = 1; w < (blockDim.x >> 5); w++) m = fmaxf(m, sv[w]);
    return m;
}
__device__ unsigned sel_sum_all(unsigned s, unsigned* su) {
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0) su[threadIdx.x >> 5] = s;
    __syncthreads();
    s = 0;
    for (unsigned w = 0; w < (blockDim.x >> 5); w++) s += su[w];
    return s;
}
// The row's largest finite logit from its B partials, and the sum of the first nb of B unsigned partials.
__device__ float sel_rowmax(const unsigned* pmax, unsigned B, float* sv) {
    float m = -INFINITY;
    for (unsigned i = threadIdx.x; i < B; i += blockDim.x) m = fmaxf(m, __uint_as_float(pmax[i]));
    return sel_max_all(m, sv);
}
__device__ unsigned sel_psum(const unsigned* p, unsigned nb, unsigned* su) {
    unsigned s = 0;
    for (unsigned i = threadIdx.x; i < nb; i += blockDim.x) s += p[i];
    return sel_sum_all(s, su);
}
// One radix step over a 256-bin histogram (blockDim.x = 256): the bin d holding the krem-th largest key (counting from the top
// bin) and the rank left within it. Every thread gets both.
__device__ void sel_digit(const unsigned* h, unsigned krem, unsigned* su, unsigned& d, unsigned& left) {
    __shared__ unsigned pick[2];
    const unsigned t = threadIdx.x, lane = t & 31u, w = t >> 5;
    const unsigned c = h[255u - t];
    unsigned inc = c;
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= (unsigned)o) inc += y;
    }
    __syncthreads();
    if (lane == 31u) su[w] = inc;
    __syncthreads();
    for (unsigned i = 0; i < w; i++) inc += su[i];
    const unsigned exc = inc - c;
    if (exc < krem && krem <= inc) { pick[0] = 255u - t; pick[1] = krem - exc; }
    __syncthreads();
    d = pick[0];
    left = pick[1];
}
__device__ __forceinline__ bool sel_narrow(unsigned total, unsigned C, unsigned k) { return total > C && k > 0u && k <= C; }

extern "C" __global__ void __launch_bounds__(256) astral_q4_sel_max(const float* __restrict__ x, unsigned n, unsigned stride, unsigned* __restrict__ sel) { PDL_WAIT();
    __shared__ float sv[8];
    const SelRow s = sel_row(x, n, stride, sel, blockIdx.y);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < 1024u; i += gridDim.x * blockDim.x) s.hist[i] = 0u;
    float m = -INFINITY;
    for (unsigned i = s.lo + threadIdx.x; i < s.hi; i += blockDim.x) {
        const float v = s.l[i];
        if (isfinite(v)) m = fmaxf(m, v);
    }
    m = sel_max_all(m, sv);
    if (threadIdx.x == 0) s.pmax[blockIdx.x] = __float_as_uint(m);
}

// pcnt, and the histogram of the top byte of the keys of the finite logits >= lo.
extern "C" __global__ void __launch_bounds__(256) astral_q4_sel_count(const float* __restrict__ x, unsigned n, unsigned stride, float span, unsigned* __restrict__ sel) { PDL_WAIT();
    __shared__ float sv[8];
    __shared__ unsigned su[8];
    __shared__ unsigned h[256];
    const SelRow s = sel_row(x, n, stride, sel, blockIdx.y);
    const float m = sel_rowmax(s.pmax, gridDim.x, sv);
    h[threadIdx.x] = 0u;
    __syncthreads();
    unsigned c = 0;
    if (m != -INFINITY) {
        const float lo = m - span;
        for (unsigned i = s.lo + threadIdx.x; i < s.hi; i += blockDim.x) {
            const float v = s.l[i];
            if (isfinite(v) && v >= lo) {
                c++;
                atomicAdd(&h[sel_key(v) >> 24], 1u);
            }
        }
    }
    c = sel_sum_all(c, su);
    if (threadIdx.x == 0) s.pcnt[blockIdx.x] = c;
    if (h[threadIdx.x]) atomicAdd(&s.hist[threadIdx.x], h[threadIdx.x]);
}

// Pass p (1..3) of a narrowed row: selects byte p - 1 of the k-th largest key from hist[p - 1], then counts byte p of the keys
// that share the p bytes chosen so far.
extern "C" __global__ void __launch_bounds__(256) astral_q4_sel_pass(const float* __restrict__ x, unsigned n, unsigned stride, float span, unsigned C,
                                                                   unsigned k, unsigned p, unsigned* __restrict__ sel) { PDL_WAIT();
    __shared__ float sv[8];
    __shared__ unsigned su[8];
    __shared__ unsigned h[256];
    const SelRow s = sel_row(x, n, stride, sel, blockIdx.y);
    const float m = sel_rowmax(s.pmax, gridDim.x, sv);
    if (m == -INFINITY) return;
    if (!sel_narrow(sel_psum(s.pcnt, gridDim.x, su), C, k)) return;
    unsigned prefix = p == 1u ? 0u : s.st[4u * (p - 2u)], krem = p == 1u ? k : s.st[4u * (p - 2u) + 1u], d, left;
    sel_digit(s.hist + 256u * (p - 1u), krem, su, d, left);
    prefix = (prefix << 8) | d;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        s.st[4u * (p - 1u)] = prefix;
        s.st[4u * (p - 1u) + 1u] = left;
    }
    h[threadIdx.x] = 0u;
    __syncthreads();
    const float lo = m - span;
    const unsigned sh = 24u - 8u * p;
    for (unsigned i = s.lo + threadIdx.x; i < s.hi; i += blockDim.x) {
        const float v = s.l[i];
        if (isfinite(v) && v >= lo) {
            const unsigned key = sel_key(v);
            if ((key >> (sh + 8u)) == prefix) atomicAdd(&h[(key >> sh) & 255u], 1u);
        }
    }
    __syncthreads();
    if (h[threadIdx.x]) atomicAdd(&s.hist[256u * p + threadIdx.x], h[threadIdx.x]);
}

// The row's threshold (its k-th largest logit for a narrowed row, else lo) and pcnt2; block 0 records them in st[r][3].
extern "C" __global__ void __launch_bounds__(256) astral_q4_sel_thresh(const float* __restrict__ x, unsigned n, unsigned stride, float span, unsigned C,
                                                                     unsigned k, unsigned* __restrict__ sel) { PDL_WAIT();
    __shared__ float sv[8];
    __shared__ unsigned su[8];
    const SelRow s = sel_row(x, n, stride, sel, blockIdx.y);
    const float m = sel_rowmax(s.pmax, gridDim.x, sv);
    const unsigned total = sel_psum(s.pcnt, gridDim.x, su);
    const bool narrow = m != -INFINITY && sel_narrow(total, C, k);
    const bool over = m != -INFINITY && total > C && !narrow;
    float th = m - span;
    if (narrow) {
        unsigned d, left;
        sel_digit(s.hist + 768u, s.st[9], su, d, left);
        th = sel_unkey((s.st[8] << 8) | d);
    }
    unsigned c = 0;
    if (m != -INFINITY && !over)
        for (unsigned i = s.lo + threadIdx.x; i < s.hi; i += blockDim.x) {
            const float v = s.l[i];
            if (isfinite(v) && v >= th) c++;
        }
    c = sel_sum_all(c, su);
    if (threadIdx.x == 0) s.pcnt2[blockIdx.x] = c;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        s.st[12] = __float_as_uint(m);
        s.st[13] = __float_as_uint(th);
        s.st[14] = over ? 1u : 0u;
    }
}

// The heads and the candidates: row r's pairs start after the rows before it that are not over C.
extern "C" __global__ void __launch_bounds__(256) astral_q4_sel_emit(const float* __restrict__ x, unsigned n, unsigned stride, unsigned C,
                                                                   unsigned* __restrict__ sel, unsigned* __restrict__ out) { PDL_WAIT();
    __shared__ unsigned su[8];
    __shared__ unsigned cnt;
    const unsigned r = blockIdx.y, R = gridDim.y, B = gridDim.x;
    unsigned base = 0;
    for (unsigned q = 0; q < r; q++) {
        const SelRow o = sel_row(x, n, stride, sel, q);
        const unsigned nq = sel_psum(o.pcnt2, B, su);
        if (o.st[14] == 0u && nq <= C) base += nq;
    }
    const SelRow s = sel_row(x, n, stride, sel, r);
    const unsigned nr = sel_psum(s.pcnt2, B, su);
    const bool over = s.st[14] != 0u || nr > C;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[3u * r] = s.st[12];
        out[3u * r + 1u] = over ? 0xffffffffu : nr;
        out[3u * r + 2u] = base;
    }
    if (over || nr == 0u) return;
    const unsigned off = base + sel_psum(s.pcnt2, blockIdx.x, su);
    const float th = __uint_as_float(s.st[13]);
    if (threadIdx.x == 0) cnt = 0u;
    __syncthreads();
    unsigned* body = out + 3u * R;
    for (unsigned i = s.lo + threadIdx.x; i < s.hi; i += blockDim.x) {
        const float v = s.l[i];
        if (isfinite(v) && v >= th) {
            const unsigned q = off + atomicAdd(&cnt, 1u);
            body[2u * (u64)q] = i;
            body[2u * (u64)q + 1u] = __float_as_uint(v);
        }
    }
}

// xr[t k + j] = x[t] (rows of dim): the expert GEMV reads one input row per (token, slot).
// grid = (ceil(dim / 256), T k).
extern "C" __global__ void astral_q4_rep_rows(const float* __restrict__ x, float* __restrict__ xr, unsigned dim, unsigned k) { PDL_WAIT();
    const unsigned r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    xr[(u64)r * dim + i] = x[(u64)(r / k) * dim + i];
}

// out[r][i] = silu(gu[r][i]) * gu[r][n + i] for rows gu_stride apart. grid = (ceil(n / 256), rows).
extern "C" __global__ void astral_q4_swiglu(const float* __restrict__ gu, unsigned gu_stride, unsigned n, float* __restrict__ out) { PDL_WAIT();
    const unsigned r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* g = gu + (u64)r * gu_stride;
    out[(u64)r * n + i] = silu(g[i]) * g[n + i];
}

// out[t][i] = sum_j w[t][j] y[t k + j][i] + sigmoid(sg[t sg_stride]) sy[t][i] (routed experts in
// route order, then the gated shared expert). grid = (ceil(dim / 256), T).
extern "C" __global__ void astral_q4_moe_combine(const float* __restrict__ y, const float* __restrict__ w, unsigned k, const float* __restrict__ sy,
                                                 const float* __restrict__ sg, unsigned sg_stride, float* __restrict__ out, unsigned dim) { PDL_WAIT();
    const unsigned t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float acc = 0.0f;
    for (unsigned j = 0; j < k; ++j) acc = fmaf(w[(u64)t * k + j], y[((u64)t * k + j) * dim + i], acc);
    out[(u64)t * dim + i] = fmaf(sigm(sg[(u64)t * sg_stride]), sy[(u64)t * dim + i], acc);
}

// ---------------------------------------------------------------------------------------------
// Looped trunk (LQ-R01): the workspace entry and the cross-pass mixers of loop_math.py, the maths
// of crates/model/src/qwen4/loop_ref.rs. The gates arrive as tanh(gate) of one extra pass, folded
// on the host; the low-rank products run on the f32 GEMV.

// rms_match: each group of `group` values of u (rows u_stride apart) times sqrt(mean(r^2) + eps) /
// sqrt(mean(u^2) + eps) over the same group of r; with by_ref_only the second root is left out
// (s_hat_mode mul_ref_rms). y may be u. grid = (groups per row, T), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_q4_rms_match(const float* u, unsigned u_stride, const float* __restrict__ r, unsigned r_stride,
                                                                      float* y, unsigned y_stride, unsigned group, float eps, unsigned by_ref_only) { PDL_WAIT();
    const unsigned g = blockIdx.x, t = blockIdx.y;
    const float* ur = u + (u64)t * u_stride + (u64)g * group;
    const float* rr = r + (u64)t * r_stride + (u64)g * group;
    float su = 0.0f, sr = 0.0f;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) {
        su = fmaf(ur[i], ur[i], su);
        sr = fmaf(rr[i], rr[i], sr);
    }
    const float tu = block_sum(su);
    const float tr = block_sum(sr);
    const float ref = sqrtf(tr / (float)group + eps);
    const float k = by_ref_only ? ref : ref / sqrtf(tu / (float)group + eps);
    float* yr = y + (u64)t * y_stride + (u64)g * group;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) yr[i] = ur[i] * k;
}

// Workspace entry: y = a + tgs (s_hat - a) + tgm d over n = T width values, the gates [width]
// repeated on every row.
extern "C" __global__ void astral_q4_loop_entry(const float* __restrict__ a, const float* __restrict__ sh, const float* __restrict__ d,
                                                const float* __restrict__ tgs, const float* __restrict__ tgm, float* __restrict__ y, unsigned width,
                                                u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        const unsigned j = (unsigned)(i % width);
        y[i] = a[i] + tgs[j] * (sh[i] - a[i]) + tgm[j] * d[i];
    }
}

// Cross-pass mixer, in place: x = x + tdk x + tg d over n = T width values.
extern "C" __global__ void astral_q4_loop_mix(float* __restrict__ x, const float* __restrict__ d, const float* __restrict__ tdk,
                                              const float* __restrict__ tg, unsigned width, u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        const unsigned j = (unsigned)(i % width);
        const float v = x[i];
        x[i] = v + tdk[j] * v + tg[j] * d[i];
    }
}

// Q4-13: dst[t * dst_stride + c] = src[t * src_stride + c] for c < width (the draft's taps: one
// column block of each token's row). grid = (ceil(width / 256), T).
extern "C" __global__ void astral_q4_copy_cols(const float* __restrict__ src, unsigned src_stride, float* __restrict__ dst, unsigned dst_stride,
                                               unsigned width) { PDL_WAIT();
    const unsigned t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    dst[(u64)t * dst_stride + c] = src[(u64)t * src_stride + c];
}

// Q4-13: block attention of the RadixArk DFlash2 draft. Block (t, h) is query row t of the draft
// block, at position p = pos[0] + t, query head h (KV head h / (heads / kv_heads)); it reads the
// keys at positions [max(0, p + 1 - window), p]: the context before the block and the block's rows
// up to its own (causal inside the block), each row with its own sliding window. Key j is row
// j % rows of kc / vc ([rows][kv_heads * 128], f32). Q4D_WARPS warps split the keys, each with an
// online softmax, merged at the end. out is [nblk][heads * 128].
#define Q4D_HD 128
#define Q4D_WARPS 16
extern "C" __global__ void __launch_bounds__(32 * Q4D_WARPS) astral_q4d_attn(const float* __restrict__ q, unsigned q_stride, const float* __restrict__ kc,
                                                                    const float* __restrict__ vc, float* __restrict__ out, const int* __restrict__ pos_p,
                                                                    unsigned heads, unsigned kv_heads, unsigned window, unsigned rows, float scale) { PDL_WAIT();
    const unsigned t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned kh = h / (heads / kv_heads), kvw = kv_heads * Q4D_HD;
    const int hi = pos_p[0] + (int)t + 1;
    const int lo = max(0, hi - (int)window);
    const float4 qv = *reinterpret_cast<const float4*>(q + (u64)t * q_stride + h * Q4D_HD + lane * 4);
    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int key = lo + (int)warp; key < hi; key += Q4D_WARPS) {
        const u64 off = (u64)((unsigned)key % rows) * kvw + kh * Q4D_HD + lane * 4;
        const float4 k = *reinterpret_cast<const float4*>(kc + off);
        const float4 v = *reinterpret_cast<const float4*>(vc + off);
        const float s = warp_sum(qv.x * k.x + qv.y * k.y + qv.z * k.z + qv.w * k.w) * scale;
        const float mn = fmaxf(m, s);
        const float corr = expf(m - mn), p = expf(s - mn);
        l = l * corr + p;
        a0 = a0 * corr + p * v.x;
        a1 = a1 * corr + p * v.y;
        a2 = a2 * corr + p * v.z;
        a3 = a3 * corr + p * v.w;
        m = mn;
    }
    __shared__ float sm[Q4D_WARPS], sl[Q4D_WARPS], sacc[Q4D_WARPS][Q4D_HD];
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    sacc[warp][lane * 4] = a0;
    sacc[warp][lane * 4 + 1] = a1;
    sacc[warp][lane * 4 + 2] = a2;
    sacc[warp][lane * 4 + 3] = a3;
    __syncthreads();
    const unsigned d = threadIdx.x;
    if (d >= Q4D_HD) return;
    float mm = -INFINITY;
    for (int w = 0; w < Q4D_WARPS; w++) mm = fmaxf(mm, sm[w]);
    float num = 0.0f, den = 0.0f;
    for (int w = 0; w < Q4D_WARPS; w++) {
        if (sm[w] == -INFINITY) continue;
        const float c = expf(sm[w] - mm);
        num += c * sacc[w][d];
        den += c * sl[w];
    }
    out[(u64)t * heads * Q4D_HD + h * Q4D_HD + d] = den > 0.0f ? num / den : 0.0f;
}

// L1 (v3.0.422, ASTRAL_Q4_DRAFT_ATTN2=1): astral_q4d_attn in two launches with its arithmetic. Block (w, t, kv) runs
// warp w of astral_q4d_attn's block (t, h) for every query head h of KV head kv, one warp each (heads / kv_heads <= 8),
// and keeps that warp's (m, l, acc) in part ([nblk][heads][Q4D_WARPS][Q4D_PS]); astral_q4d_attn_merge merges the
// Q4D_WARPS partials of each (t, h) in astral_q4d_attn's order. A warp loads and scores Q4D_U of its keys before their
// (serial) softmax updates, so the loads and the shuffle sums overlap instead of each key waiting on the last.
#define Q4D_PS (4 + Q4D_HD)
#define Q4D_U 8
template <bool TB>
__device__ __forceinline__ void q4d_attn_part_b(const float* __restrict__ q, unsigned q_stride, const float* kc, const float* vc, float* __restrict__ part,
                                                const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned window, unsigned rows, float scale) {
    const unsigned warp = blockIdx.x, t = blockIdx.y, kh = blockIdx.z, lane = threadIdx.x & 31u;
    const unsigned g = heads / kv_heads;
    if ((threadIdx.x >> 5) >= g) return;
    const unsigned h = kh * g + (threadIdx.x >> 5), kvw = kv_heads * Q4D_HD;
    const int hi = (int)row_pos<TB>(pos_p, t) + 1;
    const int lo = max(0, hi - (int)window);
    kc = row_ptr<TB>(kc, pos_p, t);
    vc = row_ptr<TB>(vc, pos_p, t);
    const float4 qv = *reinterpret_cast<const float4*>(q + (u64)t * q_stride + h * Q4D_HD + lane * 4);
    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    // Q4D_U keys of the warp at a time: their loads and scores first (none depends on the running max), then the
    // updates in key order, each as astral_q4d_attn's.
    for (int key = lo + (int)warp; key < hi; key += Q4D_WARPS * Q4D_U) {
        float4 kk[Q4D_U], vv[Q4D_U];
        float sj[Q4D_U];
#pragma unroll
        for (int j = 0; j < Q4D_U; j++) {
            const int kj = key + j * Q4D_WARPS;
            kk[j] = vv[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kj < hi) {
                const u64 off = (u64)((unsigned)kj % rows) * kvw + kh * Q4D_HD + lane * 4;
                kk[j] = *reinterpret_cast<const float4*>(kc + off);
                vv[j] = *reinterpret_cast<const float4*>(vc + off);
            }
        }
#pragma unroll
        for (int j = 0; j < Q4D_U; j++) sj[j] = warp_sum(qv.x * kk[j].x + qv.y * kk[j].y + qv.z * kk[j].z + qv.w * kk[j].w) * scale;
#pragma unroll
        for (int j = 0; j < Q4D_U; j++) {
            if (key + j * Q4D_WARPS >= hi) break;
            const float s = sj[j];
            const float4 v = vv[j];
            const float mn = fmaxf(m, s);
            const float corr = expf(m - mn), p = expf(s - mn);
            l = l * corr + p;
            a0 = a0 * corr + p * v.x;
            a1 = a1 * corr + p * v.y;
            a2 = a2 * corr + p * v.z;
            a3 = a3 * corr + p * v.w;
            m = mn;
        }
    }
    float* pr = part + (((u64)t * heads + h) * Q4D_WARPS + warp) * Q4D_PS;
    if (lane == 0) {
        pr[0] = m;
        pr[1] = l;
    }
    *reinterpret_cast<float4*>(pr + 4 + lane * 4) = make_float4(a0, a1, a2, a3);
}

extern "C" __global__ void __launch_bounds__(256) astral_q4d_attn_part(const float* __restrict__ q, unsigned q_stride, const float* __restrict__ kc,
                                                                  const float* __restrict__ vc, float* __restrict__ part, const int* __restrict__ pos_p,
                                                                  unsigned heads, unsigned kv_heads, unsigned window, unsigned rows, float scale) { PDL_WAIT();
    q4d_attn_part_b<false>(q, q_stride, kc, vc, part, pos_p, heads, kv_heads, window, rows, scale);
}
extern "C" __global__ void __launch_bounds__(256) astral_q4d_attn_part_l(const float* __restrict__ q, unsigned q_stride, const float* kc, const float* vc,
                                                                    float* __restrict__ part, const int* __restrict__ tab, unsigned heads, unsigned kv_heads,
                                                                    unsigned window, unsigned rows, float scale) { PDL_WAIT();
    q4d_attn_part_b<true>(q, q_stride, kc, vc, part, tab, heads, kv_heads, window, rows, scale);
}
extern "C" __global__ void __launch_bounds__(Q4D_HD) astral_q4d_attn_merge(const float* __restrict__ part, float* __restrict__ out, unsigned heads) { PDL_WAIT();
    const unsigned t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* pr = part + ((u64)t * heads + h) * Q4D_WARPS * Q4D_PS;
    float mm = -INFINITY;
    for (int w = 0; w < Q4D_WARPS; w++) mm = fmaxf(mm, pr[w * Q4D_PS]);
    float num = 0.0f, den = 0.0f;
    for (int w = 0; w < Q4D_WARPS; w++) {
        const float mw = pr[w * Q4D_PS];
        if (mw == -INFINITY) continue;
        const float c = expf(mw - mm);
        num += c * pr[w * Q4D_PS + 4 + d];
        den += c * pr[w * Q4D_PS + 1];
    }
    out[(u64)t * heads * Q4D_HD + h * Q4D_HD + d] = den > 0.0f ? num / den : 0.0f;
}
// ASTRAL_Q4_DRAFT_ATTN_TC=1: the draft's attention with each key read once for all rows and heads. Block (c, kv) takes 64 keys, those from 64 c of
// the union of a conversation's windows (rows of one conversation have consecutive positions), as f16 in shared memory; warp w makes the
// scores of heads 2 w and 2 w + 1 of KV head kv for the 8 rows with mma.m16n8k16 (queries, keys and values rounded to f16, f32 sums), masks a
// row's keys to its window, and with p = exp(s - m), rounded to f16, the partial sums of p V. Partials: [row][head][c][m, l, -, -, 128 sums];
// astral_q4d_attn_tc_merge adds a head's together. Conversations one after the other. grid = (ceil((window + 7) / 64), kv_heads), 128 threads,
// 8 heads per KV head, 8 rows, at most 64 blocks of keys. Other roundings than astral_q4d_attn_part's: only the drafts depend on them.
extern "C" __global__ void __launch_bounds__(128) astral_q4d_attn_tc_l(const float* __restrict__ q, unsigned q_stride, const float* kc, const float* vc,
                                                                       float* __restrict__ part, const int* __restrict__ tab, unsigned heads, unsigned kv_heads,
                                                                       unsigned window, unsigned ring, float scale) { PDL_WAIT();
    // Rows of 68 and 37 words: the reads of a fragment's 8 rows fall in distinct banks (nearly), the writes of vt's columns in 8.
    __shared__ __align__(16) __half ks[64][Q4D_HD + 8], vt[Q4D_HD][64 + 10];
    const unsigned c = blockIdx.x, nc = gridDim.x, kh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, lr = lane >> 2, lc = lane & 3u;
    const unsigned kvw = kv_heads * Q4D_HD, h0 = kh * 8u + 2u * warp;
    const RowT* rt = reinterpret_cast<const RowT*>(tab);
    unsigned aq[Q4D_HD / 16][4];
    {
        const float* qr = q + (u64)lr * q_stride + h0 * Q4D_HD + 2u * lc;
        float2 x[Q4D_HD / 16][4];
#pragma unroll
        for (unsigned s = 0; s < Q4D_HD / 16; ++s)
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e) x[s][e] = *reinterpret_cast<const float2*>(qr + 16u * s + (e & 1u) * Q4D_HD + (e >> 1) * 8u);
#pragma unroll
        for (unsigned s = 0; s < Q4D_HD / 16; ++s)
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e) aq[s][e] = q4_h2u(__floats2half2_rn(x[s][e].x, x[s][e].y));
    }
    for (unsigned u = 0; u < KV3_ROWS;) {
        unsigned end = u + 1u;
        while (end < KV3_ROWS && rt[end].seg == rt[u].seg) ++end;
        const unsigned p0 = rt[u].pos, hi = p0 + (end - u), k0 = (p0 + 1u > window ? p0 + 1u - window : 0u) + c * 64u;
        const bool mine = lr >= u && lr < end;
        float* pr = part + (((u64)lr * heads + h0) * nc + c) * Q4D_PS;
        if (k0 >= hi) {
            if (mine && lc == 0u) pr[0] = pr[nc * Q4D_PS] = -INFINITY;
        } else {
            const float* kb = reinterpret_cast<const float*>(rt[u].base + reinterpret_cast<u64>(kc)) + kh * Q4D_HD + lane * 4u;
            const float* vb = reinterpret_cast<const float*>(rt[u].base + reinterpret_cast<u64>(vc)) + kh * Q4D_HD + lane * 4u;
            float4 k[16], v[16];
#pragma unroll
            for (unsigned j = 0; j < 16u; ++j) {
                const unsigned key = k0 + 2u * warp + (j & 1u) + 8u * (j >> 1);
                k[j] = v[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (key < hi) {
                    const u64 at = (u64)(key % ring) * kvw;
                    k[j] = *reinterpret_cast<const float4*>(kb + at);
                    v[j] = *reinterpret_cast<const float4*>(vb + at);
                }
            }
            __syncthreads();
#pragma unroll
            for (unsigned j = 0; j < 16u; ++j) {
                const unsigned i = 2u * warp + (j & 1u) + 8u * (j >> 1);
                *reinterpret_cast<uint2*>(&ks[i][lane * 4u]) = make_uint2(q4_h2u(__floats2half2_rn(k[j].x, k[j].y)), q4_h2u(__floats2half2_rn(k[j].z, k[j].w)));
                if (j & 1u) {   // the values of two keys next to each other
                    *reinterpret_cast<unsigned*>(&vt[lane * 4u][i - 1u]) = q4_h2u(__floats2half2_rn(v[j - 1u].x, v[j].x));
                    *reinterpret_cast<unsigned*>(&vt[lane * 4u + 1u][i - 1u]) = q4_h2u(__floats2half2_rn(v[j - 1u].y, v[j].y));
                    *reinterpret_cast<unsigned*>(&vt[lane * 4u + 2u][i - 1u]) = q4_h2u(__floats2half2_rn(v[j - 1u].z, v[j].z));
                    *reinterpret_cast<unsigned*>(&vt[lane * 4u + 3u][i - 1u]) = q4_h2u(__floats2half2_rn(v[j - 1u].w, v[j].w));
                }
            }
            __syncthreads();
            // The scores: a lane has row lr of both heads and the keys 8 j + 2 lc and + 1.
            const unsigned top = p0 + (lr - u) + 1u, low = top > window ? top - window : 0u;
            float s[8][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) {
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (unsigned x = 0; x < Q4D_HD / 16; ++x)
                    q4_mma16816(d, aq[x], *reinterpret_cast<const unsigned*>(&ks[8u * j + lr][16u * x + 2u * lc]), *reinterpret_cast<const unsigned*>(&ks[8u * j + lr][16u * x + 8u + 2u * lc]));
#pragma unroll
                for (unsigned e = 0; e < 4u; ++e) {
                    const unsigned key = k0 + 8u * j + 2u * lc + (e & 1u);
                    s[j][e] = mine && key < top && key >= low ? d[e] * scale : -INFINITY;
                    m[e >> 1] = fmaxf(m[e >> 1], s[j][e]);
                }
            }
#pragma unroll
            for (unsigned e = 0; e < 2u; ++e) {
                m[e] = fmaxf(m[e], __shfl_xor_sync(0xffffffffu, m[e], 1));
                m[e] = fmaxf(m[e], __shfl_xor_sync(0xffffffffu, m[e], 2));
            }
            unsigned p[8][2];
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j)
#pragma unroll
                for (unsigned e = 0; e < 2u; ++e) {
                    const float a = s[j][2u * e], b = s[j][2u * e + 1u];
                    const __half2 h = __floats2half2_rn(a == -INFINITY ? 0.0f : expf(a - m[e]), b == -INFINITY ? 0.0f : expf(b - m[e]));
                    const float2 f = __half22float2(h);
                    l[e] += f.x + f.y;
                    p[j][e] = q4_h2u(h);
                }
#pragma unroll
            for (unsigned e = 0; e < 2u; ++e) {
                l[e] += __shfl_xor_sync(0xffffffffu, l[e], 1);
                l[e] += __shfl_xor_sync(0xffffffffu, l[e], 2);
            }
            if (mine && lc == 0u) {
                *reinterpret_cast<float2*>(pr) = make_float2(m[0], l[0]);
                *reinterpret_cast<float2*>(pr + nc * Q4D_PS) = make_float2(m[1], l[1]);
            }
#pragma unroll
            for (unsigned n = 0; n < Q4D_HD / 8; ++n) {
                float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (unsigned x = 0; x < 4u; ++x) {
                    const unsigned a[4] = {p[2u * x][0], p[2u * x][1], p[2u * x + 1u][0], p[2u * x + 1u][1]};
                    q4_mma16816(o, a, *reinterpret_cast<const unsigned*>(&vt[8u * n + lr][16u * x + 2u * lc]), *reinterpret_cast<const unsigned*>(&vt[8u * n + lr][16u * x + 8u + 2u * lc]));
                }
                if (mine) {
                    *reinterpret_cast<float2*>(pr + 4u + 8u * n + 2u * lc) = make_float2(o[0], o[1]);
                    *reinterpret_cast<float2*>(pr + nc * Q4D_PS + 4u + 8u * n + 2u * lc) = make_float2(o[2], o[3]);
                }
            }
        }
        u = end;
    }
}
// grid = (rows, heads), 128 threads, nc <= 64 partials a head.
extern "C" __global__ void __launch_bounds__(Q4D_HD) astral_q4d_attn_tc_merge(const float* __restrict__ part, float* __restrict__ out, unsigned heads, unsigned nc) { PDL_WAIT();
    __shared__ float ms[64], ls[64];
    const unsigned t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* pr = part + ((u64)t * heads + h) * nc * Q4D_PS;
    if (d < nc) {
        const float2 x = *reinterpret_cast<const float2*>(pr + d * Q4D_PS);
        ms[d] = x.x;
        ls[d] = x.y;
    }
    __syncthreads();
    float mm = -INFINITY;
    for (unsigned c = 0; c < nc; ++c) mm = fmaxf(mm, ms[c]);
    float num = 0.0f, den = 0.0f;
    for (unsigned c = 0; c < nc; c += 8u) {
        float x[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) x[i] = c + i < nc && ms[c + i] != -INFINITY ? pr[(c + i) * Q4D_PS + 4u + d] : 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i)
            if (c + i < nc && ms[c + i] != -INFINITY) {
                const float f = expf(ms[c + i] - mm);
                num = fmaf(f, x[i], num);
                den = fmaf(f, ls[c + i], den);
            }
    }
    out[((u64)t * heads + h) * Q4D_HD + d] = den > 0.0f ? num / den : 0.0f;
}

// L1 (v3.0.422, ASTRAL_Q4_DRAFT_VOCAB): the draft's candidates over a subset of the LM head's rows back to token ids,
// ids[i] = map[ids[i]] for ids[i] in [0, m).
extern "C" __global__ void astral_q4d_remap(int* __restrict__ ids, const int* __restrict__ map, unsigned n, unsigned m) { PDL_WAIT();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int v = ids[i];
    if (v >= 0 && (unsigned)v < m) ids[i] = map[v];
}

// Q4-17R: L2 weight read-ahead (after NInfer's weight_read_ahead). A side stream reads the given
// spans of 128-byte lines through L2 only (one word of every 32-byte sector), so the kernels that
// come to them find them in L2. Launches alternate between two lanes and take turns by `turn`:
// one that sees a later launch started stops. Reads only; the sink store keeps the loads.
#define Q4_AHEAD_SPANS 16
struct Q4AheadSpans { u64 data[Q4_AHEAD_SPANS]; long long lines[Q4_AHEAD_SPANS]; };
extern "C" __global__ void __launch_bounds__(128) astral_q4_read_ahead(Q4AheadSpans s, int count, unsigned* turn, unsigned id, unsigned* sink) {
    const long long step = (long long)gridDim.x * blockDim.x;
    const long long self = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (self == 0) asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(turn), "r"(id) : "memory");
    unsigned acc = 0, poll = 0;
    bool yield = false;
    for (int i = 0; i < count && !yield; ++i) {
        const u8* base = reinterpret_cast<const u8*>(s.data[i]);
        for (long long w = self; w < s.lines[i]; w += step) {
            if ((poll++ & 3u) == 0u) {
                unsigned seen;
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(seen) : "l"(turn));
                if (((seen - id) & 63u) - 1u < 31u) { yield = true; break; }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) acc ^= __ldcg(reinterpret_cast<const unsigned*>(base + w * 128 + 32 * r));
        }
    }
    if (acc == 0x9E3779B9u) *sink = acc;
}

// ---------------------------------------------------------------------------------------------
// Q4-21 (ASTRAL_Q4_HC_MMA=1, P1, launches of more than 16 tokens): the gated-residual mix as astral_q4_hc_prep (a = silu(dz / S)
// and the inject scales, one block per token), a TF32 GEMM d = up a on the [S H][R] BF16 plane (astral_gemm_bf16_tf32) and
// astral_q4_hc_comb (in = sum over k of sigm(d) n, in astral_q4_hc_mix's order of k, times 1 / S). Only the dot products differ
// (TF32 activations, the GEMM's order of sums).
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_prep(const float* __restrict__ dz, unsigned dz_stride, float* __restrict__ a,
                                                                    float* __restrict__ inj, unsigned R, unsigned S) { PDL_WAIT();
    const unsigned t = blockIdx.x;
    const float inv_s = 1.0f / (float)S;
    const float* d = dz + (u64)t * dz_stride;
    for (unsigned r = threadIdx.x; r < R; r += blockDim.x) a[(u64)t * R + r] = silu(d[r] * inv_s);
    if (inj && threadIdx.x < S) inj[(u64)t * S + threadIdx.x] = 2.0f * sigm(d[R + threadIdx.x] * inv_s);
}

extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_comb(const float* __restrict__ n, const float* __restrict__ d, float* __restrict__ in,
                                                                    unsigned S, unsigned H) { PDL_WAIT();
    const unsigned t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    const float inv_s = 1.0f / (float)S;
    float acc = 0.0f;
    for (unsigned k = 0; k < S; ++k) {
        const u64 o = ((u64)t * S + k) * H + i;
        acc = fmaf(sigm(d[o]), n[o], acc);
    }
    in[(u64)t * H + i] = acc * inv_s;
}

// Q4-21 (ASTRAL_Q4_MOE_NOREP=1): out[i] = in[i] / d (a routed slot's token), so the P1 MoE reads each token's activations
// once instead of from k copies.
extern "C" __global__ void astral_q4_div_u32(const unsigned* __restrict__ in, unsigned* __restrict__ out, unsigned d, unsigned n) { PDL_WAIT();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] / d;
}

// ---------------------------------------------------------------------------------------------
// L4 (opt-in ASTRAL_Q4_PF_BF16S=1 / ASTRAL_Q4_PF_F16S=1, B class): prefill launches on the lazy HC path keep the four residual streams x
// in 16 bits (BF16 or f16) instead of f32. A kernel that reads x widens each value exactly; one that updates it computes in f32 as its
// f32 form does and stores the value rounded to nearest even (f16: saturated at +-65504, window 26 measured |x| <= 2475; NaN kept),
// and the 1 / rms it leaves (inv) sums the squares of the stored values, so the consumers normalise the streams they read. Decode and
// verify launches keep f32 streams (the streams do not outlive a launch). Entry points: _b (BF16) and _h (f16).
__device__ __forceinline__ u16 bf16_rn(float f) {
    const unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x40u);   // NaN stays a (quiet) NaN
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
struct SBf16 {
    static __device__ __forceinline__ float ld(u16 v) { return bf16f(v); }
    static __device__ __forceinline__ u16 st(float f) { return bf16_rn(f); }
};
struct SF16 {
    static __device__ __forceinline__ float ld(u16 v) { return __half2float(__ushort_as_half(v)); }
    static __device__ __forceinline__ u16 st(float f) { return __half_as_ushort(__float2half_rn(f != f ? f : fminf(fmaxf(f, -65504.0f), 65504.0f))); }
};
#define S16_ENTRIES(NAME, PARAMS, ARGS)                                                                       \
    extern "C" __global__ void NAME##_b PARAMS { PDL_WAIT(); NAME##_s<SBf16> ARGS; }                         \
    extern "C" __global__ void NAME##_h PARAMS { PDL_WAIT(); NAME##_s<SF16> ARGS; }
#define S16_ENTRIES_LB(NAME, PARAMS, ARGS)                                                                    \
    extern "C" __global__ void __launch_bounds__(256) NAME##_b PARAMS { PDL_WAIT(); NAME##_s<SBf16> ARGS; }  \
    extern "C" __global__ void __launch_bounds__(256) NAME##_h PARAMS { PDL_WAIT(); NAME##_s<SF16> ARGS; }

// astral_q4_embed_streams into 16-bit streams (BF16: a copy of the rows).
template <class SF>
__device__ __forceinline__ void astral_q4_embed_streams_s(const u16* __restrict__ e, u16* __restrict__ x, unsigned hidden, unsigned streams) {
    const unsigned t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const u16 v = SF::st(bf16f(e[(u64)t * hidden + i]));
    for (unsigned s = 0; s < streams; ++s) x[((u64)t * streams + s) * hidden + i] = v;
}
S16_ENTRIES(astral_q4_embed_streams, (const u16* __restrict__ e, u16* __restrict__ x, unsigned hidden, unsigned streams), (e, x, hidden, streams))

// astral_q4_rms_groups_2048 of 16-bit streams (x_stride in values).
template <class SF>
__device__ __forceinline__ void astral_q4_rms_groups_2048_s(const u16* __restrict__ x, unsigned x_stride, const float* __restrict__ w,
                                                            unsigned w_period, float* __restrict__ y, unsigned y_stride, unsigned group,
                                                            float eps) {
    const unsigned g = blockIdx.x, t = blockIdx.y;
    const u16* xr = x + (u64)t * x_stride + (u64)g * group;
    float v[8], wv[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) v[j] = SF::ld(xr[threadIdx.x + 256u * j]);
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) wv[j] = w[((u64)g * group + threadIdx.x + 256u * j) % w_period];
    float ss = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) ss = fmaf(v[j], v[j], ss);
    const float inv = rsqrtf(block_sum(ss) / (float)group + eps);
    float* yr = y + (u64)t * y_stride + (u64)g * group;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) yr[threadIdx.x + 256u * j] = v[j] * inv * wv[j];
}
S16_ENTRIES_LB(astral_q4_rms_groups_2048, (const u16* __restrict__ x, unsigned x_stride, const float* __restrict__ w, unsigned w_period, float* __restrict__ y, unsigned y_stride, unsigned group, float eps),
               (x, x_stride, w, w_period, y, y_stride, group, eps))

// astral_q4_ple_gate reading 16-bit streams.
template <class SF>
__device__ __forceinline__ void astral_q4_ple_gate_s(const float* __restrict__ key, const u16* __restrict__ x, const float* __restrict__ value,
                                                     const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc,
                                                     float* __restrict__ gated, float* __restrict__ line, unsigned S, unsigned H, float eps) {
    const unsigned k = blockIdx.x, t = blockIdx.y;
    const u64 base = ((u64)t * S + k) * H;
    const float* kr = key + base;
    const u16* xr = x + base;
    const float* vr = value + (u64)t * H;
    float sk = 0.0f, sq = 0.0f, sv = 0.0f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) {
        sk = fmaf(kr[i], kr[i], sk);
        sq = fmaf(SF::ld(xr[i]), SF::ld(xr[i]), sq);
        sv = fmaf(vr[i], vr[i], sv);
    }
    const float ik = rsqrtf(block_sum(sk) / (float)H + eps), iq = rsqrtf(block_sum(sq) / (float)H + eps);
    const float mv = block_sum(sv) / (float)H;
    float dot = 0.0f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) dot = fmaf(kr[i] * ik * nk[(u64)k * H + i], SF::ld(xr[i]) * iq * nq[(u64)k * H + i], dot);
    dot = block_sum(dot) / sqrtf((float)H);
    const float sign = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);   // torch.sign(0) = 0
    const float g = sigm(sqrtf(fmaxf(fabsf(dot), 1e-6f)) * sign);
    const float ig = rsqrtf(g * g * mv + eps);
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = g * vr[i];
        gated[base + i] = v;
        line[base + i] = v * ig * nc[(u64)k * H + i];
    }
}
S16_ENTRIES_LB(astral_q4_ple_gate, (const float* __restrict__ key, const u16* __restrict__ x, const float* __restrict__ value, const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc, float* __restrict__ gated, float* __restrict__ line, unsigned S, unsigned H, float eps),
               (key, x, value, nk, nq, nc, gated, line, S, H, eps))

// astral_q4_add into 16-bit streams: x = x + y, rounded.
template <class SF>
__device__ __forceinline__ void astral_q4_add_s(u16* __restrict__ x, const float* __restrict__ y, u64 n) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) x[i] = SF::st(SF::ld(x[i]) + y[i]);
}
S16_ENTRIES(astral_q4_add, (u16* __restrict__ x, const float* __restrict__ y, u64 n), (x, y, n))

// astral_q4_hc_inject into 16-bit streams. grid = (ceil(S H / 256), T).
template <class SF>
__device__ __forceinline__ void astral_q4_hc_inject_s(u16* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, unsigned S, unsigned H) {
    const unsigned t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= S * H) return;
    u16* xc = x + (u64)t * S * H + c;
    *xc = SF::st(fmaf(y[(u64)t * H + c % H], inj[(u64)t * S + c / H], SF::ld(*xc)));
}
S16_ENTRIES(astral_q4_hc_inject, (u16* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, unsigned S, unsigned H), (x, y, inj, S, H))

// astral_q4_hc_inject_inv_2048 on 16-bit streams. grid = (S, T), 256 threads.
template <class SF>
__device__ __forceinline__ void astral_q4_hc_inject_inv_2048_s(u16* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj,
                                                               float* __restrict__ inv, unsigned S, float eps) {
    const unsigned g = blockIdx.x, t = blockIdx.y;
    u16* xr = x + ((u64)t * S + g) * 2048u;
    const float* yr = y + (u64)t * 2048u;
    const float sj = inj[(u64)t * S + g];
    float v[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) {
        const u16 b = SF::st(fmaf(yr[threadIdx.x + 256u * j], sj, SF::ld(xr[threadIdx.x + 256u * j])));
        xr[threadIdx.x + 256u * j] = b;
        v[j] = SF::ld(b);
    }
    float ss = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) ss = fmaf(v[j], v[j], ss);
    const float r = rsqrtf(block_sum(ss) / 2048.0f + eps);
    if (threadIdx.x == 0) inv[(u64)t * S + g] = r;
}
S16_ENTRIES_LB(astral_q4_hc_inject_inv_2048, (u16* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, float* __restrict__ inv, unsigned S, float eps),
               (x, y, inj, inv, S, eps))

// L4 (ASTRAL_Q4_PF_Y16=1, with PF_F16S): the routed experts' outputs y in f16 (the IQ t128wh down GEMM's), widened exactly as read.
__device__ __forceinline__ float yld(float v) { return v; }
__device__ __forceinline__ float yld(__half v) { return __half2float(v); }

// astral_q4_moe_combine_inject_inv_2048 on 16-bit streams (YT: y's element type). grid = T, 256 threads.
template <class SF, class YT = float>
__device__ __forceinline__ void astral_q4_moe_combine_inject_inv_2048_s(u16* __restrict__ x, const YT* __restrict__ y, const float* __restrict__ w,
                                                                        unsigned k, const float* __restrict__ sy, const float* __restrict__ sg,
                                                                        unsigned sg_stride, const float* __restrict__ inj, float* __restrict__ inv,
                                                                        unsigned S, float eps) {
    const unsigned t = blockIdx.x;
    float o[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) o[j] = 0.0f;
    for (unsigned e = 0; e < k; ++e) {
        const float we = w[(u64)t * k + e];
        const YT* yr = y + ((u64)t * k + e) * 2048u;
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) o[j] = fmaf(we, yld(yr[threadIdx.x + 256u * j]), o[j]);
    }
    const float gs = sigm(sg[(u64)t * sg_stride]);
    const float* sr = sy + (u64)t * 2048u;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) o[j] = fmaf(gs, sr[threadIdx.x + 256u * j], o[j]);
    for (unsigned g = 0; g < S; ++g) {
        u16* xr = x + ((u64)t * S + g) * 2048u;
        const float sj = inj[(u64)t * S + g];
        float v[8];
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            const u16 b = SF::st(fmaf(o[j], sj, SF::ld(xr[threadIdx.x + 256u * j])));
            xr[threadIdx.x + 256u * j] = b;
            v[j] = SF::ld(b);
        }
        float ss = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) ss = fmaf(v[j], v[j], ss);
        const float r = rsqrtf(block_sum(ss) / 2048.0f + eps);
        if (threadIdx.x == 0) inv[(u64)t * S + g] = r;
    }
}
S16_ENTRIES_LB(astral_q4_moe_combine_inject_inv_2048,
               (u16* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w, unsigned k, const float* __restrict__ sy, const float* __restrict__ sg, unsigned sg_stride, const float* __restrict__ inj, float* __restrict__ inv, unsigned S, float eps),
               (x, y, w, k, sy, sg, sg_stride, inj, inv, S, eps))
// f16 streams with f16 y (ASTRAL_Q4_PF_F16S=1 + ASTRAL_Q4_PF_Y16=1).
extern "C" __global__ void __launch_bounds__(256) astral_q4_moe_combine_inject_inv_2048_hy(
    u16* __restrict__ x, const __half* __restrict__ y, const float* __restrict__ w, unsigned k, const float* __restrict__ sy,
    const float* __restrict__ sg, unsigned sg_stride, const float* __restrict__ inj, float* __restrict__ inv, unsigned S, float eps) { PDL_WAIT();
    astral_q4_moe_combine_inject_inv_2048_s<SF16, __half>(x, y, w, k, sy, sg, sg_stride, inj, inv, S, eps);
}

// astral_q4_moe_combine with f16 y (ASTRAL_Q4_PF_Y16=1, where the combine is not fused into the inject).
extern "C" __global__ void astral_q4_moe_combine_y16(const __half* __restrict__ y, const float* __restrict__ w, unsigned k, const float* __restrict__ sy,
                                                     const float* __restrict__ sg, unsigned sg_stride, float* __restrict__ out, unsigned dim) { PDL_WAIT();
    const unsigned t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float acc = 0.0f;
    for (unsigned j = 0; j < k; ++j) acc = fmaf(w[(u64)t * k + j], __half2float(y[((u64)t * k + j) * dim + i]), acc);
    out[(u64)t * dim + i] = fmaf(sigm(sg[(u64)t * sg_stride]), sy[(u64)t * dim + i], acc);
}

// ---------------------------------------------------------------------------------------------
// KV-3 (ASTRAL_Q4_LAZY): the recurrent state of a verify. The state on the device is that before the rows the last commit kept; a verify
// makes their updates first (from the record of the verify they came from), stores the state, then runs its own rows without storing
// what they change: a step needs no snapshot, and a commit no restore and no second pass. The operations on each value and their
// order are those of astral_qw_conv_silu / _conv_state / _gdn_recur and astral_q4_ple_conv / _state: the same bits.

// astral_qw_conv_silu: the inputs before row 0 are the kept rows of prev, before those the state. grid = (ceil(channels / 128), T).
extern "C" __global__ void astral_q4_conv_silu_l(const float* __restrict__ src, const float* __restrict__ prev, unsigned stride,
                                                 float* __restrict__ dst, const void* __restrict__ tab, u64 state_off,
                                                 const float* __restrict__ w, unsigned channels) { PDL_WAIT();
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (c >= channels) return;
    const SegT& g = seg_at(tab, reinterpret_cast<const RowT*>(tab)[r].seg);
    const float* state = reinterpret_cast<const float*>(g.base + state_off);
    const int t = (int)(r - g.r0), k = (int)g.k;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = t - 3 + j;
        x[j] = i >= 0 ? src[(u64)(g.r0 + (unsigned)i) * stride + c] : k + i >= 0 ? prev[(u64)(g.k0 + (unsigned)(k + i)) * stride + c] : state[c * 3u + (unsigned)(3 + k + i)];
    }
    const float* wc = w + (u64)c * 4;
    float o = x[0] * wc[0];
    o = fmaf(x[1], wc[1], o);
    o = fmaf(x[2], wc[2], o);
    o = fmaf(x[3], wc[3], o);
    dst[(u64)r * channels + c] = silu(o);
}
// The state after the kept rows. grid = (ceil(channels / 128), conversations).
extern "C" __global__ void astral_q4_conv_state_l(const float* __restrict__ prev, unsigned stride, const void* __restrict__ tab, u64 state_off,
                                                  unsigned channels) { PDL_WAIT();
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const SegT& g = seg_at(tab, blockIdx.y);
    if (c >= channels || g.k == 0u) return;
    float* state = reinterpret_cast<float*>(g.base + state_off) + c * 3u;
    float x[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = (int)g.k - 3 + j;
        x[j] = i >= 0 ? prev[(u64)(g.k0 + (unsigned)i) * stride + c] : state[3 + i];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) state[j] = x[j];
}
// ASTRAL_Q4_GDN_FUSE=1: astral_q4_conv_silu_l and astral_qw_gdn_prep of its output in one launch, the same bits. Block b of row r convolves
// channels 128 b .. (one head of 128: kh of q, kh of k, vh of v) and normalises a q or k head in place of storing it first; the first
// block of the v heads writes beta and g. grid = (2 kh + vh, T), 128 threads, vh <= 128.
extern "C" __global__ void __launch_bounds__(128) astral_q4_gdn_conv_prep_l(const float* __restrict__ src, const float* __restrict__ prev, unsigned stride,
                                                                            float* __restrict__ qkv, const void* __restrict__ tab, u64 state_off,
                                                                            const float* __restrict__ w, const float* __restrict__ b,
                                                                            const float* __restrict__ a, unsigned ab_stride, const float* __restrict__ neg_a,
                                                                            const float* __restrict__ dt_bias, float* __restrict__ beta,
                                                                            float* __restrict__ g, unsigned kh, unsigned vh) { PDL_WAIT();
    const unsigned hb = blockIdx.x, r = blockIdx.y, i = threadIdx.x, c = hb * 128u + i;
    const SegT& sg = seg_at(tab, reinterpret_cast<const RowT*>(tab)[r].seg);
    const float* state = reinterpret_cast<const float*>(sg.base + state_off);
    const int t = (int)(r - sg.r0), k = (int)sg.k;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = t - 3 + j;
        x[j] = n >= 0 ? src[(u64)(sg.r0 + (unsigned)n) * stride + c] : k + n >= 0 ? prev[(u64)(sg.k0 + (unsigned)(k + n)) * stride + c] : state[c * 3u + (unsigned)(3 + k + n)];
    }
    const float* wc = w + (u64)c * 4;
    float o = x[0] * wc[0];
    o = fmaf(x[1], wc[1], o);
    o = fmaf(x[2], wc[2], o);
    o = fmaf(x[3], wc[3], o);
    o = silu(o);
    if (hb < 2u * kh) {
        const float s = block_sum(o * o);
        // blockDim.x (128), not a constant: a folded rsqrtf is rounded differently from astral_qw_gdn_prep's.
        o = hb < kh ? o * rsqrtf(s + 1e-6f) * rsqrtf((float)blockDim.x) : o * rsqrtf(s + 1e-6f);
    } else if (hb == 2u * kh && i < vh) {
        beta[(u64)r * vh + i] = 1.0f / (1.0f + expf(-b[(u64)r * ab_stride + i]));
        const float y = a[(u64)r * ab_stride + i] + dt_bias[i];
        const float sp = y > 20.0f ? y : log1pf(expf(y));
        g[(u64)r * vh + i] = neg_a[i] * sp;
    }
    qkv[(u64)r * (2u * kh + vh) * 128u + c] = o;
}
// astral_qw_gdn_recur over the kept rows (prepared rows qkv_p, beta_p, g_p of the record), the state stored after them, then over the
// new rows (qkv, beta, gg), whose outputs go to out. At most 8 + 8 rows. grid = (vh, 128 / 32, conversations), 128 threads.
// CS (ASTRAL_Q4_GDN_FUSE=1): also astral_q4_conv_state_l (raw: the kept rows' projections), its channels spread over the grid's threads.
template <bool CS>
__device__ __forceinline__ void gdn_recur_l(const float* __restrict__ qkv, const float* __restrict__ beta, const float* __restrict__ gg,
                                            const float* __restrict__ qkv_p, const float* __restrict__ beta_p, const float* __restrict__ g_p,
                                            unsigned stride, const void* __restrict__ tab, u64 state_off, float* __restrict__ out, unsigned kh,
                                            unsigned vh, const float* __restrict__ raw, unsigned raw_stride, u64 conv_off) {
    const unsigned D = 128u, Q = 32u;
    const SegT& sg = seg_at(tab, blockIdx.z);
    const unsigned k = sg.k, m = k + sg.n;
    if (CS && k != 0u) {
        const unsigned channels = (2u * kh + vh) * D, step = gridDim.x * gridDim.y * blockDim.x;
        for (unsigned c = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x; c < channels; c += step) {
            float* cs = reinterpret_cast<float*>(sg.base + conv_off) + c * 3u;
            float x[3];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int i = (int)k - 3 + j;
                x[j] = i >= 0 ? raw[(u64)(sg.k0 + (unsigned)i) * raw_stride + c] : cs[3 + i];
            }
#pragma unroll
            for (int j = 0; j < 3; ++j) cs[j] = x[j];
        }
    }
    if (m == 0u || m > 16u) return;
    const unsigned h = blockIdx.x, lane = threadIdx.x & 31u, q = lane & 3u;
    const unsigned jl = (threadIdx.x >> 5) * 8u + (lane >> 2);
    const unsigned j = blockIdx.y * 32u + jl, hk = h / (vh / kh);
    __shared__ float qs[16][128], ks[16][128], vs[16][32], gs[16], bs[16];
    float s[32];
    float* st = reinterpret_cast<float*>(sg.base + state_off) + (u64)h * D * D + (u64)(q * Q) * D + j;
#pragma unroll
    for (unsigned i = 0; i < 32u; ++i) s[i] = st[(u64)i * D];
    for (unsigned x = threadIdx.x; x < m * D; x += blockDim.x) {
        const unsigned tt = x / D, i = x % D;
        const float* row = tt < k ? qkv_p + (u64)(sg.k0 + tt) * stride : qkv + (u64)(sg.r0 + tt - k) * stride;
        qs[tt][i] = row[(u64)hk * D + i];
        ks[tt][i] = row[(u64)kh * D + (u64)hk * D + i];
    }
    for (unsigned x = threadIdx.x; x < m * 32u; x += blockDim.x) {
        const unsigned tt = x / 32u, c = x % 32u;
        const float* row = tt < k ? qkv_p + (u64)(sg.k0 + tt) * stride : qkv + (u64)(sg.r0 + tt - k) * stride;
        vs[tt][c] = row[2u * (u64)kh * D + (u64)h * D + blockIdx.y * 32u + c];
    }
    if (threadIdx.x < m) {
        const unsigned tt = threadIdx.x;
        const bool old = tt < k;
        const u64 at = (u64)(old ? sg.k0 + tt : sg.r0 + tt - k) * vh + h;
        gs[tt] = expf((old ? g_p : gg)[at]);
        bs[tt] = (old ? beta_p : beta)[at];
    }
    __syncthreads();
    for (unsigned tt = 0; tt < m; ++tt) {
        const float decay = gs[tt], bt = bs[tt];
        const float* kq = ks[tt] + q * Q;
        const float* qq = qs[tt] + q * Q;
        float kd = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 32u; ++i) {
            s[i] *= decay;
            kd = fmaf(s[i], kq[i], kd);
        }
        kd += __shfl_xor_sync(0xffffffffu, kd, 1);
        kd += __shfl_xor_sync(0xffffffffu, kd, 2);
        const float delta = (vs[tt][jl] - kd) * bt;
        float o = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 32u; ++i) {
            s[i] = fmaf(kq[i], delta, s[i]);
            o = fmaf(s[i], qq[i], o);
        }
        if (tt >= k) {
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            if (q == 0) out[(u64)(sg.r0 + tt - k) * vh * D + (u64)h * D + j] = o;
        } else if (tt + 1u == k) {
#pragma unroll
            for (unsigned i = 0; i < 32u; ++i) st[(u64)i * D] = s[i];
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) astral_q4_gdn_recur_l(const float* __restrict__ qkv, const float* __restrict__ beta,
                                                                        const float* __restrict__ gg, const float* __restrict__ qkv_p,
                                                                        const float* __restrict__ beta_p, const float* __restrict__ g_p,
                                                                        unsigned stride, const void* __restrict__ tab, u64 state_off,
                                                                        float* __restrict__ out, unsigned kh, unsigned vh) { PDL_WAIT();
    gdn_recur_l<false>(qkv, beta, gg, qkv_p, beta_p, g_p, stride, tab, state_off, out, kh, vh, nullptr, 0u, 0ull);
}
extern "C" __global__ void __launch_bounds__(128) astral_q4_gdn_recur_cs_l(const float* __restrict__ qkv, const float* __restrict__ beta,
                                                                           const float* __restrict__ gg, const float* __restrict__ qkv_p,
                                                                           const float* __restrict__ beta_p, const float* __restrict__ g_p,
                                                                           unsigned stride, const void* __restrict__ tab, u64 state_off,
                                                                           float* __restrict__ out, unsigned kh, unsigned vh,
                                                                           const float* __restrict__ raw, unsigned raw_stride, u64 conv_off) { PDL_WAIT();
    gdn_recur_l<true>(qkv, beta, gg, qkv_p, beta_p, g_p, stride, tab, state_off, out, kh, vh, raw, raw_stride, conv_off);
}
// astral_q4_ple_conv with the inputs before row 0 from the kept rows of prev, before those from the state. grid = (ceil(C / 256), T).
extern "C" __global__ void astral_q4_ple_conv_l(float* __restrict__ out, const float* __restrict__ line, const float* __restrict__ prev,
                                                const void* __restrict__ tab, u64 state_off, const float* __restrict__ w, unsigned C,
                                                unsigned K, unsigned dil, unsigned hist) { PDL_WAIT();
    const unsigned r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const SegT& g = seg_at(tab, reinterpret_cast<const RowT*>(tab)[r].seg);
    const float* state = reinterpret_cast<const float*>(g.base + state_off);
    const int t = (int)(r - g.r0), k = (int)g.k;
    float acc = 0.0f;
    for (unsigned j = 0; j < K; ++j) {
        const int i = t - (int)((K - 1 - j) * dil);
        const float v = i >= 0 ? line[(u64)(g.r0 + (unsigned)i) * C + c] : k + i >= 0 ? prev[(u64)(g.k0 + (unsigned)(k + i)) * C + c] : state[(u64)((int)hist + k + i) * C + c];
        acc = fmaf(w[(u64)c * K + j], v, acc);
    }
    out[(u64)r * C + c] += silu(acc);
}
// The state after the kept rows. grid = (ceil(C / 256), conversations).
extern "C" __global__ void astral_q4_ple_conv_state_l(const float* __restrict__ prev, const void* __restrict__ tab, u64 state_off, unsigned C,
                                                      unsigned hist) { PDL_WAIT();
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const SegT& g = seg_at(tab, blockIdx.y);
    if (c >= C || g.k == 0u) return;
    float* state = reinterpret_cast<float*>(g.base + state_off);
    for (unsigned r = 0; r < hist; ++r) {
        const unsigned j = g.k + r;
        state[(u64)r * C + c] = j < hist ? state[(u64)j * C + c] : prev[(u64)(g.k0 + j - hist) * C + c];
    }
}
