// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//
// Inkling 2 Mini decode operations (P1, one token per step, correctness first). Each kernel
// reproduces one step of llama.cpp's inkling2 graph (src/models/inkling2.cpp, MIT) so results
// can be checked against llama.cpp's per-op dumps on the same GGUF. All activations are f32;
// the KV cache is f16, as in llama.cpp's default.
// Parameter lists are mirrored by the launchers in crates/kernels/src/inkling.rs.

#include <cuda_fp16.h>
#include <cuda_fp8.h>

// Programmatic dependent launch: on Hopper every kernel may be launched before its predecessor
// finishes (overlapping launch latency); griddepcontrol.wait blocks until the predecessor's
// results are visible, so it is the first thing every kernel does. A no-op otherwise.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#if !defined(ASTRAL_PDL_LATE)  // small, mostly single-wave kernels: let the successor start scheduling now
#define PDL_WAIT() asm volatile("griddepcontrol.wait;\n griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#endif
#else
#define PDL_WAIT() do {} while (0)
#endif

typedef unsigned long long u64;
typedef unsigned char u8;
typedef unsigned short u16;

#define MAX_DEPTH 8      // attention-residual states mixed at once (Inkling uses at most 4 blocks + cur);
                         // kept small so the per-state partial sums of astral_ink_mix stay in registers

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Sum over the whole block (blockDim.x a multiple of 32, <= 1024). All threads get the result.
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

// ---------------------------------------------------------------------------------------------
// Token embedding: dequantise row `token` of a repacked Q8_0 matrix (K = dim).
extern "C" __global__ void astral_ink_embed_q8_0(const u8* __restrict__ qs, const u8* __restrict__ d,
                                                 const int* __restrict__ token, float* __restrict__ out, unsigned dim,
                                                 unsigned n_rows) { PDL_WAIT();
    // One block per token (blockIdx.x); the row index is clamped to the table.
    const unsigned t = blockIdx.x;
    const u64 row = (u64)min((unsigned)token[t], n_rows - 1u);
    const u16* dr = reinterpret_cast<const u16*>(d) + row * (dim >> 5);
    float* o = out + (u64)t * dim;
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) {
        const float s = __half2float(__ushort_as_half(dr[i >> 5]));
        o[i] = (float)(signed char)qs[row * dim + i] * s;
    }
}

// ---------------------------------------------------------------------------------------------
// clip(): per head of `hd` values, optional per-channel scale, then cap the L2 norm at thr:
//   x *= scale; n = sqrt(sum x^2) + 1e-6; x *= clamp(thr / n, 0, 1).   One warp per head.
extern "C" __global__ void astral_ink_clip_heads(float* __restrict__ x, const float* __restrict__ scale,
                                                 unsigned heads, unsigned hd, float thr) { PDL_WAIT();
    const unsigned h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (h >= heads) return;
    float* xh = x + (u64)h * hd;
    float ss = 0.0f;
    for (unsigned i = lane; i < hd; i += 32u) {
        const float v = scale ? xh[i] * scale[(u64)h * hd + i] : xh[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    const float n = sqrtf(ss) + 1e-6f;
    const float f = fminf(fmaxf(thr / n, 0.0f), 1.0f);
    for (unsigned i = lane; i < hd; i += 32u) {
        const float v = scale ? xh[i] * scale[(u64)h * hd + i] : xh[i];
        xh[i] = v * f;
    }
}

// x *= tau, tau = 1 + alpha * log(max(1, (pos + 1) / floor)): the log-length scale applied to
// q and r on global layers, computed from the position on the device.
extern "C" __global__ void astral_ink_scale_tau(float* __restrict__ x, unsigned n, const int* __restrict__ pos,
                                                float floor_len, float alpha) { PDL_WAIT();
    const float tau = 1.0f + alpha * logf(fmaxf(((float)pos[0] + 1.0f) / floor_len, 1.0f));
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] *= tau;
}

// ---------------------------------------------------------------------------------------------
// mix(): attention over depth. States = blocks[idx[0..depth)] (rows of `bank`) followed by `cur`.
// Each state is RMS-normalised (no weight, eps 1e-6); for every query q_j (rows of `query`,
// nq of them): p = softmax_depth(states . q_j / sqrt(dim)); out_j = sum p * normalised state.
// One block per query; 256 threads.
struct DepthIdx {
    unsigned v[MAX_DEPTH];
};
extern "C" __global__ void __launch_bounds__(1024) astral_ink_mix(const float* __restrict__ bank, DepthIdx idx, unsigned depth,
                                                                  unsigned row_stride, const float* __restrict__ cur,
                                                                  const float* __restrict__ query, float* __restrict__ out,
                                                                  unsigned dim) { PDL_WAIT();
    // blockIdx.x = query j, blockIdx.y = token t. Bank row r of token t starts at
    // bank + r * row_stride + t * dim; cur and out are token-major ([t][dim], [t][nq][dim]).
    constexpr unsigned S = MAX_DEPTH + 1;
    const unsigned j = blockIdx.x, t = blockIdx.y, nq = gridDim.x;
    const float* q = query + (u64)j * dim;
    const float* ct = cur + (u64)t * dim;
    const float* bt = bank + (u64)t * dim;
    const unsigned n_states = depth + 1;
    float ss[S], dot[S];
#pragma unroll
    for (unsigned s = 0; s < S; ++s) { ss[s] = 0.0f; dot[s] = 0.0f; }
    const unsigned d4 = dim >> 2;
    for (unsigned i = threadIdx.x; i < d4; i += blockDim.x) {
        const float4 qi = reinterpret_cast<const float4*>(q)[i];
#pragma unroll
        for (unsigned s = 0; s < S; ++s) {
            if (s < n_states) {
                const float4 v = reinterpret_cast<const float4*>(s < depth ? bt + (u64)idx.v[s] * row_stride : ct)[i];
                ss[s] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                dot[s] += v.x * qi.x + v.y * qi.y + v.z * qi.z + v.w * qi.w;
            }
        }
    }
    __shared__ float part[32][2 * S];
    __shared__ float p[S];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
#pragma unroll
    for (unsigned s = 0; s < S; ++s) {
        if (s < n_states) {
            const float a = warp_sum(ss[s]), b = warp_sum(dot[s]);
            if (lane == 0) { part[warp][2 * s] = a; part[warp][2 * s + 1] = b; }
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const unsigned nw = blockDim.x >> 5;
        float sc = -INFINITY, inv = 0.0f;
        if (lane < n_states) {
            float a = 0.0f, b = 0.0f;
            for (unsigned w = 0; w < nw; ++w) { a += part[w][2 * lane]; b += part[w][2 * lane + 1]; }
            inv = rsqrtf(a / (float)dim + 1e-6f);
            sc = b * inv * rsqrtf((float)dim);
        }
        const float m = warp_max(sc);
        const float e = lane < n_states ? expf(sc - m) : 0.0f;
        const float sum = warp_sum(e);
        if (lane < n_states) p[lane] = e / sum * inv;   // fold the RMS scale in
    }
    __syncthreads();
    float* o = out + ((u64)t * nq + j) * dim;
    for (unsigned i = threadIdx.x; i < d4; i += blockDim.x) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (unsigned s = 0; s < n_states; ++s) {
            const float4 v = reinterpret_cast<const float4*>(s < depth ? bt + (u64)idx.v[s] * row_stride : ct)[i];
            acc.x = fmaf(p[s], v.x, acc.x); acc.y = fmaf(p[s], v.y, acc.y);
            acc.z = fmaf(p[s], v.z, acc.z); acc.w = fmaf(p[s], v.w, acc.w);
        }
        reinterpret_cast<float4*>(o)[i] = acc;
    }
}

// astral_ink_mix fused with the RMSNorm + int8 quantisation that follows it (rms_q8): for query
// j the mixed row (written to `out` when given) is normalised with weight w[j], stored to y[j]
// (optional, [t][dim]) and quantised into (xq[j], xd[j], xh[j]) (token-major). Needs
// blockDim >= dim / 4 (each thread holds one float4 of the row) and blockDim % 32 == 0.
#define MIX_OUTS 3
struct MixRmsOut {
    const float* w[MIX_OUTS];
    float* y[MIX_OUTS];
    signed char* xq[MIX_OUTS];
    float* xd[MIX_OUTS];
    __half* xh[MIX_OUTS];
};
extern "C" __global__ void __launch_bounds__(1024) astral_ink_mix_rms_q8(const float* __restrict__ bank, DepthIdx idx, unsigned depth,
                                                                          unsigned row_stride, const float* __restrict__ cur,
                                                                          const float* __restrict__ query, float* __restrict__ out,
                                                                          unsigned dim, MixRmsOut mo, float eps) { PDL_WAIT();
    constexpr unsigned S = MAX_DEPTH + 1;
    const unsigned j = blockIdx.x, t = blockIdx.y, nq = gridDim.x;
    const float* q = query + (u64)j * dim;
    const float* ct = cur + (u64)t * dim;
    const float* bt = bank + (u64)t * dim;
    const unsigned n_states = depth + 1;
    const unsigned d4 = dim >> 2, i = threadIdx.x;
    float ss[S], dot[S];
#pragma unroll
    for (unsigned s = 0; s < S; ++s) { ss[s] = 0.0f; dot[s] = 0.0f; }
    if (i < d4) {
        const float4 qi = reinterpret_cast<const float4*>(q)[i];
#pragma unroll
        for (unsigned s = 0; s < S; ++s) {
            if (s < n_states) {
                const float4 v = reinterpret_cast<const float4*>(s < depth ? bt + (u64)idx.v[s] * row_stride : ct)[i];
                ss[s] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                dot[s] += v.x * qi.x + v.y * qi.y + v.z * qi.z + v.w * qi.w;
            }
        }
    }
    __shared__ float part[32][2 * S];
    __shared__ float p[S];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
#pragma unroll
    for (unsigned s = 0; s < S; ++s) {
        if (s < n_states) {
            const float a = warp_sum(ss[s]), b = warp_sum(dot[s]);
            if (lane == 0) { part[warp][2 * s] = a; part[warp][2 * s + 1] = b; }
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const unsigned nw = blockDim.x >> 5;
        float sc = -INFINITY, inv = 0.0f;
        if (lane < n_states) {
            float a = 0.0f, b = 0.0f;
            for (unsigned w = 0; w < nw; ++w) { a += part[w][2 * lane]; b += part[w][2 * lane + 1]; }
            inv = rsqrtf(a / (float)dim + 1e-6f);
            sc = b * inv * rsqrtf((float)dim);
        }
        const float m = warp_max(sc);
        const float e = lane < n_states ? expf(sc - m) : 0.0f;
        const float sum = warp_sum(e);
        if (lane < n_states) p[lane] = e / sum * inv;
    }
    __syncthreads();
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i < d4) {
        for (unsigned s = 0; s < n_states; ++s) {
            const float4 v = reinterpret_cast<const float4*>(s < depth ? bt + (u64)idx.v[s] * row_stride : ct)[i];
            acc.x = fmaf(p[s], v.x, acc.x); acc.y = fmaf(p[s], v.y, acc.y);
            acc.z = fmaf(p[s], v.z, acc.z); acc.w = fmaf(p[s], v.w, acc.w);
        }
        if (out) reinterpret_cast<float4*>(out + ((u64)t * nq + j) * dim)[i] = acc;
    }
    // RMSNorm of the mixed row (as astral_ink_rms_q8: rsqrt(mean(x^2) + eps) * w).
    const float inv = rsqrtf(block_sum(acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w) / (float)dim + eps);
    if (i < d4) {
        const float4 w = reinterpret_cast<const float4*>(mo.w[j])[i];
        const float4 v = make_float4(acc.x * inv * w.x, acc.y * inv * w.y, acc.z * inv * w.z, acc.w * inv * w.w);
        const u64 o = (u64)t * dim;
        if (mo.y[j]) reinterpret_cast<float4*>(mo.y[j] + o)[i] = v;
        // 32-value quantisation groups = 8 neighbouring threads.
        float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
        const float d = a * (1.0f / 127.0f);
        const auto qz = [&](float x) { return (signed char)(a == 0.0f ? 0 : __float2int_rn(x / d)); };
        char4 c;
        c.x = qz(v.x); c.y = qz(v.y); c.z = qz(v.z); c.w = qz(v.w);
        reinterpret_cast<char4*>(mo.xq[j] + o)[i] = c;
        if ((i & 7u) == 0) mo.xd[j][(o >> 5) + (i >> 3)] = d;
        if (mo.xh[j]) {
            __half2* h = reinterpret_cast<__half2*>(mo.xh[j] + o) + 2 * i;
            h[0] = __floats2half2_rn(v.x, v.y);
            h[1] = __floats2half2_rn(v.z, v.w);
        }
    } else {
        // Keep the group shuffles convergent for a partial last warp (unused lanes).
        float a = 0.0f;
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
    }
}

// ---------------------------------------------------------------------------------------------
// Loop controller pieces. gate = concat(rms(cur), rms(msg)) (each weight-less, eps 1e-6).
extern "C" __global__ void __launch_bounds__(256) astral_ink_concat_rms2(const float* __restrict__ a, const float* __restrict__ b,
                                                                         float* __restrict__ out, unsigned dim) { PDL_WAIT();
    float sa = 0.0f, sb = 0.0f;
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) { sa += a[i] * a[i]; sb += b[i] * b[i]; }
    sa = block_sum(sa);
    sb = block_sum(sb);
    const float ra = rsqrtf(sa / (float)dim + 1e-6f), rb = rsqrtf(sb / (float)dim + 1e-6f);
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) { out[i] = a[i] * ra; out[dim + i] = b[i] * rb; }
}

// out = cur - tanh(f) * cur + tanh(g) * msg    (f, g: the forget and gain projections)
extern "C" __global__ void astral_ink_control_combine(const float* __restrict__ cur, const float* __restrict__ msg,
                                                      const float* __restrict__ gain, const float* __restrict__ forget,
                                                      float* __restrict__ out, unsigned dim) { PDL_WAIT();
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < dim; i += gridDim.x * blockDim.x) {
        const float c = cur[i];
        out[i] = (c - tanhf(forget[i]) * c) + tanhf(gain[i]) * msg[i];
    }
}

// ---------------------------------------------------------------------------------------------
// convolve(): causal 4-tap depthwise conv with residual, one token. `state` holds the previous
// n_conv - 1 = 3 inputs per channel (state[c*3 + 0] oldest). weight[c*4 + j], j = 0 oldest .. 3
// current. Optional dynamic taps dyn[h*4 + lag] for head h = c / (channels / heads); lag 0 =
// current input. out = (x + conv + taps) / sqrt((dyn ? 2 : 1) * 4 + 1). The state is advanced.
extern "C" __global__ void astral_ink_conv_step(float* __restrict__ x, float* __restrict__ state,
                                                const float* __restrict__ weight, const float* __restrict__ dyn,
                                                unsigned channels, unsigned heads) { PDL_WAIT();
    const float norm = rsqrtf(dyn ? 9.0f : 5.0f);
    const unsigned per_head = heads ? channels / heads : 1u;
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < channels; c += gridDim.x * blockDim.x) {
        const float in0 = state[c * 3 + 0], in1 = state[c * 3 + 1], in2 = state[c * 3 + 2], cur = x[c];
        const float* w = weight + (u64)c * 4;
        float out = in0 * w[0];
        out += in1 * w[1];
        out += in2 * w[2];
        out += cur * w[3];
        if (dyn) {
            const float* t = dyn + (u64)(c / per_head) * 4;
            out += cur * t[0];
            out += in2 * t[1];
            out += in1 * t[2];
            out += in0 * t[3];
        }
        state[c * 3 + 0] = in1;
        state[c * 3 + 1] = in2;
        state[c * 3 + 2] = cur;
        x[c] = (cur + out) * norm;
    }
}

// ---------------------------------------------------------------------------------------------
// Physical KV-cache row of position j. Sliding-window layers keep a ring of `rows` positions
// (rows >= window + the longest pass, so a pass never overwrites a row one of its own queries
// still reads); full-attention layers have rows = capacity, where this is the identity.
__device__ __forceinline__ u64 kv_row(unsigned j, unsigned rows) { return (u64)(j < rows ? j : j % rows); }

// T44 KV8 cache (full-attention layers, ASTRAL_KV8=1): the f16 cache buffer holds rows * width
// e4m3 bytes, then rows * kv_heads f32 scales (amax / 448 of that row's head).
__device__ __forceinline__ const float* kv8_scales(const __half* c, unsigned rows, unsigned width) {
    return reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(c) + (u64)rows * width);
}
__device__ __forceinline__ float* kv8_scales(__half* c, unsigned rows, unsigned width) {
    return reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(c) + (u64)rows * width);
}
// Four e4m3 (byte i = element i) to f32, through the sm_89 cvt.rn.f16x2.e4m3x2.
__device__ __forceinline__ float4 e4m3x4(unsigned w) {
    const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3)));
    const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16), __NV_E4M3)));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
// Max over the whole block (blockDim.x a multiple of 32). All threads get the result.
__device__ float block_max(float v) {
    __shared__ float bpart[32];
    __shared__ float btotal;
    v = warp_max(v);
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) bpart[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = lane < (blockDim.x >> 5) ? bpart[lane] : -INFINITY;
        t = warp_max(t);
        if (lane == 0) btotal = t;
    }
    __syncthreads();
    return btotal;
}

// ---------------------------------------------------------------------------------------------
// Append this token's K and V (f32, [kv_heads * hd]) to an f16 cache at position `pos`.
extern "C" __global__ void astral_ink_kv_append(const float* __restrict__ k, const float* __restrict__ v,
                                                __half* __restrict__ kc, __half* __restrict__ vc,
                                                const int* __restrict__ pos, unsigned width, unsigned capacity, unsigned rows) { PDL_WAIT();
    const u64 base = kv_row(min((unsigned)pos[0], capacity - 1u), rows) * width;   // clamped to the cache
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
        kc[base + i] = __float2half_rn(k[i]);
        vc[base + i] = __float2half_rn(v[i]);
    }
}

// ---------------------------------------------------------------------------------------------
// Attention for one query token at position pos over cache positions [lo, pos]:
//   bias(h, d) = sum_k rel_bias[min(d, extent) * n_rel + k] * R[h, k]   (row `extent` is zero)
//   logit_j    = scale * (q_h . k_j) + bias(h, pos - j) - sink_h   (bias and sink enter as the
//                mask, unscaled, as in llama.cpp's build_attn_rel)
//   out_h      = sum_j softmax_j(logit, plus a sink logit of 0) * v_j
// SWA layers pass window = n_swa (positions with pos - j >= window are masked); global layers
// pass window = 0 (no window). GQA: kv head = h / (heads / kv_heads). One block per head; the
// logits of up to MAX_CTX positions live in shared memory (the caller keeps the span within it).
#define MAX_CTX 8192
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_decode(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ out, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned hd,
    unsigned n_rel, unsigned extent, unsigned window, float scale, unsigned capacity, unsigned rows) { PDL_WAIT();
    __shared__ float logit[MAX_CTX];
    __shared__ float rs[64];
    const unsigned h = blockIdx.x;
    const unsigned kvh = h / (heads / kv_heads);
    const unsigned pos = min((unsigned)pos_p[0], capacity - 1u);   // clamped
    const unsigned lo = (window && pos + 1 > window) ? pos + 1 - window : 0u;
    const unsigned n = pos + 1 - lo;
    const float* qh = q + (u64)h * hd;
    const unsigned width = kv_heads * hd;
    for (unsigned i = threadIdx.x; i < n_rel; i += blockDim.x) rs[i] = r[(u64)h * n_rel + i];
    __syncthreads();
    const float sk = sink[h];
    float m = 0.0f;   // the sink logit is 0
    for (unsigned t = threadIdx.x; t < n; t += blockDim.x) {
        const unsigned j = lo + t;
        const __half* kj = kc + kv_row(j, rows) * width + (u64)kvh * hd;
        float dot = 0.0f;
        for (unsigned d = 0; d < hd; ++d) dot = fmaf(qh[d], __half2float(kj[d]), dot);
        const unsigned dist = pos - j;
        float bias = 0.0f;
        if (dist < extent) {
            const float* row = rel_bias + (u64)dist * n_rel;
            for (unsigned k = 0; k < n_rel; ++k) bias = fmaf(row[k], rs[k], bias);
        }
        const float l = fmaf(scale, dot, bias) - sk;
        logit[t] = l;
        m = fmaxf(m, l);
    }
    // block max
    __shared__ float red[4];
    m = warp_max(m);
    if ((threadIdx.x & 31u) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float sum = 0.0f;
    for (unsigned t = threadIdx.x; t < n; t += blockDim.x) {
        const float e = expf(logit[t] - m);
        logit[t] = e;
        sum += e;
    }
    sum = block_sum(sum) + expf(0.0f - m);
    __syncthreads();
    const float inv = 1.0f / sum;
    for (unsigned d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned t = 0; t < n; ++t) acc = fmaf(logit[t], __half2float(vc[kv_row(lo + t, rows) * width + (u64)kvh * hd + d]), acc);
        out[(u64)h * hd + d] = acc * inv;
    }
}

// ---------------------------------------------------------------------------------------------
// MoE router: probs = sigmoid(logits); pick top-k of probs + bias; weights = probs[picked],
// normalised by their sum (+1e-20), then times w_scale. One warp; n_expert <= 256, k <= 32.
extern "C" __global__ void __launch_bounds__(256) astral_ink_router_topk(const float* __restrict__ logits, const float* __restrict__ bias,
                                                                         int* __restrict__ ids, float* __restrict__ weights,
                                                                         unsigned n_expert, unsigned k, float w_scale) { PDL_WAIT();
    // One block per token (blockIdx.x), one thread per expert. An expert's rank is the number of
    // experts ahead of it (higher score, or equal score and lower index: a stable descending
    // sort); ranks < k are picked.
    __shared__ float prob[256], sel[256], wsel[32];
    const unsigned t = threadIdx.x, tok = blockIdx.x;
    logits += (u64)tok * n_expert;
    ids += (u64)tok * k;
    weights += (u64)tok * k;
    if (t < n_expert) {
        const float pr = 1.0f / (1.0f + expf(-logits[t]));
        prob[t] = pr;
        sel[t] = bias ? pr + bias[t] : pr;
    }
    __syncthreads();
    if (t < n_expert) {
        const float v = sel[t];
        unsigned rank = 0;
        for (unsigned j = 0; j < n_expert; ++j) {
            const float o = sel[j];
            rank += (o > v || (o == v && j < t)) ? 1u : 0u;
        }
        if (rank < k) { ids[rank] = (int)t; wsel[rank] = prob[t]; }
    }
    __syncthreads();
    if (t < k) {
        float sum = 0.0f;
        for (unsigned j = 0; j < k; ++j) sum += wsel[j];   // in rank order
        weights[t] = wsel[t] / (sum + 1e-20f) * w_scale;
    }
}

// Router GEMV (F32 weights [n_expert][K], x rows of K) fused with astral_ink_router_topk: block
// (e, t) writes logit e of token t; the last block of token t to finish (counter[t], reset
// after use so graph replays start from zero) then runs the top-k selection for that token.
// Grid (n_expert, ntok), 256 threads (n_expert <= 256).
extern "C" __global__ void __launch_bounds__(256) astral_ink_router_fused(const float* __restrict__ w, const float* __restrict__ x, unsigned K,
                                                                          float* logits, const float* __restrict__ bias,
                                                                          int* __restrict__ ids, float* __restrict__ weights,
                                                                          unsigned n_expert, unsigned k, float w_scale,
                                                                          unsigned* __restrict__ counter) { PDL_WAIT();
    const unsigned e = blockIdx.x, tok = blockIdx.y, t = threadIdx.x;
    const float4* wv = reinterpret_cast<const float4*>(w + (u64)e * K);
    const float4* xv = reinterpret_cast<const float4*>(x + (u64)tok * K);
    float acc = 0.0f;
    for (unsigned i = t; i < (K >> 2); i += blockDim.x) {
        const float4 a = __ldg(wv + i), b = xv[i];
        acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc); acc = fmaf(a.z, b.z, acc); acc = fmaf(a.w, b.w, acc);
    }
    acc = block_sum(acc);
    __shared__ unsigned last;
    if (t == 0) {
        logits[(u64)tok * n_expert + e] = acc;
        __threadfence();
        last = atomicAdd(&counter[tok], 1u) == n_expert - 1u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    __shared__ float prob[256], sel[256], wsel[32];
    const float* lg = logits + (u64)tok * n_expert;
    ids += (u64)tok * k;
    weights += (u64)tok * k;
    if (t < n_expert) {
        const float pr = 1.0f / (1.0f + expf(-__ldcg(lg + t)));
        prob[t] = pr;
        sel[t] = bias ? pr + bias[t] : pr;
    }
    __syncthreads();
    if (t < n_expert) {
        const float v = sel[t];
        unsigned rank = 0;
        for (unsigned j = 0; j < n_expert; ++j) {
            const float o = sel[j];
            rank += (o > v || (o == v && j < t)) ? 1u : 0u;
        }
        if (rank < k) { ids[rank] = (int)t; wsel[rank] = prob[t]; }
    }
    __syncthreads();
    if (t < k) {
        float sum = 0.0f;
        for (unsigned j = 0; j < k; ++j) sum += wsel[j];
        weights[t] = wsel[t] / (sum + 1e-20f) * w_scale;
    }
    if (t == 0) counter[tok] = 0u;
}

// SITU on the fused gate_up output (rows of 2*n_ff: gate first, up second):
//   act = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)
extern "C" __global__ void astral_ink_situ(const float* __restrict__ gu, float* __restrict__ act, unsigned n_ff,
                                           unsigned slots, float beta, float lb) { PDL_WAIT();
    const unsigned total = n_ff * slots;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned s = i / n_ff, c = i - s * n_ff;
        const float g = gu[(u64)s * 2 * n_ff + c];
        const float u = gu[(u64)s * 2 * n_ff + n_ff + c];
        const float a = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
        act[i] = a * (lb > 0.0f ? lb * tanhf(u / lb) : u);
    }
}

// out[c] = sum_s w[s] * y[s, c]
extern "C" __global__ void astral_ink_moe_combine(const float* __restrict__ y, const float* __restrict__ w,
                                                  float* __restrict__ out, unsigned dim, unsigned slots) { PDL_WAIT();
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < dim; c += gridDim.x * blockDim.x) {
        float acc = 0.0f;
        for (unsigned s = 0; s < slots; ++s) acc += w[s] * y[(u64)s * dim + c];
        out[c] = acc;
    }
}

// ---------------------------------------------------------------------------------------------
// Elementwise helpers.
extern "C" __global__ void astral_ink_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, unsigned n) { PDL_WAIT();
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = a[i] + b[i];
}
// x *= sigmoid(g)
extern "C" __global__ void astral_ink_mul_sigmoid(float* __restrict__ x, const float* __restrict__ g, unsigned n) { PDL_WAIT();
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] *= 1.0f / (1.0f + expf(-g[i]));
}
// Philox4x32-10: first output word of counter (c0, c1, 0, 0) under key (k0, k1).
__device__ __forceinline__ unsigned philox(unsigned c0, unsigned c1, unsigned k0, unsigned k1) {
    unsigned c2 = 0, c3 = 0;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const u64 a = (u64)0xD2511F53u * c0, b = (u64)0xCD9E8D57u * c2;
        c0 = (unsigned)(b >> 32) ^ c1 ^ k0;
        c1 = (unsigned)b;
        c2 = (unsigned)(a >> 32) ^ c3 ^ k1;
        c3 = (unsigned)a;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

__device__ __forceinline__ float block_sum1024(float v, float* sh) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    for (unsigned w = 0; w < 32; ++w) t += sh[w];
    __syncthreads();
    return t;
}

// Sampling (T50). prm = {1 / temperature, top_p, seed lo, seed hi}; 1 / temperature = 0 returns at
// once and leaves the greedy pick in out[]. Otherwise row r (x + r * stride, first n logits, the
// token for position pos[0] + off + r + 1) gets argmax_i(x[i] / T + g_i) with Gumbel noise g_i from
// Philox keyed by the seed at counter (position, token id): an exact categorical sample that depends
// only on the logits, the seed and the position, so decode steps and verify rows pick the same
// token. top_p < 1: pick the largest representable cutoff whose retained weight reaches top_p,
// including all tokens tied at the cutoff. One block per row. Grid (rows), 1024 threads.
extern "C" __global__ void __launch_bounds__(1024) astral_ink_sample(const float* __restrict__ x, unsigned stride, unsigned n, const unsigned* __restrict__ prm,
                                                                     const int* __restrict__ pos, unsigned off, int* __restrict__ out) { PDL_WAIT();
    const float it = __uint_as_float(prm[0]), top_p = __uint_as_float(prm[1]);
    if (!(it > 0.0f)) return;
    __shared__ float sh[32];
    __shared__ unsigned si[32];
    const unsigned tid = threadIdx.x, r = blockIdx.x;
    x += (u64)r * stride;
    float cut = -INFINITY, mx = -INFINITY;
    for (unsigned i = tid; i < n; i += 1024u) mx = fmaxf(mx, x[i]);
    mx = warp_max(mx);
    if ((tid & 31u) == 0) sh[tid >> 5] = mx;
    __syncthreads();
    for (unsigned w = 0; w < 32; ++w) mx = fmaxf(mx, sh[w]);
    __syncthreads();
    if (top_p < 1.0f) {
        float z = 0.0f;
        for (unsigned i = tid; i < n; i += 1024u) z += expf((x[i] - mx) * it);
        z = block_sum1024(z, sh);
        const float target = top_p * z;
        // The scaled logits are nonpositive. Search their IEEE-754 magnitude bits instead
        // of a linear float interval: the old fixed step could straddle distinct logits.
        // Increasing the magnitude moves the cutoff from -0 toward -inf, adding mass.
        unsigned lo = 0, hi = 0x7f800000u;
        while (lo < hi) {  // Uniform across the block, at most 31 mass reductions.
            const unsigned mid = lo + (hi - lo) / 2;
            const float threshold = __uint_as_float(mid | 0x80000000u);
            float m = 0.0f;
            for (unsigned i = tid; i < n; i += 1024u) {
                const float y = (x[i] - mx) * it;
                if (y >= threshold) m += expf(y);
            }
            m = block_sum1024(m, sh);
            if (m >= target) hi = mid; else lo = mid + 1;
        }
        cut = __uint_as_float(lo | 0x80000000u);
    }
    const unsigned p = (unsigned)(pos[0] + (int)(off + r) + 1);
    float best = -INFINITY;
    unsigned idx = 0xffffffffu;
    for (unsigned i = tid; i < n; i += 1024u) {
        const float y = (x[i] - mx) * it;
        if (y < cut) continue;
        // -log(E), E = -log(1 - v) exponential; v in (0, 1 - 2^-24] keeps both logs finite.
        const float v = fminf(((float)philox(p, i, prm[2], prm[3]) + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);
        const float k = y - logf(-log1pf(-v));
        if (k > best) { best = k; idx = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const unsigned oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
    }
    if ((tid & 31u) == 0) { sh[tid >> 5] = best; si[tid >> 5] = idx; }
    __syncthreads();
    if (tid == 0) {
        for (unsigned w = 1; w < 32; ++w) if (sh[w] > best || (sh[w] == best && si[w] < idx)) { best = sh[w]; idx = si[w]; }
        if (idx < n) out[r] = (int)idx;
    }
}

// x = cap * tanh(x / cap)
extern "C" __global__ void astral_ink_softcap(float* __restrict__ x, unsigned n, float cap) { PDL_WAIT();
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = cap * tanhf(x[i] / cap);
}
// Greedy sampling: index of the largest of the first n logits (lowest index on ties). One block.
extern "C" __global__ void __launch_bounds__(1024) astral_ink_argmax(const float* __restrict__ x, unsigned n, int* __restrict__ out) { PDL_WAIT();
    __shared__ float bv[32];
    __shared__ unsigned bi[32];
    float best = -INFINITY;
    unsigned idx = 0xffffffffu;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        if (x[i] > best) { best = x[i]; idx = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const unsigned oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
    }
    if ((threadIdx.x & 31u) == 0) { bv[threadIdx.x >> 5] = best; bi[threadIdx.x >> 5] = idx; }
    __syncthreads();
    if (threadIdx.x < 32) {
        best = threadIdx.x < (blockDim.x >> 5) ? bv[threadIdx.x] : -INFINITY;
        idx = threadIdx.x < (blockDim.x >> 5) ? bi[threadIdx.x] : 0xffffffffu;
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
        }
        if (threadIdx.x == 0) out[0] = (int)idx;
    }
}

// =============================================================================================
// Fused decode kernels (P1 optimisation). Each replaces a chain of the kernels above with one
// launch; the arithmetic per element is unchanged, so results match the unfused path up to
// summation order. Mirrored by the `fused` launchers in crates/kernels/src/inkling.rs.

// int8 quantisation of one 32-value block held one value per lane (llama.cpp q8_1 scheme,
// as astral_quantize_x_q8 in gemv.cu).
__device__ __forceinline__ void q8_store(float v, signed char* __restrict__ xq, float* __restrict__ xd, unsigned blk, unsigned lane,
                                         __half* __restrict__ xh) {
    if (xh) xh[blk * 32u + lane] = __float2half_rn(v);   // f16 copy for the prefill tensor-core GEMM
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a * (1.0f / 127.0f);
    xq[blk * 32u + lane] = (signed char)(a == 0.0f ? 0 : __float2int_rn(v / d));
    if (lane == 0) xd[blk] = d;
}

// y = rms_norm(x) * w (y optional), and y quantised to int8 per 32 values. One block.
extern "C" __global__ void __launch_bounds__(1024) astral_ink_rms_q8(const float* __restrict__ x, unsigned x_stride, const float* __restrict__ w,
                                                                     float* __restrict__ y, signed char* __restrict__ xq,
                                                                     float* __restrict__ xd, __half* __restrict__ xh, unsigned dim, float eps) { PDL_WAIT();
    // One block per row t: x row at x + t * x_stride; y, xq token-major.
    const unsigned t = blockIdx.x;
    x += (u64)t * x_stride;
    if (y) y += (u64)t * dim;
    xq += (u64)t * dim;
    xd += (u64)t * (dim >> 5);
    if (xh) xh += (u64)t * dim;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    const float inv = rsqrtf(block_sum(ss) / (float)dim + eps);
    const unsigned lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    for (unsigned b = threadIdx.x >> 5; b < (dim >> 5); b += nw) {
        const unsigned i = b * 32u + lane;
        const float v = x[i] * inv * (w ? w[i] : 1.0f);
        if (y) y[i] = v;
        q8_store(v, xq, xd, b, lane, xh);
    }
}

// Attention prep for one token, one block (128 threads) per job:
//   jobs [0, H)        Q head: x *= q_scale; clip(thr_qk); global: *= tau
//   jobs [H, 2H)       R head: x *= r_scale; clip(thr_rel); global: *= tau
//   jobs [2H, 2H+KH)   K head: conv (+ dyn taps) ; clip(thr_qk) ; store f16 at pos (and f32)
//   jobs [2H+KH, +KH)  V head: conv (+ dyn taps) ; rms_norm(eps) ; store f16 at pos (and f32)
// conv_kv = this slot's conv state at channel 0 (K) / width (V); dyn_heads taps per projection.
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_prep(
    float* __restrict__ q, float* __restrict__ r, float* __restrict__ k, float* __restrict__ v,
    const float* __restrict__ q_scale, const float* __restrict__ r_scale,
    float* __restrict__ conv_kv, const float* __restrict__ k_conv_w, const float* __restrict__ v_conv_w,
    const float* __restrict__ kdyn, const float* __restrict__ vdyn, unsigned dyn_heads,
    __half* __restrict__ kc, __half* __restrict__ vc, const int* __restrict__ pos_p,
    unsigned heads, unsigned kv_heads, unsigned hd, unsigned n_rel, float thr_qk, float thr_rel, float eps,
    unsigned global, float floor_len, float alpha, unsigned capacity, unsigned do_conv, unsigned rows, unsigned kv8) { PDL_WAIT();
    // blockIdx.y = token t at position pos_p[0] + t; buffers are token-major. With do_conv = 0
    // the K/V convs were already applied (astral_ink_conv_seq, prefill) and are skipped.
    const unsigned job = blockIdx.x, t = threadIdx.x, tok = blockIdx.y;
    const unsigned width = kv_heads * hd;
    q += (u64)tok * heads * hd;
    r += (u64)tok * heads * n_rel;
    k += (u64)tok * width;
    v += (u64)tok * width;
    const int posi = pos_p[0] + (int)tok;
    const float tau = 1.0f + alpha * logf(fmaxf(((float)posi + 1.0f) / floor_len, 1.0f));
    if (job < 2u * heads) {
        const bool is_r = job >= heads;
        const unsigned h = is_r ? job - heads : job, n = is_r ? n_rel : hd;
        float* xh = (is_r ? r : q) + (u64)h * n;
        const float* sc = (is_r ? r_scale : q_scale) + (u64)h * n;
        float val[2] = {0.0f, 0.0f};   // hd <= 256
        float ss = 0.0f;
        for (unsigned i = t, j = 0; i < n && j < 2; i += blockDim.x, ++j) { val[j] = xh[i] * sc[i]; ss = fmaf(val[j], val[j], ss); }
        ss = block_sum(ss);
        const float f = fminf(fmaxf((is_r ? thr_rel : thr_qk) / (sqrtf(ss) + 1e-6f), 0.0f), 1.0f) * (global ? tau : 1.0f);
        for (unsigned i = t, j = 0; i < n && j < 2; i += blockDim.x, ++j) xh[i] = val[j] * f;
        return;
    }
    const bool is_v = job >= 2u * heads + kv_heads;
    const unsigned h = job - 2u * heads - (is_v ? kv_heads : 0u);
    float* x = is_v ? v : k;
    float* st = conv_kv + (is_v ? (u64)width * 3u : 0u);
    const float* wt = is_v ? v_conv_w : k_conv_w;
    const float* dyn = is_v ? vdyn : kdyn;
    const unsigned per_head = dyn_heads ? width / dyn_heads : 1u;
    const float norm = rsqrtf(dyn ? 9.0f : 5.0f);
    float val[2] = {0.0f, 0.0f};
    float ss = 0.0f;
    for (unsigned i = t, j = 0; i < hd && j < 2; i += blockDim.x, ++j) {
        const unsigned c = h * hd + i;
        if (do_conv) {
            const float in0 = st[c * 3 + 0], in1 = st[c * 3 + 1], in2 = st[c * 3 + 2], cur = x[c];
            const float* w = wt + (u64)c * 4;
            float out = in0 * w[0];
            out += in1 * w[1];
            out += in2 * w[2];
            out += cur * w[3];
            if (dyn) {
                const float* tp = dyn + (u64)(c / per_head) * 4;
                out += cur * tp[0];
                out += in2 * tp[1];
                out += in1 * tp[2];
                out += in0 * tp[3];
            }
            st[c * 3 + 0] = in1;
            st[c * 3 + 1] = in2;
            st[c * 3 + 2] = cur;
            val[j] = (cur + out) * norm;
        } else {
            val[j] = x[c];
        }
        ss = fmaf(val[j], val[j], ss);
    }
    ss = block_sum(ss);
    const float f = is_v ? rsqrtf(ss / (float)hd + eps) : fminf(fmaxf(thr_qk / (sqrtf(ss) + 1e-6f), 0.0f), 1.0f);
    const u64 prow = kv_row(min((unsigned)posi, capacity - 1u), rows);
    const u64 base = prow * width;
    __half* cache = is_v ? vc : kc;
    if (kv8) {
        // e4m3 with one scale per (row, kv head) = amax / 448: nothing saturates.
        float amax = 0.0f;
        for (unsigned i = t, j = 0; i < hd && j < 2; i += blockDim.x, ++j) amax = fmaxf(amax, fabsf(val[j] * f));
        amax = block_max(amax);
        const float sc = amax > 0.0f ? amax / 448.0f : 1.0f, inv = 1.0f / sc;
        unsigned char* b8 = reinterpret_cast<unsigned char*>(cache);
        for (unsigned i = t, j = 0; i < hd && j < 2; i += blockDim.x, ++j) {
            const unsigned c = h * hd + i;
            const float o = val[j] * f;
            if (do_conv) x[c] = o;   // K22-I: see the f16 store below
            b8[base + c] = __nv_cvt_float_to_fp8(o * inv, __NV_SATFINITE, __NV_E4M3);
        }
        if (t == 0) kv8_scales(cache, rows, width)[prow * kv_heads + h] = sc;
        return;
    }
    for (unsigned i = t, j = 0; i < hd && j < 2; i += blockDim.x, ++j) {
        const unsigned c = h * hd + i;
        const float o = val[j] * f;
        // K22-I: the f32 copy only when decoding (do_conv); with several tokens k / v are the attention output
        // and output projection buffers, which overwrite it before anything reads it.
        if (do_conv) x[c] = o;
        cache[base + c] = __float2half_rn(o);
    }
}

// Short conv over `ntok` consecutive tokens (prefill), one thread per channel, in place:
// x[t * x_stride + c]. Optional per-token dynamic taps dyn[t * dyn_stride + head * 4 + lag].
// Same arithmetic per token as astral_ink_conv_step; the state ends at the last token.
extern "C" __global__ void astral_ink_conv_seq(float* __restrict__ x, unsigned x_stride, unsigned ntok, float* __restrict__ state,
                                               const float* __restrict__ weight, const float* __restrict__ dyn, unsigned dyn_stride,
                                               unsigned dyn_heads, unsigned channels) { PDL_WAIT();
    const float norm = rsqrtf(dyn ? 9.0f : 5.0f);
    const unsigned per_head = dyn_heads ? channels / dyn_heads : 1u;
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < channels; c += gridDim.x * blockDim.x) {
        float in0 = state[c * 3 + 0], in1 = state[c * 3 + 1], in2 = state[c * 3 + 2];
        const float w0 = weight[c * 4 + 0], w1 = weight[c * 4 + 1], w2 = weight[c * 4 + 2], w3 = weight[c * 4 + 3];
        for (unsigned t = 0; t < ntok; ++t) {
            float* xp = x + (u64)t * x_stride + c;
            const float cur = *xp;
            float out = in0 * w0;
            out += in1 * w1;
            out += in2 * w2;
            out += cur * w3;
            if (dyn) {
                const float* tp = dyn + (u64)t * dyn_stride + (u64)(c / per_head) * 4;
                out += cur * tp[0];
                out += in2 * tp[1];
                out += in1 * tp[2];
                out += in0 * tp[3];
            }
            in0 = in1;
            in1 = in2;
            in2 = cur;
            *xp = (cur + out) * norm;
        }
        state[c * 3 + 0] = in0;
        state[c * 3 + 1] = in1;
        state[c * 3 + 2] = in2;
    }
}

// Loop controller, part 1: cd[r] = W_down[r] . concat(rms(x), rms(msg)) (W_down F32 [rank, 2*dim]).
// One block per rank row; every block recomputes the two RMS scales (cheap, from L2).
extern "C" __global__ void __launch_bounds__(256) astral_ink_ctrl_down(const float* __restrict__ wd, const float* __restrict__ x,
                                                                       unsigned x_stride, const float* __restrict__ msg,
                                                                       unsigned msg_stride, float* __restrict__ cd, unsigned dim) { PDL_WAIT();
    // blockIdx.x = rank row, blockIdx.y = token.
    const unsigned t = blockIdx.y;
    x += (u64)t * x_stride;
    msg += (u64)t * msg_stride;
    const float* w = wd + (u64)blockIdx.x * 2u * dim;
    float sx = 0.0f, sm = 0.0f, dx = 0.0f, dm = 0.0f;
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) {
        const float a = x[i], b = msg[i];
        sx = fmaf(a, a, sx);
        sm = fmaf(b, b, sm);
        dx = fmaf(w[i], a, dx);
        dm = fmaf(w[dim + i], b, dm);
    }
    sx = block_sum(sx);
    sm = block_sum(sm);
    dx = block_sum(dx);
    dm = block_sum(dm);
    if (threadIdx.x == 0) cd[(u64)t * gridDim.x + blockIdx.x] = dx * rsqrtf(sx / (float)dim + 1e-6f) + dm * rsqrtf(sm / (float)dim + 1e-6f);
}

// Loop controller, part 2: gain = Wg cd, forget = Wf cd (W_gf F32 [2*dim, rank], gain rows
// first); out = x - tanh(forget) x + tanh(gain) msg. One warp per output element.
extern "C" __global__ void __launch_bounds__(256) astral_ink_ctrl_combine(const float* __restrict__ wgf, const float* __restrict__ cd,
                                                                          const float* __restrict__ x, unsigned x_stride,
                                                                          const float* __restrict__ msg, unsigned msg_stride,
                                                                          float* __restrict__ out, unsigned dim, unsigned rank) { PDL_WAIT();
    // blockIdx.y = token; out is token-major [t][dim].
    const unsigned tok = blockIdx.y;
    const unsigned n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (n >= dim) return;
    cd += (u64)tok * rank;
    const float* wg = wgf + (u64)n * rank;
    const float* wf = wgf + (u64)(dim + n) * rank;
    float g = 0.0f, f = 0.0f;
    for (unsigned i = lane; i < rank; i += 32u) {
        const float c = cd[i];
        g = fmaf(wg[i], c, g);
        f = fmaf(wf[i], c, f);
    }
    g = warp_sum(g);
    f = warp_sum(f);
    if (lane == 0) {
        const float c = x[(u64)tok * x_stride + n];
        out[(u64)tok * dim + n] = (c - tanhf(f) * c) + tanhf(g) * msg[(u64)tok * msg_stride + n];
    }
}

// Up to three independent loop-controller jobs in one launch (the Q, K and V inputs of a
// looped layer): job j = blockIdx.z with its own weights, input, message and outputs.
struct Ctrl3 {
    const float* wd[3];
    const float* wgf[3];
    const float* x[3];
    const float* msg[3];
    float* cd[3];
    float* out[3];
};
extern "C" __global__ void __launch_bounds__(256) astral_ink_ctrl_down3(Ctrl3 c, unsigned x_stride, unsigned msg_stride, unsigned dim) { PDL_WAIT();
    const unsigned j = blockIdx.z, t = blockIdx.y;
    const float* x = c.x[j] + (u64)t * x_stride;
    const float* msg = c.msg[j] + (u64)t * msg_stride;
    const float* w = c.wd[j] + (u64)blockIdx.x * 2u * dim;
    float sx = 0.0f, sm = 0.0f, dx = 0.0f, dm = 0.0f;
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) {
        const float a = x[i], b = msg[i];
        sx = fmaf(a, a, sx);
        sm = fmaf(b, b, sm);
        dx = fmaf(w[i], a, dx);
        dm = fmaf(w[dim + i], b, dm);
    }
    sx = block_sum(sx);
    sm = block_sum(sm);
    dx = block_sum(dx);
    dm = block_sum(dm);
    if (threadIdx.x == 0) c.cd[j][(u64)t * gridDim.x + blockIdx.x] = dx * rsqrtf(sx / (float)dim + 1e-6f) + dm * rsqrtf(sm / (float)dim + 1e-6f);
}
extern "C" __global__ void __launch_bounds__(256) astral_ink_ctrl_combine3(Ctrl3 c, unsigned x_stride, unsigned msg_stride, unsigned dim,
                                                                           unsigned rank) { PDL_WAIT();
    const unsigned j = blockIdx.z, tok = blockIdx.y;
    const unsigned n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (n >= dim) return;
    const float* cd = c.cd[j] + (u64)tok * rank;
    const float* wg = c.wgf[j] + (u64)n * rank;
    const float* wf = c.wgf[j] + (u64)(dim + n) * rank;
    float g = 0.0f, f = 0.0f;
    for (unsigned i = lane; i < rank; i += 32u) {
        const float v = cd[i];
        g = fmaf(wg[i], v, g);
        f = fmaf(wf[i], v, f);
    }
    g = warp_sum(g);
    f = warp_sum(f);
    if (lane == 0) {
        const float xv = c.x[j][(u64)tok * x_stride + n];
        c.out[j][(u64)tok * dim + n] = (xv - tanhf(f) * xv) + tanhf(g) * c.msg[j][(u64)tok * msg_stride + n];
    }
}

// Up to three rms_q8 jobs (blockIdx.y = job): y_j = rms_norm(x_j) * w_j, quantised. Rows of x_j at
// t * x_stride; grid (ntok, jobs).
struct Rms3 {
    const float* x[3];
    const float* w[3];
    float* y[3];
    signed char* xq[3];
    float* xd[3];
    __half* xh[3];
};
extern "C" __global__ void __launch_bounds__(1024) astral_ink_rms_q8_3(Rms3 r, unsigned x_stride, unsigned dim, float eps) { PDL_WAIT();
    const unsigned t = blockIdx.x, j = blockIdx.y;
    const float* x = r.x[j] + (u64)t * x_stride;
    float* y = r.y[j] ? r.y[j] + (u64)t * dim : nullptr;
    signed char* xq = r.xq[j] + (u64)t * dim;
    float* xd = r.xd[j] + (u64)t * (dim >> 5);
    __half* xh = r.xh[j] ? r.xh[j] + (u64)t * dim : nullptr;
    const float* w = r.w[j];
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    const float inv = rsqrtf(block_sum(ss) / (float)dim + eps);
    const unsigned lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    for (unsigned b = threadIdx.x >> 5; b < (dim >> 5); b += nw) {
        const unsigned i = b * 32u + lane;
        const float v = x[i] * inv * w[i];
        if (y) y[i] = v;
        q8_store(v, xq, xd, b, lane, xh);
    }
}

// x *= sigmoid(g), then quantised to int8 (n % 32 == 0). One warp per 32-value block.
extern "C" __global__ void __launch_bounds__(256) astral_ink_gate_q8(float* __restrict__ x, const float* __restrict__ g,
                                                                     signed char* __restrict__ xq, float* __restrict__ xd,
                                                                     __half* __restrict__ xh, unsigned n) { PDL_WAIT();
    const unsigned b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (b >= (n >> 5)) return;
    const unsigned i = b * 32u + lane;
    const float v = x[i] * (1.0f / (1.0f + expf(-g[i])));
    x[i] = v;
    q8_store(v, xq, xd, b, lane, xh);
}

// SITU over `slots` gate_up rows, quantised to int8 per 32 values (n_ff % 32 == 0).
extern "C" __global__ void __launch_bounds__(256) astral_ink_situ_q8(const float* __restrict__ gu, signed char* __restrict__ xq,
                                                                     float* __restrict__ xd, __half* __restrict__ xh, unsigned n_ff,
                                                                     unsigned slots, float beta, float lb) { PDL_WAIT();
    const unsigned b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (b >= slots * (n_ff >> 5)) return;
    const unsigned i = b * 32u + lane;
    const unsigned s = i / n_ff, c = i - s * n_ff;
    const float g = gu[(u64)s * 2 * n_ff + c];
    const float u = gu[(u64)s * 2 * n_ff + n_ff + c];
    const float a = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    q8_store(a * (lb > 0.0f ? lb * tanhf(u / lb) : u), xq, xd, b, lane, xh);
}

// Short conv (no dynamic taps) of `x` into the residual stream:
//   y = conv(x)   (x = sum_s w[s] y_s[c] when `moe_w` is set: the MoE combine first)
//   bank_row ? (bank_row = cur, cur = y) : (cur += y)
extern "C" __global__ void astral_ink_conv_residual(const float* __restrict__ x, const float* __restrict__ moe_w, unsigned slots,
                                                    unsigned ntok, float* __restrict__ state, const float* __restrict__ weight,
                                                    float* __restrict__ cur, float* __restrict__ bank_row, unsigned channels) { PDL_WAIT();
    // Over `ntok` consecutive tokens (token-major x / cur / bank_row), one thread per channel.
    // With moe_w: x is [t][slot][c] and the input is sum_s moe_w[t * slots + s] x[t][s][c].
    const float norm = rsqrtf(5.0f);
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < channels; c += gridDim.x * blockDim.x) {
        float in0 = state[c * 3 + 0], in1 = state[c * 3 + 1], in2 = state[c * 3 + 2];
        const float* w = weight + (u64)c * 4;
        const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        for (unsigned t = 0; t < ntok; ++t) {
            float xin;
            if (moe_w) {
                xin = 0.0f;
                for (unsigned s = 0; s < slots; ++s) xin += moe_w[(u64)t * slots + s] * x[((u64)t * slots + s) * channels + c];
            } else {
                xin = x[(u64)t * channels + c];
            }
            float out = in0 * w0;
            out += in1 * w1;
            out += in2 * w2;
            out += xin * w3;
            in0 = in1;
            in1 = in2;
            in2 = xin;
            const float y = (xin + out) * norm;
            const u64 o = (u64)t * channels + c;
            if (bank_row) {
                bank_row[o] = cur[o];
                cur[o] = y;
            } else {
                cur[o] = cur[o] + y;
            }
        }
        state[c * 3 + 0] = in0;
        state[c * 3 + 1] = in1;
        state[c * 3 + 2] = in2;
    }
}

// =============================================================================================
// Split-K decode attention (flash-decode). Same maths as astral_ink_attn_decode:
//   logit_j = scale * q.k_j + bias(h, pos - j) - sink_h, softmax with an extra zero sink logit.
// Pass 1: grid (heads, max_splits); block = 4 warps over one chunk of ATT_CHUNK positions, one
// warp per key (lane = 4 dims, so hd must be 128), online softmax per warp, merged per block
// into part[h][split] = {m, l, acc[hd]}. Splits past the last position exit at once (the grid
// is fixed so the launch can live in a CUDA graph). Pass 2 merges the splits and the sink.
#define ATT_CHUNK 64
// GK: keys per warp per round. f16 keeps 4 (at the memory bandwidth already). KV8 uses 8 (K18 step 1):
// its loads are half as large, so with 4 it is bound by loads in flight; on an RTX 4090 a global slot
// at 128K takes 404 instead of 530 us (16 is slower: 897 us), while skipping the e4m3 decode altogether
// saves only 4%.
template <bool KV8, unsigned GK>
__device__ __forceinline__ void attn_split_body(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ part, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned n_rel,
    unsigned extent, unsigned window, float scale, unsigned capacity, unsigned max_splits, unsigned rows) { PDL_WAIT();
    // blockIdx.z = query token at position pos_p[0] + z (causal: it sees positions <= its own).
    constexpr unsigned HD = 128;
    const unsigned h = blockIdx.x, sp = blockIdx.y, z = blockIdx.z;
    q += (u64)z * heads * HD;
    r += (u64)z * heads * n_rel;
    sink += (u64)z * heads;
    part += (u64)z * heads * max_splits * (HD + 2);
    const unsigned kvh = h / (heads / kv_heads);
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned lo = (window && pos + 1 > window) ? pos + 1 - window : 0u;
    // Split sp takes chunks sp, sp + gridDim.y, ... (a fixed split count serves any context).
    if (lo + sp * ATT_CHUNK > pos) return;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned width = kv_heads * HD;
    const float4 qv = reinterpret_cast<const float4*>(q + (u64)h * HD)[lane];
    const float rs = lane < n_rel ? r[(u64)h * n_rel + lane] : 0.0f;
    const float sk = sink[h];
    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    // Keys warp, warp + 4, ...: processed GK at a time as independent chains (loads, dots and
    // reductions interleaved), then one online-softmax update per group.
    for (unsigned start = lo + sp * ATT_CHUNK; start <= pos; start += gridDim.y * ATT_CHUNK) {
    const unsigned end = min(pos + 1, start + ATT_CHUNK);
    for (unsigned j0 = start + warp; j0 < end; j0 += 4u * GK) {
        float sc[GK];
        uint2 vr[GK];
        float vsc[GK];
#pragma unroll
        for (unsigned u = 0; u < GK; ++u) {
            const unsigned j = j0 + 4u * u;
            const bool ok = j < end;
            const unsigned jj = ok ? j : j0;
            const u64 prow = kv_row(jj, rows);
            const u64 row = prow * width + (u64)kvh * HD;
            float4 kf;
            float ks = scale;
            if constexpr (KV8) {
                kf = e4m3x4(reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(kc) + row)[lane]);
                vr[u].x = reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(vc) + row)[lane];
                const u64 si = prow * kv_heads + kvh;
                ks *= kv8_scales(kc, rows, width)[si];
                vsc[u] = kv8_scales(vc, rows, width)[si];
            } else {
                const uint2 kr = reinterpret_cast<const uint2*>(kc + row)[lane];
                vr[u] = reinterpret_cast<const uint2*>(vc + row)[lane];
                const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                kf = make_float4(k01.x, k01.y, k23.x, k23.y);
            }
            float tt = ks * (qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w);
            const unsigned dist = pos - jj;
            if (lane < n_rel && dist < extent) tt = fmaf(rel_bias[(u64)dist * n_rel + lane], rs, tt);
            sc[u] = tt;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (unsigned u = 0; u < GK; ++u) sc[u] += __shfl_xor_sync(0xffffffffu, sc[u], o);
        }
        float mx = m;
#pragma unroll
        for (unsigned u = 0; u < GK; ++u) {
            sc[u] = (j0 + 4u * u < end) ? sc[u] - sk : -INFINITY;
            mx = fmaxf(mx, sc[u]);
        }
        const float c = expf(m - mx);
        l *= c; a0 *= c; a1 *= c; a2 *= c; a3 *= c;
#pragma unroll
        for (unsigned u = 0; u < GK; ++u) {
            const float p = expf(sc[u] - mx);
            float4 vf;
            float pv = p;
            if constexpr (KV8) {
                vf = e4m3x4(vr[u].x);
                pv = p * vsc[u];
            } else {
                const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vr[u].x));
                const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vr[u].y));
                vf = make_float4(v01.x, v01.y, v23.x, v23.y);
            }
            l += p;
            a0 = fmaf(pv, vf.x, a0); a1 = fmaf(pv, vf.y, a1);
            a2 = fmaf(pv, vf.z, a2); a3 = fmaf(pv, vf.w, a3);
        }
        m = mx;
    }
    }
    __shared__ float wm[4], wl[4], wacc[4][HD];
    if (lane == 0) { wm[warp] = m; wl[warp] = l; }
    wacc[warp][lane * 4 + 0] = a0; wacc[warp][lane * 4 + 1] = a1;
    wacc[warp][lane * 4 + 2] = a2; wacc[warp][lane * 4 + 3] = a3;
    __syncthreads();
    const float M = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    float* out = part + ((u64)h * max_splits + sp) * (HD + 2);
    const unsigned d = threadIdx.x;   // 128 threads = HD
    float acc = 0.0f, L = 0.0f;
#pragma unroll
    for (unsigned w = 0; w < 4; ++w) {
        const float f = wm[w] == -INFINITY ? 0.0f : expf(wm[w] - M);
        acc = fmaf(wacc[w][d], f, acc);
        L = fmaf(wl[w], f, L);
    }
    out[2 + d] = acc;
    if (d == 0) { out[0] = M; out[1] = L; }
}
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_split(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ part, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned n_rel,
    unsigned extent, unsigned window, float scale, unsigned capacity, unsigned max_splits, unsigned rows) { attn_split_body<false, 4>(q, r, sink, kc, vc, rel_bias, part, pos_p, heads, kv_heads, n_rel, extent, window, scale, capacity, max_splits, rows); }
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_split_kv8(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ part, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned n_rel,
    unsigned extent, unsigned window, float scale, unsigned capacity, unsigned max_splits, unsigned rows) { attn_split_body<true, 8>(q, r, sink, kc, vc, rel_bias, part, pos_p, heads, kv_heads, n_rel, extent, window, scale, capacity, max_splits, rows); }

// The looped split for up to R rows (a verify pass) of one head on a global slot (window 0) per
// block: every key's K / V is loaded (and decoded) once for all of them instead of once per row.
// Per row the arithmetic is attn_split_body<KV8, GK>'s: the same chunks, key groups, masks and
// online-softmax updates, so each row is bit-identical to a one-row pass (and so to a decode
// step). blockIdx.z = group of R rows; nz = rows in the pass. On an RTX 4090 R = 4 is the default
// (ASTRAL_ATTN_ROWS): R = 8 needs 218 registers with FP8 and is slower there, equal with f16.
template <bool KV8, unsigned GK, unsigned R>
__device__ __forceinline__ void attn_splitm_body(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ part, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned n_rel,
    unsigned extent, unsigned window, float scale, unsigned capacity, unsigned max_splits, unsigned rows, unsigned nz) { PDL_WAIT();
    constexpr unsigned HD = 128;
    (void)window;   // 0: global slots only (sliding-window rows start their chunks at different keys)
    const unsigned h = blockIdx.x, sp = blockIdx.y, z0 = blockIdx.z * R;
    if (z0 >= nz) return;
    const unsigned nr = min(R, nz - z0);
    const unsigned kvh = h / (heads / kv_heads);
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned width = kv_heads * HD;
    unsigned pos[R];
    float4 qv[R];
    float rs[R], sk[R], m[R], l[R], a0[R], a1[R], a2[R], a3[R];
    unsigned pmax = 0;
#pragma unroll
    for (unsigned i = 0; i < R; ++i) {
        const unsigned z = z0 + (i < nr ? i : nr - 1);   // rows past nr repeat the last (not written)
        pos[i] = min((unsigned)pos_p[0] + z, capacity - 1u);
        pmax = max(pmax, pos[i]);
        const u64 qh = (u64)z * heads + h;
        qv[i] = reinterpret_cast<const float4*>(q + qh * HD)[lane];
        rs[i] = lane < n_rel ? r[qh * n_rel + lane] : 0.0f;
        sk[i] = sink[qh];
        m[i] = -INFINITY; l[i] = 0.0f; a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f;
    }
    if (sp * ATT_CHUNK > pmax) return;
    for (unsigned start = sp * ATT_CHUNK; start <= pmax; start += gridDim.y * ATT_CHUNK) {
    const unsigned emax = min(pmax + 1, start + ATT_CHUNK);
    for (unsigned j0 = start + warp; j0 < emax; j0 += 4u * GK) {
        float4 kf[GK];
        uint2 vr[GK];
        float ks[GK], vsc[GK];
#pragma unroll
        for (unsigned u = 0; u < GK; ++u) {
            const unsigned j = j0 + 4u * u;
            const u64 prow = kv_row(j < emax ? j : j0, rows);
            const u64 row = prow * width + (u64)kvh * HD;
            ks[u] = scale;
            if constexpr (KV8) {
                kf[u] = e4m3x4(reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(kc) + row)[lane]);
                vr[u].x = reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(vc) + row)[lane];
                const u64 si = prow * kv_heads + kvh;
                ks[u] *= kv8_scales(kc, rows, width)[si];
                vsc[u] = kv8_scales(vc, rows, width)[si];
            } else {
                const uint2 kr = reinterpret_cast<const uint2*>(kc + row)[lane];
                vr[u] = reinterpret_cast<const uint2*>(vc + row)[lane];
                const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                kf[u] = make_float4(k01.x, k01.y, k23.x, k23.y);
                vsc[u] = 1.0f;
            }
        }
#pragma unroll
        for (unsigned i = 0; i < R; ++i) {
            const unsigned end = min(pos[i] + 1, start + ATT_CHUNK);
            if (i >= nr || j0 >= end) continue;   // the one-row pass never runs this group for this row
            float sc[GK];
#pragma unroll
            for (unsigned u = 0; u < GK; ++u) {
                const unsigned j = j0 + 4u * u;
                const unsigned jj = j < end ? j : j0;
                float tt = ks[u] * (qv[i].x * kf[u].x + qv[i].y * kf[u].y + qv[i].z * kf[u].z + qv[i].w * kf[u].w);
                const unsigned dist = pos[i] - jj;
                if (lane < n_rel && dist < extent) tt = fmaf(rel_bias[(u64)dist * n_rel + lane], rs[i], tt);
                sc[u] = tt;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
                for (unsigned u = 0; u < GK; ++u) sc[u] += __shfl_xor_sync(0xffffffffu, sc[u], o);
            }
            float mx = m[i];
#pragma unroll
            for (unsigned u = 0; u < GK; ++u) {
                sc[u] = (j0 + 4u * u < end) ? sc[u] - sk[i] : -INFINITY;
                mx = fmaxf(mx, sc[u]);
            }
            const float c = expf(m[i] - mx);
            l[i] *= c; a0[i] *= c; a1[i] *= c; a2[i] *= c; a3[i] *= c;
#pragma unroll
            for (unsigned u = 0; u < GK; ++u) {
                const float p = expf(sc[u] - mx);
                float4 vf;
                float pv = p;
                if constexpr (KV8) {
                    vf = e4m3x4(vr[u].x);
                    pv = p * vsc[u];
                } else {
                    const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vr[u].x));
                    const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vr[u].y));
                    vf = make_float4(v01.x, v01.y, v23.x, v23.y);
                }
                l[i] += p;
                a0[i] = fmaf(pv, vf.x, a0[i]); a1[i] = fmaf(pv, vf.y, a1[i]);
                a2[i] = fmaf(pv, vf.z, a2[i]); a3[i] = fmaf(pv, vf.w, a3[i]);
            }
            m[i] = mx;
        }
    }
    }
    __shared__ float wm[4], wl[4], wacc[4][HD];
    const unsigned d = threadIdx.x;   // 128 threads = HD
#pragma unroll
    for (unsigned i = 0; i < R; ++i) {
        if (i >= nr || sp * ATT_CHUNK > pos[i]) continue;   // the one-row pass returns without writing
        if (lane == 0) { wm[warp] = m[i]; wl[warp] = l[i]; }
        wacc[warp][lane * 4 + 0] = a0[i]; wacc[warp][lane * 4 + 1] = a1[i];
        wacc[warp][lane * 4 + 2] = a2[i]; wacc[warp][lane * 4 + 3] = a3[i];
        __syncthreads();
        const float M = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
        float* out = part + (((u64)(z0 + i) * heads + h) * max_splits + sp) * (HD + 2);
        float acc = 0.0f, L = 0.0f;
#pragma unroll
        for (unsigned w = 0; w < 4; ++w) {
            const float f = wm[w] == -INFINITY ? 0.0f : expf(wm[w] - M);
            acc = fmaf(wacc[w][d], f, acc);
            L = fmaf(wl[w], f, L);
        }
        out[2 + d] = acc;
        if (d == 0) { out[0] = M; out[1] = L; }
        __syncthreads();   // the next row reuses wm / wl / wacc
    }
}
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_splitm4(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ part, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned n_rel,
    unsigned extent, unsigned window, float scale, unsigned capacity, unsigned max_splits, unsigned rows, unsigned nz) { attn_splitm_body<false, 4, 4>(q, r, sink, kc, vc, rel_bias, part, pos_p, heads, kv_heads, n_rel, extent, window, scale, capacity, max_splits, rows, nz); }
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_splitm8(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ part, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned n_rel,
    unsigned extent, unsigned window, float scale, unsigned capacity, unsigned max_splits, unsigned rows, unsigned nz) { attn_splitm_body<false, 4, 8>(q, r, sink, kc, vc, rel_bias, part, pos_p, heads, kv_heads, n_rel, extent, window, scale, capacity, max_splits, rows, nz); }
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_splitm4_kv8(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ part, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned n_rel,
    unsigned extent, unsigned window, float scale, unsigned capacity, unsigned max_splits, unsigned rows, unsigned nz) { attn_splitm_body<true, 8, 4>(q, r, sink, kc, vc, rel_bias, part, pos_p, heads, kv_heads, n_rel, extent, window, scale, capacity, max_splits, rows, nz); }
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_splitm8_kv8(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ part, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned n_rel,
    unsigned extent, unsigned window, float scale, unsigned capacity, unsigned max_splits, unsigned rows, unsigned nz) { attn_splitm_body<true, 8, 8>(q, r, sink, kc, vc, rel_bias, part, pos_p, heads, kv_heads, n_rel, extent, window, scale, capacity, max_splits, rows, nz); }

template <bool KV8>
__device__ __forceinline__ void attn_split1_body(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ part, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned n_rel,
    unsigned extent, unsigned window, float scale, unsigned capacity, unsigned max_splits, unsigned rows) { PDL_WAIT();
    // blockIdx.z = query token at position pos_p[0] + z (causal: it sees positions <= its own).
    constexpr unsigned HD = 128;
    const unsigned h = blockIdx.x, sp = blockIdx.y, z = blockIdx.z;
    q += (u64)z * heads * HD;
    r += (u64)z * heads * n_rel;
    sink += (u64)z * heads;
    part += (u64)z * heads * max_splits * (HD + 2);
    const unsigned kvh = h / (heads / kv_heads);
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned lo = (window && pos + 1 > window) ? pos + 1 - window : 0u;
    // One 64-position chunk per split: the caller launches enough splits for the whole range
    // (decode at full capacity, exact-size prefill). Faster per call than the looping form.
    const unsigned start = lo + sp * ATT_CHUNK;
    if (start > pos) return;
    const unsigned end = min(pos + 1, start + ATT_CHUNK);
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned width = kv_heads * HD;
    const float4 qv = reinterpret_cast<const float4*>(q + (u64)h * HD)[lane];
    const float rs = lane < n_rel ? r[(u64)h * n_rel + lane] : 0.0f;
    const float sk = sink[h];
    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    // Keys warp, warp + 4, ...: processed 4 at a time as independent chains (loads, dots and
    // reductions interleaved), then one online-softmax update per group.
    constexpr unsigned GK = 4;
    {
    for (unsigned j0 = start + warp; j0 < end; j0 += 4u * GK) {
        float sc[GK];
        uint2 vr[GK];
        float vsc[GK];
#pragma unroll
        for (unsigned u = 0; u < GK; ++u) {
            const unsigned j = j0 + 4u * u;
            const bool ok = j < end;
            const unsigned jj = ok ? j : j0;
            const u64 prow = kv_row(jj, rows);
            const u64 row = prow * width + (u64)kvh * HD;
            float4 kf;
            float ks = scale;
            if constexpr (KV8) {
                kf = e4m3x4(reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(kc) + row)[lane]);
                vr[u].x = reinterpret_cast<const unsigned*>(reinterpret_cast<const unsigned char*>(vc) + row)[lane];
                const u64 si = prow * kv_heads + kvh;
                ks *= kv8_scales(kc, rows, width)[si];
                vsc[u] = kv8_scales(vc, rows, width)[si];
            } else {
                const uint2 kr = reinterpret_cast<const uint2*>(kc + row)[lane];
                vr[u] = reinterpret_cast<const uint2*>(vc + row)[lane];
                const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                kf = make_float4(k01.x, k01.y, k23.x, k23.y);
            }
            float tt = ks * (qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w);
            const unsigned dist = pos - jj;
            if (lane < n_rel && dist < extent) tt = fmaf(rel_bias[(u64)dist * n_rel + lane], rs, tt);
            sc[u] = tt;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (unsigned u = 0; u < GK; ++u) sc[u] += __shfl_xor_sync(0xffffffffu, sc[u], o);
        }
        float mx = m;
#pragma unroll
        for (unsigned u = 0; u < GK; ++u) {
            sc[u] = (j0 + 4u * u < end) ? sc[u] - sk : -INFINITY;
            mx = fmaxf(mx, sc[u]);
        }
        const float c = expf(m - mx);
        l *= c; a0 *= c; a1 *= c; a2 *= c; a3 *= c;
#pragma unroll
        for (unsigned u = 0; u < GK; ++u) {
            const float p = expf(sc[u] - mx);
            float4 vf;
            float pv = p;
            if constexpr (KV8) {
                vf = e4m3x4(vr[u].x);
                pv = p * vsc[u];
            } else {
                const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vr[u].x));
                const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vr[u].y));
                vf = make_float4(v01.x, v01.y, v23.x, v23.y);
            }
            l += p;
            a0 = fmaf(pv, vf.x, a0); a1 = fmaf(pv, vf.y, a1);
            a2 = fmaf(pv, vf.z, a2); a3 = fmaf(pv, vf.w, a3);
        }
        m = mx;
    }
    }
    __shared__ float wm[4], wl[4], wacc[4][HD];
    if (lane == 0) { wm[warp] = m; wl[warp] = l; }
    wacc[warp][lane * 4 + 0] = a0; wacc[warp][lane * 4 + 1] = a1;
    wacc[warp][lane * 4 + 2] = a2; wacc[warp][lane * 4 + 3] = a3;
    __syncthreads();
    const float M = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    float* out = part + ((u64)h * max_splits + sp) * (HD + 2);
    const unsigned d = threadIdx.x;   // 128 threads = HD
    float acc = 0.0f, L = 0.0f;
#pragma unroll
    for (unsigned w = 0; w < 4; ++w) {
        const float f = wm[w] == -INFINITY ? 0.0f : expf(wm[w] - M);
        acc = fmaf(wacc[w][d], f, acc);
        L = fmaf(wl[w], f, L);
    }
    out[2 + d] = acc;
    if (d == 0) { out[0] = M; out[1] = L; }
}
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_split1(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ part, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned n_rel,
    unsigned extent, unsigned window, float scale, unsigned capacity, unsigned max_splits, unsigned rows) { attn_split1_body<false>(q, r, sink, kc, vc, rel_bias, part, pos_p, heads, kv_heads, n_rel, extent, window, scale, capacity, max_splits, rows); }
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_split1_kv8(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ part, const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned n_rel,
    unsigned extent, unsigned window, float scale, unsigned capacity, unsigned max_splits, unsigned rows) { attn_split1_body<true>(q, r, sink, kc, vc, rel_bias, part, pos_p, heads, kv_heads, n_rel, extent, window, scale, capacity, max_splits, rows); }

extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_merge(const float* __restrict__ part, float* __restrict__ out,
                                                                        const int* __restrict__ pos_p, unsigned window,
                                                                        unsigned capacity, unsigned max_splits) { PDL_WAIT();
    // blockIdx.x = head, blockIdx.y = query token.
    constexpr unsigned HD = 128;
    const unsigned h = blockIdx.x, z = blockIdx.y, d = threadIdx.x, heads = gridDim.x;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned lo = (window && pos + 1 > window) ? pos + 1 - window : 0u;
    const unsigned n_splits = min((pos + 1 - lo + ATT_CHUNK - 1) / ATT_CHUNK, max_splits);
    const float* p = part + ((u64)z * heads + h) * max_splits * (HD + 2);
    float M = 0.0f;   // the sink logit
    for (unsigned s = 0; s < n_splits; ++s) M = fmaxf(M, p[(u64)s * (HD + 2)]);
    float L = expf(0.0f - M), acc = 0.0f;
    for (unsigned s = 0; s < n_splits; ++s) {
        const float* ps = p + (u64)s * (HD + 2);
        const float f = expf(ps[0] - M);
        L = fmaf(ps[1], f, L);
        acc = fmaf(ps[2 + d], f, acc);
    }
    out[((u64)z * heads + h) * HD + d] = acc / L;
}

// attn_merge fused with the output gate and its quantisation (gate_q8): v = merged *
// sigmoid(g), stored to out and quantised per 32 values into (xq, xd, xh) for the O projection.
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_merge_q8(const float* __restrict__ part, float* __restrict__ out,
                                                                           const int* __restrict__ pos_p, unsigned window,
                                                                           unsigned capacity, unsigned max_splits,
                                                                           const float* __restrict__ g, signed char* __restrict__ xq,
                                                                           float* __restrict__ xd, __half* __restrict__ xh) { PDL_WAIT();
    constexpr unsigned HD = 128;
    const unsigned h = blockIdx.x, z = blockIdx.y, d = threadIdx.x, heads = gridDim.x;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned lo = (window && pos + 1 > window) ? pos + 1 - window : 0u;
    const unsigned n_splits = min((pos + 1 - lo + ATT_CHUNK - 1) / ATT_CHUNK, max_splits);
    const float* p = part + ((u64)z * heads + h) * max_splits * (HD + 2);
    float M = 0.0f;
    for (unsigned s = 0; s < n_splits; ++s) M = fmaxf(M, p[(u64)s * (HD + 2)]);
    float L = expf(0.0f - M), acc = 0.0f;
    for (unsigned s = 0; s < n_splits; ++s) {
        const float* ps = p + (u64)s * (HD + 2);
        const float f = expf(ps[0] - M);
        L = fmaf(ps[1], f, L);
        acc = fmaf(ps[2 + d], f, acc);
    }
    const u64 i = ((u64)z * heads + h) * HD + d;
    const float v = acc / L * (1.0f / (1.0f + expf(-g[i])));
    out[i] = v;
    q8_store(v, xq, xd, (unsigned)(i >> 5), d & 31u, xh);
}

// =============================================================================================
// Parallel prefill convs. A 4-tap causal conv has no recurrence: output t needs inputs
// t-3..t, taken from the saved state for t < 3. So every (token, channel) runs in parallel,
// reading `src` and writing `dst` (never in place); astral_ink_conv_state then stores the last
// three inputs as the new state (it must run after the conv, which reads the old state).

__device__ __forceinline__ float conv_in(const float* __restrict__ src, unsigned stride, const float* __restrict__ state,
                                         int t, unsigned c) {
    // t >= 0: token t of src; t = -1..-3: state slots 2..0 (state[c*3 + 2] is the newest).
    return t >= 0 ? src[(u64)t * stride + c] : state[c * 3 + (unsigned)(3 + t)];
}

// dst[t*dst_stride + c] = (x_t + conv + taps) * norm; optional per-token dynamic taps.
extern "C" __global__ void astral_ink_conv_par(const float* __restrict__ src, unsigned src_stride, float* __restrict__ dst,
                                               unsigned dst_stride, unsigned ntok, const float* __restrict__ state,
                                               const float* __restrict__ weight, const float* __restrict__ dyn, unsigned dyn_stride,
                                               unsigned dyn_heads, unsigned channels, float* __restrict__ hist) { PDL_WAIT();
    const float norm = rsqrtf(dyn ? 9.0f : 5.0f);
    const unsigned per_head = dyn_heads ? channels / dyn_heads : 1u;
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= channels || t >= ntok) return;
    const int ti = (int)t;
    const float in0 = conv_in(src, src_stride, state, ti - 3, c), in1 = conv_in(src, src_stride, state, ti - 2, c);
    const float in2 = conv_in(src, src_stride, state, ti - 1, c), cur = src[(u64)t * src_stride + c];
    if (hist) hist[(u64)t * channels + c] = cur;   // verify passes: the conv input, for the rollback
    const float* w = weight + (u64)c * 4;
    float out = in0 * w[0];
    out += in1 * w[1];
    out += in2 * w[2];
    out += cur * w[3];
    if (dyn) {
        const float* tp = dyn + (u64)t * dyn_stride + (u64)(c / per_head) * 4;
        out += cur * tp[0];
        out += in2 * tp[1];
        out += in1 * tp[2];
        out += in0 * tp[3];
    }
    dst[(u64)t * dst_stride + c] = (cur + out) * norm;
}

// Residual form: y = conv(src); bank_row ? (bank_row = cur, cur = y) : (cur += y). Token-major.
extern "C" __global__ void astral_ink_conv_res_par(const float* __restrict__ src, unsigned ntok, const float* __restrict__ state,
                                                   const float* __restrict__ weight, float* __restrict__ cur,
                                                   float* __restrict__ bank_row, unsigned channels, float* __restrict__ hist) { PDL_WAIT();
    const float norm = rsqrtf(5.0f);
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= channels || t >= ntok) return;
    const int ti = (int)t;
    const float in0 = conv_in(src, channels, state, ti - 3, c), in1 = conv_in(src, channels, state, ti - 2, c);
    const float in2 = conv_in(src, channels, state, ti - 1, c), x = src[(u64)t * channels + c];
    if (hist) hist[(u64)t * channels + c] = x;   // verify passes: the conv input, for the rollback
    const float* w = weight + (u64)c * 4;
    float out = in0 * w[0];
    out += in1 * w[1];
    out += in2 * w[2];
    out += x * w[3];
    const float y = (x + out) * norm;
    const u64 o = (u64)t * channels + c;
    if (bank_row) {
        bank_row[o] = cur[o];
        cur[o] = y;
    } else {
        cur[o] = cur[o] + y;
    }
}

// New conv state after `ntok` tokens of src: the last three inputs (older state shifts in
// when ntok < 3).
extern "C" __global__ void astral_ink_conv_state(const float* __restrict__ src, unsigned src_stride, unsigned ntok,
                                                 float* __restrict__ state, unsigned channels) { PDL_WAIT();
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int n = (int)ntok;
    const float s0 = conv_in(src, src_stride, state, n - 3, c), s1 = conv_in(src, src_stride, state, n - 2, c);
    const float s2 = conv_in(src, src_stride, state, n - 1, c);
    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;
}

// out[t][c] = sum_s w[t*slots + s] * y[(t*slots + s)][c]   (MoE combine over ntok tokens)
extern "C" __global__ void astral_ink_moe_combine_t(const float* __restrict__ y, const float* __restrict__ w, float* __restrict__ out,
                                                    unsigned dim, unsigned slots, unsigned ntok) { PDL_WAIT();
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= dim || t >= ntok) return;
    float acc = 0.0f;
    for (unsigned s = 0; s < slots; ++s) acc += w[(u64)t * slots + s] * y[((u64)t * slots + s) * dim + c];
    out[(u64)t * dim + c] = acc;
}

// Loop controller part 1, 8 tokens per block: cd[t][r] = rx_t * (Wx[r] . x_t) + rm_t * (Wm[r] . msg_t),
// one warp per rank row r (W row read once per 8 tokens); the RMS scales come from `rms`
// ([t][2]: x, msg), computed once per token by astral_ink_rms2.
extern "C" __global__ void __launch_bounds__(256) astral_ink_ctrl_down_t(const float* __restrict__ wd, const float* __restrict__ x,
                                                                         unsigned x_stride, const float* __restrict__ msg,
                                                                         unsigned msg_stride, const float* __restrict__ rms,
                                                                         float* __restrict__ cd, unsigned dim, unsigned rank,
                                                                         unsigned ntok) { PDL_WAIT();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    const unsigned t0 = blockIdx.y * 8u;
    for (unsigned r = blockIdx.x * nw + warp; r < rank; r += gridDim.x * nw) {
        const float* w = wd + (u64)r * 2u * dim;
        float dx[8], dm[8];
#pragma unroll
        for (unsigned b = 0; b < 8; ++b) { dx[b] = 0.0f; dm[b] = 0.0f; }
        for (unsigned i = lane; i < dim; i += 32u) {
            const float wx = w[i], wm = w[dim + i];
#pragma unroll
            for (unsigned b = 0; b < 8; ++b) {
                const unsigned t = min(t0 + b, ntok - 1u);
                dx[b] = fmaf(wx, x[(u64)t * x_stride + i], dx[b]);
                dm[b] = fmaf(wm, msg[(u64)t * msg_stride + i], dm[b]);
            }
        }
#pragma unroll
        for (unsigned b = 0; b < 8; ++b) {
            const float a = warp_sum(dx[b]), m = warp_sum(dm[b]);
            const unsigned t = t0 + b;
            if (lane == 0 && t < ntok) cd[(u64)t * rank + r] = a * rms[2 * t] + m * rms[2 * t + 1];
        }
    }
}

// rms[t] = {1/rms(x_t), 1/rms(msg_t)} (eps 1e-6). One block per token.
extern "C" __global__ void __launch_bounds__(256) astral_ink_rms2(const float* __restrict__ x, unsigned x_stride, const float* __restrict__ msg,
                                                                  unsigned msg_stride, float* __restrict__ rms, unsigned dim) { PDL_WAIT();
    const unsigned t = blockIdx.x;
    const float* a = x + (u64)t * x_stride;
    const float* b = msg + (u64)t * msg_stride;
    float sa = 0.0f, sb = 0.0f;
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) { sa = fmaf(a[i], a[i], sa); sb = fmaf(b[i], b[i], sb); }
    sa = block_sum(sa);
    sb = block_sum(sb);
    if (threadIdx.x == 0) { rms[2 * t] = rsqrtf(sa / (float)dim + 1e-6f); rms[2 * t + 1] = rsqrtf(sb / (float)dim + 1e-6f); }
}

// Loop controller part 2, 8 tokens per block: one warp per output element n, its gain and
// forget rows read once for the block's 8 tokens.
extern "C" __global__ void __launch_bounds__(256) astral_ink_ctrl_combine_t(const float* __restrict__ wgf, const float* __restrict__ cd,
                                                                            const float* __restrict__ x, unsigned x_stride,
                                                                            const float* __restrict__ msg, unsigned msg_stride,
                                                                            float* __restrict__ out, unsigned dim, unsigned rank,
                                                                            unsigned ntok) { PDL_WAIT();
    const unsigned n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (n >= dim) return;
    const unsigned t0 = blockIdx.y * 8u;
    const float* wg = wgf + (u64)n * rank;
    const float* wf = wgf + (u64)(dim + n) * rank;
    float g[8], f[8];
#pragma unroll
    for (unsigned b = 0; b < 8; ++b) { g[b] = 0.0f; f[b] = 0.0f; }
    for (unsigned i = lane; i < rank; i += 32u) {
        const float a = wg[i], bb = wf[i];
#pragma unroll
        for (unsigned b = 0; b < 8; ++b) {
            const float c = cd[(u64)min(t0 + b, ntok - 1u) * rank + i];
            g[b] = fmaf(a, c, g[b]);
            f[b] = fmaf(bb, c, f[b]);
        }
    }
#pragma unroll
    for (unsigned b = 0; b < 8; ++b) {
        const float gs = warp_sum(g[b]), fs = warp_sum(f[b]);
        const unsigned t = t0 + b;
        if (lane == 0 && t < ntok) {
            const float c = x[(u64)t * x_stride + n];
            out[(u64)t * dim + n] = (c - tanhf(fs) * c) + tanhf(gs) * msg[(u64)t * msg_stride + n];
        }
    }
}

// =============================================================================================
// Small f32 GEMM for the prefill loop controller: C[m][n] (+)= sum_k A(m, k) * W[n * ldw + k].
// A(m, k) = k < k_split ? a0[m * lda + k] * s(m, 0) : a1[m * lda1 + k - k_split] * s(m, 1), with
// s from `row_scale` ([m][2], or 1) -- so concat(rms(x), rms(msg)) is never materialised.
// 32x32 tiles, BK 32, 256 threads (2x2 outputs each); grid z splits K. `atomic`: 0 stores into C
// (one split), 1 adds atomically into a zeroed C, 2 stores split z into its own slice
// C + z * M * ldc, for astral_ink_sum_splits to add in split order (bit-reproducible).
extern "C" __global__ void __launch_bounds__(256) astral_ink_sgemm_tn(const float* __restrict__ a0, const float* __restrict__ a1,
                                                                      unsigned lda, unsigned lda1, unsigned k_split, const float* __restrict__ row_scale,
                                                                      const float* __restrict__ w, unsigned ldw, float* __restrict__ c,
                                                                      unsigned ldc, unsigned M, unsigned N, unsigned K,
                                                                      unsigned k_per_split, unsigned atomic) { PDL_WAIT();
    __shared__ float As[32][33], Ws[32][33];
    const unsigned tx = threadIdx.x & 15u, ty = threadIdx.x >> 4;   // 16 x 16 threads
    const unsigned m0 = blockIdx.y * 32u, n0 = blockIdx.x * 32u;
    const unsigned kbeg = blockIdx.z * k_per_split, kend = min(K, kbeg + k_per_split);
    if (atomic == 2u) c += (u64)blockIdx.z * M * ldc;
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (unsigned k0 = kbeg; k0 < kend; k0 += 32u) {
        for (unsigned i = threadIdx.x; i < 32u * 32u; i += blockDim.x) {
            const unsigned r = i >> 5, kk = i & 31u, k = k0 + kk;
            float av = 0.0f, wv = 0.0f;
            const unsigned m = m0 + r, n = n0 + r;
            if (m < M && k < kend) {
                if (k < k_split) av = a0[(u64)m * lda + k] * (row_scale ? row_scale[2 * m] : 1.0f);
                else av = a1[(u64)m * lda1 + (k - k_split)] * (row_scale ? row_scale[2 * m + 1] : 1.0f);
            }
            if (n < N && k < kend) wv = w[(u64)n * ldw + k];
            As[kk][r] = av;
            Ws[kk][r] = wv;
        }
        __syncthreads();
#pragma unroll 8
        for (unsigned kk = 0; kk < 32u; ++kk) {
            const float x0 = As[kk][ty * 2u], x1 = As[kk][ty * 2u + 1u];
            const float y0 = Ws[kk][tx * 2u], y1 = Ws[kk][tx * 2u + 1u];
            acc[0][0] = fmaf(x0, y0, acc[0][0]);
            acc[0][1] = fmaf(x0, y1, acc[0][1]);
            acc[1][0] = fmaf(x1, y0, acc[1][0]);
            acc[1][1] = fmaf(x1, y1, acc[1][1]);
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned m = m0 + ty * 2u + i, n = n0 + tx * 2u + j;
            if (m < M && n < N) {
                if (atomic == 1u) atomicAdd(&c[(u64)m * ldc + n], acc[i][j]);
                else c[(u64)m * ldc + n] = acc[i][j];
            }
        }
    }
}

// K22-D: register-blocked astral_ink_sgemm_tn for modes 0 and 2 when every K split is whole 32-blocks:
// 32 x 64 tile, BK 32, 128 threads with 4 x 4 outputs each, the next tile loaded into registers while
// the current one is used. Every output is the same fmaf chain as in astral_ink_sgemm_tn: over k
// ascending from 0.0f within its split, with A(m, k) = a * row scale rounded before use, so the
// results are bit-identical. Needs K % 32 == 0, k_per_split % 32 == 0, k_split % 4 == 0 and 16-byte
// aligned rows (checked by the host). grid = (ceil(N / 64), ceil(M / 32), splits).
extern "C" __global__ void __launch_bounds__(128) astral_ink_sgemm_tn2(const float* __restrict__ a0, const float* __restrict__ a1,
                                                                       unsigned lda, unsigned lda1, unsigned k_split, const float* __restrict__ row_scale,
                                                                       const float* __restrict__ w, unsigned ldw, float* __restrict__ c,
                                                                       unsigned ldc, unsigned M, unsigned N, unsigned K,
                                                                       unsigned k_per_split, unsigned atomic) { PDL_WAIT();
    __shared__ __align__(16) float As[2][32][32];   // [k][m]
    __shared__ __align__(16) float Ws[2][32][64];   // [k][n]
    const unsigned tid = threadIdx.x, tx = tid & 15u, ty = tid >> 4;
    const unsigned m0 = blockIdx.y * 32u, n0 = blockIdx.x * 64u;
    const unsigned kbeg = blockIdx.z * k_per_split, kend = min(K, kbeg + k_per_split);
    if (atomic == 2u) c += (u64)blockIdx.z * M * ldc;
    float4 ra[2], rw[4];
    // Lane -> row (32 rows of A, 64 of W), warp -> 4-value k quad, so the transposed stores are conflict free.
    auto gload = [&](unsigned k0) {
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned idx = tid + i * 128u, r = idx & 31u, k = k0 + (idx >> 5) * 4u, m = m0 + r;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m < M) {
                float s;
                if (k < k_split) {
                    v = *reinterpret_cast<const float4*>(a0 + (u64)m * lda + k);
                    s = row_scale ? row_scale[2 * m] : 1.0f;
                } else {
                    v = *reinterpret_cast<const float4*>(a1 + (u64)m * lda1 + (k - k_split));
                    s = row_scale ? row_scale[2 * m + 1] : 1.0f;
                }
                v.x = v.x * s;
                v.y = v.y * s;
                v.z = v.z * s;
                v.w = v.w * s;
            }
            ra[i] = v;
        }
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned idx = tid + i * 128u, n = n0 + (idx & 63u), k = k0 + (idx >> 6) * 4u;
            rw[i] = n < N ? *reinterpret_cast<const float4*>(w + (u64)n * ldw + k) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto sstore = [&](unsigned b) {
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned idx = tid + i * 128u, r = idx & 31u, q = (idx >> 5) * 4u;
            As[b][q][r] = ra[i].x;
            As[b][q + 1][r] = ra[i].y;
            As[b][q + 2][r] = ra[i].z;
            As[b][q + 3][r] = ra[i].w;
        }
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned idx = tid + i * 128u, n = idx & 63u, q = (idx >> 6) * 4u;
            Ws[b][q][n] = rw[i].x;
            Ws[b][q + 1][n] = rw[i].y;
            Ws[b][q + 2][n] = rw[i].z;
            Ws[b][q + 3][n] = rw[i].w;
        }
    };
    float acc[4][4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    if (kbeg < kend) {
        gload(kbeg);
        sstore(0);
    }
    __syncthreads();
    unsigned b = 0;
    for (unsigned k0 = kbeg; k0 < kend; k0 += 32u) {
        const bool more = k0 + 32u < kend;
        if (more) gload(k0 + 32u);
#pragma unroll 8
        for (unsigned kk = 0; kk < 32u; ++kk) {
            const float4 x = *reinterpret_cast<const float4*>(&As[b][kk][ty * 4u]);
            const float4 y = *reinterpret_cast<const float4*>(&Ws[b][kk][tx * 4u]);
            const float xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) acc[i][j] = fmaf(xs[i], ys[j], acc[i][j]);
        }
        if (more) {
            sstore(b ^ 1u);   // buffer b ^ 1 was last read before the previous barrier
            __syncthreads();
            b ^= 1u;
        }
    }
    const unsigned n = n0 + tx * 4u;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned m = m0 + ty * 4u + i;
        if (m >= M) continue;
        float* cr = c + (u64)m * ldc + n;
        if (n + 3u < N) {
            *reinterpret_cast<float4*>(cr) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        } else {
#pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                if (n + j < N) cr[j] = acc[i][j];
        }
    }
}

// c[i] = ws[0][i] + ... + ws[splits - 1][i] in split order (slices n apart): the second half of the
// deterministic split-K in astral_ink_sgemm_tn.
extern "C" __global__ void astral_ink_sum_splits(const float* __restrict__ ws, float* __restrict__ c, unsigned n, unsigned splits) { PDL_WAIT();
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float s = 0.0f;
        for (unsigned z = 0; z < splits; ++z) s += ws[(u64)z * n + i];
        c[i] = s;
    }
}

// out[t][n] = x - tanh(f) x + tanh(g) msg, with gf[t] = [gain (dim), forget (dim)].
extern "C" __global__ void astral_ink_ctrl_apply(const float* __restrict__ gf, const float* __restrict__ x, unsigned x_stride,
                                                 const float* __restrict__ msg, unsigned msg_stride, float* __restrict__ out,
                                                 unsigned dim, unsigned ntok) { PDL_WAIT();
    const unsigned n = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (n >= dim || t >= ntok) return;
    const float g = gf[(u64)t * 2u * dim + n], f = gf[(u64)t * 2u * dim + dim + n];
    const float c = x[(u64)t * x_stride + n];
    out[(u64)t * dim + n] = (c - tanhf(f) * c) + tanhf(g) * msg[(u64)t * msg_stride + n];
}

// K22-I: astral_ink_ctrl_apply followed by astral_ink_rms_q8 in one launch (the prefill loop controller and the
// input norm after it). Row t of the control output, (c - tanh(f) c) + tanh(g) msg as in ctrl_apply, stays in
// registers: thread tid holds columns tid + k * blockDim, the columns both loops of rms_q8 give it, so the sum of
// squares, block_sum, the scale and the q8 blocks are rms_q8's in the same order (bit-identical to the two
// launches). Grid (ntok); block as rms_q8 ((dim / 4) rounded up to 32, at most 1024); dim <= 4 * blockDim and
// dim % 32 == 0. gf rows [gain (dim), forget (dim)], y optional ([t][dim]), (xq, xd, xh) token-major.
#define CTRL_RMS_PER 4
extern "C" __global__ void __launch_bounds__(1024) astral_ink_ctrl_rms_q8(const float* __restrict__ gf, const float* __restrict__ x,
                                                                           unsigned x_stride, const float* __restrict__ msg,
                                                                           unsigned msg_stride, const float* __restrict__ w,
                                                                           float* __restrict__ y, signed char* __restrict__ xq,
                                                                           float* __restrict__ xd, __half* __restrict__ xh, unsigned dim,
                                                                           float eps) { PDL_WAIT();
    const unsigned t = blockIdx.x;
    gf += (u64)t * 2u * dim;
    x += (u64)t * x_stride;
    msg += (u64)t * msg_stride;
    if (y) y += (u64)t * dim;
    xq += (u64)t * dim;
    xd += (u64)t * (dim >> 5);
    if (xh) xh += (u64)t * dim;
    float cv[CTRL_RMS_PER];
    float ss = 0.0f;
#pragma unroll
    for (unsigned k = 0; k < CTRL_RMS_PER; ++k) {
        const unsigned n = threadIdx.x + k * blockDim.x;
        cv[k] = 0.0f;
        if (n < dim) {
            const float g = gf[n], f = gf[dim + n];
            const float c = x[n];
            cv[k] = (c - tanhf(f) * c) + tanhf(g) * msg[n];
            ss = fmaf(cv[k], cv[k], ss);
        }
    }
    const float inv = rsqrtf(block_sum(ss) / (float)dim + eps);
    const unsigned lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
#pragma unroll
    for (unsigned k = 0; k < CTRL_RMS_PER; ++k) {
        const unsigned b = (threadIdx.x >> 5) + k * nw;   // warp-uniform; column b * 32 + lane = tid + k * blockDim
        if (b < (dim >> 5)) {
            const unsigned i = b * 32u + lane;
            const float v = cv[k] * inv * (w ? w[i] : 1.0f);
            if (y) y[i] = v;
            q8_store(v, xq, xd, b, lane, xh);
        }
    }
}

// =============================================================================================
// Flash-attention prefill (tensor cores, sm_80+). Same maths as astral_ink_attn_decode for
// every query token t (position pos[0] + t), causal over the cache:
//   logit = scale * q.k + bias(h, dist) - sink_{t,h},  softmax over keys plus a zero sink logit.
// Block = 4 warps = 64 queries of one head; keys in tiles of 64 staged in shared memory.
// QK^T and PV with mma m16n8k16 (f16 in, f32 accumulate; Q rounded to f16 as llama.cpp's flash
// attention does); the relative bias (n_rel <= 16) is a 16-term dot per (query, key) in f32.
// head_dim must be 128. grid = (ceil(ntok / 64), heads), 128 threads.
__device__ __forceinline__ void cp_async16(void* smem, const void* g) {
    const unsigned sp = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sp), "l"(g));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

#define FA_Q 64
#define FA_K 64
#define FA_ROW 136   // halves per smem row: 128 + 8 pad (conflict-free fragment / ldmatrix reads)
#define FA_BLD 20    // floats per staged rel_bias row (K22-G): 16 + 4 pad, so a warp's float4 reads spread over the banks

__device__ __forceinline__ void mma_f16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// K22-N3: m16n8k16 accumulating in f16 (twice the f32-accumulating rate on sm_89). d[0] / d[1] hold rows g / g + 8 as
// the half2 of columns 2t, 2t + 1 (the f32 accumulator's d[0..1] / d[2..3]); h_flush adds them to an f32 accumulator.
__device__ __forceinline__ void mma_f16h(unsigned (&d)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void h_flush(float (&o)[4], const unsigned (&h)[2]) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h[0]));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&h[1]));
    o[0] += lo.x;
    o[1] += lo.y;
    o[2] += hi.x;
    o[3] += hi.y;
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
// K22-A 2a: m16n8k32 int8 MMA with s32 accumulation (four times the f16 / f32-accumulating rate on sm_89).
__device__ __forceinline__ void mma_s8(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Four floats times s, rounded to nearest even, as four int8 (byte i = element i). |v * s| <= 127 by construction.
__device__ __forceinline__ unsigned s8x4(float4 v, float s) {
    const int a = __float2int_rn(v.x * s), b = __float2int_rn(v.y * s), c = __float2int_rn(v.z * s), d = __float2int_rn(v.w * s);
    return ((unsigned)a & 0xffu) | (((unsigned)b & 0xffu) << 8) | (((unsigned)c & 0xffu) << 16) | ((unsigned)d << 24);
}
#define FA_ROW8 144  // bytes per int8 K smem row: 128 + 16 pad (the 8 rows of an ldmatrix hit distinct banks)

// K22-A 2b: m16n8k32 with e4m3 A / B and f32 accumulation (on Ada the accumulator keeps 13 mantissa bits, so it is used
// for one 64-key tile at a time and then added to the f32 output).
__device__ __forceinline__ void mma_f8(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Four floats to e4m3 (round to nearest even, saturating at 448), byte i = element i.
__device__ __forceinline__ unsigned f8x4(float a, float b, float c, float d) {
    unsigned short lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
    return (unsigned)lo | ((unsigned)hi << 16);
}
// 4 x 4 byte transpose: byte m of result d is byte d of w_m.
__device__ __forceinline__ uint4 tr4(unsigned w0, unsigned w1, unsigned w2, unsigned w3) {
    const unsigned t0 = __byte_perm(w0, w1, 0x5140), t1 = __byte_perm(w0, w1, 0x7362);
    const unsigned t2 = __byte_perm(w2, w3, 0x5140), t3 = __byte_perm(w2, w3, 0x7362);
    return make_uint4(__byte_perm(t0, t2, 0x5410), __byte_perm(t0, t2, 0x7632), __byte_perm(t1, t3, 0x5410), __byte_perm(t1, t3, 0x7632));
}
// K22-A 2b: the tile key whose V bytes thread group r (= tid >> 4) loads i-th; it lands in key slot 8 r + i. Within each
// 16 keys, slot 4 t + 2 h + b holds key 8 h + 2 t + b: the order of the S accumulators (thread t holds keys 2 t, 2 t + 1
// of each 8), which is the order m16n8k32's A fragment wants (4 consecutive k per thread).
__device__ __forceinline__ unsigned pv8_key(unsigned r, unsigned i) {
    return 16u * (r >> 1) + 4u * (r & 1u) + 2u * (i >> 2) + 8u * ((i >> 1) & 1u) + (i & 1u);
}
// K22-A 2b: thread (r, part8) holds the V bytes of keys pv8_key(r, 0..7) at dims part8..part8 + 7 and writes them to key
// slots 8 r .. 8 r + 7 of those dims' rows of Vt8, and the keys' row scales to Vsc (by key). Rows are 64 B; segment s
// (16 B) of row d sits at s ^ (((d >> 1) ^ (d >> 4)) & 3), so the 8 rows of an ldmatrix hit distinct banks; odd parts
// write their dims in pair-swapped order (2-way store conflicts instead of 4-way).
__device__ __forceinline__ void pv8_stage(unsigned char* Vt8, float* Vsc, const uint2 (&vw)[8], const float (&vsc)[8], unsigned r, unsigned part8) {
    const uint4 l0 = tr4(vw[0].x, vw[1].x, vw[2].x, vw[3].x), l1 = tr4(vw[0].y, vw[1].y, vw[2].y, vw[3].y);
    const uint4 h0 = tr4(vw[4].x, vw[5].x, vw[6].x, vw[7].x), h1 = tr4(vw[4].y, vw[5].y, vw[6].y, vw[7].y);
    const unsigned lo[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    const unsigned hi[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    const bool odd = (part8 >> 3) & 1u;
#pragma unroll
    for (unsigned k = 0; k < 8; ++k) {
        const unsigned d = part8 + (odd ? k ^ 1u : k);
        const unsigned seg = (r >> 1) ^ (((d >> 1) ^ (d >> 4)) & 3u);
        *reinterpret_cast<uint2*>(Vt8 + d * 64u + seg * 16u + (r & 1u) * 8u) = make_uint2(odd ? lo[k ^ 1u] : lo[k], odd ? hi[k ^ 1u] : hi[k]);
    }
    if (part8 == 0u) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) Vsc[pv8_key(r, i)] = vsc[i];
    }
}

// Eight e4m3 (w, byte i = element i) times s into eight f16 at dst (16-byte aligned): a KV8 tile row part.
__device__ __forceinline__ void kv8_put8(__half* dst, uint2 w, float s) {
    const float4 a = e4m3x4(w.x), b = e4m3x4(w.y);
    *reinterpret_cast<uint4*>(dst) = make_uint4(pack_h2(a.x * s, a.y * s), pack_h2(a.z * s, a.w * s), pack_h2(b.x * s, b.y * s), pack_h2(b.z * s, b.w * s));
}

// H (K22-N3, ASTRAL_ATTN_F16ACC=1): P V of each 64-key tile accumulates in f16 (as llama.cpp's mma flash
// attention keeps VKQ in half2) and is added to the f32 output accumulator once per tile; S = Q K^T stays f32.
// QI8 (K22-A 2a, KV8 only, ASTRAL_ATTN_QK=i8): S = Q K^T in int8 with s32 accumulation. Q per (token, head) at
// amax / 127; each K tile re-quantised from the e4m3 cache per row, int8 = rn(e4m3 * 127 / 448), so the row scale
// is the KV8 scale times 448 / 127 (the KV8 row's amax encodes to 448). S = acc * q scale * K row scale.
// PV8 (K22-A 2b, on QI8, ASTRAL_ATTN_PV=f8): P V in e4m3 with f32 accumulation per tile. V's cache bytes go to smem
// dim-major (pv8_stage) without decoding; each row's P is taken against its own tile maximum, times the key's V row
// scale over the tile's largest and 448, so the largest weight of each row and tile is exact; the tile's sum is added
// to o with e^(tile max - running max) * vmax / 448.
template <bool KV8, bool H = false, bool QI8 = false, bool PV8 = false>
__device__ __forceinline__ void attn_prefill_body(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ out, const int* __restrict__ pos_p, unsigned ntok, unsigned heads, unsigned kv_heads,
    unsigned n_rel, unsigned extent, unsigned window, float scale, unsigned capacity, unsigned rows) { PDL_WAIT();
    static_assert(!QI8 || KV8, "int8 Q K^T reads the KV8 cache");
    static_assert(!PV8 || (QI8 && H), "FP8 P V is built on the 2a kernel");
    constexpr unsigned HD = 128;
    __shared__ __align__(16) __half Ks[QI8 ? 8 : FA_K * FA_ROW];
    __shared__ __align__(16) unsigned char Ks8[QI8 ? FA_K * FA_ROW8 : 16];
    __shared__ __align__(16) float Ksc[QI8 ? FA_K : 4];
    __shared__ __align__(16) __half Vs[PV8 ? 8 : FA_K * FA_ROW];
    // PV8: V's e4m3 bytes, one 64-byte row of key slots per dim (pv8_stage), and the tile's V row scales by key.
    __shared__ __align__(16) unsigned char Vt8[PV8 ? HD * FA_K : 16];
    __shared__ __align__(16) float Vsc[PV8 ? FA_K : 4];
    // K22-G (f16 kernel only; the KV8 kernel has no registers to spare): the rel_bias rows a tile's
    // logits read, fewer than FA_Q + FA_K distances, staged per tile with the K / V tile.
    __shared__ __align__(16) float Bs[KV8 ? 4 : (FA_Q + FA_K) * FA_BLD];
    const unsigned h = blockIdx.y, qt = blockIdx.x;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned kvh = h / (heads / kv_heads), width = kv_heads * HD;
    const unsigned cap = capacity;
    const unsigned pos0 = (unsigned)pos_p[0];
    // This lane's two query rows (token indices), clamped for loads; `ok` marks real rows.
    const unsigned ta = qt * FA_Q + warp * 16u + g, tb = ta + 8u;
    const bool oka = ta < ntok, okb = tb < ntok;
    const unsigned la = min(ta, ntok - 1u), lb = min(tb, ntok - 1u);
    const unsigned pa = min(pos0 + la, cap - 1u), pb = min(pos0 + lb, cap - 1u);
    // Q fragments (A operand) for the 8 k-steps of 16 dims.
    unsigned qa[8][4];
    // QI8: the int8 A fragments of the 4 k-steps of 32 dims (rows g / g + 8, dims 32 kk + 4t.. and 32 kk + 16 + 4t..).
    unsigned qi[4][4];
    float qsa = 0.0f, qsb = 0.0f;
    if constexpr (QI8) {
        const float* qra = q + ((u64)la * heads + h) * HD;
        const float* qrb = q + ((u64)lb * heads + h) * HD;
        float4 va[8], vb[8];
        float ama = 0.0f, amb = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned c = (j >> 1) * 32u + (j & 1u) * 16u + 4u * t;
            va[j] = *reinterpret_cast<const float4*>(qra + c);
            vb[j] = *reinterpret_cast<const float4*>(qrb + c);
            ama = fmaxf(ama, fmaxf(fmaxf(fabsf(va[j].x), fabsf(va[j].y)), fmaxf(fabsf(va[j].z), fabsf(va[j].w))));
            amb = fmaxf(amb, fmaxf(fmaxf(fabsf(vb[j].x), fabsf(vb[j].y)), fmaxf(fabsf(vb[j].z), fabsf(vb[j].w))));
        }
        ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, 1));
        ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, 2));
        amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, 1));
        amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, 2));
        qsa = ama / 127.0f;
        qsb = amb / 127.0f;
        const float ia = ama > 0.0f ? 127.0f / ama : 0.0f, ib = amb > 0.0f ? 127.0f / amb : 0.0f;
#pragma unroll
        for (unsigned kk = 0; kk < 4; ++kk) {
            qi[kk][0] = s8x4(va[2 * kk], ia);
            qi[kk][1] = s8x4(vb[2 * kk], ib);
            qi[kk][2] = s8x4(va[2 * kk + 1], ia);
            qi[kk][3] = s8x4(vb[2 * kk + 1], ib);
        }
    } else {
        const float* qra = q + ((u64)la * heads + h) * HD;
        const float* qrb = q + ((u64)lb * heads + h) * HD;
#pragma unroll
        for (unsigned ks = 0; ks < 8; ++ks) {
            const unsigned c = ks * 16u + 2u * t;
            qa[ks][0] = pack_h2(qra[c], qra[c + 1]);
            qa[ks][1] = pack_h2(qrb[c], qrb[c + 1]);
            qa[ks][2] = pack_h2(qra[c + 8], qra[c + 9]);
            qa[ks][3] = pack_h2(qrb[c + 8], qrb[c + 9]);
        }
    }
    float ra[16], rb[16];
    // QI8: the 16 relative-bias coefficients of the block's rows live in smem instead (the int8 Q K^T needs the
    // registers); the same values, read in the same order. Each warp reads only its own 16 rows.
    __shared__ __align__(16) float Rs[QI8 ? FA_Q * 16 : 4];
    if constexpr (QI8) {
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned i = 4u * t + j;
            Rs[(warp * 16u + g) * 16u + i] = i < n_rel ? r[((u64)la * heads + h) * n_rel + i] : 0.0f;
            Rs[(warp * 16u + g + 8u) * 16u + i] = i < n_rel ? r[((u64)lb * heads + h) * n_rel + i] : 0.0f;
        }
        __syncwarp();
    } else {
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        ra[i] = i < n_rel ? r[((u64)la * heads + h) * n_rel + i] : 0.0f;
        rb[i] = i < n_rel ? r[((u64)lb * heads + h) * n_rel + i] : 0.0f;
    }
    }
    const float ska = sink[(u64)la * heads + h], skb = sink[(u64)lb * heads + h];
    // Key range of the whole block.
    const unsigned first = min(pos0 + qt * FA_Q, cap - 1u);
    const unsigned last = min(pos0 + min(qt * FA_Q + FA_Q - 1u, ntok - 1u), cap - 1u);
    const unsigned kbeg = (window && first + 1u > window) ? first + 1u - window : 0u;
    float ma = -1e30f, mb = -1e30f, sa = 0.0f, sb = 0.0f;
    float o[16][4];
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;

    // KV8 (K22-A step 1): the next tile's e4m3 bytes and scales are loaded into registers while the
    // current tile is in the MMAs, then dequantised into Ks / Vs with kv8_put8 (the arithmetic the
    // synchronous loop used, so tiles and output are bit-identical). With 128 threads, thread tid
    // owns column part tid & 15 of rows (tid >> 4) + 8 i, i < 8 (the old loop's c = tid + 128 i).
    constexpr unsigned KV8_N = FA_K * 16u / 128u;
    static_assert(!PV8 || KV8_N == 8u, "pv8_stage transposes 8 rows per thread");
    uint2 kw[KV8_N], vw[KV8_N];
    float ksc[KV8_N], vsc[KV8_N];
    const unsigned part8 = (tid & 15u) * 8u, row0 = tid >> 4;
    auto kv8_load = [&](unsigned kb) {
        const unsigned char* kc8 = reinterpret_cast<const unsigned char*>(kc);
        const unsigned char* vc8 = reinterpret_cast<const unsigned char*>(vc);
        const float* kscl = kv8_scales(kc, rows, width);
        const float* vscl = kv8_scales(vc, rows, width);
#pragma unroll
        for (unsigned i = 0; i < KV8_N; ++i) {
            const u64 pr = kv_row(min(kb + row0 + 8u * i, last), rows);
            const u64 src = pr * width + (u64)kvh * HD + part8;
            kw[i] = *reinterpret_cast<const uint2*>(kc8 + src);
            ksc[i] = kscl[pr * kv_heads + kvh];
            // PV8: V rows in the order pv8_stage transposes them.
            const u64 pv = PV8 ? kv_row(min(kb + pv8_key(row0, i), last), rows) : pr;
            vw[i] = *reinterpret_cast<const uint2*>(vc8 + pv * width + (u64)kvh * HD + part8);
            vsc[i] = vscl[pv * kv_heads + kvh];
        }
    };
    unsigned kb = kbeg & ~(FA_K - 1u);
    if constexpr (KV8) {
        if (blockDim.x != 128u) __trap();
        if (kb <= last) kv8_load(kb);
    }
    for (; kb <= last; kb += FA_K) {
        __syncthreads();
        if constexpr (KV8) {
#pragma unroll
            for (unsigned i = 0; i < KV8_N; ++i) {
                if constexpr (QI8) {
                    constexpr float KI8 = 127.0f / 448.0f;
                    const float4 a = e4m3x4(kw[i].x), b = e4m3x4(kw[i].y);
                    *reinterpret_cast<uint2*>(Ks8 + (row0 + 8u * i) * FA_ROW8 + part8) = make_uint2(s8x4(a, KI8), s8x4(b, KI8));
                    if (part8 == 0u) Ksc[row0 + 8u * i] = ksc[i] * (448.0f / 127.0f);
                } else {
                    kv8_put8(Ks + (row0 + 8u * i) * FA_ROW + part8, kw[i], ksc[i]);
                }
                if constexpr (!PV8) kv8_put8(Vs + (row0 + 8u * i) * FA_ROW + part8, vw[i], vsc[i]);
            }
            if constexpr (PV8) pv8_stage(Vt8, Vsc, vw, vsc, row0, part8);
        } else {
            // K22-G: unless the tile takes the bulk path (no bias), stage rows dlo.. of rel_bias: every
            // distance qp - key with qp in [first, last], key in [kb, kb + FA_K) and below extent. The
            // logits read the same floats from Bs as from rel_bias before, in the same fmaf order.
            const unsigned dlo = first > kb + FA_K - 1u ? first - (kb + FA_K - 1u) : 0u;
            if (!(!window && kb + FA_K - 1u + extent <= first) && extent > 0u && dlo <= min(last - kb, extent - 1u)) {
                const unsigned nv = n_rel >> 2, nc = (min(last - kb, extent - 1u) - dlo + 1u) * nv;
                for (unsigned c = tid; c < nc; c += blockDim.x) {
                    const unsigned row = c / nv, v = c - row * nv;
                    cp_async16(Bs + row * FA_BLD + 4u * v, rel_bias + (u64)(dlo + row) * n_rel + 4u * v);
                }
            }
            for (unsigned c = tid; c < FA_K * 16u; c += blockDim.x) {
                const unsigned row = c >> 4, part = c & 15u;
                const unsigned kp = min(kb + row, last);
                const u64 src = kv_row(kp, rows) * width + (u64)kvh * HD + part * 8u;
                cp_async16(Ks + row * FA_ROW + part * 8u, kc + src);
                cp_async16(Vs + row * FA_ROW + part * 8u, vc + src);
            }
            cp_async_commit();
            cp_async_wait<0>();
        }
        __syncthreads();
        if constexpr (KV8) {
            if (kb + FA_K <= last) kv8_load(kb + FA_K);
        }
        // S = Q K^T for this warp's 16 queries x 64 keys. K22-A step 1b: one ldmatrix.x2 per k-step gives
        // the B fragments (lanes 0..7 address the rows of the low 8 dims, lanes 8..15 the high 8); they are
        // the halves the two 32-bit loads read, and the MMAs keep their order. (An x4 over two k-steps
        // spills in the KV8 kernel, which holds the next tile's prefetch in registers.)
        float s[8][4];
        if constexpr (QI8) {
            // K22-A 2a: one ldmatrix.x4 gives the B fragments of two k-steps (matrices 0 / 1: bytes 0..15 / 16..31 of
            // k-step 2 kp, 2 / 3 of k-step 2 kp + 1; thread (g, t) gets key g's bytes 4t..4t + 3 of each).
            const unsigned kfrag8 = (unsigned)__cvta_generic_to_shared(Ks8 + (lane & 7u) * FA_ROW8 + (lane >> 3) * 16u);
#pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                int si[4] = {0, 0, 0, 0};
#pragma unroll
                for (unsigned kp = 0; kp < 2; ++kp) {
                    unsigned b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(kfrag8 + nt * 8u * FA_ROW8 + kp * 64u));
                    mma_s8(si, qi[2 * kp], b0, b1);
                    mma_s8(si, qi[2 * kp + 1], b2, b3);
                }
                const float2 kq = *reinterpret_cast<const float2*>(Ksc + nt * 8u + 2u * t);
                s[nt][0] = (float)si[0] * qsa * kq.x;
                s[nt][1] = (float)si[1] * qsa * kq.y;
                s[nt][2] = (float)si[2] * qsb * kq.x;
                s[nt][3] = (float)si[3] * qsb * kq.y;
            }
        } else {
        const unsigned kfrag = (unsigned)__cvta_generic_to_shared(Ks + (lane & 7u) * FA_ROW + ((lane >> 3) & 1u) * 8u);
#pragma unroll
        for (unsigned nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
            for (unsigned ks = 0; ks < 8; ++ks) {
                unsigned b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(kfrag + (nt * 8u * FA_ROW + ks * 16u) * 2u));
                mma_f16(s[nt], qa[ks], b0, b1);
            }
        }
        }
        // Logits with bias, sink and masks; tile row maxima. K22-A step 1b: a tile whose keys every real
        // row sees (no window) at distances past the bias extent takes the same arithmetic without the
        // per-key tests (bias stays 0.0f there, as in the general path).
        float tma = -INFINITY, tmb = -INFINITY;
        if (!window && kb + FA_K - 1u + extent <= first) {
#pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    const bool rowb = i >= 2;
                    const float l = (rowb ? okb : oka) ? fmaf(scale, s[nt][i], 0.0f) - (rowb ? skb : ska) : -INFINITY;
                    s[nt][i] = l;
                    if (rowb) tmb = fmaxf(tmb, l); else tma = fmaxf(tma, l);
                }
            }
        } else
#pragma unroll
        for (unsigned nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const bool rowb = i >= 2;
                const unsigned key = kb + nt * 8u + 2u * t + (i & 1u);
                const unsigned qp = rowb ? pb : pa;
                const bool valid = (rowb ? okb : oka) && key <= qp && (!window || qp - key < window);
                float l = -INFINITY;
                if (valid) {
                    const unsigned dist = qp - key;
                    float bias = 0.0f;
                    if (dist < extent) {
                        const unsigned dlo = first > kb + FA_K - 1u ? first - (kb + FA_K - 1u) : 0u;
                        const float4* br = KV8 ? reinterpret_cast<const float4*>(rel_bias + (u64)dist * n_rel)
                                               : reinterpret_cast<const float4*>(Bs + (dist - dlo) * FA_BLD);   // K22-G
                        const float* rr;
                        if constexpr (QI8) rr = Rs + (warp * 16u + g + (rowb ? 8u : 0u)) * 16u;
                        else rr = rowb ? rb : ra;
#pragma unroll
                        for (unsigned v = 0; v < 4; ++v) {
                            if (v * 4u < n_rel) {
                                const float4 b4 = KV8 ? __ldg(br + v) : br[v];
                                bias = fmaf(b4.x, rr[4 * v], bias);
                                bias = fmaf(b4.y, rr[4 * v + 1], bias);
                                bias = fmaf(b4.z, rr[4 * v + 2], bias);
                                bias = fmaf(b4.w, rr[4 * v + 3], bias);
                            }
                        }
                    }
                    l = fmaf(scale, s[nt][i], bias) - (rowb ? skb : ska);
                }
                s[nt][i] = l;
                if (rowb) tmb = fmaxf(tmb, l); else tma = fmaxf(tma, l);
            }
        }
        tma = fmaxf(tma, __shfl_xor_sync(0xffffffffu, tma, 1));
        tma = fmaxf(tma, __shfl_xor_sync(0xffffffffu, tma, 2));
        tmb = fmaxf(tmb, __shfl_xor_sync(0xffffffffu, tmb, 1));
        tmb = fmaxf(tmb, __shfl_xor_sync(0xffffffffu, tmb, 2));
        const float na = fmaxf(ma, tma), nb = fmaxf(mb, tmb);
        const float ca = expf(ma - na), cb = expf(mb - nb);
        ma = na;
        mb = nb;
        if constexpr (PV8) {
            float vm = fmaxf(Vsc[lane], Vsc[lane + 32u]);
#pragma unroll
            for (unsigned x = 16; x > 0; x >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, x));
            const float wi = vm > 0.0f ? 448.0f / vm : 0.0f;
            const float za = tma == -INFINITY ? na : tma, zb = tmb == -INFINITY ? nb : tmb;
            float psa = 0.0f, psb = 0.0f;
#pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                s[nt][0] = expf(s[nt][0] - za); s[nt][1] = expf(s[nt][1] - za);
                s[nt][2] = expf(s[nt][2] - zb); s[nt][3] = expf(s[nt][3] - zb);
                psa += s[nt][0] + s[nt][1];
                psb += s[nt][2] + s[nt][3];
            }
            psa += __shfl_xor_sync(0xffffffffu, psa, 1);
            psa += __shfl_xor_sync(0xffffffffu, psa, 2);
            psb += __shfl_xor_sync(0xffffffffu, psb, 1);
            psb += __shfl_xor_sync(0xffffffffu, psb, 2);
            const float ea = expf(za - na), eb = expf(zb - nb);
            sa = sa * ca + psa * ea;
            sb = sb * cb + psb * eb;
#pragma unroll
            for (unsigned dn = 0; dn < 16; ++dn) { o[dn][0] *= ca; o[dn][1] *= ca; o[dn][2] *= cb; o[dn][3] *= cb; }
            // A fragments of the two 32-key k-steps: thread (g, t) holds rows g / g + 8 at keys 32 j + 16 hh + {2 t,
            // 2 t + 1, 8 + 2 t, 9 + 2 t} (slots 32 j + 16 hh + 4 t .. + 3).
            unsigned p8[2][4];
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
#pragma unroll
                for (unsigned hh = 0; hh < 2; ++hh) {
                    const unsigned n0 = 4u * j + 2u * hh, n1 = n0 + 1u;
                    const float2 w0 = *reinterpret_cast<const float2*>(Vsc + n0 * 8u + 2u * t);
                    const float2 w1 = *reinterpret_cast<const float2*>(Vsc + n1 * 8u + 2u * t);
                    const float u0 = w0.x * wi, u1 = w0.y * wi, u2 = w1.x * wi, u3 = w1.y * wi;
                    p8[j][2u * hh] = f8x4(s[n0][0] * u0, s[n0][1] * u1, s[n1][0] * u2, s[n1][1] * u3);
                    p8[j][2u * hh + 1u] = f8x4(s[n0][2] * u0, s[n0][3] * u1, s[n1][2] * u2, s[n1][3] * u3);
                }
            }
            // B fragments: one ldmatrix.x4 per 8 dims gives the 4 key segments (matrices 0 / 1: k-step 0, 2 / 3: k-step 1).
            const float fa = ea * vm * (1.0f / 448.0f), fb = eb * vm * (1.0f / 448.0f);
            const unsigned vrow = lane & 7u, vx = (lane >> 3) ^ ((vrow >> 1) & 3u);
            const unsigned vbase = (unsigned)__cvta_generic_to_shared(Vt8 + vrow * 64u);
#pragma unroll
            for (unsigned dn = 0; dn < 16; ++dn) {
                unsigned b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(vbase + dn * 512u + 16u * (vx ^ ((dn >> 1) & 3u))));
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_f8(acc, p8[0], b0, b1);
                mma_f8(acc, p8[1], b2, b3);
                o[dn][0] = fmaf(fa, acc[0], o[dn][0]);
                o[dn][1] = fmaf(fa, acc[1], o[dn][1]);
                o[dn][2] = fmaf(fb, acc[2], o[dn][2]);
                o[dn][3] = fmaf(fb, acc[3], o[dn][3]);
            }
            continue;
        }
        float psa = 0.0f, psb = 0.0f;
#pragma unroll
        for (unsigned nt = 0; nt < 8; ++nt) {
            s[nt][0] = expf(s[nt][0] - na); s[nt][1] = expf(s[nt][1] - na);
            s[nt][2] = expf(s[nt][2] - nb); s[nt][3] = expf(s[nt][3] - nb);
            psa += s[nt][0] + s[nt][1];
            psb += s[nt][2] + s[nt][3];
        }
        psa += __shfl_xor_sync(0xffffffffu, psa, 1);
        psa += __shfl_xor_sync(0xffffffffu, psa, 2);
        psb += __shfl_xor_sync(0xffffffffu, psb, 1);
        psb += __shfl_xor_sync(0xffffffffu, psb, 2);
        sa = sa * ca + psa;
        sb = sb * cb + psb;
#pragma unroll
        for (unsigned dn = 0; dn < 16; ++dn) { o[dn][0] *= ca; o[dn][1] *= ca; o[dn][2] *= cb; o[dn][3] *= cb; }
        // O += P V: P (16 x 64) as A fragments straight from the S accumulators.
        if constexpr (H) {
            // K22-N3: per pair of output column blocks, the 4 k-steps of the tile into f16 accumulators, then one
            // f32 add per element (the f16 sums hold at most 64 products of p <= 1 and a normalised V).
            unsigned pa_[4][4];
#pragma unroll
            for (unsigned kk = 0; kk < 4; ++kk) {
                pa_[kk][0] = pack_h2(s[2 * kk][0], s[2 * kk][1]);
                pa_[kk][1] = pack_h2(s[2 * kk][2], s[2 * kk][3]);
                pa_[kk][2] = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
                pa_[kk][3] = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            }
#pragma unroll
            for (unsigned dn = 0; dn < 16; dn += 2) {
                unsigned h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
#pragma unroll
                for (unsigned kk = 0; kk < 4; ++kk) {
                    unsigned b0, b1, b2, b3;
                    const __half* vp = Vs + (kk * 16u + (lane & 15u)) * FA_ROW + (dn + (lane >> 4)) * 8u;
                    const unsigned sp = (unsigned)__cvta_generic_to_shared(vp);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(sp));
                    mma_f16h(h0, pa_[kk], b0, b1);
                    mma_f16h(h1, pa_[kk], b2, b3);
                }
                h_flush(o[dn], h0);
                h_flush(o[dn + 1u], h1);
            }
        } else
#pragma unroll
        for (unsigned kk = 0; kk < 4; ++kk) {
            const unsigned pa_[4] = {pack_h2(s[2 * kk][0], s[2 * kk][1]), pack_h2(s[2 * kk][2], s[2 * kk][3]),
                                     pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
            // K22-A step 1b: ldmatrix.x4.trans loads the fragments of two output column blocks (lanes 16..31
            // address column block dn + 1); same values and MMA order as two x2 loads.
#pragma unroll
            for (unsigned dn = 0; dn < 16; dn += 2) {
                unsigned b0, b1, b2, b3;
                const __half* vp = Vs + (kk * 16u + (lane & 15u)) * FA_ROW + (dn + (lane >> 4)) * 8u;
                const unsigned sp = (unsigned)__cvta_generic_to_shared(vp);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(sp));
                mma_f16(o[dn], pa_, b0, b1);
                mma_f16(o[dn + 1u], pa_, b2, b3);
            }
        }
    }
    // Normalise with the zero sink logit: out = o / (sum + exp(0 - m)).
    const float ia = 1.0f / (sa + expf(-ma)), ib = 1.0f / (sb + expf(-mb));
#pragma unroll
    for (unsigned dn = 0; dn < 16; ++dn) {
        const unsigned c = dn * 8u + 2u * t;
        if (oka) {
            float* orow = out + ((u64)ta * heads + h) * HD;
            orow[c] = o[dn][0] * ia;
            orow[c + 1] = o[dn][1] * ia;
        }
        if (okb) {
            float* orow = out + ((u64)tb * heads + h) * HD;
            orow[c] = o[dn][2] * ib;
            orow[c + 1] = o[dn][3] * ib;
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_prefill(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ out, const int* __restrict__ pos_p, unsigned ntok, unsigned heads, unsigned kv_heads,
    unsigned n_rel, unsigned extent, unsigned window, float scale, unsigned capacity, unsigned rows) { attn_prefill_body<false>(q, r, sink, kc, vc, rel_bias, out, pos_p, ntok, heads, kv_heads, n_rel, extent, window, scale, capacity, rows); }
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_prefill_kv8(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ out, const int* __restrict__ pos_p, unsigned ntok, unsigned heads, unsigned kv_heads,
    unsigned n_rel, unsigned extent, unsigned window, float scale, unsigned capacity, unsigned rows) { attn_prefill_body<true>(q, r, sink, kc, vc, rel_bias, out, pos_p, ntok, heads, kv_heads, n_rel, extent, window, scale, capacity, rows); }
// K22-N3: the same two kernels with P V accumulated in f16 per tile.
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_prefill_h(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ out, const int* __restrict__ pos_p, unsigned ntok, unsigned heads, unsigned kv_heads,
    unsigned n_rel, unsigned extent, unsigned window, float scale, unsigned capacity, unsigned rows) { attn_prefill_body<false, true>(q, r, sink, kc, vc, rel_bias, out, pos_p, ntok, heads, kv_heads, n_rel, extent, window, scale, capacity, rows); }
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_prefill_kv8_h(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ out, const int* __restrict__ pos_p, unsigned ntok, unsigned heads, unsigned kv_heads,
    unsigned n_rel, unsigned extent, unsigned window, float scale, unsigned capacity, unsigned rows) { attn_prefill_body<true, true>(q, r, sink, kc, vc, rel_bias, out, pos_p, ntok, heads, kv_heads, n_rel, extent, window, scale, capacity, rows); }
// K22-A 2a (ASTRAL_ATTN_QK=i8): the KV8 kernel with f16-accumulated P V (K22-N3L) and int8 Q K^T.
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_prefill_kv8_hi8(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ out, const int* __restrict__ pos_p, unsigned ntok, unsigned heads, unsigned kv_heads,
    unsigned n_rel, unsigned extent, unsigned window, float scale, unsigned capacity, unsigned rows) { attn_prefill_body<true, true, true>(q, r, sink, kc, vc, rel_bias, out, pos_p, ntok, heads, kv_heads, n_rel, extent, window, scale, capacity, rows); }
// K22-A 2b (ASTRAL_ATTN_PV=f8): the 2a kernel with FP8 P V.
extern "C" __global__ void __launch_bounds__(128) astral_ink_attn_prefill_kv8_hi8p(
    const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
    const __half* __restrict__ kc, const __half* __restrict__ vc, const float* __restrict__ rel_bias,
    float* __restrict__ out, const int* __restrict__ pos_p, unsigned ntok, unsigned heads, unsigned kv_heads,
    unsigned n_rel, unsigned extent, unsigned window, float scale, unsigned capacity, unsigned rows) { attn_prefill_body<true, true, true, true>(q, r, sink, kc, vc, rel_bias, out, pos_p, ntok, heads, kv_heads, n_rel, extent, window, scale, capacity, rows); }

// =============================================================================================
#define MMA_TOK_G 64u   // tokens per GEMM work item (MMA_TOK in gemv.cu)
// MoE grouping on the GPU (prefill): sorts the P = ntok * k (token, expert) picks by expert and
// writes the tensor-core GEMM work items for gate_up (activation row = token) and down
// (activation row = pair), so no host sync is needed. Items are [e, start, count <= 64];
// entries past the last real item get count 0 (the GEMM skips them), so the GEMM grid can
// be the fixed maximum `max_items`. Order within an expert follows atomics (each output row
// is computed independently, so results do not depend on it). One block of 1024 threads;
// n_expert <= 256.
// K22-B: items of up to TOK tokens: 64 for gemm_mma3 (astral_ink_moe_group), 128 for gemm_mma4
// (astral_ink_moe_group128).
template <unsigned TOK>
__device__ __forceinline__ void moe_group_body(const int* __restrict__ ids, unsigned P, unsigned k,
                                               unsigned n_expert, unsigned* __restrict__ items_gu,
                                               unsigned* __restrict__ xidx_gu, unsigned* __restrict__ yidx_gu,
                                               unsigned* __restrict__ items_dn, unsigned* __restrict__ xidx_dn,
                                               unsigned* __restrict__ yidx_dn, unsigned max_items) {
    __shared__ unsigned cnt[256], off[256], ibase[256], cur[256];
    const unsigned tid = threadIdx.x;
    for (unsigned e = tid; e < 256u; e += blockDim.x) { cnt[e] = 0u; cur[e] = 0u; }
    __syncthreads();
    for (unsigned p = tid; p < P; p += blockDim.x) atomicAdd(&cnt[min((unsigned)max(ids[p], 0), n_expert - 1u)], 1u);
    __syncthreads();
    if (tid == 0) {
        unsigned o = 0, ib = 0;
        for (unsigned e = 0; e < n_expert; ++e) {
            off[e] = o;
            ibase[e] = ib;
            o += cnt[e];
            ib += (cnt[e] + TOK - 1u) / TOK;
        }
        cur[255] = ib;   // total items (stashed; cur[e] for e < n_expert <= 255 restarts at 0)
    }
    __syncthreads();
    const unsigned total_items = cur[255];
    __syncthreads();
    if (tid == 0) cur[255] = 0u;
    __syncthreads();
    for (unsigned p = tid; p < P; p += blockDim.x) {
        const unsigned e = min((unsigned)max(ids[p], 0), n_expert - 1u);
        const unsigned slot = off[e] + atomicAdd(&cur[e], 1u);
        xidx_gu[slot] = p / k;
        yidx_gu[slot] = p;
        xidx_dn[slot] = p;
        yidx_dn[slot] = p;
    }
    for (unsigned e = tid; e < n_expert; e += blockDim.x) {
        const unsigned chunks = (cnt[e] + TOK - 1u) / TOK;
        for (unsigned c = 0; c < chunks; ++c) {
            const unsigned i = ibase[e] + c;
            if (i >= max_items) break;
            const unsigned st = off[e] + c * TOK, n = min(TOK, cnt[e] - c * TOK);
            items_gu[3 * i] = e; items_gu[3 * i + 1] = st; items_gu[3 * i + 2] = n;
            items_dn[3 * i] = e; items_dn[3 * i + 1] = st; items_dn[3 * i + 2] = n;
        }
    }
    for (unsigned i = total_items + tid; i < max_items; i += blockDim.x) {
        items_gu[3 * i] = 0u; items_gu[3 * i + 1] = 0u; items_gu[3 * i + 2] = 0u;
        items_dn[3 * i] = 0u; items_dn[3 * i + 1] = 0u; items_dn[3 * i + 2] = 0u;
    }
}
extern "C" __global__ void __launch_bounds__(1024) astral_ink_moe_group(const int* __restrict__ ids, unsigned P, unsigned k,
                                                                        unsigned n_expert, unsigned* __restrict__ items_gu,
                                                                        unsigned* __restrict__ xidx_gu, unsigned* __restrict__ yidx_gu,
                                                                        unsigned* __restrict__ items_dn, unsigned* __restrict__ xidx_dn,
                                                                        unsigned* __restrict__ yidx_dn, unsigned max_items) { PDL_WAIT(); moe_group_body<64u>(ids, P, k, n_expert, items_gu, xidx_gu, yidx_gu, items_dn, xidx_dn, yidx_dn, max_items); }
extern "C" __global__ void __launch_bounds__(1024) astral_ink_moe_group128(const int* __restrict__ ids, unsigned P, unsigned k,
                                                                        unsigned n_expert, unsigned* __restrict__ items_gu,
                                                                        unsigned* __restrict__ xidx_gu, unsigned* __restrict__ yidx_gu,
                                                                        unsigned* __restrict__ items_dn, unsigned* __restrict__ xidx_dn,
                                                                        unsigned* __restrict__ yidx_dn, unsigned max_items) { PDL_WAIT(); moe_group_body<128u>(ids, P, k, n_expert, items_gu, xidx_gu, yidx_gu, items_dn, xidx_dn, yidx_dn, max_items); }

// Small-batch (verify) MoE grouping into the dp4a grouped-GEMV work items of gemv.cu
// (struct QItem: e, n, xi[8], yi[8]): the P = ntok * k picks in ids grouped by expert, up to
// 8 per item, so each used expert's weights are read once. gate_up items read the token's
// input (p / k) and write pair row p; down items read and write pair row p. Items from the
// last used one up to max_items get n = 0. One block of 1024 threads.
#define QITEM_NB 8u
#define QITEM_WORDS (2u + 2u * QITEM_NB)
extern "C" __global__ void __launch_bounds__(1024) astral_ink_moe_group_q(const int* __restrict__ ids, unsigned P, unsigned k,
                                                                          unsigned n_expert, unsigned* __restrict__ items_gu,
                                                                          unsigned* __restrict__ items_dn, unsigned max_items) { PDL_WAIT();
    __shared__ unsigned cnt[256], ibase[256], cur[256];
    __shared__ unsigned total;
    const unsigned tid = threadIdx.x;
    for (unsigned e = tid; e < 256u; e += blockDim.x) { cnt[e] = 0u; cur[e] = 0u; }
    __syncthreads();
    for (unsigned p = tid; p < P; p += blockDim.x) atomicAdd(&cnt[min((unsigned)max(ids[p], 0), n_expert - 1u)], 1u);
    __syncthreads();
    if (tid == 0) {
        unsigned ib = 0;
        for (unsigned e = 0; e < n_expert; ++e) {
            ibase[e] = ib;
            ib += (cnt[e] + QITEM_NB - 1u) / QITEM_NB;
        }
        total = ib;
    }
    __syncthreads();
    // Item headers (and empty items past the last one).
    for (unsigned e = tid; e < n_expert; e += blockDim.x) {
        const unsigned chunks = (cnt[e] + QITEM_NB - 1u) / QITEM_NB;
        for (unsigned c = 0; c < chunks; ++c) {
            const unsigned i = ibase[e] + c;
            if (i >= max_items) break;
            const unsigned n = min(QITEM_NB, cnt[e] - c * QITEM_NB);
            items_gu[QITEM_WORDS * i] = e; items_gu[QITEM_WORDS * i + 1] = n;
            items_dn[QITEM_WORDS * i] = e; items_dn[QITEM_WORDS * i + 1] = n;
        }
    }
    for (unsigned i = total + tid; i < max_items; i += blockDim.x) {
        items_gu[QITEM_WORDS * i] = 0u; items_gu[QITEM_WORDS * i + 1] = 0u;
        items_dn[QITEM_WORDS * i] = 0u; items_dn[QITEM_WORDS * i + 1] = 0u;
    }
    // Rows: pick p goes to slot cur[e]++ of its expert.
    for (unsigned p = tid; p < P; p += blockDim.x) {
        const unsigned e = min((unsigned)max(ids[p], 0), n_expert - 1u);
        const unsigned slot = atomicAdd(&cur[e], 1u);
        const unsigned i = ibase[e] + slot / QITEM_NB, b = slot % QITEM_NB;
        if (i >= max_items) continue;
        items_gu[QITEM_WORDS * i + 2 + b] = p / k; items_gu[QITEM_WORDS * i + 2 + QITEM_NB + b] = p;
        items_dn[QITEM_WORDS * i + 2 + b] = p;     items_dn[QITEM_WORDS * i + 2 + QITEM_NB + b] = p;
    }
}
