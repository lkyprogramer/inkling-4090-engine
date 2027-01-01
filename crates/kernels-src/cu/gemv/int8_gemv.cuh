// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

// =============================================================================================
// int8-activation path (decode fast path). Activations are quantised per 32 values to int8
// with d = amax / 127 (llama.cpp's q8_1 scheme, as used by its MMVQ kernels), then Q8_0 and
// NVFP4 weights are multiplied with dp4a: 4 multiply-adds per instruction, 16-byte weight loads
// issued ahead of use. Mirrored by Gemv::{quantize, launch_q} in crates/kernels/src/ops.rs.

// One warp per 32-value block; total_blocks = slots * K / 32. Also writes the f16 copy of x when
// xh is non-null (the plane the prefill tensor-core GEMM reads) and per-16 scaled activation sums
// when xs is non-null (for Q4_K decode GEMV).
extern "C" __global__ void __launch_bounds__(256) astral_quantize_x_q8(const float* __restrict__ x, signed char* __restrict__ xq,
                                                                        float* __restrict__ xd, __half* __restrict__ xh,
                                                                        float* __restrict__ xs, unsigned K,
                                                                        unsigned x_stride, unsigned total_blocks) { PDL_WAIT();
    const unsigned b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (b >= total_blocks) return;
    const unsigned per = K >> 5, s = b / per, kb = b - s * per;
    const float v = x[(u64)s * x_stride + kb * 32u + lane];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a * (1.0f / 127.0f);
    const signed char q = (signed char)(a == 0.0f ? 0 : __float2int_rn(v / d));
    xq[(u64)s * K + kb * 32u + lane] = q;
    if (lane == 0) xd[b] = d;
    if (xh) xh[(u64)s * K + kb * 32u + lane] = __float2half_rn(v);
    if (xs) {
        int sum = (int)q;
        for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if ((lane & 15u) == 0u) xs[(u64)b * 2u + (lane >> 4)] = d * (float)sum;
    }
}

// 16-entry int8 table lookup of the 8 nibbles of q4: .x = low nibbles of bytes 0..3,
// .y = high nibbles (llama.cpp get_int_from_table_16, MIT).
__device__ __forceinline__ int2 table16(int q4, const unsigned* t) {
    unsigned tmp[2];
    const unsigned sel = 0x32103210u | (((unsigned)q4 & 0x88888888u) >> 1);
#pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned sh = 16u * i;
        const unsigned lo = __byte_perm(t[0], t[1], (unsigned)q4 >> sh);
        const unsigned hi = __byte_perm(t[2], t[3], (unsigned)q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420), (int)__byte_perm(tmp[0], tmp[1], 0x7531));
}

// E2M1 values doubled: 0 1 2 3 4 6 8 12, then negated (the NVFP4 scale carries the 0.5).
__constant__ unsigned k_e2m1x2[4] = {0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu};

// Dot product of one weight row with int8 activations, computed by a group of G lanes (the
// group's lanes are `sub` = 0..G-1). Each lane keeps up to U 16-byte weight loads in flight,
// so a whole row is fetched in one memory round for the shapes of this model. The result is
// reduced over the group (`mask` = the group's lanes).
template <int WT, unsigned G, unsigned U>
__device__ __forceinline__ float q_dot(const u8* __restrict__ wq, const u8* __restrict__ wa, const uint4* __restrict__ xv,
                                       const float* __restrict__ xds, unsigned K, unsigned sub, unsigned mask) {
    float acc = 0.0f;
    const uint4* w = reinterpret_cast<const uint4*>(wq);
    const u16* wd = reinterpret_cast<const u16*>(wa);
    if constexpr (WT == 2) {    // Q8_0: unit = 16 weights (half a block)
        const unsigned units = K >> 4;
        for (unsigned base = 0; base < units; base += G * U) {
            uint4 wv[U];
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + sub + G * i;
                if (u < units) wv[i] = __ldg(w + u);
            }
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + sub + G * i;
                if (u < units) {
                    const uint4 a = __ldg(xv + u);
                    int sum = __dp4a((int)wv[i].x, (int)a.x, 0);
                    sum = __dp4a((int)wv[i].y, (int)a.y, sum);
                    sum = __dp4a((int)wv[i].z, (int)a.z, sum);
                    sum = __dp4a((int)wv[i].w, (int)a.w, sum);
                    acc = fmaf((float)sum, __half2float(__ushort_as_half(__ldg(wd + (u >> 1)))) * __ldg(xds + (u >> 1)), acc);
                }
            }
        }
    } else {                    // NVFP4: unit = 32 weights (two 16-value sub-blocks, one x block)
        const unsigned units = K >> 5;
        for (unsigned base = 0; base < units; base += G * U) {
            uint4 wv[U];
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + sub + G * i;
                if (u < units) wv[i] = __ldg(w + u);
            }
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + sub + G * i;
                if (u < units) {
                    const uint4 x0 = __ldg(xv + 2u * u), x1 = __ldg(xv + 2u * u + 1u);
                    const int2 a0 = table16((int)wv[i].x, k_e2m1x2), a1 = table16((int)wv[i].y, k_e2m1x2);
                    const int2 b0 = table16((int)wv[i].z, k_e2m1x2), b1 = table16((int)wv[i].w, k_e2m1x2);
                    int s0 = __dp4a(a0.x, (int)x0.x, 0);
                    s0 = __dp4a(a1.x, (int)x0.y, s0);
                    s0 = __dp4a(a0.y, (int)x0.z, s0);
                    s0 = __dp4a(a1.y, (int)x0.w, s0);
                    int s1 = __dp4a(b0.x, (int)x1.x, 0);
                    s1 = __dp4a(b1.x, (int)x1.y, s1);
                    s1 = __dp4a(b0.y, (int)x1.z, s1);
                    s1 = __dp4a(b1.y, (int)x1.w, s1);
                    // Two canonical UE4M3 scales as one half2: bits x << 7 give value * 2^-8, and
                    // ggml's extra 0.5 makes the factor 2^-9, applied once below.
                    const unsigned sc = __ldg(wd + u);
                    const float2 d2 = __half22float2(__halves2half2(__ushort_as_half((unsigned short)((sc & 0xffu) << 7)),
                                                                    __ushort_as_half((unsigned short)((sc >> 8) << 7))));
                    acc = fmaf(fmaf((float)s0, d2.x, (float)s1 * d2.y), __ldg(xds + u), acc);
                }
            }
        }
        acc *= 128.0f;   // 2^8 * 0.5
    }
#pragma unroll
    for (unsigned o = G / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(mask, acc, o);
    return acc;
}

// Rows per warp: Q8_0 1 (32 lanes per row), NVFP4 4 (8 lanes per row). Keep in sync with
// Gemv::q_rows_per_warp in ops.rs.
template <int WT> struct QShape {
    static constexpr unsigned R = WT == 2 ? 1u : 4u;
    static constexpr unsigned G = 32u / R;
    static constexpr unsigned U = WT == 2 ? 4u : 9u;
};

template <int WT, unsigned R = QShape<WT>::R, unsigned U = QShape<WT>::U>
__device__ __forceinline__ void gemv_q(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                       const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                       u64 mat_aux, unsigned xq_shared, const int* __restrict__ ids,
                                       const float* __restrict__ mat_scale, unsigned n_mats) {
    constexpr unsigned G = 32u / R;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = (blockIdx.x * (blockDim.x >> 5) + warp) * R + lane / G;
    if (n >= N) return;   // whole groups exit together (rows are group-aligned)
    const unsigned sub = lane % G, mask = (G == 32u ? 0xffffffffu : ((1u << G) - 1u) << (lane & ~(G - 1u)));
    const unsigned s = blockIdx.y;
    const unsigned e = ids ? min((unsigned)ids[s], n_mats - 1u) : s;
    const unsigned sx = xq_shared ? 0u : s;
    const uint4* xv = reinterpret_cast<const uint4*>(xq + (u64)sx * K);
    const float* xds = xd + (u64)sx * (K >> 5);
    const u64 rq = WT == 2 ? (u64)K : (u64)(K >> 1), ra = WT == 2 ? (u64)(K >> 5) * 2u : (u64)(K >> 4);
    const float acc = q_dot<WT, G, U>(qs + e * mat_qs + n * rq, aux + e * mat_aux + n * ra, xv, xds, K, sub, mask);
    if (sub == 0) y[(u64)s * N + n] = mat_scale ? acc * mat_scale[e] : acc;
}

#define GEMV_Q_ENTRY(NAME, WT)                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                        \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,                 \
        const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,      \
        unsigned xq_shared, const int* __restrict__ ids, const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();   \
        gemv_q<WT>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, xq_shared, ids, mat_scale, n_mats);                  \
    }
GEMV_Q_ENTRY(astral_gemv_q8_0_dp4a, 2)
GEMV_Q_ENTRY(astral_gemv_nvfp4_dp4a, 3)

// NVFP4 with a whole warp per row, for long rows (K >= 8192: e.g. a 17408-wide MLP down
// projection, where 4 rows per warp leave too few blocks and too many dependent rounds).
extern "C" __global__ void __launch_bounds__(256) astral_gemv_nvfp4_dp4a_r1(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, unsigned xq_shared, const int* __restrict__ ids,
    const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();
    gemv_q<3, 1, 9>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, xq_shared, ids, mat_scale, n_mats);
}

// =============================================================================================
// Block-per-row variants of the F32 / BF16 GEMV for short, wide matrices (router 128 x 2304,
// loop-controller down 64 x 4608, sinks 24 x 2304), where one warp per row leaves the GPU
// nearly idle. Same parameters as the warp-per-row entries; grid = (N, slots), 256 threads.
template <int WT>
__device__ __forceinline__ void gemv_rowblock(const u8* __restrict__ qs, const float* __restrict__ x, float* __restrict__ y,
                                              unsigned N, unsigned K, u64 mat_qs, unsigned x_stride,
                                              const int* __restrict__ ids, const float* __restrict__ mat_scale, unsigned n_mats) {
    const unsigned n = blockIdx.x, s = blockIdx.y;
    const unsigned e = ids ? min((unsigned)ids[s], n_mats - 1u) : s;
    const float4* xv = reinterpret_cast<const float4*>(x + (u64)s * x_stride);
    float acc = 0.0f;
    if constexpr (WT == 0) {
        const float4* w = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(qs + e * mat_qs) + (u64)n * K);
        for (unsigned i = threadIdx.x; i < (K >> 2); i += blockDim.x) {
            const float4 a = __ldg(w + i), b = __ldg(xv + i);
            acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc); acc = fmaf(a.z, b.z, acc); acc = fmaf(a.w, b.w, acc);
        }
    } else {
        const uint2* w = reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(qs + e * mat_qs) + (u64)n * K);
        for (unsigned i = threadIdx.x; i < (K >> 2); i += blockDim.x) {
            const uint2 a = __ldg(w + i);
            const float4 b = __ldg(xv + i);
            acc = fmaf(bf16f(a.x & 0xffffu), b.x, acc); acc = fmaf(bf16f(a.x >> 16), b.y, acc);
            acc = fmaf(bf16f(a.y & 0xffffu), b.z, acc); acc = fmaf(bf16f(a.y >> 16), b.w, acc);
        }
    }
    __shared__ float part[32];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31u) == 0) part[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        acc = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (threadIdx.x == 0) y[(u64)s * N + n] = mat_scale ? acc * mat_scale[e] : acc;
    }
}

#define GEMV_RB_ENTRY(NAME, WT)                                                                                \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                    \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y, \
        unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, unsigned x_stride, const int* __restrict__ ids,       \
        const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();                                                \
        gemv_rowblock<WT>(qs, x, y, N, K, mat_qs, x_stride, ids, mat_scale, n_mats);                           \
    }
GEMV_RB_ENTRY(astral_gemv_f32_rowblock, 0)
GEMV_RB_ENTRY(astral_gemv_bf16_rowblock, 1)

// =============================================================================================
// PW-04: shared-matrix BF16 GEMV, B slots per warp. When every slot reads the same matrix (n_mats == 1:
// the LM head and the dense trunk projections), a warp reads its weight row once and keeps one
// accumulator per slot, where the warp-per-row kernel re-reads the row for every slot. A slot's sum runs
// in exactly the order of gemv<1> (each lane's fmaf chain over i = lane, lane + 32, ..., then the xor
// tree), so its bits equal the one-slot kernel's for any B and any grouping of the slots: still
// launch-invariant. The weights load with ld.global.cg (L2 only), leaving L1 to the B activation rows
// that every warp of a block re-reads. grid = (ceil(N / 8), ceil(slots / B)); mirrored by
// Gemv::raw_shared in crates/kernels/src/ops.rs.
template <unsigned B>
__device__ __forceinline__ void gemv_bf16_shared(const u8* __restrict__ qs, const float* __restrict__ x, float* __restrict__ y,
                                                 unsigned N, unsigned K, unsigned x_stride, unsigned slots,
                                                 const float* __restrict__ mat_scale) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= N) return;
    const unsigned s0 = blockIdx.y * B;
    const unsigned nb = min(B, slots - s0);
    const uint2* w = reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(qs) + (u64)n * K);
    const float* xs = x + (u64)s0 * x_stride;
    float acc[B];
#pragma unroll
    for (unsigned b = 0; b < B; ++b) acc[b] = 0.0f;
    for (unsigned i = lane; i < (K >> 2); i += 32u) {
        const uint2 a = __ldcg(w + i);
        const float w0 = bf16f(a.x & 0xffffu), w1 = bf16f(a.x >> 16), w2 = bf16f(a.y & 0xffffu), w3 = bf16f(a.y >> 16);
#pragma unroll
        for (unsigned b = 0; b < B; ++b) {
            if (b < nb) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(xs + (u64)b * x_stride) + i);
                acc[b] = fmaf(w0, v.x, acc[b]); acc[b] = fmaf(w1, v.y, acc[b]);
                acc[b] = fmaf(w2, v.z, acc[b]); acc[b] = fmaf(w3, v.w, acc[b]);
            }
        }
    }
#pragma unroll
    for (unsigned b = 0; b < B; ++b) {
        float v = acc[b];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0 && b < nb) y[(u64)(s0 + b) * N + n] = mat_scale ? v * mat_scale[0] : v;
    }
}

#define GEMV_SHARED_ENTRY(NAME, B)                                                                             \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                    \
        const u8* __restrict__ qs, const float* __restrict__ x, float* __restrict__ y, unsigned N, unsigned K,  \
        unsigned x_stride, unsigned slots, const float* __restrict__ mat_scale) { PDL_WAIT();                  \
        gemv_bf16_shared<B>(qs, x, y, N, K, x_stride, slots, mat_scale);                                       \
    }
GEMV_SHARED_ENTRY(astral_gemv_bf16_x2, 2)
GEMV_SHARED_ENTRY(astral_gemv_bf16_x4, 4)
GEMV_SHARED_ENTRY(astral_gemv_bf16_x8, 8)

// Q4-17a2: the shared-matrix kernel for Q8_0 with f32 activations (Q4-17a's dense trunk), as gemv_bf16_shared: a warp
// reads a lane's 8 int8 weights and the block's f16 scale once and keeps one accumulator per slot. Each slot's sum
// runs in exactly gemv<2>'s order (the 8-term fmaf chain p, acc = fmaf(d, p, acc) over i = lane, lane + 32, ...,
// then the xor tree), so its bits equal the one-slot kernel's for any B and any grouping of the slots.
// grid = (ceil(N / 8), ceil(slots / B)); mirrored by Gemv::raw_shared in crates/kernels/src/ops.rs.
template <unsigned B, bool Q6 = false>
__device__ __forceinline__ void gemv_q8_0_shared(const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x,
                                                 float* __restrict__ y, unsigned N, unsigned K, unsigned x_stride, unsigned slots,
                                                 const float* __restrict__ mat_scale) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= N) return;
    const unsigned s0 = blockIdx.y * B;
    const unsigned nb = min(B, slots - s0);
    const u8* wq = qs + (u64)n * (Q6 ? 3u * (K >> 2) : K);
    const u16* wd = reinterpret_cast<const u16*>(aux) + (u64)n * (K >> 5);
    const float* xs = x + (u64)s0 * x_stride;
    float acc[B];
#pragma unroll
    for (unsigned b = 0; b < B; ++b) acc[b] = 0.0f;
    for (unsigned i = lane; i < (K >> 3); i += 32u) {
        uint2 q;
        if constexpr (Q6) q = q6_load8<true>(wq, K, i);
        else q = __ldcg(reinterpret_cast<const uint2*>(wq) + i);
        const float d = __half2float(__ushort_as_half(__ldcg(wd + (i >> 2))));
        const float w0 = (float)(signed char)(q.x), w1 = (float)(signed char)(q.x >> 8), w2 = (float)(signed char)(q.x >> 16),
                    w3 = (float)(signed char)(q.x >> 24), w4 = (float)(signed char)(q.y), w5 = (float)(signed char)(q.y >> 8),
                    w6 = (float)(signed char)(q.y >> 16), w7 = (float)(signed char)(q.y >> 24);
#pragma unroll
        for (unsigned b = 0; b < B; ++b) {
            if (b < nb) {
                const float4* xv = reinterpret_cast<const float4*>(xs + (u64)b * x_stride);
                const float4 b0 = __ldg(xv + 2 * i), b1 = __ldg(xv + 2 * i + 1);
                float p = 0.0f;
                p = fmaf(w0, b0.x, p); p = fmaf(w1, b0.y, p); p = fmaf(w2, b0.z, p); p = fmaf(w3, b0.w, p);
                p = fmaf(w4, b1.x, p); p = fmaf(w5, b1.y, p); p = fmaf(w6, b1.z, p); p = fmaf(w7, b1.w, p);
                acc[b] = fmaf(d, p, acc[b]);
            }
        }
    }
#pragma unroll
    for (unsigned b = 0; b < B; ++b) {
        float v = acc[b];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0 && b < nb) y[(u64)(s0 + b) * N + n] = mat_scale ? v * mat_scale[0] : v;
    }
}

#define GEMV_Q8_SHARED_ENTRY(NAME, B)                                                                          \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                    \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y, \
        unsigned N, unsigned K, unsigned x_stride, unsigned slots, const float* __restrict__ mat_scale) { PDL_WAIT(); \
        gemv_q8_0_shared<B>(qs, aux, x, y, N, K, x_stride, slots, mat_scale);                                  \
    }
GEMV_Q8_SHARED_ENTRY(astral_gemv_q8_0_x2, 2)
GEMV_Q8_SHARED_ENTRY(astral_gemv_q8_0_x4, 4)
GEMV_Q8_SHARED_ENTRY(astral_gemv_q8_0_x8, 8)
// L4 (v3.0.435): the same for six-bit dense rows (q6_load8), the same sums.
#define GEMV_Q6_SHARED_ENTRY(NAME, B)                                                                          \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                    \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y, \
        unsigned N, unsigned K, unsigned x_stride, unsigned slots, const float* __restrict__ mat_scale) { PDL_WAIT(); \
        gemv_q8_0_shared<B, true>(qs, aux, x, y, N, K, x_stride, slots, mat_scale);                            \
    }
GEMV_Q6_SHARED_ENTRY(astral_gemv_q6_x2, 2)
GEMV_Q6_SHARED_ENTRY(astral_gemv_q6_x4, 4)
GEMV_Q6_SHARED_ENTRY(astral_gemv_q6_x8, 8)

// L1 (v3.0.427, ASTRAL_Q4_HEAD=nvfp4, B class): the NVFP4 LM head on tensor cores for launches of 1 to 8 tokens (Gemv loops
// over groups of 8). The weights in mma.m16n8k16 A-fragment order (astral_quant::nvfp4_head_tiles): per 16-row tile and 64-value
// group, lane (g = lane / 4, t4 = lane % 4) reads one uint4 holding, per block of the group, bytes 2 t4 and 2 t4 + 1 of row g and
// of row g + 8 (an NVFP4 byte j holds values j and j + 8: the fragment's k = 2 t4, 2 t4 + 1, 2 t4 + 8, 2 t4 + 9), and per row one
// u32 of the group's four UE4M3 block scales. E2M1 codes (doubled: 0 1 2 3 4 6 8 12, exact in f16) become f16 pairs through one
// prmt on a byte table; the activations go in as an f16 hi + lo pair (two mma, about 22 bits); per block c = W x in the tensor
// core (f32), acc = fmaf(d, c, acc) in block order, times mat_scale at the end. Token j is mma column j, so its bits do not depend
// on the other tokens of the launch (a verify row equals the decode row). A warp takes 4 tiles (64 rows); grid = ceil(N / 16 / 32).
// l1_head_nv_bench: 295 us at 248320 x 2048 for 1 to 8 tokens (970 GB/s) against 574 to 613 us for the Q8_0 head.
__device__ __forceinline__ void hq_mma(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// f16 pair of the low (HI false) or high nibbles of the two bytes of w (the low half from byte 0), doubled E2M1 values.
template <bool HI>
__device__ __forceinline__ unsigned hq_e2m1x2(unsigned w) {
    const unsigned L0 = 0x42403C00u, L1 = 0x4A484644u;   // high bytes of f16 0, 1, 2, 3 | 4, 6, 8, 12
    unsigned d;
    if (HI) {
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(L0), "r"(L1), "r"(w & 0x7070u));
        return d | ((w & 0x80u) << 8) | ((w & 0x8000u) << 16);
    }
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(L0), "r"(L1), "r"((w & 0x707u) << 4));
    return d | ((w & 0x8u) << 12) | ((w & 0x800u) << 20);
}
__device__ __forceinline__ void hq_split(float a, float b, unsigned& hi, unsigned& lo) {
    const __half ha = __float2half_rn(a), hb = __float2half_rn(b);
    const __half la = __float2half_rn(a - __half2float(ha)), lb = __float2half_rn(b - __half2float(hb));
    hi = (unsigned)__half_as_ushort(ha) | ((unsigned)__half_as_ushort(hb) << 16);
    lo = (unsigned)__half_as_ushort(la) | ((unsigned)__half_as_ushort(lb) << 16);
}
template <unsigned MT>
__device__ __forceinline__ void gemv_nvfp4_tc(const uint4* __restrict__ tq, const unsigned* __restrict__ ts, const float* __restrict__ x,
                                              float* __restrict__ y, unsigned N, unsigned K, unsigned x_stride, unsigned slots,
                                              const float* __restrict__ mat_scale) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned mtn = (N + 15u) >> 4, mt0 = (blockIdx.x * (blockDim.x >> 5) + warp) * MT;
    if (mt0 >= mtn) return;
    const unsigned kgn = K >> 6;
    const bool live = g < slots;
    const float* xg = x + (u64)min(g, slots - 1u) * x_stride + 2u * t4;
    float acc[MT][4];
#pragma unroll
    for (unsigned m = 0; m < MT; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
    const uint4* tw[MT];
    const unsigned* tsc[MT];
#pragma unroll
    for (unsigned m = 0; m < MT; ++m) {
        const unsigned mt = min(mt0 + m, mtn - 1u);
        tw[m] = tq + (u64)mt * kgn * 32u + lane;
        tsc[m] = ts + (u64)mt * kgn * 16u + g;
    }
#pragma unroll 2
    for (unsigned kg = 0; kg < kgn; ++kg) {
        uint4 wv[MT];
        unsigned s0[MT], s1[MT];
#pragma unroll
        for (unsigned m = 0; m < MT; ++m) {
            wv[m] = __ldcs(tw[m] + kg * 32u);
            s0[m] = __ldcs(tsc[m] + kg * 16u);
            s1[m] = __ldcs(tsc[m] + kg * 16u + 8u);
        }
#pragma unroll
        for (unsigned blk = 0; blk < 4u; ++blk) {
            const unsigned kbase = (kg * 4u + blk) * 16u;
            float2 xa = make_float2(0.f, 0.f), xb = make_float2(0.f, 0.f);
            if (live) {
                xa = __ldg(reinterpret_cast<const float2*>(xg + kbase));
                xb = __ldg(reinterpret_cast<const float2*>(xg + kbase + 8u));
            }
            unsigned bh0, bl0, bh1, bl1;
            hq_split(xa.x, xa.y, bh0, bl0);
            hq_split(xb.x, xb.y, bh1, bl1);
#pragma unroll
            for (unsigned m = 0; m < MT; ++m) {
                const unsigned w = blk == 0u ? wv[m].x : blk == 1u ? wv[m].y : blk == 2u ? wv[m].z : wv[m].w;
                const unsigned a0 = hq_e2m1x2<false>(w & 0xffffu), a1 = hq_e2m1x2<false>(w >> 16);
                const unsigned a2 = hq_e2m1x2<true>(w & 0xffffu), a3 = hq_e2m1x2<true>(w >> 16);
                float c[4] = {0.f, 0.f, 0.f, 0.f};
                hq_mma(c, a0, a1, a2, a3, bh0, bh1);
                hq_mma(c, a0, a1, a2, a3, bl0, bl1);
                const float d0 = ue4m3_half((s0[m] >> (8u * blk)) & 0xffu), d1 = ue4m3_half((s1[m] >> (8u * blk)) & 0xffu);
                acc[m][0] = fmaf(d0, c[0], acc[m][0]);
                acc[m][1] = fmaf(d0, c[1], acc[m][1]);
                acc[m][2] = fmaf(d1, c[2], acc[m][2]);
                acc[m][3] = fmaf(d1, c[3], acc[m][3]);
            }
        }
    }
    const float ms = mat_scale ? mat_scale[0] : 1.0f;
#pragma unroll
    for (unsigned m = 0; m < MT; ++m) {
        if (mt0 + m >= mtn) break;
        const unsigned r0 = (mt0 + m) * 16u + g, r1 = r0 + 8u, c0 = 2u * t4;
#pragma unroll
        for (unsigned j = 0; j < 2u; ++j) {
            if (c0 + j >= slots) continue;
            if (r0 < N) y[(u64)(c0 + j) * N + r0] = acc[m][j] * ms;
            if (r1 < N) y[(u64)(c0 + j) * N + r1] = acc[m][2u + j] * ms;
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) astral_gemv_nvfp4_tc(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                       const float* __restrict__ x, float* __restrict__ y, unsigned N,
                                                                       unsigned K, unsigned x_stride, unsigned slots,
                                                                       const float* __restrict__ mat_scale) { PDL_WAIT();
    gemv_nvfp4_tc<4>(reinterpret_cast<const uint4*>(qs), reinterpret_cast<const unsigned*>(aux), x, y, N, K, x_stride, slots, mat_scale);
}

// L1 (v3.0.428, ASTRAL_Q4_HEAD=hybrid): a split LM head's two outputs, ya [slots][na] (its Q8_0 rows) and yb [slots][nb] (its
// NVFP4 rows), written to y [slots][vocab] at the token ids map[0 .. na + nb) (the Q8_0 rows' ids, then the NVFP4 rows').
// grid = (ceil((na + nb) / 256), slots), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_gemv_head_scatter(const float* __restrict__ ya, unsigned na, const float* __restrict__ yb,
                                                                         unsigned nb, const int* __restrict__ map, float* __restrict__ y,
                                                                         unsigned vocab) {
    PDL_WAIT();
    const unsigned s = blockIdx.y, i = blockIdx.x * 256u + threadIdx.x;
    if (i >= na + nb) return;
    const float v = i < na ? ya[(u64)s * na + i] : yb[(u64)s * nb + (i - na)];
    y[(u64)s * vocab + (unsigned)map[i]] = v;
}

// Q4-17V: gemv_q8_0_shared with R rows per warp: a lane's activation loads serve R rows, so the L1 traffic per weight
// byte drops R-fold (the x8 kernel loads 512 activation bytes per 8 weight bytes). Each row's sum keeps the same lanes,
// the same i order and the same fmaf chain, so its bits equal gemv_q8_0_shared's (and the one-slot kernel's).
// grid = (ceil(N / (8 R)), ceil(slots / B)); mirrored by Gemv::raw_shared in crates/kernels/src/ops.rs.
template <unsigned B, unsigned R, bool Q6 = false>
__device__ __forceinline__ void gemv_q8_0_shared_r(const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x,
                                                   float* __restrict__ y, unsigned N, unsigned K, unsigned x_stride, unsigned slots,
                                                   const float* __restrict__ mat_scale) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R;
    if (n0 >= N) return;
    const unsigned s0 = blockIdx.y * B;
    const unsigned nb = min(B, slots - s0);
    const float* xs = x + (u64)s0 * x_stride;
    const u8* wq[R];
    const u16* wd[R];
#pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        const unsigned n = min(n0 + r, N - 1u);  // rows past N repeat the last row; their sums are not stored
        wq[r] = qs + (u64)n * (Q6 ? 3u * (K >> 2) : K);
        wd[r] = reinterpret_cast<const u16*>(aux) + (u64)n * (K >> 5);
    }
    float acc[R][B];
#pragma unroll
    for (unsigned r = 0; r < R; ++r)
#pragma unroll
        for (unsigned b = 0; b < B; ++b) acc[r][b] = 0.0f;
    for (unsigned i = lane; i < (K >> 3); i += 32u) {
        float w[R][8], d[R];
#pragma unroll
        for (unsigned r = 0; r < R; ++r) {
            uint2 q;
            if constexpr (Q6) q = q6_load8<true>(wq[r], K, i);
            else q = __ldcg(reinterpret_cast<const uint2*>(wq[r]) + i);
            d[r] = __half2float(__ushort_as_half(__ldcg(wd[r] + (i >> 2))));
            w[r][0] = (float)(signed char)(q.x); w[r][1] = (float)(signed char)(q.x >> 8);
            w[r][2] = (float)(signed char)(q.x >> 16); w[r][3] = (float)(signed char)(q.x >> 24);
            w[r][4] = (float)(signed char)(q.y); w[r][5] = (float)(signed char)(q.y >> 8);
            w[r][6] = (float)(signed char)(q.y >> 16); w[r][7] = (float)(signed char)(q.y >> 24);
        }
#pragma unroll
        for (unsigned b = 0; b < B; ++b) {
            if (b < nb) {
                const float4* xv = reinterpret_cast<const float4*>(xs + (u64)b * x_stride);
                const float4 b0 = __ldg(xv + 2 * i), b1 = __ldg(xv + 2 * i + 1);
#pragma unroll
                for (unsigned r = 0; r < R; ++r) {
                    float p = 0.0f;
                    p = fmaf(w[r][0], b0.x, p); p = fmaf(w[r][1], b0.y, p); p = fmaf(w[r][2], b0.z, p); p = fmaf(w[r][3], b0.w, p);
                    p = fmaf(w[r][4], b1.x, p); p = fmaf(w[r][5], b1.y, p); p = fmaf(w[r][6], b1.z, p); p = fmaf(w[r][7], b1.w, p);
                    acc[r][b] = fmaf(d[r], p, acc[r][b]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned r = 0; r < R; ++r)
#pragma unroll
        for (unsigned b = 0; b < B; ++b) {
            float v = acc[r][b];
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && b < nb && n0 + r < N) y[(u64)(s0 + b) * N + n0 + r] = mat_scale ? v * mat_scale[0] : v;
        }
}

#define GEMV_Q8_SHARED_R_ENTRY(NAME, B, R)                                                                     \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                    \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y, \
        unsigned N, unsigned K, unsigned x_stride, unsigned slots, const float* __restrict__ mat_scale) { PDL_WAIT(); \
        gemv_q8_0_shared_r<B, R>(qs, aux, x, y, N, K, x_stride, slots, mat_scale);                             \
    }
GEMV_Q8_SHARED_R_ENTRY(astral_gemv_q8_0_x2r2, 2, 2)
GEMV_Q8_SHARED_R_ENTRY(astral_gemv_q8_0_x4r2, 4, 2)
GEMV_Q8_SHARED_R_ENTRY(astral_gemv_q8_0_x8r2, 8, 2)
GEMV_Q8_SHARED_R_ENTRY(astral_gemv_q8_0_x2r4, 2, 4)
GEMV_Q8_SHARED_R_ENTRY(astral_gemv_q8_0_x4r4, 4, 4)
GEMV_Q8_SHARED_R_ENTRY(astral_gemv_q8_0_x8r4, 8, 4)
// L4 (v3.0.435): the same for six-bit dense rows.
#define GEMV_Q6_SHARED_R_ENTRY(NAME, B, R)                                                                     \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                    \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y, \
        unsigned N, unsigned K, unsigned x_stride, unsigned slots, const float* __restrict__ mat_scale) { PDL_WAIT(); \
        gemv_q8_0_shared_r<B, R, true>(qs, aux, x, y, N, K, x_stride, slots, mat_scale);                       \
    }
GEMV_Q6_SHARED_R_ENTRY(astral_gemv_q6_x2r2, 2, 2)
GEMV_Q6_SHARED_R_ENTRY(astral_gemv_q6_x4r2, 4, 2)
GEMV_Q6_SHARED_R_ENTRY(astral_gemv_q6_x8r2, 8, 2)
GEMV_Q6_SHARED_R_ENTRY(astral_gemv_q6_x2r4, 2, 4)
GEMV_Q6_SHARED_R_ENTRY(astral_gemv_q6_x4r4, 4, 4)
GEMV_Q6_SHARED_R_ENTRY(astral_gemv_q6_x8r4, 8, 4)
