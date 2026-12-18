// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//
// General decode GEMV over the weight types of the Inkling 2 Mini GGUF (P1, correctness first):
//
//   y[s, n] = mat_scale[e] * sum_k W_e[n, k] * x[s, k],    e = ids ? min(ids[s], n_mats-1) : s
//
// One warp per output row; blockIdx.y selects the matrix "slot" s (an expert for MoE, or 0).
// Weight types (Astral repacked layouts, see astral_quant):
//   0 F32    row = K floats                       (router, loop controllers)
//   1 BF16   row = K bf16                         (sink and conv-tap projections)
//   2 Q8_0   qs: K bytes/row, aux: K/32 f16/row   (attention, embedding, lm head)
//   3 NVFP4  qs: K/2 bytes/row, aux: K/16 UE4M3   (experts; mat_scale = per-expert f32 scale)
// Decoding matches ggml bit for bit (dequantize_row_q8_0 / _nvfp4); astral_quant is the oracle.
// Parameter list mirrored by Gemv in crates/kernels/src/ops.rs.

#include <cuda_fp16.h>

// Programmatic dependent launch: on Hopper every kernel may be launched before its predecessor
// finishes (overlapping launch latency); griddepcontrol.wait blocks until the predecessor's
// results are visible, so it is the first thing every kernel does. A no-op otherwise.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#if defined(ASTRAL_PDL_EARLY)  // multi-wave GEMV/GEMM: waiting successors would hold SM slots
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

__device__ __forceinline__ float bf16f(unsigned b) { return __uint_as_float(b << 16); }
// L4 (ASTRAL_Q4_PF_BF16S / ASTRAL_Q4_PF_F16S): residual-stream values from f32, BF16 (u16) or f16 (__half) storage, widened exactly
// (element 0 in the low half).
__device__ __forceinline__ float4 ldx4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 ldx4(const u16* p) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}
__device__ __forceinline__ float2 ldx2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 ldx2(const u16* p) {
    const unsigned v = *reinterpret_cast<const unsigned*>(p);
    return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}
__device__ __forceinline__ float4 ldx4(const __half* p) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float2 ldx2(const __half* p) { return __half22float2(*reinterpret_cast<const __half2*>(p)); }

__device__ __forceinline__ float e2m1_doubled(unsigned q) {
    // 0 1 2 3 4 6 8 12 from a nibble table, made a float without I2F (2^23 + v as bits minus 2^23 is v exactly) and the sign
    // xored in: the same values, -0 included, as (float) of the table entry and its negation (Q4-17Q H2c step 4).
    const unsigned v = (0xc8643210u >> ((q & 7u) << 2)) & 0xfu;
    const float f = __uint_as_float(0x4b000000u | v) - 8388608.0f;
    return __uint_as_float(__float_as_uint(f) ^ ((q & 8u) << 28));
}

// ggml_ue4m3_to_fp32: unsigned E4M3 (bias 7), 0x00 and 0x7F -> 0, result halved.
__device__ __forceinline__ float ue4m3_half(unsigned x) {
    if (x == 0u || x == 0x7fu) return 0.0f;
    const unsigned e = (x >> 3) & 0xfu, m = x & 7u;
    return e == 0u ? (float)m * 0.0009765625f                      // m * 2^-9 * 0.5
                   : __uint_as_float(((e + 119u) << 23) | (m << 20)); // (1 + m/8) * 2^(e-7) * 0.5
}

// L4 (v3.0.435, ASTRAL_Q4_DENSE_Q6): a six-bit dense row of K values is K / 2 bytes of low nibbles (byte b: value 2 b in the
// low nibble, 2 b + 1 in the high one) then K / 4 bytes of high bit pairs (u16 i: value 8 i + j in bits 2 j, 2 j + 1); a value is
// the six-bit two's complement (u6 ^ 32) - 32. Its block scales are the Q8_0 plane. q6_unpack8 gives the eight values of group i
// (lo = the group's u32 of nibbles, hi = its u16 of bit pairs) as the eight int8 bytes a Q8_0 row holds there, so every kernel
// that reads them sums exactly what it sums for the same values in Q8_0.
__device__ __forceinline__ uint2 q6_unpack8(unsigned lo, unsigned hi) {
    const unsigned e = lo & 0x0f0f0f0fu, o = (lo >> 4) & 0x0f0f0f0fu;
    unsigned h0 = hi & 0xffu, h1 = (hi >> 8) & 0xffu;
    h0 = (h0 | (h0 << 12)) & 0x000f000fu;
    h0 = (h0 | (h0 << 6)) & 0x03030303u;
    h1 = (h1 | (h1 << 12)) & 0x000f000fu;
    h1 = (h1 | (h1 << 6)) & 0x03030303u;
    uint2 r;
    r.x = __vsub4((__byte_perm(e, o, 0x5140u) | (h0 << 4)) ^ 0x20202020u, 0x20202020u);
    r.y = __vsub4((__byte_perm(e, o, 0x7362u) | (h1 << 4)) ^ 0x20202020u, 0x20202020u);
    return r;
}
// Group i of the six-bit row at `row` (K values), through the read-only (__ldg) or L2-only (__ldcg) path.
template <bool CG>
__device__ __forceinline__ uint2 q6_load8(const u8* __restrict__ row, unsigned K, unsigned i) {
    const unsigned* lo = reinterpret_cast<const unsigned*>(row);
    const u16* hi = reinterpret_cast<const u16*>(row + (K >> 1));
    if constexpr (CG) return q6_unpack8(__ldcg(lo + i), __ldcg(hi + i));
    else return q6_unpack8(__ldg(lo + i), __ldg(hi + i));
}

template <int WT, bool ILP = false>
__device__ __forceinline__ void gemv(const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x,
                                     float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, unsigned x_stride,
                                     const int* __restrict__ ids, const float* __restrict__ mat_scale, unsigned n_mats) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= N) return;
    const unsigned s = blockIdx.y;
    // Device-side ids are clamped so a bad id can never read outside the weights.
    const unsigned e = ids ? min((unsigned)ids[s], n_mats - 1u) : s;
    const float* xs = x + (u64)s * x_stride;
    float acc = 0.0f;

    if constexpr (WT == 0) {  // F32, K % 4 == 0
        const float4* w = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(qs + e * mat_qs) + (u64)n * K);
        const float4* xv = reinterpret_cast<const float4*>(xs);
        for (unsigned i = lane; i < (K >> 2); i += 32u) {
            const float4 a = __ldg(w + i), b = __ldg(xv + i);
            acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc); acc = fmaf(a.z, b.z, acc); acc = fmaf(a.w, b.w, acc);
        }
    } else if constexpr (WT == 1) {  // BF16, K % 4 == 0
        const uint2* w = reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(qs + e * mat_qs) + (u64)n * K);
        const float4* xv = reinterpret_cast<const float4*>(xs);
        unsigned i = lane;
        if constexpr (ILP) {  // Q4-19c: four strides' loads issued together, summed in the same order
            for (; i + 96u < (K >> 2); i += 128u) {
                uint2 a[4];
                float4 b[4];
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) { a[j] = __ldg(w + i + 32u * j); b[j] = __ldg(xv + i + 32u * j); }
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    acc = fmaf(bf16f(a[j].x & 0xffffu), b[j].x, acc); acc = fmaf(bf16f(a[j].x >> 16), b[j].y, acc);
                    acc = fmaf(bf16f(a[j].y & 0xffffu), b[j].z, acc); acc = fmaf(bf16f(a[j].y >> 16), b[j].w, acc);
                }
            }
        }
        for (; i < (K >> 2); i += 32u) {
            const uint2 a = __ldg(w + i);
            const float4 b = __ldg(xv + i);
            acc = fmaf(bf16f(a.x & 0xffffu), b.x, acc); acc = fmaf(bf16f(a.x >> 16), b.y, acc);
            acc = fmaf(bf16f(a.y & 0xffffu), b.z, acc); acc = fmaf(bf16f(a.y >> 16), b.w, acc);
        }
    } else if constexpr (WT == 2) {  // Q8_0, K % 32 == 0: each lane takes 8 values (a quarter block)
        const u8* wq = qs + e * mat_qs + (u64)n * K;
        const u16* wd = reinterpret_cast<const u16*>(aux + e * mat_aux) + (u64)n * (K >> 5);
        unsigned i = lane;
        if constexpr (ILP) {  // Q4-19c: four strides' loads issued together, summed in the same order
            for (; i + 96u < (K >> 3); i += 128u) {
                uint2 q[4];
                float d[4];
                float4 b0[4], b1[4];
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    const unsigned ii = i + 32u * j;
                    q[j] = __ldg(reinterpret_cast<const uint2*>(wq) + ii);
                    d[j] = __half2float(__ushort_as_half(__ldg(wd + (ii >> 2))));
                    b0[j] = __ldg(reinterpret_cast<const float4*>(xs) + 2 * ii);
                    b1[j] = __ldg(reinterpret_cast<const float4*>(xs) + 2 * ii + 1);
                }
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    float p = 0.0f;
                    p = fmaf((float)(signed char)(q[j].x), b0[j].x, p);       p = fmaf((float)(signed char)(q[j].x >> 8), b0[j].y, p);
                    p = fmaf((float)(signed char)(q[j].x >> 16), b0[j].z, p); p = fmaf((float)(signed char)(q[j].x >> 24), b0[j].w, p);
                    p = fmaf((float)(signed char)(q[j].y), b1[j].x, p);       p = fmaf((float)(signed char)(q[j].y >> 8), b1[j].y, p);
                    p = fmaf((float)(signed char)(q[j].y >> 16), b1[j].z, p); p = fmaf((float)(signed char)(q[j].y >> 24), b1[j].w, p);
                    acc = fmaf(d[j], p, acc);
                }
            }
        }
        for (; i < (K >> 3); i += 32u) {
            const uint2 q = __ldg(reinterpret_cast<const uint2*>(wq) + i);
            const float d = __half2float(__ushort_as_half(__ldg(wd + (i >> 2))));
            const float4 b0 = __ldg(reinterpret_cast<const float4*>(xs) + 2 * i);
            const float4 b1 = __ldg(reinterpret_cast<const float4*>(xs) + 2 * i + 1);
            float p = 0.0f;
            p = fmaf((float)(signed char)(q.x), b0.x, p);       p = fmaf((float)(signed char)(q.x >> 8), b0.y, p);
            p = fmaf((float)(signed char)(q.x >> 16), b0.z, p); p = fmaf((float)(signed char)(q.x >> 24), b0.w, p);
            p = fmaf((float)(signed char)(q.y), b1.x, p);       p = fmaf((float)(signed char)(q.y >> 8), b1.y, p);
            p = fmaf((float)(signed char)(q.y >> 16), b1.z, p); p = fmaf((float)(signed char)(q.y >> 24), b1.w, p);
            acc = fmaf(d, p, acc);
        }
    } else if constexpr (WT == 4) {  // L4: six-bit dense (n_mats 1, K % 32 == 0), summed exactly as the Q8_0 branch above
        const u8* wq = qs + (u64)n * (3u * (K >> 2));
        const u16* wd = reinterpret_cast<const u16*>(aux) + (u64)n * (K >> 5);
        for (unsigned i = lane; i < (K >> 3); i += 32u) {
            const uint2 q = q6_load8<false>(wq, K, i);
            const float d = __half2float(__ushort_as_half(__ldg(wd + (i >> 2))));
            const float4 b0 = __ldg(reinterpret_cast<const float4*>(xs) + 2 * i);
            const float4 b1 = __ldg(reinterpret_cast<const float4*>(xs) + 2 * i + 1);
            float p = 0.0f;
            p = fmaf((float)(signed char)(q.x), b0.x, p);       p = fmaf((float)(signed char)(q.x >> 8), b0.y, p);
            p = fmaf((float)(signed char)(q.x >> 16), b0.z, p); p = fmaf((float)(signed char)(q.x >> 24), b0.w, p);
            p = fmaf((float)(signed char)(q.y), b1.x, p);       p = fmaf((float)(signed char)(q.y >> 8), b1.y, p);
            p = fmaf((float)(signed char)(q.y >> 16), b1.z, p); p = fmaf((float)(signed char)(q.y >> 24), b1.w, p);
            acc = fmaf(d, p, acc);
        }
    } else {  // NVFP4, K % 64 == 0: each lane takes one 16-element sub-block (8 bytes + 1 scale)
        const u8* wq = qs + e * mat_qs + (u64)n * (K >> 1);
        const u8* wd = aux + e * mat_aux + (u64)n * (K >> 4);
        for (unsigned sb = lane; sb < (K >> 4); sb += 32u) {
            const uint2 q = __ldg(reinterpret_cast<const uint2*>(wq) + sb);
            const float d = ue4m3_half(__ldg(wd + sb));
            const float* xb = xs + (u64)sb * 16u;
            const float4 lo0 = __ldg(reinterpret_cast<const float4*>(xb));
            const float4 lo1 = __ldg(reinterpret_cast<const float4*>(xb) + 1);
            const float4 hi0 = __ldg(reinterpret_cast<const float4*>(xb) + 2);
            const float4 hi1 = __ldg(reinterpret_cast<const float4*>(xb) + 3);
            const float lo[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
            const float hi[8] = {hi0.x, hi0.y, hi0.z, hi0.w, hi1.x, hi1.y, hi1.z, hi1.w};
            const unsigned w2[2] = {q.x, q.y};
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned byte = (w2[j >> 2] >> ((j & 3) * 8)) & 0xffu;
                p = fmaf(e2m1_doubled(byte & 0xfu), lo[j], p);   // element j
                p = fmaf(e2m1_doubled(byte >> 4), hi[j], p);     // element j + 8
            }
            acc = fmaf(d, p, acc);
        }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[(u64)s * N + n] = mat_scale ? acc * mat_scale[e] : acc;
}

#define GEMV_ENTRY(NAME, WT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                    \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y, \
        unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, unsigned x_stride, const int* __restrict__ ids,       \
        const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();                                                \
        gemv<WT>(qs, aux, x, y, N, K, mat_qs, mat_aux, x_stride, ids, mat_scale, n_mats);                      \
    }
GEMV_ENTRY(astral_gemv_f32, 0)
GEMV_ENTRY(astral_gemv_bf16, 1)
GEMV_ENTRY(astral_gemv_q8_0, 2)
GEMV_ENTRY(astral_gemv_nvfp4, 3)
GEMV_ENTRY(astral_gemv_q6, 4)
// L4 (v3.0.435): a six-bit dense matrix (N rows of K) unpacked to the Q8_0 values plane [N][K] (for the prefill GEMMs, which then
// read it with the matrix's own scales). One thread per group of 8 values; grid = ceil(N K / 8 / 256).
extern "C" __global__ void __launch_bounds__(256) astral_q6_to_q8(const u8* __restrict__ qs6, u8* __restrict__ qs8, unsigned N, unsigned K) {
    PDL_WAIT();
    const unsigned gpr = K >> 3;
    const u64 g = (u64)blockIdx.x * 256u + threadIdx.x;
    if (g >= (u64)N * gpr) return;
    const u64 n = g / gpr;
    const unsigned i = (unsigned)(g - n * gpr);
    reinterpret_cast<uint2*>(qs8 + n * K)[i] = q6_load8<true>(qs6 + n * (3u * (K >> 2)), K, i);
}
// Q4-21 (ASTRAL_Q4_GEMV_ST=1): the BF16 GEMV with every block's rows (2 per block, 4 warps) copied whole into shared memory by
// cp.async before any product, so a row's loads are all in flight at once instead of one 256-byte stride per loop step (ncu9: the
// decode HC dz GEMV at 39% DRAM, occupancy 16%, latency bound). Warp w < 2 then sums row w exactly as gemv<1> (lane strides of 4
// values, the same fma order and the same shuffle tree): the same bits. Dynamic shared memory 2 K x 2 bytes; K % 8 == 0.
extern "C" __global__ void __launch_bounds__(128) astral_gemv_bf16_st(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                      const float* __restrict__ x, float* __restrict__ y, unsigned N,
                                                                      unsigned K, u64 mat_qs, u64 mat_aux, unsigned x_stride,
                                                                      const int* __restrict__ ids, const float* __restrict__ mat_scale,
                                                                      unsigned n_mats) { PDL_WAIT();
    extern __shared__ __align__(16) unsigned char st_smem[];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, s = blockIdx.y;
    const unsigned n0 = blockIdx.x * 2u;
    const unsigned e = ids ? min((unsigned)ids[s], n_mats - 1u) : s;
    const u16* wm = reinterpret_cast<const u16*>(qs + e * mat_qs);
    const unsigned nr = min(2u, N - n0), chunks = K >> 3;   // 16-byte chunks per row
    for (unsigned c = threadIdx.x; c < nr * chunks; c += blockDim.x) {
        const unsigned r = c / chunks, j = c - r * chunks;
        const unsigned saddr = (unsigned)__cvta_generic_to_shared(st_smem + ((size_t)r * K + j * 8u) * 2u);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(wm + (u64)(n0 + r) * K + j * 8u));
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    if (warp >= nr) return;
    const unsigned n = n0 + warp;
    const uint2* w = reinterpret_cast<const uint2*>(st_smem + (size_t)warp * K * 2u);
    const float4* xv = reinterpret_cast<const float4*>(x + (u64)s * x_stride);
    float acc = 0.0f;
    for (unsigned i = lane; i < (K >> 2); i += 32u) {
        const uint2 a = w[i];
        const float4 b = __ldg(xv + i);
        acc = fmaf(bf16f(a.x & 0xffffu), b.x, acc); acc = fmaf(bf16f(a.x >> 16), b.y, acc);
        acc = fmaf(bf16f(a.y & 0xffffu), b.z, acc); acc = fmaf(bf16f(a.y >> 16), b.w, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[(u64)s * N + n] = mat_scale ? acc * mat_scale[e] : acc;
}
#define GEMV_ILP_ENTRY(NAME, WT)                                                                               \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                    \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y, \
        unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, unsigned x_stride, const int* __restrict__ ids,       \
        const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();                                                \
        gemv<WT, true>(qs, aux, x, y, N, K, mat_qs, mat_aux, x_stride, ids, mat_scale, n_mats);                \
    }
GEMV_ILP_ENTRY(astral_gemv_bf16_ilp, 1)
GEMV_ILP_ENTRY(astral_gemv_q8_0_ilp, 2)

// Q4-17Q H2a: routed experts as raw GGUF IQ blocks (256 elements a block; aux unused; F = 4 IQ1_M, 5 IQ2_XXS,
// 6 IQ2_XS, 7 IQ2_S, 8 IQ3_XXS, 9 IQ3_S, GemvType's order). One warp per output row as gemv<WT>; a lane takes the
// 16-element units u = lane, lane + 32, ... (block u / 16, 32-element group (u / 2) % 8, half u % 2), sums the 16
// grid values (signed integers; IQ1_M's shifted by 1/8) times x in element order, then acc = fmaf(scale, p, acc) with
// the unit's scale as dequantize_row_* computes it. Decode, verify and prefill all call this kernel, so a row's bits
// do not depend on the launch (spec == plain). astral_quant::iq decodes the same blocks on the CPU (selftest oracle).
#include "iq_tables.cuh"

template <int F> struct IqBlock;
template <> struct IqBlock<4> { static constexpr unsigned B = 56; };
template <> struct IqBlock<5> { static constexpr unsigned B = 66; };
template <> struct IqBlock<6> { static constexpr unsigned B = 74; };
template <> struct IqBlock<7> { static constexpr unsigned B = 82; };
template <> struct IqBlock<8> { static constexpr unsigned B = 98; };
template <> struct IqBlock<9> { static constexpr unsigned B = 110; };

// Every IQ block size is even and a row starts at a block, so all u16 fields are 2-byte aligned: one 16-bit load
// each (H2c step 1; the values, and so every output, are those of the byte-wise reads they replace).
__device__ __forceinline__ unsigned iq_u16(const u8* b, unsigned i) { return (unsigned)__ldg(reinterpret_cast<const unsigned short*>(b + i)); }
__device__ __forceinline__ unsigned iq_u32(const u8* b, unsigned i) { return iq_u16(b, i) | (iq_u16(b, i + 2) << 16); }
__device__ __forceinline__ float iq_f16(unsigned h) { return __half2float(__ushort_as_half((unsigned short)h)); }
// Byte j of a grid entry, negated when bit j of signs is set.
// H2c step 3: no I2F (a quarter of the FMA rate on sm_89). 2^23 + v as bits minus 2^23 is v exactly (v < 256), and the
// sign is xored in, so the value (including -0 for v = 0) is that of (float)v and -v.
__device__ __forceinline__ float iq_u8f(unsigned v) { return __uint_as_float(0x4b000000u | v) - 8388608.0f; }
__device__ __forceinline__ float iq_gs(u64 g, unsigned j, unsigned signs, unsigned sj) {
    // step 4: one PRMT places byte j of g under the 0x4b exponent (bits 0x4b0000vv), as iq_u8f's or does
    const unsigned word = j < 4u ? (unsigned)g : (unsigned)(g >> 32);
    const float v = __uint_as_float(__byte_perm(word, 0x4b000000u, 0x7440u | (j & 3u))) - 8388608.0f;
    return __uint_as_float(__float_as_uint(v) ^ (((signs >> sj) & 1u) << 31));
}

// The 16 weights (w, unscaled) and the scale of half h of 32-element group g of block b.
template <int F>
__device__ __forceinline__ float iq_unit(const u8* b, unsigned g, unsigned h, float* w) {
    if constexpr (F == 4) {  // IQ1_M
        const unsigned s0 = iq_u16(b, 48), s1 = iq_u16(b, 50), s2 = iq_u16(b, 52), s3 = iq_u16(b, 54);
        const float d = iq_f16((s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u));
        const unsigned sc[4] = {s0, s1, s2, s3};
        const float scale = d * (float)(2u * ((sc[g >> 1] >> (6u * (g & 1u) + 3u * h)) & 7u) + 1u);
        const unsigned qh = __ldg(b + 32u + 2u * g + h);
        const unsigned q2 = iq_u16(b, 4u * g + 2u * h);
#pragma unroll
        for (unsigned l = 0; l < 2; ++l) {
            const unsigned idx = ((q2 >> (8u * l)) & 0xffu) | ((qh << (l ? 4u : 8u)) & 0x700u);
            const float delta = (qh & (l ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const u64 gr = __ldg(iq1s_grid + idx);
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) w[8u * l + j] = (iq_u8f(((unsigned)(gr >> (8u * j)) & 0xffu) ^ 0x80u) - 128.0f) + delta;
        }
        return scale;
    } else if constexpr (F == 5) {  // IQ2_XXS
        const unsigned o = 2u + 8u * g, a1 = iq_u32(b, o + 4u), q2 = iq_u16(b, o + 2u * h);
        const float scale = iq_f16(iq_u16(b, 0)) * (0.5f + (float)(a1 >> 28)) * 0.25f;
#pragma unroll
        for (unsigned l = 2u * h, i = 0; i < 2; ++l, ++i) {
            const u64 gr = __ldg(iq2xxs_grid + ((q2 >> (8u * i)) & 0xffu));
            const unsigned signs = __ldg(ksigns_iq2xs + ((a1 >> (7u * l)) & 127u));
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) w[8u * i + j] = iq_gs(gr, j, signs, j);
        }
        return scale;
    } else if constexpr (F == 6 || F == 7) {  // IQ2_XS, IQ2_S
        const unsigned sb = __ldg(b + (F == 6 ? 66u : 74u) + g);
        const float scale = iq_f16(iq_u16(b, 0)) * (0.5f + (float)(h ? sb >> 4 : sb & 0xfu)) * 0.25f;
        unsigned q2 = 0u, s2 = 0u, qh = 0u;
        if constexpr (F == 7) { q2 = iq_u16(b, 2u + 4u * g + 2u * h); s2 = iq_u16(b, 34u + 4u * g + 2u * h); qh = __ldg(b + 66u + g); }
#pragma unroll
        for (unsigned l = 2u * h, i = 0; i < 2; ++l, ++i) {
            u64 gr;
            unsigned signs;
            if constexpr (F == 6) {
                const unsigned q = iq_u16(b, 2u + 2u * (4u * g + l));
                gr = __ldg(iq2xs_grid + (q & 511u));
                signs = __ldg(ksigns_iq2xs + (q >> 9));
            } else {
                gr = __ldg(iq2s_grid + (((q2 >> (8u * i)) & 0xffu) | ((qh << (8u - 2u * l)) & 0x300u)));
                signs = (s2 >> (8u * i)) & 0xffu;
            }
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) w[8u * i + j] = iq_gs(gr, j, signs, j);
        }
        return scale;
    } else if constexpr (F == 8) {  // IQ3_XXS
        const unsigned a = iq_u32(b, 66u + 4u * g);
        const float scale = iq_f16(iq_u16(b, 0)) * (0.5f + (float)(a >> 28)) * 0.5f;
#pragma unroll
        for (unsigned l = 2u * h, i = 0; i < 2; ++l, ++i) {
            const unsigned signs = __ldg(ksigns_iq2xs + ((a >> (7u * l)) & 127u));
            const unsigned q2 = iq_u16(b, 2u + 8u * g + 2u * l);
            const u64 g1 = __ldg(iq3xxs_grid + (q2 & 0xffu)), g2 = __ldg(iq3xxs_grid + (q2 >> 8));
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                w[8u * i + j] = iq_gs(g1, j, signs, j);
                w[8u * i + j + 4u] = iq_gs(g2, j, signs, j + 4u);
            }
        }
        return scale;
    } else {  // IQ3_S
        const unsigned sb = __ldg(b + 106u + (g >> 1));
        const float scale = iq_f16(iq_u16(b, 0)) * (float)(1u + 2u * ((g & 1u) ? sb >> 4 : sb & 0xfu));
        const unsigned qh = __ldg(b + 66u + g);
        const unsigned s2 = iq_u16(b, 74u + 4u * g + 2u * h);
#pragma unroll
        for (unsigned l = 2u * h, i = 0; i < 2; ++l, ++i) {
            const unsigned q2 = iq_u16(b, 2u + 8u * g + 2u * l);
            const unsigned i1 = (q2 & 0xffu) | ((qh << (8u - 2u * l)) & 256u);
            const unsigned i2 = (q2 >> 8) | ((qh << (7u - 2u * l)) & 256u);
            const u64 g1 = __ldg(iq3s_grid + i1), g2 = __ldg(iq3s_grid + i2);
            const unsigned signs = (s2 >> (8u * i)) & 0xffu;
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                w[8u * i + j] = iq_gs(g1, j, signs, j);
                w[8u * i + j + 4u] = iq_gs(g2, j, signs, j + 4u);
            }
        }
        return scale;
    }
}

template <int F>
__device__ __forceinline__ void gemv_iq(const u8* __restrict__ qs, const float* __restrict__ x, float* __restrict__ y, unsigned N, unsigned K,
                                        u64 mat_qs, unsigned x_stride, const int* __restrict__ ids, const float* __restrict__ mat_scale,
                                        unsigned n_mats) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= N) return;
    const unsigned s = blockIdx.y;
    const unsigned e = ids ? min((unsigned)ids[s], n_mats - 1u) : s;
    const float* xs = x + (u64)s * x_stride;
    const unsigned bpr = K >> 8;
    const u8* row = qs + e * mat_qs + (u64)n * bpr * IqBlock<F>::B;
    float acc = 0.0f;
#pragma unroll 4
    for (unsigned u = lane; u < 16u * bpr; u += 32u) {
        float w[16];
        const float scale = iq_unit<F>(row + (u >> 4) * IqBlock<F>::B, (u >> 1) & 7u, u & 1u, w);
        const float4* xb = reinterpret_cast<const float4*>(xs + (u64)u * 16u);
        float p = 0.0f;
#pragma unroll
        for (unsigned q = 0; q < 4; ++q) {
            const float4 v = __ldg(xb + q);
            p = fmaf(w[4u * q], v.x, p); p = fmaf(w[4u * q + 1u], v.y, p); p = fmaf(w[4u * q + 2u], v.z, p); p = fmaf(w[4u * q + 3u], v.w, p);
        }
        acc = fmaf(scale, p, acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[(u64)s * N + n] = mat_scale ? acc * mat_scale[e] : acc;
}

#define GEMV_IQ_ENTRY(NAME, F)                                                                                   \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                    \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y, \
        unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, unsigned x_stride, const int* __restrict__ ids,       \
        const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();                                     \
        (void)aux; (void)mat_aux;                                                                              \
        gemv_iq<F>(qs, x, y, N, K, mat_qs, x_stride, ids, mat_scale, n_mats);                                  \
    }
GEMV_IQ_ENTRY(astral_gemv_iq1_m, 4)
GEMV_IQ_ENTRY(astral_gemv_iq2_xxs, 5)
GEMV_IQ_ENTRY(astral_gemv_iq2_xs, 6)
GEMV_IQ_ENTRY(astral_gemv_iq2_s, 7)
GEMV_IQ_ENTRY(astral_gemv_iq3_xxs, 8)
GEMV_IQ_ENTRY(astral_gemv_iq3_s, 9)

// Q4-17Q H2b step 1: gemv_iq's arithmetic for r <= 4 slots (sl) of expert e that share each block decode: per slot the
// same lane split, order and reduction, so each output is astral_gemv_iq*'s bit for bit (C0 against H2a).
template <int F>
__device__ __forceinline__ void iq_slots4(const u8* __restrict__ row, const float* __restrict__ x, float* __restrict__ y, unsigned N,
                                          unsigned K, unsigned x_stride, const unsigned (&sl)[4], unsigned r, unsigned n, unsigned lane,
                                          const float* __restrict__ mat_scale, unsigned e) {
    float acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = 0.0f;
    const unsigned bpr = K >> 8;
    for (unsigned u = lane; u < 16u * bpr; u += 32u) {
        float w[16];
        const float scale = iq_unit<F>(row + (u >> 4) * IqBlock<F>::B, (u >> 1) & 7u, u & 1u, w);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((unsigned)i < r) {
                const float4* xb = reinterpret_cast<const float4*>(x + (u64)sl[i] * x_stride + (u64)u * 16u);
                float p = 0.0f;
#pragma unroll
                for (unsigned q = 0; q < 4; ++q) {
                    const float4 v = __ldg(xb + q);
                    p = fmaf(w[4u * q], v.x, p); p = fmaf(w[4u * q + 1u], v.y, p); p = fmaf(w[4u * q + 2u], v.z, p); p = fmaf(w[4u * q + 3u], v.w, p);
                }
                acc[i] = fmaf(scale, p, acc[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if ((unsigned)i < r) {
            float a = acc[i];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) y[(u64)sl[i] * N + n] = mat_scale ? a * mat_scale[e] : a;
        }
    }
}

// astral_gemv_nvfp4_grouped / _sorted for the IQ types (same parameters, aux unused).
#define GEMV_IQ_GROUP_ENTRIES(T, F)                                                                                 \
    extern "C" __global__ void __launch_bounds__(256, 4) astral_gemv_##T##_grouped(                                  \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y,    \
        unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, unsigned x_stride, const int* __restrict__ ids,          \
        const float* __restrict__ mat_scale, unsigned n_mats, unsigned slots) { PDL_WAIT();                       \
        (void)aux; (void)mat_aux;                                                                                  \
        const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;                                          \
        const unsigned n = blockIdx.x * (blockDim.x >> 5) + warp;                                                  \
        if (n >= N) return;                                                                                        \
        const unsigned s = blockIdx.y, top = n_mats - 1u;                                                          \
        const unsigned e = min((unsigned)ids[s], top);                                                             \
        const bool in_a = lane < slots && min((unsigned)ids[lane], top) == e;                                      \
        const bool in_b = lane + 32u < slots && min((unsigned)ids[lane + 32u], top) == e;                          \
        u64 m = (u64)__ballot_sync(0xffffffffu, in_a) | ((u64)__ballot_sync(0xffffffffu, in_b) << 32);            \
        if ((unsigned)(__ffsll((long long)m) - 1) != s) return;                                                    \
        const u8* row = qs + e * mat_qs + (u64)n * (K >> 8) * IqBlock<F>::B;                                       \
        while (m) {                                                                                                \
            unsigned sl[4], r = 0u;                                                                                \
            _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                                        \
                if (m) { sl[i] = (unsigned)(__ffsll((long long)m) - 1); m &= m - 1ull; r = (unsigned)i + 1u; } else { sl[i] = sl[0]; } \
            }                                                                                                      \
            iq_slots4<F>(row, x, y, N, K, x_stride, sl, r, n, lane, mat_scale, e);                                 \
        }                                                                                                          \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(256, 4) astral_gemv_##T##_sorted(                                   \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y,    \
        unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, unsigned x_stride, const int* __restrict__ order,        \
        const int* __restrict__ start, const float* __restrict__ mat_scale, unsigned slots) { PDL_WAIT();         \
        (void)aux; (void)mat_aux;                                                                                  \
        const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;                                          \
        const unsigned n = blockIdx.x * (blockDim.x >> 5) + warp;                                                  \
        if (n >= N) return;                                                                                        \
        const unsigned e = blockIdx.y;                                                                             \
        const unsigned end = min((unsigned)start[e + 1], slots), b = min((unsigned)start[e], end);                 \
        if (b == end) return;                                                                                      \
        const u8* row = qs + e * mat_qs + (u64)n * (K >> 8) * IqBlock<F>::B;                                       \
        for (unsigned i0 = b; i0 < end; i0 += 4u) {                                                                \
            const unsigned r = min(4u, end - i0);                                                                  \
            unsigned sl[4];                                                                                        \
            _Pragma("unroll") for (int i = 0; i < 4; ++i) sl[i] = min((unsigned)order[min(i0 + (unsigned)i, end - 1u)], slots - 1u); \
            iq_slots4<F>(row, x, y, N, K, x_stride, sl, r, n, lane, mat_scale, e);                                 \
        }                                                                                                          \
    }
GEMV_IQ_GROUP_ENTRIES(iq1_m, 4)
GEMV_IQ_GROUP_ENTRIES(iq2_xxs, 5)
GEMV_IQ_GROUP_ENTRIES(iq2_xs, 6)
GEMV_IQ_GROUP_ENTRIES(iq2_s, 7)
GEMV_IQ_GROUP_ENTRIES(iq3_xxs, 8)
GEMV_IQ_GROUP_ENTRIES(iq3_s, 9)

// L1 (v3.0.421): iq_slots4's arithmetic with R rows a warp and the x of up to P slots held in registers across those rows
// (one x load per slot and unit instead of one per row and slot), in passes of P slots, under __launch_bounds__(256, MB):
// per output the lane split, order and reduction of gemv_iq, so every output is astral_gemv_<iq>'s bit for bit. Grid
// (ceil(N / (8 R)), slots), the parameters of astral_gemv_<iq>_grouped; Gemv::launch_ids_grouped picks R and P by slot
// count (ASTRAL_Q4_IQ_MRX=1). Microbenchmark (tools/q4/l1_iq_bench.cu, IQ3_S at the Qwen4 shapes, 40 layers): 0.92 -> 0.69,
// 1.46 -> 1.27, 2.57 -> 1.97, 4.67 -> 3.44 ms at 8, 16, 32, 64 slots.
template <int F, int R, int P>
__device__ __forceinline__ void iq_grouped_mrx(const u8* __restrict__ qs, const float* __restrict__ x, float* __restrict__ y, unsigned N, unsigned K,
                                               u64 mat_qs, unsigned x_stride, const int* __restrict__ ids, const float* __restrict__ mat_scale,
                                               unsigned n_mats, unsigned slots) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R;
    if (n0 >= N) return;
    const unsigned s = blockIdx.y, top = n_mats - 1u;
    const unsigned e = min((unsigned)ids[s], top);
    const bool in_a = lane < slots && min((unsigned)ids[lane], top) == e;
    const bool in_b = lane + 32u < slots && min((unsigned)ids[lane + 32u], top) == e;
    u64 m = (u64)__ballot_sync(0xffffffffu, in_a) | ((u64)__ballot_sync(0xffffffffu, in_b) << 32);
    if ((unsigned)(__ffsll((long long)m) - 1) != s) return;
    const unsigned bpr = K >> 8;
    const u64 rb = (u64)bpr * IqBlock<F>::B;
    const u8* row = qs + e * mat_qs + (u64)n0 * rb;
    const unsigned nr = min((unsigned)R, N - n0);
    while (m) {
        unsigned sl[P], rc = 0u;
#pragma unroll
        for (int i = 0; i < P; ++i) {
            if (m) { sl[i] = (unsigned)(__ffsll((long long)m) - 1); m &= m - 1ull; rc = (unsigned)i + 1u; } else { sl[i] = sl[0]; }
        }
        float acc[R][P];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int i = 0; i < P; ++i) acc[r][i] = 0.0f;
        for (unsigned u = lane; u < 16u * bpr; u += 32u) {
            float4 v[P][4];
#pragma unroll
            for (int i = 0; i < P; ++i) {
                const float4* xb = reinterpret_cast<const float4*>(x + (u64)sl[i] * x_stride + (u64)u * 16u);
#pragma unroll
                for (int q = 0; q < 4; ++q) v[i][q] = (unsigned)i < rc ? __ldg(xb + q) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if ((unsigned)r < nr) {
                    float w[16];
                    const float scale = iq_unit<F>(row + r * rb + (u >> 4) * IqBlock<F>::B, (u >> 1) & 7u, u & 1u, w);
#pragma unroll
                    for (int i = 0; i < P; ++i) {
                        if ((unsigned)i < rc) {
                            float p = 0.0f;
#pragma unroll
                            for (unsigned q = 0; q < 4; ++q) {
                                p = fmaf(w[4u * q], v[i][q].x, p); p = fmaf(w[4u * q + 1u], v[i][q].y, p); p = fmaf(w[4u * q + 2u], v[i][q].z, p); p = fmaf(w[4u * q + 3u], v[i][q].w, p);
                            }
                            acc[r][i] = fmaf(scale, p, acc[r][i]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int i = 0; i < P; ++i) {
                if ((unsigned)i < rc) {
                    float a = acc[r][i];
                    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                    if (lane == 0 && (unsigned)r < nr) y[(u64)sl[i] * N + n0 + r] = mat_scale ? a * mat_scale[e] : a;
                }
            }
    }
}

#define GEMV_IQ_MRX_ENTRY(T, F, V, R, MB, P)                                                                        \
    extern "C" __global__ void __launch_bounds__(256, MB) astral_gemv_##T##_mrx##V(                                  \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y,    \
        unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, unsigned x_stride, const int* __restrict__ ids,          \
        const float* __restrict__ mat_scale, unsigned n_mats, unsigned slots) { PDL_WAIT();                       \
        (void)aux; (void)mat_aux;                                                                                  \
        iq_grouped_mrx<F, R, P>(qs, x, y, N, K, mat_qs, x_stride, ids, mat_scale, n_mats, slots);                  \
    }
// V 0: up to 8 slots (decode), 1: up to 16, 2: more; R = 2, 2, 4 (the rows Gemv::launch_ids_grouped sizes the grid by).
#define GEMV_IQ_MRX_ENTRIES(T, F) GEMV_IQ_MRX_ENTRY(T, F, 0, 2, 4, 1) GEMV_IQ_MRX_ENTRY(T, F, 1, 2, 4, 2) GEMV_IQ_MRX_ENTRY(T, F, 2, 4, 3, 2)
GEMV_IQ_MRX_ENTRIES(iq1_m, 4)
GEMV_IQ_MRX_ENTRIES(iq2_xxs, 5)
GEMV_IQ_MRX_ENTRIES(iq2_xs, 6)
GEMV_IQ_MRX_ENTRIES(iq2_s, 7)
GEMV_IQ_MRX_ENTRIES(iq3_xxs, 8)
GEMV_IQ_MRX_ENTRIES(iq3_s, 9)

// L1 (v3.0.425, B class, ASTRAL_Q4_IQ_DQ=1): the routed-expert IQ3_XXS / IQ3_S GEMV of a verify or decode (1 to 64 slots) with
// int8 activations, astral_quantize_x_q8's per-32 values and scales (as the prefill int8 kernels): each unit's 16 weights decode
// to 4 words of signed int8 grid values (iq_unit_q: iq_unit's values and scale), 4 dp4a per slot, and (weight scale x
// activation scale) x the integer sum goes into the f32 sum in iq_grouped_mrx's order (its grouping, 2 rows a warp, slots in
// passes of 2). The x row of slot s is s / xdiv (xdiv = top-k: the token's quantised input, no rep_rows copies). Lossy against
// astral_gemv_<iq> by the activations' int8 rounding (tools/q4/l1_iq_dp4a_bench.cu, IQ3_S at the Qwen4 shapes: rms relative
// error 0.54%; 40 layers 0.69 -> 0.63, 1.27 -> 1.06, 1.95 -> 1.61, 3.34 -> 2.69 ms at 1, 2, 4, 8 tokens).
template <int F>
__device__ __forceinline__ float iq_unit_q(const u8* b, unsigned g, unsigned h, int* wq) {
    static_assert(F == 8 || F == 9, "iq_unit_q: IQ3_XXS and IQ3_S");
    float scale;
    unsigned g1[2], g2[2], sg[2];
    if constexpr (F == 8) {
        const unsigned a = iq_u32(b, 66u + 4u * g);
        scale = iq_f16(iq_u16(b, 0)) * (0.5f + (float)(a >> 28)) * 0.5f;
#pragma unroll
        for (unsigned i = 0; i < 2u; ++i) {
            const unsigned l = 2u * h + i;
            sg[i] = __ldg(ksigns_iq2xs + ((a >> (7u * l)) & 127u));
            const unsigned q2 = iq_u16(b, 2u + 8u * g + 2u * l);
            g1[i] = __ldg(iq3xxs_grid + (q2 & 0xffu));
            g2[i] = __ldg(iq3xxs_grid + (q2 >> 8));
        }
    } else {
        const unsigned sb = __ldg(b + 106u + (g >> 1));
        scale = iq_f16(iq_u16(b, 0)) * (float)(1u + 2u * ((g & 1u) ? sb >> 4 : sb & 0xfu));
        const unsigned qh = __ldg(b + 66u + g);
        const unsigned s2 = iq_u16(b, 74u + 4u * g + 2u * h);
#pragma unroll
        for (unsigned i = 0; i < 2u; ++i) {
            const unsigned l = 2u * h + i;
            const unsigned q2 = iq_u16(b, 2u + 8u * g + 2u * l);
            g1[i] = __ldg(iq3s_grid + ((q2 & 0xffu) | ((qh << (8u - 2u * l)) & 256u)));
            g2[i] = __ldg(iq3s_grid + ((q2 >> 8) | ((qh << (7u - 2u * l)) & 256u)));
            sg[i] = (s2 >> (8u * i)) & 0xffu;
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 2u; ++i) {
        // 0xff in byte j where sign bit j (weight j of the grid entry) is set; (v ^ m) - m negates those bytes
        const unsigned m1 = __vcmpne4(((sg[i] & 0xfu) * 0x01010101u) & 0x08040201u, 0u);
        const unsigned m2 = __vcmpne4(((sg[i] >> 4) * 0x01010101u) & 0x08040201u, 0u);
        wq[2u * i] = (int)__vsub4(g1[i] ^ m1, m1);
        wq[2u * i + 1u] = (int)__vsub4(g2[i] ^ m2, m2);
    }
    return scale;
}

template <int F, int R, int P>
__device__ __forceinline__ void iq_grouped_dq(const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd,
                                              float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, unsigned xdiv,
                                              const int* __restrict__ ids, const float* __restrict__ mat_scale, unsigned n_mats,
                                              unsigned slots) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R;
    if (n0 >= N) return;
    const unsigned s = blockIdx.y, top = n_mats - 1u;
    const unsigned e = min((unsigned)ids[s], top);
    const bool in_a = lane < slots && min((unsigned)ids[lane], top) == e;
    const bool in_b = lane + 32u < slots && min((unsigned)ids[lane + 32u], top) == e;
    u64 m = (u64)__ballot_sync(0xffffffffu, in_a) | ((u64)__ballot_sync(0xffffffffu, in_b) << 32);
    if ((unsigned)(__ffsll((long long)m) - 1) != s) return;
    const unsigned bpr = K >> 8, kb = K >> 5;
    const u64 rb = (u64)bpr * IqBlock<F>::B;
    const u8* row = qs + e * mat_qs + (u64)n0 * rb;
    const unsigned nr = min((unsigned)R, N - n0);
    while (m) {
        unsigned sl[P], xr[P], rc = 0u;
#pragma unroll
        for (int i = 0; i < P; ++i) {
            if (m) { sl[i] = (unsigned)(__ffsll((long long)m) - 1); m &= m - 1ull; rc = (unsigned)i + 1u; } else { sl[i] = sl[0]; }
            xr[i] = sl[i] / xdiv;
        }
        float acc[R][P];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int i = 0; i < P; ++i) acc[r][i] = 0.0f;
        for (unsigned u = lane; u < 16u * bpr; u += 32u) {
            int4 xv[P];
            float dx[P];
#pragma unroll
            for (int i = 0; i < P; ++i) {
                xv[i] = (unsigned)i < rc ? __ldg(reinterpret_cast<const int4*>(xq + (u64)xr[i] * K + (u64)u * 16u)) : make_int4(0, 0, 0, 0);
                dx[i] = (unsigned)i < rc ? __ldg(xd + (u64)xr[i] * kb + (u >> 1)) : 0.0f;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if ((unsigned)r < nr) {
                    int wq[4];
                    const float scale = iq_unit_q<F>(row + r * rb + (u >> 4) * IqBlock<F>::B, (u >> 1) & 7u, u & 1u, wq);
#pragma unroll
                    for (int i = 0; i < P; ++i) {
                        if ((unsigned)i < rc) {
                            int sm = __dp4a(wq[0], xv[i].x, 0);
                            sm = __dp4a(wq[1], xv[i].y, sm);
                            sm = __dp4a(wq[2], xv[i].z, sm);
                            sm = __dp4a(wq[3], xv[i].w, sm);
                            acc[r][i] = fmaf(scale * dx[i], (float)sm, acc[r][i]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int i = 0; i < P; ++i) {
                if ((unsigned)i < rc) {
                    float a = acc[r][i];
                    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                    if (lane == 0 && (unsigned)r < nr) y[(u64)sl[i] * N + n0 + r] = mat_scale ? a * mat_scale[e] : a;
                }
            }
    }
}

// grid (ceil(N / 16), slots), 256 threads; slots <= 64, K % 256 == 0, x rows of K int8 values and K / 32 scales.
#define GEMV_IQ_DQ_ENTRY(T, F)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256, 4) astral_gemv_##T##_dq(                                       \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, \
        unsigned N, unsigned K, u64 mat_qs, unsigned xdiv, const int* __restrict__ ids, const float* __restrict__ mat_scale, \
        unsigned n_mats, unsigned slots) { PDL_WAIT();                                                             \
        iq_grouped_dq<F, 2, 2>(qs, xq, xd, y, N, K, mat_qs, xdiv, ids, mat_scale, n_mats, slots);                 \
    }
GEMV_IQ_DQ_ENTRY(iq3_xxs, 8)
GEMV_IQ_DQ_ENTRY(iq3_s, 9)

// L4 (v3.0.436, A class, ASTRAL_Q4_IQ_DQ3=1): astral_gemv_iq3_s_dq's outputs bit for bit with fewer integer instructions (the
// kernel is ALU-bound, ncu window 39: 78% of the ALU pipe from L2). (1) The signs without the emulated __vcmpne4 / __vsub4: bit j
// of a signs byte goes to bit 0 of byte j ((t & mask) + 0x7f7f7f7f, >> 7, & 0x01010101; bytes <= 0x80, no carries), and
// (g ^ 0xff) + 1 = -g per byte (iq3s_grid bytes are 1..15, never 0, so no carry leaves a byte): the bytes of __vsub4(g ^ m, m).
// (2) Lane j's units are j + L t + 32 k, so the offsets inside a block and the qh shifts are fixed per lane: computed once.
// (3) L lanes per row, 32 / L row sets a warp: lane j keeps the dq kernel's per-lane fmaf chains of the virtual lanes
// v = j + L t (units v, v + 32, ... in order), and the sum is that kernel's xor butterfly (offsets >= L inside the lane, < L by
// shuffles; IEEE adds commute, so every lane's sum has the same bits). Window 41 (40 layers, 256 experts, distinct experts as
// in the real drafts): gate_up 1.69 -> 1.50 ms at 64 slots (L 32, R 2, P 3), down 1.12 -> 0.88 ms (L 8, R 1, P 2).
__device__ __forceinline__ float iq3s_unit_h(const u8* p, unsigned ob, unsigned oq, unsigned oqh, unsigned os, unsigned osc, unsigned scsh,
                                             unsigned qsh, int* wq) {
    const unsigned sb = __ldg(p + osc);
    const float scale = iq_f16(iq_u16(p, ob)) * (float)(1u + 2u * ((sb >> scsh) & 0xfu));
    const unsigned qhs = (unsigned)__ldg(p + oqh) >> qsh;
    const unsigned s2 = iq_u16(p, os);
    const unsigned qa = iq_u16(p, oq), qb = iq_u16(p, oq + 2u);
    const unsigned g1a = __ldg(iq3s_grid + ((qa & 0xffu) | ((qhs << 8) & 256u)));
    const unsigned g2a = __ldg(iq3s_grid + ((qa >> 8) | ((qhs << 7) & 256u)));
    const unsigned g1b = __ldg(iq3s_grid + ((qb & 0xffu) | ((qhs << 6) & 256u)));
    const unsigned g2b = __ldg(iq3s_grid + ((qb >> 8) | ((qhs << 5) & 256u)));
    const unsigned ta = (s2 & 0xffu) * 0x01010101u, tb = (s2 >> 8) * 0x01010101u;
    const unsigned la = (((ta & 0x08040201u) + 0x7f7f7f7fu) >> 7) & 0x01010101u, ha = (((ta & 0x80402010u) + 0x7f7f7f7fu) >> 7) & 0x01010101u;
    const unsigned lb = (((tb & 0x08040201u) + 0x7f7f7f7fu) >> 7) & 0x01010101u, hb = (((tb & 0x80402010u) + 0x7f7f7f7fu) >> 7) & 0x01010101u;
    wq[0] = (int)((g1a ^ (la * 0xffu)) + la);
    wq[1] = (int)((g2a ^ (ha * 0xffu)) + ha);
    wq[2] = (int)((g1b ^ (lb * 0xffu)) + lb);
    wq[3] = (int)((g2b ^ (hb * 0xffu)) + hb);
    return scale;
}

// L4 (v3.0.441, A class, ASTRAL_Q4_IQ_DQ3X=1): the same rewrite for IQ3_XXS (iq_unit_q<8>'s bits). The signs byte of weight
// pair l is ksigns_iq2xs[(a >> 7 l) & 127] (a: the unit's scale-and-signs word); iq3xxs_grid bytes are 4..62, never 0, so the
// per-byte negation (g ^ 0xff) + 1 leaves no carry, as for IQ3_S.
__device__ __forceinline__ float iq3xxs_unit_h(const u8* p, unsigned ob, unsigned oa, unsigned oq, unsigned ssh, int* wq) {
    const unsigned a = iq_u32(p, oa);
    const float scale = iq_f16(iq_u16(p, ob)) * (0.5f + (float)(a >> 28)) * 0.5f;
    const unsigned sa = __ldg(ksigns_iq2xs + ((a >> ssh) & 127u)), sb = __ldg(ksigns_iq2xs + ((a >> (ssh + 7u)) & 127u));
    const unsigned qa = iq_u16(p, oq), qb = iq_u16(p, oq + 2u);
    const unsigned g1a = __ldg(iq3xxs_grid + (qa & 0xffu)), g2a = __ldg(iq3xxs_grid + (qa >> 8));
    const unsigned g1b = __ldg(iq3xxs_grid + (qb & 0xffu)), g2b = __ldg(iq3xxs_grid + (qb >> 8));
    const unsigned ta = sa * 0x01010101u, tb = sb * 0x01010101u;
    const unsigned la = (((ta & 0x08040201u) + 0x7f7f7f7fu) >> 7) & 0x01010101u, ha = (((ta & 0x80402010u) + 0x7f7f7f7fu) >> 7) & 0x01010101u;
    const unsigned lb = (((tb & 0x08040201u) + 0x7f7f7f7fu) >> 7) & 0x01010101u, hb = (((tb & 0x80402010u) + 0x7f7f7f7fu) >> 7) & 0x01010101u;
    wq[0] = (int)((g1a ^ (la * 0xffu)) + la);
    wq[1] = (int)((g2a ^ (ha * 0xffu)) + ha);
    wq[2] = (int)((g1b ^ (lb * 0xffu)) + lb);
    wq[3] = (int)((g2b ^ (hb * 0xffu)) + hb);
    return scale;
}

// grid (N / (8 (32 / L) R), slots), 256 threads; N % (8 (32 / L) R) == 0, K % 512 == 0, slots <= 64.
template <int F, int L, int R, int P>
__device__ __forceinline__ void iq3_grouped_dq3(const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd,
                                                 float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, unsigned xdiv,
                                                 const int* __restrict__ ids, const float* __restrict__ mat_scale, unsigned n_mats,
                                                 unsigned slots) {
    constexpr int G = 32 / L, T = 32 / L;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, j = lane % (unsigned)L, grp = lane / (unsigned)L;
    const unsigned s = blockIdx.y, top = n_mats - 1u;
    const unsigned e = min((unsigned)ids[s], top);
    const bool in_a = lane < slots && min((unsigned)ids[lane], top) == e;
    const bool in_b = lane + 32u < slots && min((unsigned)ids[lane + 32u], top) == e;
    u64 m = (u64)__ballot_sync(0xffffffffu, in_a) | ((u64)__ballot_sync(0xffffffffu, in_b) << 32);
    if ((unsigned)(__ffsll((long long)m) - 1) != s) return;
    const unsigned n0 = (blockIdx.x * (blockDim.x >> 5) + warp) * (unsigned)(G * R) + grp * (unsigned)R;
    const unsigned bpr = K >> 8, kb = K >> 5, nk = bpr >> 1;
    const u64 rb = (u64)bpr * IqBlock<F>::B;
    const u8* row = qs + e * mat_qs + (u64)n0 * rb;
    unsigned ob[T], oq[T], oqh[T], os[T], osc[T], scsh[T], qsh[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const unsigned v = j + (unsigned)(L * t), g = (v >> 1) & 7u, h = v & 1u, base = (v >> 4) * IqBlock<F>::B;
        ob[t] = base; oq[t] = base + 2u + 8u * g + 4u * h;
        if constexpr (F == 9) {
            oqh[t] = base + 66u + g; os[t] = base + 74u + 4u * g + 2u * h; osc[t] = base + 106u + (g >> 1); scsh[t] = (g & 1u) * 4u; qsh[t] = 4u * h;
        } else {
            oqh[t] = base + 66u + 4u * g; qsh[t] = 14u * h; os[t] = 0u; osc[t] = 0u; scsh[t] = 0u;  // oqh: the scale-and-signs word
        }
    }
    while (m) {
        unsigned sl[P], xr[P], rc = 0u;
#pragma unroll
        for (int i = 0; i < P; ++i) {
            if (m) { sl[i] = (unsigned)(__ffsll((long long)m) - 1); m &= m - 1ull; rc = (unsigned)i + 1u; } else { sl[i] = sl[0]; }
            xr[i] = sl[i] / xdiv;
        }
        float acc[T][R][P];
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int i = 0; i < P; ++i) acc[t][r][i] = 0.0f;
        for (unsigned k = 0; k < nk; ++k) {
            const u8* pk = row + (u64)k * (2u * IqBlock<F>::B);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const unsigned u = j + (unsigned)(L * t) + 32u * k;
                int4 xv[P];
                float dx[P];
#pragma unroll
                for (int i = 0; i < P; ++i) {
                    xv[i] = (unsigned)i < rc ? __ldg(reinterpret_cast<const int4*>(xq + (u64)xr[i] * K + (u64)u * 16u)) : make_int4(0, 0, 0, 0);
                    dx[i] = (unsigned)i < rc ? __ldg(xd + (u64)xr[i] * kb + (u >> 1)) : 0.0f;
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int wq[4];
                    float scale;
                    if constexpr (F == 9) scale = iq3s_unit_h(pk + r * rb, ob[t], oq[t], oqh[t], os[t], osc[t], scsh[t], qsh[t], wq);
                    else scale = iq3xxs_unit_h(pk + r * rb, ob[t], oqh[t], oq[t], qsh[t], wq);
#pragma unroll
                    for (int i = 0; i < P; ++i) {
                        if ((unsigned)i < rc) {
                            int sm = __dp4a(wq[0], xv[i].x, 0);
                            sm = __dp4a(wq[1], xv[i].y, sm);
                            sm = __dp4a(wq[2], xv[i].z, sm);
                            sm = __dp4a(wq[3], xv[i].w, sm);
                            acc[t][r][i] = fmaf(scale * dx[i], (float)sm, acc[t][r][i]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int i = 0; i < P; ++i) {
                if ((unsigned)i < rc) {
#pragma unroll
                    for (int st = T / 2; st > 0; st >>= 1)
#pragma unroll
                        for (int t = 0; t < T; ++t)
                            if ((t & st) == 0) acc[t][r][i] = acc[t][r][i] + acc[t + st][r][i];
                    float a = acc[0][r][i];
#pragma unroll
                    for (int o = L / 2; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                    if (j == 0) y[(u64)sl[i] * N + n0 + r] = mat_scale ? a * mat_scale[e] : a;
                }
            }
    }
}

// a: L 32, R 2, P 2 (16 rows a block); b: L 32, R 2, P 3 (16 rows); c: L 8, R 1, P 2 (32 rows). Gemv::launch_ids_dq picks.
#define GEMV_IQ3_DQ3_ENTRY(T, F, V, L, R, P)                                                                         \
    extern "C" __global__ void __launch_bounds__(256, 4) astral_gemv_##T##_dq3##V(                                   \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, \
        unsigned N, unsigned K, u64 mat_qs, unsigned xdiv, const int* __restrict__ ids, const float* __restrict__ mat_scale, \
        unsigned n_mats, unsigned slots) { PDL_WAIT();                                                             \
        iq3_grouped_dq3<F, L, R, P>(qs, xq, xd, y, N, K, mat_qs, xdiv, ids, mat_scale, n_mats, slots);            \
    }
GEMV_IQ3_DQ3_ENTRY(iq3_s, 9, a, 32, 2, 2)
GEMV_IQ3_DQ3_ENTRY(iq3_s, 9, b, 32, 2, 3)
GEMV_IQ3_DQ3_ENTRY(iq3_s, 9, c, 8, 1, 2)
GEMV_IQ3_DQ3_ENTRY(iq3_xxs, 8, a, 32, 2, 2)
GEMV_IQ3_DQ3_ENTRY(iq3_xxs, 8, b, 32, 2, 3)
GEMV_IQ3_DQ3_ENTRY(iq3_xxs, 8, c, 8, 1, 2)

// Q4-14b / Q4-14c: astral_gemv_nvfp4's arithmetic for r <= 4 slots (sl) of expert e that share each weight load: per
// slot the same lane split, order and reduction, so each output is that kernel's bit for bit.
__device__ __forceinline__ void nvfp4_slots4(const u8* __restrict__ wq, const u8* __restrict__ wd, const float* __restrict__ x,
                                             float* __restrict__ y, unsigned N, unsigned K, unsigned x_stride, const unsigned (&sl)[4],
                                             unsigned r, unsigned n, unsigned lane, const float* __restrict__ mat_scale, unsigned e) {
    float acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = 0.0f;
    for (unsigned sb = lane; sb < (K >> 4); sb += 32u) {
        const uint2 q = __ldg(reinterpret_cast<const uint2*>(wq) + sb);
        const float d = ue4m3_half(__ldg(wd + sb));
        const unsigned w2[2] = {q.x, q.y};
        float wl[8], wh[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned byte = (w2[j >> 2] >> ((j & 3) * 8)) & 0xffu;
            wl[j] = e2m1_doubled(byte & 0xfu);   // element j
            wh[j] = e2m1_doubled(byte >> 4);     // element j + 8
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((unsigned)i < r) {
                const float* xb = x + (u64)sl[i] * x_stride + (u64)sb * 16u;
                const float4 lo0 = __ldg(reinterpret_cast<const float4*>(xb));
                const float4 lo1 = __ldg(reinterpret_cast<const float4*>(xb) + 1);
                const float4 hi0 = __ldg(reinterpret_cast<const float4*>(xb) + 2);
                const float4 hi1 = __ldg(reinterpret_cast<const float4*>(xb) + 3);
                const float lo[8] = {lo0.x, lo0.y, lo0.z, lo0.w, lo1.x, lo1.y, lo1.z, lo1.w};
                const float hi[8] = {hi0.x, hi0.y, hi0.z, hi0.w, hi1.x, hi1.y, hi1.z, hi1.w};
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    p = fmaf(wl[j], lo[j], p);
                    p = fmaf(wh[j], hi[j], p);
                }
                acc[i] = fmaf(d, p, acc[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if ((unsigned)i < r) {
            float a = acc[i];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) y[(u64)sl[i] * N + n] = mat_scale ? a * mat_scale[e] : a;
        }
    }
}

// Q4-14b: astral_gemv_nvfp4 over routed slots (ids) for launches of at most 64 slots (a verify). The slots that chose
// the same expert share each weight load: block (x, s) works only when s is the first slot of its (clamped) expert, and
// then computes every slot of that expert, up to 4 per pass (64 registers, 4 blocks per SM), with nvfp4_slots4.
extern "C" __global__ void __launch_bounds__(256, 4) astral_gemv_nvfp4_grouped(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y, unsigned N,
    unsigned K, u64 mat_qs, u64 mat_aux, unsigned x_stride, const int* __restrict__ ids, const float* __restrict__ mat_scale,
    unsigned n_mats, unsigned slots) { PDL_WAIT();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= N) return;
    const unsigned s = blockIdx.y, top = n_mats - 1u;
    const unsigned e = min((unsigned)ids[s], top);
    const bool in_a = lane < slots && min((unsigned)ids[lane], top) == e;
    const bool in_b = lane + 32u < slots && min((unsigned)ids[lane + 32u], top) == e;
    u64 m = (u64)__ballot_sync(0xffffffffu, in_a) | ((u64)__ballot_sync(0xffffffffu, in_b) << 32);
    if ((unsigned)(__ffsll((long long)m) - 1) != s) return;  // not the first slot of e
    const u8* wq = qs + e * mat_qs + (u64)n * (K >> 1);
    const u8* wd = aux + e * mat_aux + (u64)n * (K >> 4);
    while (m) {
        unsigned sl[4], r = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (m) { sl[i] = (unsigned)(__ffsll((long long)m) - 1); m &= m - 1ull; r = (unsigned)i + 1u; } else { sl[i] = sl[0]; }
        }
        nvfp4_slots4(wq, wd, x, y, N, K, x_stride, sl, r, n, lane, mat_scale, e);
    }
}

// Q4-14c: the routed slots of a launch sorted by (clamped) expert: order[start[e] .. start[e + 1]) lists the slots of
// expert e, in no particular order (a slot's output does not depend on the slots it shares a pass with). One block of
// 1024 threads, n_mats <= 1024.
extern "C" __global__ void __launch_bounds__(1024) astral_moe_sort_slots(const int* __restrict__ ids, unsigned slots, unsigned n_mats,
                                                                          int* __restrict__ order, int* __restrict__ start) { PDL_WAIT();
    __shared__ unsigned cnt[1024], base[1024];
    const unsigned top = n_mats - 1u;
    for (unsigned e = threadIdx.x; e < n_mats; e += blockDim.x) cnt[e] = 0u;
    __syncthreads();
    for (unsigned s = threadIdx.x; s < slots; s += blockDim.x) atomicAdd(&cnt[min((unsigned)ids[s], top)], 1u);
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned a = 0u;
        for (unsigned e = 0; e < n_mats; ++e) { base[e] = a; start[e] = (int)a; a += cnt[e]; cnt[e] = 0u; }
        start[n_mats] = (int)a;
    }
    __syncthreads();
    for (unsigned s = threadIdx.x; s < slots; s += blockDim.x) {
        const unsigned e = min((unsigned)ids[s], top);
        order[base[e] + atomicAdd(&cnt[e], 1u)] = (int)s;
    }
}

// Q4-14c: astral_gemv_nvfp4 over routed slots sorted by astral_moe_sort_slots (a prefill launch): block (x, e) computes
// every slot of expert e, up to 4 per pass, with nvfp4_slots4. Indices are clamped to the launch's slots.
extern "C" __global__ void __launch_bounds__(256, 4) astral_gemv_nvfp4_sorted(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x, float* __restrict__ y, unsigned N,
    unsigned K, u64 mat_qs, u64 mat_aux, unsigned x_stride, const int* __restrict__ order, const int* __restrict__ start,
    const float* __restrict__ mat_scale, unsigned slots) { PDL_WAIT();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= N) return;
    const unsigned e = blockIdx.y;
    const unsigned end = min((unsigned)start[e + 1], slots), b = min((unsigned)start[e], end);
    if (b == end) return;
    const u8* wq = qs + e * mat_qs + (u64)n * (K >> 1);
    const u8* wd = aux + e * mat_aux + (u64)n * (K >> 4);
    for (unsigned i0 = b; i0 < end; i0 += 4u) {
        const unsigned r = min(4u, end - i0);
        unsigned sl[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) sl[i] = min((unsigned)order[min(i0 + (unsigned)i, end - 1u)], slots - 1u);
        nvfp4_slots4(wq, wd, x, y, N, K, x_stride, sl, r, n, lane, mat_scale, e);
    }
}

// =============================================================================================
// int8-activation path (decode fast path). Activations are quantised per 32 values to int8
// with d = amax / 127 (llama.cpp's q8_1 scheme, as used by its MMVQ kernels), then Q8_0 and
// NVFP4 weights are multiplied with dp4a: 4 multiply-adds per instruction, 16-byte weight loads
// issued ahead of use. Mirrored by Gemv::{quantize, launch_q} in crates/kernels/src/ops.rs.

// One warp per 32-value block; total_blocks = slots * K / 32. Also writes the f16 copy of x when
// xh is non-null (the plane the prefill tensor-core GEMM reads).
extern "C" __global__ void __launch_bounds__(256) astral_quantize_x_q8(const float* __restrict__ x, signed char* __restrict__ xq,
                                                                        float* __restrict__ xd, __half* __restrict__ xh, unsigned K,
                                                                        unsigned x_stride, unsigned total_blocks) { PDL_WAIT();
    const unsigned b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (b >= total_blocks) return;
    const unsigned per = K >> 5, s = b / per, kb = b - s * per;
    const float v = x[(u64)s * x_stride + kb * 32u + lane];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a * (1.0f / 127.0f);
    const int q = a == 0.0f ? 0 : __float2int_rn(v / d);
    xq[(u64)s * K + kb * 32u + lane] = (signed char)q;
    if (lane == 0) xd[b] = d;
    if (xh) xh[(u64)s * K + kb * 32u + lane] = __float2half_rn(v);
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

// =============================================================================================
// Several Q8_0 GEMVs with the same K in one launch (int8 activations): an attention layer's
// Q, gate, R, K and V projections. Each launch costs a few microseconds of ramp-up and tail;
// one launch over ~20 MB of weights instead of five keeps the memory system busy throughout.
// Blocks [start_i, start_{i+1}) compute matrix i, 8 rows per block.
#define MULTI_MAX 8
struct MultiQ8 {
    const u8* qs[MULTI_MAX];
    const u8* aux[MULTI_MAX];
    const signed char* xq[MULTI_MAX];
    const float* xd[MULTI_MAX];
    float* y[MULTI_MAX];
    unsigned n[MULTI_MAX];
    unsigned start[MULTI_MAX + 1];
    unsigned count;
};

extern "C" __global__ void __launch_bounds__(256) astral_gemv_q8_0_multi(MultiQ8 m, unsigned K) { PDL_WAIT();
    constexpr unsigned R = QShape<2>::R, G = QShape<2>::G;
    const unsigned bx = blockIdx.x;
    unsigned i = 0;
    while (i + 1 < m.count && bx >= m.start[i + 1]) ++i;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = ((bx - m.start[i]) * (blockDim.x >> 5) + warp) * R + lane / G;
    if (n >= m.n[i]) return;
    const unsigned sub = lane % G, mask = (G == 32u ? 0xffffffffu : ((1u << G) - 1u) << (lane & ~(G - 1u)));
    const float acc = q_dot<2, G, QShape<2>::U>(m.qs[i] + (u64)n * K, m.aux[i] + (u64)n * (K >> 5) * 2u,
                                           reinterpret_cast<const uint4*>(m.xq[i]), m.xd[i], K, sub, mask);
    if (sub == 0) m.y[i][n] = acc;
}

// The same for T tokens at once (speculative verification, draft blocks): every weight row is
// read once and multiplied with the T int8 activation rows of its matrix (row t at
// xq + t * K); matrix i writes y[i] + t * n[i] + row. T is a template parameter so the T
// accumulators stay in registers.
template <unsigned T>
__device__ __forceinline__ void q8_multi_t(const MultiQ8& m, unsigned K) {
    constexpr unsigned G = 32u, U = QShape<2>::U;
    const unsigned bx = blockIdx.x;
    unsigned i = 0;
    while (i + 1 < m.count && bx >= m.start[i + 1]) ++i;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x;
    const unsigned n = (bx - m.start[i]) * (blockDim.x >> 5) + warp;
    if (n >= m.n[i]) return;
    const unsigned sub = lane & 31u, units = K >> 4;
    const uint4* w = reinterpret_cast<const uint4*>(m.qs[i] + (u64)n * K);
    const u16* wd = reinterpret_cast<const u16*>(m.aux[i] + (u64)n * (K >> 5) * 2u);
    const uint4* xv = reinterpret_cast<const uint4*>(m.xq[i]);
    const float* xd = m.xd[i];
    float acc[T];
#pragma unroll
    for (unsigned t = 0; t < T; ++t) acc[t] = 0.0f;
    for (unsigned base = 0; base < units; base += G * U) {
        uint4 wv[U];
#pragma unroll
        for (unsigned j = 0; j < U; ++j) {
            const unsigned u = base + sub + G * j;
            if (u < units) wv[j] = __ldg(w + u);
        }
#pragma unroll
        for (unsigned j = 0; j < U; ++j) {
            const unsigned u = base + sub + G * j;
            if (u < units) {
                const float dw = __half2float(__ushort_as_half(__ldg(wd + (u >> 1))));
#pragma unroll
                for (unsigned t = 0; t < T; ++t) {
                    const uint4 a = __ldg(xv + (u64)t * units + u);
                    int sum = __dp4a((int)wv[j].x, (int)a.x, 0);
                    sum = __dp4a((int)wv[j].y, (int)a.y, sum);
                    sum = __dp4a((int)wv[j].z, (int)a.z, sum);
                    sum = __dp4a((int)wv[j].w, (int)a.w, sum);
                    acc[t] = fmaf((float)sum, dw * __ldg(xd + (u64)t * (K >> 5) + (u >> 1)), acc[t]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (sub == t) m.y[i][(u64)t * m.n[i] + n] = a;   // lane t stores token t
    }
}

// Tensor-core version for 1..8 tokens: int8 mma.sync m16n8k32 with the weights as A (16 rows x
// 32) and the T activation rows as B (32 x 8; columns >= T are zero). One Q8_0 scale block is
// exactly one k-step, so each step's int32 result is scaled by (weight scale x activation scale)
// into f32 accumulators. A block is 4 warps on the same 16 rows, each taking a quarter of K;
// the partial sums are added in shared memory. Same MultiQ8 as above (blocks per matrix =
// ceil(n / 16)); y_i[t * n_i + row].
__device__ __forceinline__ void mma_s8_16832(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}

extern "C" __global__ void __launch_bounds__(128) astral_gemv_q8_0_multi_mma(MultiQ8 m, unsigned K, unsigned T) { PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned bx = blockIdx.x;
    unsigned i = 0;
    while (i + 1 < m.count && bx >= m.start[i + 1]) ++i;
    const unsigned N = m.n[i], row0 = (bx - m.start[i]) * 16u;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, tg = lane & 3u;
    const unsigned KB = K >> 5;
    const unsigned r0 = min(row0 + g, N - 1u), r1 = min(row0 + g + 8u, N - 1u);
    const unsigned char* w0 = m.qs[i] + (u64)r0 * K + tg * 4u;
    const unsigned char* w1 = m.qs[i] + (u64)r1 * K + tg * 4u;
    const u16* s0 = reinterpret_cast<const u16*>(m.aux[i]) + (u64)r0 * KB;
    const u16* s1 = reinterpret_cast<const u16*>(m.aux[i]) + (u64)r1 * KB;
    const bool tok_ok = g < T;
    const signed char* xb = m.xq[i] + (u64)min(g, T - 1u) * K + tg * 4u;
    const unsigned t0 = tg * 2u, t1 = tg * 2u + 1u;
    const float* xd0 = m.xd[i] + (u64)min(t0, T - 1u) * KB;
    const float* xd1 = m.xd[i] + (u64)min(t1, T - 1u) * KB;
    const bool ok0 = t0 < T, ok1 = t1 < T;
    const unsigned kb0 = warp * KB / 4u, kb1 = (warp + 1u) * KB / 4u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr unsigned U = 4;
    for (unsigned kb = kb0; kb < kb1; kb += U) {
        unsigned a[U][4], b[U][2];
        float ws0[U], ws1[U], xs0[U], xs1[U];
#pragma unroll
        for (unsigned u = 0; u < U; ++u) {
            const unsigned k = min(kb + u, kb1 - 1u);
            const unsigned off = k * 32u;
            a[u][0] = __ldg(reinterpret_cast<const unsigned*>(w0 + off));
            a[u][1] = __ldg(reinterpret_cast<const unsigned*>(w1 + off));
            a[u][2] = __ldg(reinterpret_cast<const unsigned*>(w0 + off + 16u));
            a[u][3] = __ldg(reinterpret_cast<const unsigned*>(w1 + off + 16u));
            b[u][0] = tok_ok ? __ldg(reinterpret_cast<const unsigned*>(xb + off)) : 0u;
            b[u][1] = tok_ok ? __ldg(reinterpret_cast<const unsigned*>(xb + off + 16u)) : 0u;
            ws0[u] = __half2float(__ushort_as_half(__ldg(s0 + k)));
            ws1[u] = __half2float(__ushort_as_half(__ldg(s1 + k)));
            xs0[u] = ok0 ? __ldg(xd0 + k) : 0.0f;
            xs1[u] = ok1 ? __ldg(xd1 + k) : 0.0f;
        }
#pragma unroll
        for (unsigned u = 0; u < U; ++u) {
            if (kb + u < kb1) {
                int c[4];
                mma_s8_16832(c, a[u], b[u][0], b[u][1]);
                acc[0] = fmaf((float)c[0], ws0[u] * xs0[u], acc[0]);
                acc[1] = fmaf((float)c[1], ws0[u] * xs1[u], acc[1]);
                acc[2] = fmaf((float)c[2], ws1[u] * xs0[u], acc[2]);
                acc[3] = fmaf((float)c[3], ws1[u] * xs1[u], acc[3]);
            }
        }
    }
    __shared__ float red[4][32][4];
#pragma unroll
    for (int e = 0; e < 4; ++e) red[warp][lane][e] = acc[e];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = red[0][lane][e] + red[1][lane][e] + red[2][lane][e] + red[3][lane][e];
        const unsigned ra = row0 + g, rb = row0 + g + 8u;
        float* y = m.y[i];
        if (ra < N && ok0) y[(u64)t0 * N + ra] = acc[0];
        if (ra < N && ok1) y[(u64)t1 * N + ra] = acc[1];
        if (rb < N && ok0) y[(u64)t0 * N + rb] = acc[2];
        if (rb < N && ok1) y[(u64)t1 * N + rb] = acc[3];
    }
#endif
}

#define Q8_MULTI_T_ENTRY(T) \
    extern "C" __global__ void __launch_bounds__(256) astral_gemv_q8_0_multi_t##T(MultiQ8 m, unsigned K) { PDL_WAIT(); q8_multi_t<T>(m, K); }
Q8_MULTI_T_ENTRY(1)
Q8_MULTI_T_ENTRY(2)
Q8_MULTI_T_ENTRY(3)
Q8_MULTI_T_ENTRY(4)
Q8_MULTI_T_ENTRY(5)
Q8_MULTI_T_ENTRY(6)
Q8_MULTI_T_ENTRY(7)
Q8_MULTI_T_ENTRY(8)

// =============================================================================================
// Grouped int8-activation GEMM for prefill: work item i = (matrix e, up to NB activation rows
// xi[], output rows yi[]); every weight row is loaded once and multiplied with all of the
// item's activations. Dense layers use items of consecutive tokens; MoE layers group the
// (token, expert) pairs by expert. Indices are clamped to x_rows / y_rows on the device.
// grid = (row tiles, n_items), 256 threads. Mirrored by Gemv::launch_items in ops.rs.
#define NB 8
struct QItem {
    unsigned e, n, xi[NB], yi[NB];
};

__device__ __forceinline__ uint4 ld_stream16(const void* p);   // below: L1::no_allocate

template <int WT, unsigned NBT = NB>
__device__ __forceinline__ void gemm_items(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                           const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                           u64 mat_aux, const QItem* __restrict__ items, unsigned x_rows, unsigned y_rows,
                                           const float* __restrict__ mat_scale, unsigned n_mats) {
    constexpr unsigned R = QShape<WT>::R, G = QShape<WT>::G, U = 4;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = (blockIdx.x * (blockDim.x >> 5) + warp) * R + lane / G;
    if (n >= N) return;
    const unsigned sub = lane % G, mask = (G == 32u ? 0xffffffffu : ((1u << G) - 1u) << (lane & ~(G - 1u)));
    const QItem& it = items[blockIdx.y];
    const unsigned e = min(it.e, n_mats - 1u), cnt = min(it.n, NBT);
    if (cnt == 0) return;   // unused work item (device-built lists end with empty ones)
    unsigned xr[NBT];
#pragma unroll
    for (unsigned b = 0; b < NBT; ++b) xr[b] = min(it.xi[b], x_rows - 1u);
    float acc[NBT];
#pragma unroll
    for (unsigned b = 0; b < NBT; ++b) acc[b] = 0.0f;
    if constexpr (WT == 2) {    // Q8_0: unit = 16 weights
        const unsigned units = K >> 4;
        const uint4* w = reinterpret_cast<const uint4*>(qs + e * mat_qs + (u64)n * K);
        const u16* wd = reinterpret_cast<const u16*>(aux + e * mat_aux) + (u64)n * (K >> 5);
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
                    const float dw = __half2float(__ushort_as_half(__ldg(wd + (u >> 1))));
#pragma unroll
                    for (unsigned b = 0; b < NBT; ++b) {
                        if (b < cnt) {
                            const uint4 a = __ldg(reinterpret_cast<const uint4*>(xq + (u64)xr[b] * K) + u);
                            int sum = __dp4a((int)wv[i].x, (int)a.x, 0);
                            sum = __dp4a((int)wv[i].y, (int)a.y, sum);
                            sum = __dp4a((int)wv[i].z, (int)a.z, sum);
                            sum = __dp4a((int)wv[i].w, (int)a.w, sum);
                            acc[b] = fmaf((float)sum, dw * __ldg(xd + (u64)xr[b] * (K >> 5) + (u >> 1)), acc[b]);
                        }
                    }
                }
            }
        }
    } else {                    // NVFP4: unit = 32 weights
        const unsigned units = K >> 5;
        const uint4* w = reinterpret_cast<const uint4*>(qs + e * mat_qs + (u64)n * (K >> 1));
        const u16* wd = reinterpret_cast<const u16*>(aux + e * mat_aux + (u64)n * (K >> 4));
        for (unsigned base = 0; base < units; base += G * U) {
            uint4 wv[U];
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + sub + G * i;
                if (u < units) wv[i] = ld_stream16(w + u);
            }
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + sub + G * i;
                if (u < units) {
                    const int2 a0 = table16((int)wv[i].x, k_e2m1x2), a1 = table16((int)wv[i].y, k_e2m1x2);
                    const int2 b0 = table16((int)wv[i].z, k_e2m1x2), b1 = table16((int)wv[i].w, k_e2m1x2);
                    const unsigned sc = __ldg(wd + u);
                    const float2 d2 = __half22float2(__halves2half2(__ushort_as_half((unsigned short)((sc & 0xffu) << 7)),
                                                                    __ushort_as_half((unsigned short)((sc >> 8) << 7))));
#pragma unroll
                    for (unsigned b = 0; b < NBT; ++b) {
                        if (b < cnt) {
                            const uint4* xv = reinterpret_cast<const uint4*>(xq + (u64)xr[b] * K);
                            const uint4 x0 = __ldg(xv + 2u * u), x1 = __ldg(xv + 2u * u + 1u);
                            int s0 = __dp4a(a0.x, (int)x0.x, 0);
                            s0 = __dp4a(a1.x, (int)x0.y, s0);
                            s0 = __dp4a(a0.y, (int)x0.z, s0);
                            s0 = __dp4a(a1.y, (int)x0.w, s0);
                            int s1 = __dp4a(b0.x, (int)x1.x, 0);
                            s1 = __dp4a(b1.x, (int)x1.y, s1);
                            s1 = __dp4a(b0.y, (int)x1.z, s1);
                            s1 = __dp4a(b1.y, (int)x1.w, s1);
                            acc[b] = fmaf(fmaf((float)s0, d2.x, (float)s1 * d2.y), __ldg(xd + (u64)xr[b] * (K >> 5) + u), acc[b]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (unsigned b = 0; b < NBT; ++b) acc[b] *= 128.0f;
    }
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
#pragma unroll
    for (unsigned b = 0; b < NBT; ++b) {
        float a = acc[b];
#pragma unroll
        for (unsigned o = G / 2; o > 0; o >>= 1) a += __shfl_xor_sync(mask, a, o);
        if (sub == 0 && b < cnt) y[(u64)min(it.yi[b], y_rows - 1u) * N + n] = a * ms;
    }
}

#define GEMM_ITEMS_ENTRY(NAME, WT)                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,                  \
        const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,       \
        const QItem* __restrict__ items, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale,     \
        unsigned n_mats) { PDL_WAIT();                                                                                          \
        gemm_items<WT>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, items, x_rows, y_rows, mat_scale, n_mats);        \
    }
GEMM_ITEMS_ENTRY(astral_gemm_q8_0_items, 2)
GEMM_ITEMS_ENTRY(astral_gemm_nvfp4_items, 3)

// K25: the decode form of astral_gemm_nvfp4_items. With one token every work item holds one row,
// so one accumulator does: the per-row arithmetic (8 lanes a row, lane sub takes units sub + 8 j
// in order, the same shuffle reduction) is that of gemm_items<3>, bit for bit. Fewer registers
// and 6 warps a block let a 2304-row matrix run as 96 x 8 = 768 blocks, one wave of 6 per SM on
// a 128-SM GPU (the 8-row form needs 80 registers: 3 blocks of 8 warps per SM, 1.5 waves).
// Mirrored by Gemv::launch_items1 in ops.rs.
extern "C" __global__ void __launch_bounds__(192, 6) astral_gemm_nvfp4_items1(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
    const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,
    const QItem* __restrict__ items, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale,
    unsigned n_mats) { PDL_WAIT();
    gemm_items<3, 1>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, items, x_rows, y_rows, mat_scale, n_mats);
}

// =============================================================================================
// Tensor-core int8 GEMM for prefill (mma.sync, sm_80+). Same maths as gemm_items: per 32-value
// activation block, an integer dot of weights and int8 activations, scaled by both scales.
//   Q8_0:  mma m16n8k32 s8 per 32-wide weight block (one weight scale per block)
//   NVFP4: mma m16n8k16 s8 per 16-wide sub-block (E2M1 nibbles decoded to int8 in registers)
// A warp computes 16 weight rows x up to 64 tokens (8 n-tiles), so each weight fragment is
// loaded once per 64 tokens; 8 warps per block cover 128 rows. Work item i (3 words: matrix e,
// start, count <= 64) takes activation rows xidx[start..+count] to output rows yidx[..].
// N % 16 == 0, K % 32 == 0 (K % 64 for NVFP4). All indices are clamped on the device.
// grid = (ceil(N / 128), n_items), 256 threads. Mirrored by Gemv::launch_mma in ops.rs.
#define MMA_TOK 64

// (float)c for |c| < 2^22 without I2F (a quarter of the FMA rate on sm_89): c added to the bits of 1.5 * 2^23, whose ulp is 1,
// then 1.5 * 2^23 subtracted, both exact, so the value is that of (float)c.
__device__ __forceinline__ float i2f_small(int c) { return __int_as_float(0x4B400000 + c) - 12582912.0f; }
__device__ __forceinline__ void mma_k32(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}
__device__ __forceinline__ void mma_k16(int (&c)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}
// The int8 products with the accumulator starting at the bits of 1.5 * 2^23 (0x4B400000) instead of 0: the integer sum is the same,
// so c holds what i2f_small adds before its subtraction, and m2f(c) == i2f_small(c - 0x4B400000) bit for bit without the four
// integer adds per mma (the int8 GEMMs' epilogues are issue-bound: ncu7 t128s 2.3 IPC).
#define I2F_MAGIC 0x4B400000
__device__ __forceinline__ float m2f(int c) { return __int_as_float(c) - 12582912.0f; }
__device__ __forceinline__ void mma_k32m(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(I2F_MAGIC), "r"(I2F_MAGIC), "r"(I2F_MAGIC), "r"(I2F_MAGIC));
}
__device__ __forceinline__ void mma_k16m(int (&c)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(I2F_MAGIC), "r"(I2F_MAGIC), "r"(I2F_MAGIC), "r"(I2F_MAGIC));
}

template <int WT>
__device__ __forceinline__ void gemm_mma(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                         const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                         u64 mat_aux, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
                                         const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,
                                         const float* __restrict__ mat_scale, unsigned n_mats) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned row0 = blockIdx.x * 128u + warp * 16u;
    if (row0 >= N) return;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)MMA_TOK), idx_len - start);
    if (count == 0) return;
    const unsigned ntiles = (count + 7u) / 8u;
    // B-fragment token (column g of each n-tile) and C-fragment tokens (columns 2t, 2t+1).
    unsigned xb[8], xc0[8], xc1[8];
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        const unsigned jb = min(nt * 8u + g, count - 1u), j0 = min(nt * 8u + 2u * t, count - 1u), j1 = min(nt * 8u + 2u * t + 1u, count - 1u);
        xb[nt] = min(xidx[start + jb], x_rows - 1u);
        xc0[nt] = min(xidx[start + j0], x_rows - 1u);
        xc1[nt] = min(xidx[start + j1], x_rows - 1u);
    }
    float acc[8][4];
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    const unsigned kb32 = K >> 5;
    const unsigned r_lo = row0 + g, r_hi = row0 + g + 8u;
    if constexpr (WT == 2) {
        const u8* w = qs + e * mat_qs;
        const u16* wd = reinterpret_cast<const u16*>(aux + e * mat_aux);
        for (unsigned kb = 0; kb < kb32; ++kb) {
            const u8* wl = w + (u64)r_lo * K + kb * 32u + 4u * t;
            const u8* wh = w + (u64)r_hi * K + kb * 32u + 4u * t;
            const unsigned a0 = __ldg(reinterpret_cast<const unsigned*>(wl)), a2 = __ldg(reinterpret_cast<const unsigned*>(wl + 16));
            const unsigned a1 = __ldg(reinterpret_cast<const unsigned*>(wh)), a3 = __ldg(reinterpret_cast<const unsigned*>(wh + 16));
            const float d_lo = __half2float(__ushort_as_half(__ldg(wd + (u64)r_lo * kb32 + kb)));
            const float d_hi = __half2float(__ushort_as_half(__ldg(wd + (u64)r_hi * kb32 + kb)));
#pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                if (nt < ntiles) {
                    const signed char* xr = xq + (u64)xb[nt] * K + kb * 32u + 4u * t;
                    const unsigned b0 = __ldg(reinterpret_cast<const unsigned*>(xr)), b1 = __ldg(reinterpret_cast<const unsigned*>(xr + 16));
                    int c[4];
                    mma_k32(c, a0, a1, a2, a3, b0, b1);
                    const float x0 = __ldg(xd + (u64)xc0[nt] * kb32 + kb), x1 = __ldg(xd + (u64)xc1[nt] * kb32 + kb);
                    acc[nt][0] = fmaf((float)c[0], d_lo * x0, acc[nt][0]);
                    acc[nt][1] = fmaf((float)c[1], d_lo * x1, acc[nt][1]);
                    acc[nt][2] = fmaf((float)c[2], d_hi * x0, acc[nt][2]);
                    acc[nt][3] = fmaf((float)c[3], d_hi * x1, acc[nt][3]);
                }
            }
        }
    } else {
        // NVFP4 rows: K/2 bytes, sub-block sb (16 values) = 8 bytes: low nibble = value j,
        // high nibble = value j + 8. A-fragment columns 4t..4t+3 of a sub-block are the low
        // (t < 2) or high (t >= 2) nibbles of the sub-block's word (t & 1).
        const u8* w = qs + e * mat_qs;
        const u8* wd = aux + e * mat_aux;
        const unsigned ksb = K >> 4;
        for (unsigned sb = 0; sb < ksb; ++sb) {
            const unsigned wl = __ldg(reinterpret_cast<const unsigned*>(w + (u64)r_lo * (K >> 1) + sb * 8u) + (t & 1u));
            const unsigned wh = __ldg(reinterpret_cast<const unsigned*>(w + (u64)r_hi * (K >> 1) + sb * 8u) + (t & 1u));
            const int2 tl = table16((int)wl, k_e2m1x2), th = table16((int)wh, k_e2m1x2);
            const unsigned a0 = (unsigned)(t < 2u ? tl.x : tl.y), a1 = (unsigned)(t < 2u ? th.x : th.y);
            // Canonical UE4M3 as f16 bits x << 7 (= value * 2^-8); the 2^8 * 0.5 comes at the end.
            const float d_lo = __half2float(__ushort_as_half((unsigned short)((unsigned)__ldg(wd + (u64)r_lo * ksb + sb) << 7)));
            const float d_hi = __half2float(__ushort_as_half((unsigned short)((unsigned)__ldg(wd + (u64)r_hi * ksb + sb) << 7)));
            const unsigned kb = sb >> 1;
#pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                if (nt < ntiles) {
                    const unsigned b0 = __ldg(reinterpret_cast<const unsigned*>(xq + (u64)xb[nt] * K + sb * 16u + 4u * t));
                    int c[4];
                    mma_k16(c, a0, a1, b0);
                    const float x0 = __ldg(xd + (u64)xc0[nt] * kb32 + kb), x1 = __ldg(xd + (u64)xc1[nt] * kb32 + kb);
                    acc[nt][0] = fmaf((float)c[0], d_lo * x0, acc[nt][0]);
                    acc[nt][1] = fmaf((float)c[1], d_lo * x1, acc[nt][1]);
                    acc[nt][2] = fmaf((float)c[2], d_hi * x0, acc[nt][2]);
                    acc[nt][3] = fmaf((float)c[3], d_hi * x1, acc[nt][3]);
                }
            }
        }
#pragma unroll
        for (unsigned nt = 0; nt < 8; ++nt) { acc[nt][0] *= 128.0f; acc[nt][1] *= 128.0f; acc[nt][2] *= 128.0f; acc[nt][3] *= 128.0f; }
    }
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        if (nt < ntiles) {
            const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
            if (j0 < count) {
                float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
                yr[r_lo] = acc[nt][0] * ms;
                yr[r_hi] = acc[nt][2] * ms;
            }
            if (j1 < count) {
                float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
                yr[r_lo] = acc[nt][1] * ms;
                yr[r_hi] = acc[nt][3] * ms;
            }
        }
    }
}

#define GEMM_MMA_ENTRY(NAME, WT)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,                  \
        const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,       \
        const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,   \
        unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT(); \
        gemm_mma<WT>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows,       \
                     mat_scale, n_mats);                                                                            \
    }
GEMM_MMA_ENTRY(astral_gemm_q8_0_mma, 2)
GEMM_MMA_ENTRY(astral_gemm_nvfp4_mma, 3)

// =============================================================================================
// Tensor-core int8 GEMM v2 (prefill): same maths and work items as gemm_mma, but staged through
// shared memory with a 4-stage cp.async pipeline (16-byte coalesced copies, activation rows
// gathered by xidx), so the next stages' loads are always in flight while the MMAs run.
// Block = 4 warps = 64 weight rows x 64 tokens; each stage covers 64 values of K.
// Requires N % 64 == 0 and K % 64 == 0. grid = (N / 64, n_items), 128 threads.
#define G2_STAGES 4
#define G2_ROWS 64
#define G2_ROWB 80   // padded smem row: 64 data bytes + 16 (conflict-free fragment reads)
#define G2_AROWB_FP4 48   // NVFP4 A row: 32 packed bytes + 16

__device__ __forceinline__ void cp_async16(void* smem, const void* g) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(g));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* g) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(g));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* g) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(g));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

template <int WT>
struct G2Stage {
    static constexpr unsigned A_BYTES = G2_ROWS * (WT == 2 ? G2_ROWB : G2_AROWB_FP4);
    static constexpr unsigned DA_BYTES = G2_ROWS * 4;   // Q8_0: 2 f16 / row; NVFP4: 4 UE4M3 / row
    unsigned char a[A_BYTES];
    unsigned char da[DA_BYTES];
    signed char b[MMA_TOK * G2_ROWB];
    float db[MMA_TOK * 2];
};

template <int WT>
__device__ __forceinline__ void gemm_mma2(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                          const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                          u64 mat_aux, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
                                          const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,
                                          const float* __restrict__ mat_scale, unsigned n_mats) {
    __shared__ __align__(16) G2Stage<WT> sm[G2_STAGES];
    __shared__ unsigned xrow[MMA_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G2_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)MMA_TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    if (tid < MMA_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned ntiles = (count + 7u) / 8u;
    const unsigned kb32 = K >> 5;
    const u8* wbase = qs + e * mat_qs;
    const u8* abase = aux + e * mat_aux;
    const unsigned KT = K / 64u;

    auto load = [&](unsigned stage, unsigned kt) {
        G2Stage<WT>& S = sm[stage];
        const unsigned k0 = kt * 64u;
        if constexpr (WT == 2) {
            for (unsigned c = tid; c < G2_ROWS * 4u; c += blockDim.x) {
                const unsigned r = c >> 2, part = c & 3u;
                cp_async16(S.a + r * G2_ROWB + part * 16u, wbase + (u64)(row0 + r) * K + k0 + part * 16u);
            }
            if (tid < G2_ROWS) cp_async4(S.da + tid * 4u, abase + ((u64)(row0 + tid) * kb32 + (k0 >> 5)) * 2u);
        } else {
            for (unsigned c = tid; c < G2_ROWS * 2u; c += blockDim.x) {
                const unsigned r = c >> 1, part = c & 1u;
                cp_async16(S.a + r * G2_AROWB_FP4 + part * 16u, wbase + (u64)(row0 + r) * (K >> 1) + (k0 >> 1) + part * 16u);
            }
            if (tid < G2_ROWS) cp_async4(S.da + tid * 4u, abase + (u64)(row0 + tid) * (K >> 4) + (k0 >> 4));
        }
        for (unsigned c = tid; c < MMA_TOK * 4u; c += blockDim.x) {
            const unsigned j = c >> 2, part = c & 3u;
            cp_async16(S.b + j * G2_ROWB + part * 16u, xq + (u64)xrow[j] * K + k0 + part * 16u);
        }
        if (tid >= 64u && tid < 64u + MMA_TOK) {
            const unsigned j = tid - 64u;
            cp_async8(S.db + j * 2u, xd + (u64)xrow[j] * kb32 + (k0 >> 5));
        }
    };

    float acc[8][4];
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

#pragma unroll
    for (unsigned s = 0; s < G2_STAGES - 1; ++s) {
        if (s < KT) load(s, s);
        cp_async_commit();
    }
    const unsigned rl = warp * 16u + g, rh = rl + 8u;   // this lane's rows within the tile
    for (unsigned kt = 0; kt < KT; ++kt) {
        cp_async_wait<G2_STAGES - 2>();
        __syncthreads();
        if (kt + G2_STAGES - 1 < KT) load((kt + G2_STAGES - 1) % G2_STAGES, kt + G2_STAGES - 1);
        cp_async_commit();
        const G2Stage<WT>& S = sm[kt % G2_STAGES];
        if constexpr (WT == 2) {
#pragma unroll
            for (unsigned kb = 0; kb < 2; ++kb) {
                const unsigned char* al = S.a + rl * G2_ROWB + kb * 32u + 4u * t;
                const unsigned char* ah = S.a + rh * G2_ROWB + kb * 32u + 4u * t;
                const unsigned a0 = *reinterpret_cast<const unsigned*>(al), a2 = *reinterpret_cast<const unsigned*>(al + 16);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(ah), a3 = *reinterpret_cast<const unsigned*>(ah + 16);
                const float d_lo = __half2float(reinterpret_cast<const __half*>(S.da)[rl * 2u + kb]);
                const float d_hi = __half2float(reinterpret_cast<const __half*>(S.da)[rh * 2u + kb]);
#pragma unroll
                for (unsigned nt = 0; nt < 8; ++nt) {
                    if (nt < ntiles) {
                        const signed char* br = S.b + (nt * 8u + g) * G2_ROWB + kb * 32u + 4u * t;
                        int c[4];
                        mma_k32(c, a0, a1, a2, a3, *reinterpret_cast<const unsigned*>(br), *reinterpret_cast<const unsigned*>(br + 16));
                        const float x0 = S.db[(nt * 8u + 2u * t) * 2u + kb], x1 = S.db[(nt * 8u + 2u * t + 1u) * 2u + kb];
                        acc[nt][0] = fmaf((float)c[0], d_lo * x0, acc[nt][0]);
                        acc[nt][1] = fmaf((float)c[1], d_lo * x1, acc[nt][1]);
                        acc[nt][2] = fmaf((float)c[2], d_hi * x0, acc[nt][2]);
                        acc[nt][3] = fmaf((float)c[3], d_hi * x1, acc[nt][3]);
                    }
                }
            }
        } else {
#pragma unroll
            for (unsigned sb = 0; sb < 4; ++sb) {
                const unsigned wl = *reinterpret_cast<const unsigned*>(S.a + rl * G2_AROWB_FP4 + sb * 8u + (t & 1u) * 4u);
                const unsigned wh = *reinterpret_cast<const unsigned*>(S.a + rh * G2_AROWB_FP4 + sb * 8u + (t & 1u) * 4u);
                const int2 tl = table16((int)wl, k_e2m1x2), th = table16((int)wh, k_e2m1x2);
                const unsigned a0 = (unsigned)(t < 2u ? tl.x : tl.y), a1 = (unsigned)(t < 2u ? th.x : th.y);
                const float d_lo = __half2float(__ushort_as_half((unsigned short)((unsigned)S.da[rl * 4u + sb] << 7)));
                const float d_hi = __half2float(__ushort_as_half((unsigned short)((unsigned)S.da[rh * 4u + sb] << 7)));
                const unsigned kb = sb >> 1;
#pragma unroll
                for (unsigned nt = 0; nt < 8; ++nt) {
                    if (nt < ntiles) {
                        const unsigned b0 = *reinterpret_cast<const unsigned*>(S.b + (nt * 8u + g) * G2_ROWB + sb * 16u + 4u * t);
                        int c[4];
                        mma_k16(c, a0, a1, b0);
                        const float x0 = S.db[(nt * 8u + 2u * t) * 2u + kb], x1 = S.db[(nt * 8u + 2u * t + 1u) * 2u + kb];
                        acc[nt][0] = fmaf((float)c[0], d_lo * x0, acc[nt][0]);
                        acc[nt][1] = fmaf((float)c[1], d_lo * x1, acc[nt][1]);
                        acc[nt][2] = fmaf((float)c[2], d_hi * x0, acc[nt][2]);
                        acc[nt][3] = fmaf((float)c[3], d_hi * x1, acc[nt][3]);
                    }
                }
            }
        }
    }
    cp_async_wait<0>();
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * (WT == 2 ? 1.0f : 128.0f);
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        if (nt < ntiles) {
            const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
            if (j0 < count) {
                float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
                yr[r_lo] = acc[nt][0] * ms;
                yr[r_hi] = acc[nt][2] * ms;
            }
            if (j1 < count) {
                float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
                yr[r_lo] = acc[nt][1] * ms;
                yr[r_hi] = acc[nt][3] * ms;
            }
        }
    }
}

#define GEMM_MMA2_ENTRY(NAME, WT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,                  \
        const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,       \
        const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,   \
        unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT(); \
        gemm_mma2<WT>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows,      \
                      mat_scale, n_mats);                                                                           \
    }
GEMM_MMA2_ENTRY(astral_gemm_q8_0_mma2, 2)
GEMM_MMA2_ENTRY(astral_gemm_nvfp4_mma2, 3)

// =============================================================================================
// Tensor-core GEMM v3 (prefill): weights dequantised to f16 in registers, f16 activations, f16
// mma m16n8k16 accumulating in f32 straight through K (no per-block rescaling). Same tiles,
// pipeline and work items as v2 (3 stages: the f16 activation tile is twice the int8 one).
//   NVFP4: an E2M1 nibble n as f16 bits ((n & 8) << 12) | ((n & 7) << 9) is its value * 2^-14
//          (normal and subnormal alike), and a canonical UE4M3 byte x as f16 bits x << 7 is its
//          value * 2^-8, so w = (nib * 2^14) * (scale * 2^8) is exact in f16.
//   Q8_0:  int8 b as f16 = (1024 + (b + 128)) - 1152 exactly, times the f16 block scale (one
//          f16 rounding, ~2^-11 relative: far below the int8-activation error it replaces).
__device__ __forceinline__ void mma_f16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#define G3_STAGES 3
#define G3_BROWH 72   // f16 activation smem row: 64 + 8 pad (conflict-free fragment reads)

template <int WT>
struct G3Stage {
    static constexpr unsigned A_BYTES = G2_ROWS * (WT == 2 ? G2_ROWB : G2_AROWB_FP4);
    unsigned char a[A_BYTES];
    unsigned char da[G2_ROWS * 4];
    __half b[MMA_TOK * G3_BROWH];
};

__device__ __forceinline__ unsigned nib2_to_h2(unsigned x) {   // x: nibbles at bits 0..3 and 8..11
    const unsigned y = (x & 0xfu) | ((x & 0xf00u) << 8);
    return ((y & 0x00080008u) << 12) | ((y & 0x00070007u) << 9);
}
__device__ __forceinline__ unsigned i8x2_to_h2(unsigned v) {   // v: two int8 in bits 0..15
    const unsigned x = v ^ 0x8080u;
    const unsigned b = ((x & 0xffu) | ((x & 0xff00u) << 8)) | 0x64006400u;
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&b), __float2half2_rn(1152.0f));
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ unsigned hmul2u(unsigned a, __half2 s) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), s);
    return *reinterpret_cast<const unsigned*>(&r);
}

template <int WT>
__device__ __forceinline__ void gemm_mma3(const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh,
                                          float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,
                                          const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
                                          const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,
                                          const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split,
                                          unsigned partial) {
    // blockIdx.z selects K stages [z * kt_per_split, ..): with more than one split the partial
    // sums are atomically added into y, which the caller has zeroed -- or, with `partial`, each
    // split stores into its own zeroed slice y + z * y_rows * N and astral_sum_splits_f32 adds the
    // slices in split order afterwards (bit-reproducible).
    __shared__ __align__(16) G3Stage<WT> sm[G3_STAGES];
    __shared__ unsigned xrow[MMA_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G2_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)MMA_TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    if (tid < MMA_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned ntiles = (count + 7u) / 8u;
    const unsigned kb32 = K >> 5;
    const u8* wbase = qs + e * mat_qs;
    const u8* abase = aux + e * mat_aux;
    const unsigned KT_ALL = K / 64u;
    const unsigned kt0 = blockIdx.z * kt_per_split;
    if (kt0 >= KT_ALL) return;
    const unsigned KT = min(kt_per_split, KT_ALL - kt0);
    const bool split = gridDim.z > 1 && !partial;
    if (partial) y += (u64)blockIdx.z * y_rows * N;

    auto load = [&](unsigned stage, unsigned ktl) {
        G3Stage<WT>& S = sm[stage];
        const unsigned kt = kt0 + ktl;
        const unsigned k0 = kt * 64u;
        if constexpr (WT == 2) {
            for (unsigned c = tid; c < G2_ROWS * 4u; c += blockDim.x) {
                const unsigned r = c >> 2, part = c & 3u;
                cp_async16(S.a + r * G2_ROWB + part * 16u, wbase + (u64)(row0 + r) * K + k0 + part * 16u);
            }
            if (tid < G2_ROWS) cp_async4(S.da + tid * 4u, abase + ((u64)(row0 + tid) * kb32 + (k0 >> 5)) * 2u);
        } else {
            for (unsigned c = tid; c < G2_ROWS * 2u; c += blockDim.x) {
                const unsigned r = c >> 1, part = c & 1u;
                cp_async16(S.a + r * G2_AROWB_FP4 + part * 16u, wbase + (u64)(row0 + r) * (K >> 1) + (k0 >> 1) + part * 16u);
            }
            if (tid < G2_ROWS) cp_async4(S.da + tid * 4u, abase + (u64)(row0 + tid) * (K >> 4) + (k0 >> 4));
        }
        // Only the tiles that are multiplied (count rounded up to 8 rows).
        for (unsigned c = tid; c < ntiles * 64u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * G3_BROWH + part * 8u, xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };

    float acc[8][4];
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
    for (unsigned s = 0; s < G3_STAGES - 1; ++s) {
        if (s < KT) load(s, s);
        cp_async_commit();
    }
    const unsigned rl = warp * 16u + g, rh = rl + 8u;
    const __half2 k14 = __float2half2_rn(16384.0f), k8 = __float2half2_rn(256.0f);
    for (unsigned kt = 0; kt < KT; ++kt) {
        cp_async_wait<G3_STAGES - 2>();
        __syncthreads();
        if (kt + G3_STAGES - 1 < KT) load((kt + G3_STAGES - 1) % G3_STAGES, kt + G3_STAGES - 1);
        cp_async_commit();
        const G3Stage<WT>& S = sm[kt % G3_STAGES];
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            unsigned a[4];
            if constexpr (WT == 2) {
                const unsigned kb = ks >> 1;
                const __half2 dl = __half2half2(reinterpret_cast<const __half*>(S.da)[rl * 2u + kb]);
                const __half2 dh = __half2half2(reinterpret_cast<const __half*>(S.da)[rh * 2u + kb]);
                const unsigned char* al = S.a + rl * G2_ROWB + ks * 16u + 2u * t;
                const unsigned char* ah = S.a + rh * G2_ROWB + ks * 16u + 2u * t;
                a[0] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al)), dl);
                a[1] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah)), dh);
                a[2] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al + 8)), dl);
                a[3] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah + 8)), dh);
            } else {
                // Sub-block ks: bytes 2t, 2t+1 give columns 2t, 2t+1 (low nibbles) and 2t+8, 2t+9 (high).
                const unsigned wl = *reinterpret_cast<const unsigned*>(S.a + rl * G2_AROWB_FP4 + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
                const unsigned wh = *reinterpret_cast<const unsigned*>(S.a + rh * G2_AROWB_FP4 + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
                const unsigned short sl = (unsigned short)((unsigned)S.da[rl * 4u + ks] << 7), sh = (unsigned short)((unsigned)S.da[rh * 4u + ks] << 7);
                const __half2 dl = __hmul2(__half2half2(__ushort_as_half(sl)), k8), dh = __hmul2(__half2half2(__ushort_as_half(sh)), k8);
                a[0] = hmul2u(hmul2u(nib2_to_h2(wl & 0x0f0fu), k14), dl);
                a[1] = hmul2u(hmul2u(nib2_to_h2(wh & 0x0f0fu), k14), dh);
                a[2] = hmul2u(hmul2u(nib2_to_h2((wl >> 4) & 0x0f0fu), k14), dl);
                a[3] = hmul2u(hmul2u(nib2_to_h2((wh >> 4) & 0x0f0fu), k14), dh);
            }
#pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                if (nt < ntiles) {
                    const __half* br = S.b + (nt * 8u + g) * G3_BROWH + ks * 16u + 2u * t;
                    mma_f16(acc[nt], a, *reinterpret_cast<const unsigned*>(br), *reinterpret_cast<const unsigned*>(br + 8));
                }
            }
        }
    }
    cp_async_wait<0>();
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        if (nt < ntiles) {
            const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
            if (j0 < count) {
                float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
                if (split) { atomicAdd(yr + r_lo, acc[nt][0] * ms); atomicAdd(yr + r_hi, acc[nt][2] * ms); }
                else { yr[r_lo] = acc[nt][0] * ms; yr[r_hi] = acc[nt][2] * ms; }
            }
            if (j1 < count) {
                float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
                if (split) { atomicAdd(yr + r_lo, acc[nt][1] * ms); atomicAdd(yr + r_hi, acc[nt][3] * ms); }
                else { yr[r_lo] = acc[nt][1] * ms; yr[r_hi] = acc[nt][3] * ms; }
            }
        }
    }
}

extern "C" __global__ void astral_zero_f32(float* __restrict__ y, u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) y[i] = 0.0f;
}

// y[i] = ws[0][i] + ws[1][i] + ... + ws[splits - 1][i], always in that order (slices n apart): the
// second half of a deterministic split-K GEMM.
extern "C" __global__ void astral_sum_splits_f32(const float* __restrict__ ws, float* __restrict__ y, u64 n, unsigned splits) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        float s = 0.0f;
        for (unsigned z = 0; z < splits; ++z) s += ws[(u64)z * n + i];
        y[i] = s;
    }
}

#define GEMM_MMA3_ENTRY(NAME, WT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh,                       \
        float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, \
        const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows,     \
        unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split, unsigned partial) { PDL_WAIT(); \
        gemm_mma3<WT>(qs, aux, xh, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, \
                      n_mats, kt_per_split, partial);                                                                        \
    }
GEMM_MMA3_ENTRY(astral_gemm_q8_0_mma3, 2)
GEMM_MMA3_ENTRY(astral_gemm_nvfp4_mma3, 3)

// Q4-17Q H2b step 2: the routed IQ experts of a prefill on tensor cores (P1 work items, f16 activations as
// gemm_mma3). Each 64-wide K stage is decoded into shared memory as f16 code values (the signed grid integers, IQ1_M's
// shifted by 1/8: all exact in f16) with one f32 scale per (row, 16-element unit). A k16 mma covers exactly one unit,
// so every unit's partial sum starts from zero and is added to the f32 accumulator times its scale:
// y = sum_u scale_u * (sum_{j in u} code_j * f16(x_j)), the GEMV's arithmetic with f16 activations and the tensor
// cores' summation order inside a unit. Lossy against astral_gemv_iq* (C1), like P1 against P0.
template <int F>
__device__ __forceinline__ void gemm_iq_mma(const u8* __restrict__ qs, const __half* __restrict__ xh, float* __restrict__ y,
                                            unsigned N, unsigned K, u64 mat_qs, const unsigned* __restrict__ items,
                                            const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
                                            unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats,
                                            unsigned kt_per_split, unsigned partial) {
    __shared__ __align__(16) __half sa[G2_ROWS * G3_BROWH];
    __shared__ float ssc[G2_ROWS * 4];
    __shared__ __align__(16) __half sb[MMA_TOK * G3_BROWH];
    __shared__ unsigned xrow[MMA_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G2_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)MMA_TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    if (tid < MMA_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned ntiles = (count + 7u) / 8u;
    const unsigned bpr = K >> 8;
    const u8* wbase = qs + e * mat_qs;
    const unsigned KT_ALL = K / 64u;
    const unsigned kt0 = blockIdx.z * kt_per_split;
    if (kt0 >= KT_ALL) return;
    const unsigned KT = min(kt_per_split, KT_ALL - kt0);
    const bool split = gridDim.z > 1 && !partial;
    if (partial) y += (u64)blockIdx.z * y_rows * N;
    float acc[8][4];
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    const unsigned rl = warp * 16u + g, rh = rl + 8u;
    for (unsigned ktl = 0; ktl < KT; ++ktl) {
        const unsigned k0 = (kt0 + ktl) * 64u;
        for (unsigned c = tid; c < ntiles * 64u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(sb + j * G3_BROWH + part * 8u, xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
        cp_async_commit();
        for (unsigned c = tid; c < G2_ROWS * 4u; c += blockDim.x) {
            const unsigned r = c >> 2, uu = c & 3u, u = (k0 >> 4) + uu;
            float w[16];
            const u8* rowp = wbase + (u64)(row0 + r) * bpr * IqBlock<F>::B;
            ssc[r * 4u + uu] = iq_unit<F>(rowp + (u >> 4) * IqBlock<F>::B, (u >> 1) & 7u, u & 1u, w);
            __half2* dst = reinterpret_cast<__half2*>(sa + r * G3_BROWH + uu * 16u);
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) dst[j] = __floats2half2_rn(w[2u * j], w[2u * j + 1u]);
        }
        cp_async_wait<0>();
        __syncthreads();
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            unsigned a[4];
            a[0] = *reinterpret_cast<const unsigned*>(sa + rl * G3_BROWH + ks * 16u + 2u * t);
            a[1] = *reinterpret_cast<const unsigned*>(sa + rh * G3_BROWH + ks * 16u + 2u * t);
            a[2] = *reinterpret_cast<const unsigned*>(sa + rl * G3_BROWH + ks * 16u + 2u * t + 8u);
            a[3] = *reinterpret_cast<const unsigned*>(sa + rh * G3_BROWH + ks * 16u + 2u * t + 8u);
            const float sl = ssc[rl * 4u + ks], sh = ssc[rh * 4u + ks];
#pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                if (nt < ntiles) {
                    const __half* br = sb + (nt * 8u + g) * G3_BROWH + ks * 16u + 2u * t;
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_f16(d, a, *reinterpret_cast<const unsigned*>(br), *reinterpret_cast<const unsigned*>(br + 8));
                    acc[nt][0] = fmaf(sl, d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(sl, d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(sh, d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(sh, d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        if (nt < ntiles) {
            const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
            if (j0 < count) {
                float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
                if (split) { atomicAdd(yr + r_lo, acc[nt][0] * ms); atomicAdd(yr + r_hi, acc[nt][2] * ms); }
                else { yr[r_lo] = acc[nt][0] * ms; yr[r_hi] = acc[nt][2] * ms; }
            }
            if (j1 < count) {
                float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
                if (split) { atomicAdd(yr + r_lo, acc[nt][1] * ms); atomicAdd(yr + r_hi, acc[nt][3] * ms); }
                else { yr[r_lo] = acc[nt][1] * ms; yr[r_hi] = acc[nt][3] * ms; }
            }
        }
    }
}

// Q4-21 (opt-in ASTRAL_Q4_IQ_S8=1): the routed IQ experts with one scale per 32 (IQ3_S, IQ3_XXS, IQ2_XXS) of a prefill on int8
// tensor cores, the work items of gemm_iq_mma (64 rows x up to 64 tokens per block, split K as there). The weights are decoded to
// their signed grid integers (|v| <= 62: exact in int8) with one f32 scale per 32 (the expression of iq_unit); the activations are
// the int8 values of astral_quantize_x_q8 (per-32 scale). Each 32-wide group is one m16n8k32 step whose integer sum, times
// (weight scale x activation scale), is added to the f32 sum in k order. Lossy against gemm_iq_mma by the activations' int8
// rounding (as ASTRAL_Q4_DENSE_S8 for the dense layers). Two stages in flight: the next stage's activations by cp.async and its
// raw weight fields in registers while the current stage runs; the grid and sign tables in shared memory.
// grid = (N / 64, items, splits), 128 threads; N % 64 == 0, K % 256 == 0.
#define IS8_LD 80   // int8 smem row: 64 + 16 pad (conflict-free 32-bit fragment loads)
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p);   // below
// Q4-21 (ASTRAL_Q4_IQ_RAW=1, RAW = true): the raw blocks reach shared memory whole, by coalesced 4-byte cp.async of each row's
// 256-value block (one copy per four 64-wide stages), and every thread decodes its row / group from there; without RAW each
// thread reads its fields straight from global memory (16 rows per warp request, 68% excess sectors in ncu1). The decoded values
// are the same, so the outputs are bit for bit those of RAW = false. The planes are padded by GemvMatrix::upload (16 bytes) so
// the last row's rounded-up copy stays in the allocation; IQ block bytes and every matrix offset are even (2-byte loads).
template <int F> struct IqRawLd { static constexpr unsigned W = ((IqBlock<F>::B + 6u) / 4u) | 1u; };   // odd: conflict-free rows
// NW (Q4-21 ASTRAL_Q4_IQ_W8=1, RAW only): 8 warps instead of 4, warps w and w + 4 sharing rows 16 (w % 4) .. + 15 and taking the
// first / second half of the token tiles: twice the warps per SM on the same shared memory (ncu2: 2 warps per scheduler, issue
// every 2.6 cycles). Every output is the same sequence of steps: the same bits. The decode stays with the first 128 threads.
// SWQ (Q4-21 ASTRAL_Q4_IQ_SWQ=1, RAW and 8 warps, no split K): a gate_up matrix ([gate I | up I] rows, N = 2 I); block x takes
// gate rows 32 x .. + 31 as its tile rows 0 - 31 and the matching up rows as 32 - 63, and instead of storing y it stores
// silu(gate) up quantised per 32 (int8, scale, f16 copy: astral_qw_swiglu_q8's values) into oq / od / oh, rows yidx: the same bits as
// the GEMM, then SwiGLU + quantise, without the f32 gate_up rows.
__device__ __forceinline__ float iq_silu(float x) { return x / (1.0f + expf(-x)); }   // qwen.cu's silu (same flags: the same bits)
// L4 (ASTRAL_Q4_PF_Y16=1): y stored as f16 (saturated at +-65504, NaN kept; no split-K, which adds into y atomically).
__device__ __forceinline__ void iq_ystore(float* p, float v, bool split) {
    if (split) atomicAdd(p, v);
    else *p = v;
}
__device__ __forceinline__ void iq_ystore(__half* p, float v, bool) { *p = __float2half_rn(v != v ? v : fminf(fmaxf(v, -65504.0f), 65504.0f)); }
template <int F, unsigned TOK, bool RAW = false, unsigned NW = 4u, bool SWQ = false, typename YT = float>
__device__ __forceinline__ void gemm_iq_s8(const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd,
                                           YT* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, const unsigned* __restrict__ items,
                                           const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
                                           unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats,
                                           unsigned kt_per_split, unsigned partial, signed char* __restrict__ oq = nullptr,
                                           float* __restrict__ od = nullptr, __half* __restrict__ oh = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) signed char sa[2][G2_ROWS][IS8_LD];
    // TOK 256 (Q4-21 ASTRAL_Q4_IQ_T256): the activation tiles (2 x 256 x 80 bytes) in dynamic shared memory (IQ_T256_SMEM in ops.rs),
    // beside the static arrays; up to 128 tokens they stay static.
    constexpr bool DYN = TOK > 128u;
    __shared__ __align__(16) signed char sb_s[DYN ? 1u : 2u][DYN ? 1u : TOK][IS8_LD];
    extern __shared__ __align__(16) unsigned char iq_dyn[];
    typedef signed char SbT[2][TOK][IS8_LD];
    SbT& sb = *reinterpret_cast<SbT*>(DYN ? static_cast<void*>(iq_dyn) : static_cast<void*>(&sb_s[0][0][0]));
    // H16 (Q4-21 ASTRAL_Q4_IQ_LB=1: IQ1_M, IQ2_XS, IQ2_S, raw blocks only): a scale per 16 weights, so each 32-group's product is two
    // k16 int8 mma (bytes 0 - 15 / 16 - 31 of the same ldmatrix fragments), each with its own scale.
    constexpr bool H16 = F == 4 || F == 6 || F == 7;
    static_assert(!H16 || RAW, "IQ1_M / IQ2_XS / IQ2_S int8: raw blocks only");
    __shared__ __align__(16) float ssc[2][G2_ROWS][H16 ? 4 : 2];
    __shared__ __align__(16) float sxd[2][2][TOK];   // [stage][32-group][token]
    __shared__ __align__(8) unsigned sgrid[512];   // IQ3_S: 512 entries; IQ3_XXS: 256; IQ2_XXS: 256 x 8 bytes
    __shared__ unsigned char ssig[128];
    __shared__ unsigned smask[16];   // 0xff in byte j where bit j of the index is set
    __shared__ unsigned xrow[TOK];
    constexpr unsigned RW = RAW ? IqRawLd<F>::W : 1u;
    __shared__ __align__(16) unsigned sraw[RAW ? G2_ROWS * RW : 1u];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G2_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    const unsigned KT_ALL = K / 64u;
    const unsigned kt0 = blockIdx.z * kt_per_split;
    if (kt0 >= KT_ALL) return;
    const unsigned KT = min(kt_per_split, KT_ALL - kt0);
    for (unsigned i = tid; i < TOK; i += blockDim.x) xrow[i] = min(xidx[start + min(i, count - 1u)], x_rows - 1u);
    if constexpr (!H16)
    for (unsigned i = tid; i < 512u; i += blockDim.x) {
        if constexpr (F == 9) sgrid[i] = iq3s_grid[i];
        else if constexpr (F == 8) { if (i < 256u) sgrid[i] = iq3xxs_grid[i]; }
        else sgrid[i] = (unsigned)(iq2xxs_grid[i >> 1] >> (32u * (i & 1u)));
    }
    if (tid < 128u) ssig[tid] = ksigns_iq2xs[tid];
    if (tid < 16u) smask[tid] = ((tid * 0x00204081u) & 0x01010101u) * 0xffu;
    __syncthreads();
    const unsigned ntiles = (count + 7u) / 8u, ntok = ntiles * 8u;
    const unsigned kb = K >> 5;
    const bool split = gridDim.z > 1 && !partial;
    if (partial) y += (u64)blockIdx.z * y_rows * N;
    // Decode task of this thread: row r of the tile, 32-group gg of the 64-wide stage; on 16 warps (DH 4) half dh of it (16 weights,
    // 256 decoding threads, as two 8-warp blocks have between them).
    constexpr unsigned DH = NW == 16u ? 4u : 2u, NP = 16u / DH;   // decoding threads per row; uint (4-weight) outputs per thread
    const unsigned dr = tid / DH, dg = (tid / (DH / 2u)) & 1u, dh = DH == 4u ? tid & 1u : 0u;
    // Tile row r's matrix row (SWQ: gate rows, then the matching up rows).
    const unsigned units = N >> 1;
    auto prow = [&](unsigned r) -> unsigned {
        if constexpr (SWQ) return r < 32u ? blockIdx.x * 32u + r : units + blockIdx.x * 32u + (r - 32u);
        else return row0 + r;
    };
    (void)units;
    const u8* drow = qs + e * mat_qs + (u64)prow(min(dr, G2_ROWS - 1u)) * (K >> 8) * IqBlock<F>::B;
    struct Raw { unsigned w0, w1, w2, w3, w4; };
    auto fetch = [&](unsigned kt) {
        const unsigned G = (kt0 + kt) * 2u + dg, gi = G & 7u;
        const u8* b = drow + (u64)(G >> 3) * IqBlock<F>::B;
        Raw w;
        if constexpr (RAW) {
            // This row's block in shared memory: the copy starts at the 4-byte word holding the block's first byte.
            const u8* s = reinterpret_cast<const u8*>(&sraw[dr * RW]) + ((unsigned)(size_t)b & 3u);
            auto s16 = [&](unsigned i) { return (unsigned)*reinterpret_cast<const unsigned short*>(s + i); };
            auto s32 = [&](unsigned i) { return s16(i) | (s16(i + 2u) << 16); };
            w.w0 = s16(0);
            w.w1 = s32(2u + 8u * gi);
            w.w2 = s32(6u + 8u * gi);
            if constexpr (F == 9) {
                w.w0 |= ((s[106u + (gi >> 1)] >> (4u * (gi & 1u))) & 0xfu) << 16;
                w.w3 = s[66u + gi];
                w.w4 = s32(74u + 4u * gi);
            } else if constexpr (F == 8) {
                w.w3 = s32(66u + 4u * gi);
                w.w4 = 0u;
            } else {
                w.w3 = w.w4 = 0u;
            }
            return w;
        }
        w.w0 = iq_u16(b, 0);
        w.w1 = iq_u32(b, 2u + 8u * gi);
        w.w2 = iq_u32(b, 6u + 8u * gi);
        if constexpr (F == 9) {
            w.w0 |= ((__ldg(b + 106u + (gi >> 1)) >> (4u * (gi & 1u))) & 0xfu) << 16;
            w.w3 = __ldg(b + 66u + gi);
            w.w4 = iq_u32(b, 74u + 4u * gi);
        } else if constexpr (F == 8) {
            w.w3 = iq_u32(b, 66u + 4u * gi);
            w.w4 = 0u;
        } else {
            w.w3 = w.w4 = 0u;
        }
        return w;
    };
    // RAW: the 64 rows' block of stage kt (whole 4-byte words from the one holding its first byte), coalesced along each row.
    const u8* wmat = qs + e * mat_qs;
    auto issue_raw = [&](unsigned kt) {
        const unsigned blk = (kt0 + kt) >> 2;
        for (unsigned c = tid; c < G2_ROWS * RW; c += blockDim.x) {
            const unsigned r = c / RW, wd = c - r * RW;
            const u8* src = wmat + ((u64)prow(r) * (K >> 8) + blk) * IqBlock<F>::B;
            cp_async4(&sraw[c], reinterpret_cast<const u8*>((size_t)src & ~(size_t)3) + 4u * wd);
        }
    };
    // Bytes of v negated where the nibble's bits are set: (v ^ 0xff) + 1 per byte, no carry since every grid byte is >= 1.
    auto sgn = [&](unsigned v, unsigned nib) {
        const unsigned m = smask[nib & 0xfu];
        return (v ^ m) + (m & 0x01010101u);
    };
    auto decode = [&](unsigned buf, const Raw& w) {
        unsigned o[NP];
        float sc;
        if constexpr (F == 9) {   // IQ3_S: 8 quads, 9-bit grid index (high bit from qh), sign nibbles
#pragma unroll
            for (unsigned pp = 0; pp < NP; ++pp) {
                const unsigned p = dh * NP + pp;
                const unsigned idx = (((p < 4u ? w.w1 : w.w2) >> (8u * (p & 3u))) & 0xffu) | (((w.w3 >> p) & 1u) << 8);
                o[pp] = sgn(sgrid[idx], w.w4 >> (4u * p));
            }
            sc = iq_f16(w.w0 & 0xffffu) * (float)(1u + 2u * (w.w0 >> 16));
        } else if constexpr (F == 8) {   // IQ3_XXS: 8 quads, 8-bit grid index, signs by 7-bit ksigns index per 8
#pragma unroll
            for (unsigned pp = 0; pp < NP; ++pp) {
                const unsigned p = dh * NP + pp;
                const unsigned idx = ((p < 4u ? w.w1 : w.w2) >> (8u * (p & 3u))) & 0xffu;
                const unsigned sg = ssig[(w.w3 >> (7u * (p >> 1))) & 127u];
                o[pp] = sgn(sgrid[idx], sg >> (4u * (p & 1u)));
            }
            sc = iq_f16(w.w0) * (0.5f + (float)(w.w3 >> 28)) * 0.5f;
        } else {   // IQ2_XXS: 4 octets, 8-bit index into 8-byte entries, signs by 7-bit ksigns index per 8
#pragma unroll
            for (unsigned ll = 0; ll < NP / 2u; ++ll) {
                const unsigned l = dh * (NP / 2u) + ll;
                const unsigned idx = (w.w1 >> (8u * l)) & 0xffu;
                const unsigned sg = ssig[(w.w2 >> (7u * l)) & 127u];
                o[2u * ll] = sgn(sgrid[2u * idx], sg);
                o[2u * ll + 1u] = sgn(sgrid[2u * idx + 1u], sg >> 4);
            }
            sc = iq_f16(w.w0) * (0.5f + (float)(w.w2 >> 28)) * 0.25f;
        }
        *reinterpret_cast<uint4*>(&sa[buf][dr][dg * 32u + dh * 16u]) = make_uint4(o[0], o[1], o[2], o[3]);
        if constexpr (NP == 8u) *reinterpret_cast<uint4*>(&sa[buf][dr][dg * 32u + 16u]) = make_uint4(o[NP / 2u], o[NP / 2u + 1u], o[NP / 2u + 2u], o[NP / 2u + 3u]);
        if (dh == 0u) ssc[buf][dr][dg] = sc;
    };
    auto issue = [&](unsigned buf, unsigned kt) {
        const unsigned k0 = (kt0 + kt) * 64u;
        for (unsigned c = tid; c < ntok * 4u; c += blockDim.x) {
            const unsigned j = c >> 2, part = c & 3u;
            cp_async16(&sb[buf][j][part * 16u], xq + (u64)xrow[j] * K + k0 + part * 16u);
        }
        for (unsigned c = tid; c < 2u * ntok; c += blockDim.x) cp_async4(&sxd[buf][c & 1u][c >> 1], xd + (u64)xrow[c >> 1] * kb + (k0 >> 5) + (c & 1u));
        cp_async_commit();
    };
    // H16 decode of stage kt from this row's raw block in shared memory: 32 int8 weights and the two scales of 32-group G. IQ2_XS /
    // IQ2_S: grid bytes (8, 25, 43) signed by the sign bits, scale d (0.5 + s) / 4 per 16; IQ1_M: 8 g + (delta < 0 ? -1 : 1) for grid
    // values g in {-1, 0, 1} (8 times IQ1_M's g + delta, exactly), scale d (2 s + 1) / 8 per 16. Grid entries through __ldg.
    auto decode_lb = [&](unsigned buf, unsigned kt) {
        const unsigned G = (kt0 + kt) * 2u + dg, g8 = G & 7u;
        const u8* b = drow + (u64)(G >> 3) * IqBlock<F>::B;
        const u8* s = reinterpret_cast<const u8*>(&sraw[dr * (RAW ? IqRawLd<F>::W : 1u)]) + ((unsigned)(size_t)b & 3u);
        auto s16 = [&](unsigned i) { return (unsigned)*reinterpret_cast<const unsigned short*>(s + i); };
        unsigned o[NP];
        float sc0, sc1;
        if constexpr (F == 6 || F == 7) {
            const unsigned sb = s[(F == 6 ? 66u : 74u) + g8];
            const float d = iq_f16(s16(0));
            sc0 = d * (0.5f + (float)(sb & 0xfu)) * 0.25f;
            sc1 = d * (0.5f + (float)(sb >> 4)) * 0.25f;
#pragma unroll
            for (unsigned ll = 0; ll < NP / 2u; ++ll) {
                const unsigned l = dh * (NP / 2u) + ll;
                u64 gr;
                unsigned sg;
                if constexpr (F == 6) {
                    const unsigned q = s16(2u + 2u * (4u * g8 + l));
                    gr = __ldg(iq2xs_grid + (q & 511u));
                    sg = ssig[q >> 9];
                } else {
                    const unsigned qh = s[66u + g8];
                    gr = __ldg(iq2s_grid + ((unsigned)s[2u + 4u * g8 + l] | ((qh << (8u - 2u * l)) & 0x300u)));
                    sg = s[34u + 4u * g8 + l];
                }
                o[2u * ll] = sgn((unsigned)gr, sg);
                o[2u * ll + 1u] = sgn((unsigned)(gr >> 32), sg >> 4);
            }
        } else {   // IQ1_M
            const unsigned sw[4] = {s16(48), s16(50), s16(52), s16(54)};
            const float d = iq_f16((sw[0] >> 12) | ((sw[1] >> 8) & 0x00f0u) | ((sw[2] >> 4) & 0x0f00u) | (sw[3] & 0xf000u));
            const unsigned sv = sw[g8 >> 1] >> (6u * (g8 & 1u));
            sc0 = d * (float)(2u * (sv & 7u) + 1u) * 0.125f;
            sc1 = d * (float)(2u * ((sv >> 3) & 7u) + 1u) * 0.125f;
#pragma unroll
            for (unsigned hh = 0; hh < NP / 4u; ++hh) {
                const unsigned h = dh * (NP / 4u) + hh;
                const unsigned qh = s[32u + 2u * g8 + h], q2 = s16(4u * g8 + 2u * h);
#pragma unroll
                for (unsigned l = 0; l < 2u; ++l) {
                    const u64 gr = __ldg(iq1s_grid + (((q2 >> (8u * l)) & 0xffu) | ((qh << (l ? 4u : 8u)) & 0x700u)));
                    const int ds = (qh & (l ? 0x80u : 0x08u)) ? -1 : 1;
#pragma unroll
                    for (unsigned w = 0; w < 2u; ++w) {
                        const unsigned v = (unsigned)(gr >> (32u * w));
                        unsigned r = 0u;
#pragma unroll
                        for (unsigned j = 0; j < 4u; ++j) r |= (unsigned)(u8)(8 * (int)(signed char)(v >> (8u * j)) + ds) << (8u * j);
                        o[4u * hh + 2u * l + w] = r;
                    }
                }
            }
        }
        *reinterpret_cast<uint4*>(&sa[buf][dr][dg * 32u + dh * 16u]) = make_uint4(o[0], o[1], o[2], o[3]);
        if constexpr (NP == 8u) *reinterpret_cast<uint4*>(&sa[buf][dr][dg * 32u + 16u]) = make_uint4(o[NP / 2u], o[NP / 2u + 1u], o[NP / 2u + 2u], o[NP / 2u + 3u]);
        if (dh == 0u) {
            ssc[buf][dr][2u * dg] = sc0;
            ssc[buf][dr][2u * dg + 1u] = sc1;
        }
    };
    static_assert(NW == 4u || ((NW == 8u || NW == 16u) && RAW), "8 / 16 warps: RAW only");
    static_assert(TOK <= 128u || NW == 16u, "256 tokens: 16 warps");
    static_assert(!SWQ || (RAW && ((NW == 8u && TOK == 128u) || (NW == 16u && TOK == 256u))), "SWQ: RAW, 8 warps x 128 or 16 x 256 tokens");
    constexpr unsigned NT = TOK / 8u, NTW = NT * 4u / NW;   // token tiles in all / per warp
    const unsigned wr = warp & 3u, nt0 = (warp >> 2) * NTW;
    const bool decoder = NW == 4u || tid < 64u * DH;
    (void)decoder;
    float acc[NTW][4];
#pragma unroll
    for (unsigned nt = 0; nt < NTW; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    const unsigned rl = wr * 16u + g, rh = rl + 8u;
    Raw nw{};
    if constexpr (RAW) {
        issue_raw(0u);
        issue(0u, 0u);
        cp_async_wait<0>();
        __syncthreads();
        if (decoder) {
            if constexpr (H16) decode_lb(0u, 0u);
            else decode(0u, fetch(0u));
        }
    } else {
        issue(0u, 0u);
        decode(0u, fetch(0u));
        // Raw weight fields two stages ahead: nw (stage kt + 1, fetched one iteration earlier) is decoded after stage kt's mma
        // while the loads of stage kt + 2 are in flight.
        nw = fetch(KT > 1u ? 1u : 0u);
    }
    cp_async_wait<0>();
    __syncthreads();
    for (unsigned kt = 0; kt < KT; ++kt) {
        const unsigned buf = kt & 1u;
        const bool more = kt + 1u < KT;
        // RAW: stage kt + 1 starts a new block (the copy of the current one was decoded before the last barrier).
        const bool need_raw = RAW && more && ((kt0 + kt + 1u) & 3u) == 0u;
        Raw nw2 = nw;
        if (more) {
            if (need_raw) issue_raw(kt + 1u);
            issue(buf ^ 1u, kt + 1u);
        }
        if (!RAW && kt + 2u < KT) nw2 = fetch(kt + 2u);
#pragma unroll
        for (unsigned kk = 0; kk < 2u; ++kk) {
            // ldmatrix.x4 roles (int8 pairs as b16): A matrices (rows 0-7 / 8-15) x (bytes 0-15 / 16-31) = a0, a1, a2, a3;
            // B matrices (token tile 2p / 2p + 1) x (bytes 0-15 / 16-31) = b0, b1 of each tile.
            unsigned a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &sa[buf][wr * 16u + (lane & 15u)][kk * 32u + (lane >> 4) * 16u]);
            const float sl = ssc[buf][rl][H16 ? 2u * kk : kk], sh = ssc[buf][rh][H16 ? 2u * kk : kk];
#pragma unroll
            for (unsigned np = 0; np < NTW / 2u; ++np) {
                if (nt0 + 2u * np < ntiles) {
                    unsigned bb[2][2];
                    ldsm_x4(bb[0][0], bb[0][1], bb[1][0], bb[1][1], &sb[buf][(nt0 + 2u * np) * 8u + ((lane >> 4) << 3) + (lane & 7u)][kk * 32u + ((lane >> 3) & 1u) * 16u]);
#pragma unroll
                    for (unsigned hh = 0; hh < 2u; ++hh) {
                        const unsigned nl = 2u * np + hh, nt = nt0 + nl;
                        if (nt < ntiles) {
                            const float2 xx = *reinterpret_cast<const float2*>(&sxd[buf][kk][nt * 8u + 2u * t]);
                            if constexpr (H16) {
                                const float sl1 = ssc[buf][rl][2u * kk + 1u], sh1 = ssc[buf][rh][2u * kk + 1u];
                                int c[4], c1[4];
                                mma_k16m(c, a0, a1, bb[hh][0]);
                                mma_k16m(c1, a2, a3, bb[hh][1]);
                                acc[nl][0] = fmaf(m2f(c1[0]), sl1 * xx.x, fmaf(m2f(c[0]), sl * xx.x, acc[nl][0]));
                                acc[nl][1] = fmaf(m2f(c1[1]), sl1 * xx.y, fmaf(m2f(c[1]), sl * xx.y, acc[nl][1]));
                                acc[nl][2] = fmaf(m2f(c1[2]), sh1 * xx.x, fmaf(m2f(c[2]), sh * xx.x, acc[nl][2]));
                                acc[nl][3] = fmaf(m2f(c1[3]), sh1 * xx.y, fmaf(m2f(c[3]), sh * xx.y, acc[nl][3]));
                            } else {
                            int c[4];
                            mma_k32m(c, a0, a1, a2, a3, bb[hh][0], bb[hh][1]);
                            acc[nl][0] = fmaf(m2f(c[0]), sl * xx.x, acc[nl][0]);
                            acc[nl][1] = fmaf(m2f(c[1]), sl * xx.y, acc[nl][1]);
                            acc[nl][2] = fmaf(m2f(c[2]), sh * xx.x, acc[nl][2]);
                            acc[nl][3] = fmaf(m2f(c[3]), sh * xx.y, acc[nl][3]);
                            }
                        }
                    }
                }
            }
        }
        if constexpr (RAW) {
            if (need_raw) {
                cp_async_wait<0>();
                __syncthreads();
            }
            if (more && decoder) {
                if constexpr (H16) decode_lb(buf ^ 1u, kt + 1u);
                else decode(buf ^ 1u, fetch(kt + 1u));
            }
        } else {
            if (more) decode(buf ^ 1u, nw);
            nw = nw2;
        }
        cp_async_wait<0>();
        __syncthreads();
    }
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
    if constexpr (SWQ) {
        // The loop ended on a barrier: sa and sb are free. ub[unit][token]: the up values; am[gate warp][token]: partial maxima.
        float* ub = reinterpret_cast<float*>(&sb[0][0][0]);   // 32 x TOK floats (16 / 32 KB of sb's 20 / 40)
        float* am = reinterpret_cast<float*>(&sa[0][0][0]);   // 2 x TOK floats
        const bool upw = wr >= 2u;
        const unsigned ul = (wr & 1u) * 16u + g, uh = ul + 8u;
        if (upw) {
#pragma unroll
            for (unsigned nl = 0; nl < NTW; ++nl) {
                const unsigned nt = nt0 + nl, j0 = nt * 8u + 2u * t;
                if (nt < ntiles) {
                    ub[ul * TOK + j0] = acc[nl][0] * ms;
                    ub[ul * TOK + j0 + 1u] = acc[nl][1] * ms;
                    ub[uh * TOK + j0] = acc[nl][2] * ms;
                    ub[uh * TOK + j0 + 1u] = acc[nl][3] * ms;
                }
            }
        }
        __syncthreads();
        float hv[NTW][4];
        if (!upw) {
#pragma unroll
            for (unsigned nl = 0; nl < NTW; ++nl) {
                const unsigned nt = nt0 + nl, j0 = nt * 8u + 2u * t;
                hv[nl][0] = hv[nl][1] = hv[nl][2] = hv[nl][3] = 0.0f;
                if (nt < ntiles) {
                    hv[nl][0] = iq_silu(acc[nl][0] * ms) * ub[ul * TOK + j0];
                    hv[nl][1] = iq_silu(acc[nl][1] * ms) * ub[ul * TOK + j0 + 1u];
                    hv[nl][2] = iq_silu(acc[nl][2] * ms) * ub[uh * TOK + j0];
                    hv[nl][3] = iq_silu(acc[nl][3] * ms) * ub[uh * TOK + j0 + 1u];
                }
                // This warp's 16 units of tokens j0 and j0 + 1 (lanes of one t differ in g).
                float a0 = fmaxf(fabsf(hv[nl][0]), fabsf(hv[nl][2])), a1 = fmaxf(fabsf(hv[nl][1]), fabsf(hv[nl][3]));
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
                    a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
                }
                if (g == 0u) {
                    am[(wr & 1u) * TOK + j0] = a0;
                    am[(wr & 1u) * TOK + j0 + 1u] = a1;
                }
            }
        }
        __syncthreads();
        if (!upw) {
#pragma unroll
            for (unsigned nl = 0; nl < NTW; ++nl) {
                const unsigned nt = nt0 + nl;
                if (nt >= ntiles) continue;
#pragma unroll
                for (unsigned c = 0; c < 2u; ++c) {
                    const unsigned j = nt * 8u + 2u * t + c;
                    if (j >= count) continue;
                    const float a = fmaxf(am[j], am[TOK + j]);   // the 32 units' |max|, as astral_qw_swiglu_q8's warp
                    const float d = a * (1.0f / 127.0f);
                    const u64 o = (u64)min(yidx[start + j], y_rows - 1u) * units + blockIdx.x * 32u;
                    const float vl = hv[nl][c], vh = hv[nl][2u + c];
                    oq[o + ul] = (signed char)(a == 0.0f ? 0 : __float2int_rn(vl / d));
                    oq[o + uh] = (signed char)(a == 0.0f ? 0 : __float2int_rn(vh / d));
                    if (oh) {
                        oh[o + ul] = __float2half_rn(vl);
                        oh[o + uh] = __float2half_rn(vh);
                    }
                    if (wr == 0u && g == 0u) od[o >> 5] = d;
                }
            }
        }
        return;
    }
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nl = 0; nl < NTW; ++nl) {
        const unsigned nt = nt0 + nl;
        if (nt < ntiles) {
            const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
            if (j0 < count) {
                YT* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
                iq_ystore(yr + r_lo, acc[nl][0] * ms, split);
                iq_ystore(yr + r_hi, acc[nl][2] * ms, split);
            }
            if (j1 < count) {
                YT* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
                iq_ystore(yr + r_lo, acc[nl][1] * ms, split);
                iq_ystore(yr + r_hi, acc[nl][3] * ms, split);
            }
        }
    }
#endif
}

#define GEMM_IQ_S8_ENTRY(NAME, F, TOK) GEMM_IQ_S8_ENTRY_R(NAME, F, TOK, false)
#define GEMM_IQ_S8_ENTRY_R(NAME, F, TOK, RAW)                                                                                    \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                          \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, \
        unsigned N, unsigned K, u64 mat_qs, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,     \
        const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,                         \
        const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split, unsigned partial) { PDL_WAIT();   \
        gemm_iq_s8<F, TOK, RAW>(qs, xq, xd, y, N, K, mat_qs, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats,      \
                      kt_per_split, partial);                                                                          \
    }
GEMM_IQ_S8_ENTRY(astral_gemm_iq2_xxs_s8, 5, 64u)
GEMM_IQ_S8_ENTRY(astral_gemm_iq3_xxs_s8, 8, 64u)
GEMM_IQ_S8_ENTRY(astral_gemm_iq3_s_s8, 9, 64u)
// Q4-21 (ASTRAL_Q4_IQ_T128=1): the same with work items of up to 128 tokens (each block decodes its rows once per 128 tokens).
GEMM_IQ_S8_ENTRY(astral_gemm_iq2_xxs_s8_t128, 5, 128u)
GEMM_IQ_S8_ENTRY(astral_gemm_iq3_xxs_s8_t128, 8, 128u)
GEMM_IQ_S8_ENTRY(astral_gemm_iq3_s_s8_t128, 9, 128u)
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq2_xxs_s8_t128r, 5, 128u, true)
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq3_xxs_s8_t128r, 8, 128u, true)
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq3_s_s8_t128r, 9, 128u, true)
// Q4-21 (ASTRAL_Q4_IQ_LB=1, raw blocks): IQ2_XS, IQ2_S and IQ1_M on the int8 kernels (a scale per 16: two k16 mma per 32-group; P1).
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq2_xs_s8_t128r, 6, 128u, true)
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq2_s_s8_t128r, 7, 128u, true)
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq1_m_s8_t128r, 4, 128u, true)
// Q4-21 (ASTRAL_Q4_IQ_W8=1, with IQ_RAW): the t128r kernels on 8 warps (see gemm_iq_s8's NW); 256 threads.
#define GEMM_IQ_S8_ENTRY_W(NAME, F, TOK)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                                    \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y,      \
        unsigned N, unsigned K, u64 mat_qs, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,          \
        const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,                              \
        const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split, unsigned partial) { PDL_WAIT();        \
        gemm_iq_s8<F, TOK, true, 8u>(qs, xq, xd, y, N, K, mat_qs, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale,      \
                                     n_mats, kt_per_split, partial);                                                         \
    }
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq2_xxs_s8_t128w, 5, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq3_xxs_s8_t128w, 8, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq3_s_s8_t128w, 9, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq2_xs_s8_t128w, 6, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq2_s_s8_t128w, 7, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq1_m_s8_t128w, 4, 128u)
// L4 (ASTRAL_Q4_PF_Y16=1): the t128w kernels storing y in f16 (no split-K).
#define GEMM_IQ_S8_ENTRY_WH(NAME, F, TOK)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                                    \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, __half* __restrict__ y,     \
        unsigned N, unsigned K, u64 mat_qs, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,          \
        const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,                              \
        const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split, unsigned partial) { PDL_WAIT();        \
        gemm_iq_s8<F, TOK, true, 8u, false, __half>(qs, xq, xd, y, N, K, mat_qs, items, xidx, yidx, idx_len, x_rows, y_rows,      \
                                                    mat_scale, n_mats, kt_per_split, partial);                                   \
    }
GEMM_IQ_S8_ENTRY_WH(astral_gemm_iq2_xxs_s8_t128wh, 5, 128u)
GEMM_IQ_S8_ENTRY_WH(astral_gemm_iq3_xxs_s8_t128wh, 8, 128u)
GEMM_IQ_S8_ENTRY_WH(astral_gemm_iq3_s_s8_t128wh, 9, 128u)
GEMM_IQ_S8_ENTRY_WH(astral_gemm_iq2_xs_s8_t128wh, 6, 128u)
GEMM_IQ_S8_ENTRY_WH(astral_gemm_iq2_s_s8_t128wh, 7, 128u)
GEMM_IQ_S8_ENTRY_WH(astral_gemm_iq1_m_s8_t128wh, 4, 128u)
// Q4-21 (ASTRAL_Q4_IQ_SWQ=1, with IQ_W8): the t128w kernels on a gate_up matrix with SwiGLU + per-32 quantisation in the epilogue
// (see gemm_iq_s8's SWQ): oq / od / oh are the down GEMM's activations (rows y_rows of N / 2); no split K.
#define GEMM_IQ_S8_ENTRY_S(NAME, F)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                                    \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, unsigned N, unsigned K,    \
        u64 mat_qs, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,     \
        unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats,              \
        signed char* __restrict__ oq, float* __restrict__ od, __half* __restrict__ oh) { PDL_WAIT();                          \
        gemm_iq_s8<F, 128u, true, 8u, true>(qs, xq, xd, (float*)nullptr, N, K, mat_qs, items, xidx, yidx, idx_len, x_rows, y_rows,      \
                                            mat_scale, n_mats, K / 64u, 0u, oq, od, oh);                                      \
    }
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq2_xxs_s8_t128s, 5)
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq3_xxs_s8_t128s, 8)
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq3_s_s8_t128s, 9)
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq2_xs_s8_t128s, 6)
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq2_s_s8_t128s, 7)
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq1_m_s8_t128s, 4)
// Q4-21 (ASTRAL_Q4_IQ_T256=1, with IQ_W8 / IQ_SWQ): the t128w / t128s kernels over work items of up to 256 tokens on 16 warps
// (512 threads; warps w, w + 4, w + 8, w + 12 share rows and take a quarter of the token tiles each), the activation tiles in
// dynamic shared memory: each block decodes its rows once per 256 tokens. Every output is the same sequence of steps: the same bits.
#define GEMM_IQ_S8_ENTRY_W16(NAME, F)                                                                                            \
    extern "C" __global__ void __launch_bounds__(512) NAME(                                                                    \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y,      \
        unsigned N, unsigned K, u64 mat_qs, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,          \
        const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,                              \
        const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split, unsigned partial) { PDL_WAIT();        \
        gemm_iq_s8<F, 256u, true, 16u>(qs, xq, xd, y, N, K, mat_qs, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale,    \
                                       n_mats, kt_per_split, partial);                                                       \
    }
GEMM_IQ_S8_ENTRY_W16(astral_gemm_iq2_xxs_s8_t256w, 5)
GEMM_IQ_S8_ENTRY_W16(astral_gemm_iq3_xxs_s8_t256w, 8)
GEMM_IQ_S8_ENTRY_W16(astral_gemm_iq3_s_s8_t256w, 9)
GEMM_IQ_S8_ENTRY_W16(astral_gemm_iq2_xs_s8_t256w, 6)
GEMM_IQ_S8_ENTRY_W16(astral_gemm_iq2_s_s8_t256w, 7)
GEMM_IQ_S8_ENTRY_W16(astral_gemm_iq1_m_s8_t256w, 4)
#define GEMM_IQ_S8_ENTRY_S16(NAME, F)                                                                                            \
    extern "C" __global__ void __launch_bounds__(512) NAME(                                                                    \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, unsigned N, unsigned K,    \
        u64 mat_qs, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,     \
        unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats,              \
        signed char* __restrict__ oq, float* __restrict__ od, __half* __restrict__ oh) { PDL_WAIT();                          \
        gemm_iq_s8<F, 256u, true, 16u, true>(qs, xq, xd, (float*)nullptr, N, K, mat_qs, items, xidx, yidx, idx_len, x_rows, y_rows,     \
                                             mat_scale, n_mats, K / 64u, 0u, oq, od, oh);                                     \
    }
GEMM_IQ_S8_ENTRY_S16(astral_gemm_iq2_xxs_s8_t256s, 5)
GEMM_IQ_S8_ENTRY_S16(astral_gemm_iq3_xxs_s8_t256s, 8)
GEMM_IQ_S8_ENTRY_S16(astral_gemm_iq3_s_s8_t256s, 9)
GEMM_IQ_S8_ENTRY_S16(astral_gemm_iq2_xs_s8_t256s, 6)
GEMM_IQ_S8_ENTRY_S16(astral_gemm_iq2_s_s8_t256s, 7)
GEMM_IQ_S8_ENTRY_S16(astral_gemm_iq1_m_s8_t256s, 4)

#define GEMM_IQ_MMA_ENTRY(NAME, F)                                                                                  \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh,                       \
        float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, \
        const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows,     \
        unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split, unsigned partial) { PDL_WAIT(); \
        (void)aux; (void)mat_aux;                                                                                   \
        gemm_iq_mma<F>(qs, xh, y, N, K, mat_qs, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats,      \
                       kt_per_split, partial);                                                                      \
    }
GEMM_IQ_MMA_ENTRY(astral_gemm_iq1_m_mma, 4)
GEMM_IQ_MMA_ENTRY(astral_gemm_iq2_xxs_mma, 5)
GEMM_IQ_MMA_ENTRY(astral_gemm_iq2_xs_mma, 6)
GEMM_IQ_MMA_ENTRY(astral_gemm_iq2_s_mma, 7)
GEMM_IQ_MMA_ENTRY(astral_gemm_iq3_xxs_mma, 8)
GEMM_IQ_MMA_ENTRY(astral_gemm_iq3_s_mma, 9)

// =============================================================================================
// NVFP4 decode GEMV v2: the block's int8 activations (K bytes + K/32 scales) are staged in
// shared memory once; weights stream with ld.global.nc.L1::no_allocate (no L1 pollution).
// R rows per warp (G = 32 / R lanes per row), U 16-byte weight loads in flight per lane.
// Same parameters as GEMV_Q_ENTRY; dynamic shared memory = K + K/8 bytes.
__device__ __forceinline__ uint4 ld_stream16(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ unsigned ld_stream_u16(const void* p) {
    unsigned short r;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=h"(r) : "l"(p));
    return r;
}

template <unsigned R, unsigned U>
__device__ __forceinline__ void gemv_fp4_smem(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                              const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                              u64 mat_aux, unsigned xq_shared, const int* __restrict__ ids,
                                              const float* __restrict__ mat_scale, unsigned n_mats) {
    extern __shared__ uint4 smem4[];
    constexpr unsigned G = 32u / R;
    const unsigned s = blockIdx.y;
    const unsigned sx = xq_shared ? 0u : s;
    // Stage this slot's activations: K int8 then K/32 float scales.
    uint4* sq = smem4;
    float* sd = reinterpret_cast<float*>(reinterpret_cast<signed char*>(smem4) + K);
    {
        const uint4* gq = reinterpret_cast<const uint4*>(xq + (u64)sx * K);
        for (unsigned i = threadIdx.x; i < (K >> 4); i += blockDim.x) sq[i] = __ldg(gq + i);
        const float* gd = xd + (u64)sx * (K >> 5);
        for (unsigned i = threadIdx.x; i < (K >> 5); i += blockDim.x) sd[i] = __ldg(gd + i);
    }
    __syncthreads();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = (blockIdx.x * (blockDim.x >> 5) + warp) * R + lane / G;
    if (n >= N) return;
    const unsigned sub = lane % G, mask = (G == 32u ? 0xffffffffu : ((1u << G) - 1u) << (lane & ~(G - 1u)));
    const unsigned e = ids ? min((unsigned)ids[s], n_mats - 1u) : s;
    const u8* w = qs + e * mat_qs + (u64)n * (K >> 1);
    const u8* wd = aux + e * mat_aux + (u64)n * (K >> 4);
    const unsigned units = K >> 5;
    float acc = 0.0f;
    for (unsigned base = 0; base < units; base += G * U) {
        uint4 wv[U];
        unsigned sc[U];
#pragma unroll
        for (unsigned i = 0; i < U; ++i) {
            const unsigned u = base + sub + G * i;
            if (u < units) {
                wv[i] = ld_stream16(w + (u64)u * 16u);
                sc[i] = ld_stream_u16(wd + (u64)u * 2u);
            }
        }
#pragma unroll
        for (unsigned i = 0; i < U; ++i) {
            const unsigned u = base + sub + G * i;
            if (u < units) {
                const uint4 x0 = sq[2u * u], x1 = sq[2u * u + 1u];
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
                const float2 d2 = __half22float2(__halves2half2(__ushort_as_half((unsigned short)((sc[i] & 0xffu) << 7)),
                                                                __ushort_as_half((unsigned short)((sc[i] >> 8) << 7))));
                acc = fmaf(fmaf((float)s0, d2.x, (float)s1 * d2.y), sd[u], acc);
            }
        }
    }
    acc *= 128.0f;
#pragma unroll
    for (unsigned o = G / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(mask, acc, o);
    if (sub == 0) y[(u64)s * N + n] = mat_scale ? acc * mat_scale[e] : acc;
}

#define GEMV_FP4_SMEM_ENTRY(NAME, R, U)                                                                            \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                        \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,                 \
        const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,      \
        unsigned xq_shared, const int* __restrict__ ids, const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();   \
        gemv_fp4_smem<R, U>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, xq_shared, ids, mat_scale, n_mats);         \
    }
GEMV_FP4_SMEM_ENTRY(astral_gemv_nvfp4_s1, 1, 6)
GEMV_FP4_SMEM_ENTRY(astral_gemv_nvfp4_s2, 2, 6)
GEMV_FP4_SMEM_ENTRY(astral_gemv_nvfp4_s4, 4, 6)
GEMV_FP4_SMEM_ENTRY(astral_gemv_nvfp4_s1u12, 1, 12)   // long rows (K >= 8192)
GEMV_FP4_SMEM_ENTRY(astral_gemv_nvfp4_s1u9, 1, 9)

// =============================================================================================
// Tensor-core GEMM v4 (prefill, dense layers): same dequant and maths as v3, bigger tiles.
// Block = 8 warps = 128 weight rows x 128 tokens; each warp owns 16 rows x all 128 tokens, so a
// dequantised A fragment feeds 16 MMAs, and B fragments come from ldmatrix.x4 (2 n-tiles per
// instruction) on an XOR-swizzled activation tile (16-byte chunk c of token row r stored at
// c ^ (r & 7): conflict-free without padding). 2-stage cp.async pipeline, 64 values of K per
// stage. Work items as v3 but up to 128 tokens each. N % 128 == 0, K % 64 == 0.
// grid = (N / 128, n_items), 256 threads.
#define G4_ROWS 128
#define G4_TOK 128
#define G4_STAGES 2

template <int WT>
struct G4Stage {
    static constexpr unsigned AROW = WT == 2 ? 64u : 32u;   // packed A bytes per row per stage
    unsigned char a[G4_ROWS * AROW];
    unsigned char da[G4_ROWS * 4];
    __half b[G4_TOK * 64];                                    // swizzled, 128 bytes per token row
};

__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

// K22-N2: f16 accumulation (ASTRAL_F16ACC=1; off by default, lossy, judged by G2). Within each 64-wide K stage
// every n-tile's four m16n8k16 accumulate in f16 from zero -- GeForce Ada runs f16-accumulating MMAs at twice
// the f32-accumulating rate -- and the f16 sum is added to the f32 accumulator once per stage (Q8_0: once per
// 32 k, to fit 128 registers), so the f16 rounding never sees more than 64 products. NVFP4 weights enter as w * 2^-10 (|w| <= 6 * 448, so <= 2.625;
// exact except where w * 2^-10 falls below 2^-14) to keep a 64-term f16 sum far from 65504; the 2^10 goes
// into the f32 matrix scale. Q8_0 weights (q * d) are used as they are.
#define G4H_FP4_SHIFT 1024.0f
__device__ __forceinline__ void mma_f16h(unsigned (&d)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void h_flush(float (&acc)[4], const unsigned (&h)[2]) {   // f16 C fragment -> f32 one
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h[0]));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&h[1]));
    acc[0] += lo.x;
    acc[1] += lo.y;
    acc[2] += hi.x;
    acc[3] += hi.y;
}
// The MMAs of NK k-steps (ks0 ..) of a stage of the v4 tile with f16 accumulation: a holds their A fragments,
// b the stage's swizzled token rows (as G4Stage::b), same ldmatrix roles as gemm_mma4. NVFP4 runs the whole stage
// (NK = 4); Q8_0 runs it as two halves (NK = 2, flushed every 32 k) to stay within 128 registers.
template <unsigned NK>
__device__ __forceinline__ void g4h_stage(float (&acc)[16][4], const unsigned (&a)[NK][4], const __half* b, unsigned lm_q, unsigned lm_r,
                                          unsigned npairs, unsigned ks0) {
#pragma unroll
    for (unsigned np = 0; np < 8; ++np) {
        if (np < npairs) {
            unsigned h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
#pragma unroll
            for (unsigned kk = 0; kk < NK; ++kk) {
                const unsigned tok = (np * 2u + (lm_q >> 1)) * 8u + lm_r;
                const unsigned chunk = (ks0 + kk) * 2u + (lm_q & 1u);
                unsigned b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, b + tok * 64u + ((chunk ^ (tok & 7u)) * 8u));
                mma_f16h(h0, a[kk], b0, b1);
                mma_f16h(h1, a[kk], b2, b3);
            }
            h_flush(acc[2 * np], h0);
            h_flush(acc[2 * np + 1], h1);
        }
    }
}
// K22-N2c: an NVFP4 stage as two 32-k halves, each flushed to f32 (half the f16 accumulation length of g4h_stage<4>).
__device__ __forceinline__ void g4h_stage_halves(float (&acc)[16][4], const unsigned (&fh)[4][4], const __half* b, unsigned lm_q,
                                                 unsigned lm_r, unsigned npairs) {
    g4h_stage<2>(acc, *reinterpret_cast<const unsigned (*)[2][4]>(&fh[0]), b, lm_q, lm_r, npairs, 0u);
    g4h_stage<2>(acc, *reinterpret_cast<const unsigned (*)[2][4]>(&fh[2]), b, lm_q, lm_r, npairs, 2u);
}
// NVFP4 A fragments of k-steps 0..3 for tile rows rl / rh of a G4Stage<3>: gemm_mma4's dequantisation with
// 2^4 in place of 2^14, i.e. w * 2^-10.
template <unsigned AROW>
__device__ __forceinline__ void g4h_frag_fp4(unsigned (&a)[4][4], const unsigned char* sa, const unsigned char* sda, unsigned rl, unsigned rh,
                                             unsigned t) {
    const __half2 k4 = __float2half2_rn(16.0f), k8 = __float2half2_rn(256.0f);
#pragma unroll
    for (unsigned ks = 0; ks < 4; ++ks) {
        const unsigned wl = *reinterpret_cast<const unsigned*>(sa + rl * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
        const unsigned wh = *reinterpret_cast<const unsigned*>(sa + rh * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
        const unsigned short sl = (unsigned short)((unsigned)sda[rl * 4u + ks] << 7), sh = (unsigned short)((unsigned)sda[rh * 4u + ks] << 7);
        const __half2 dl = __hmul2(__half2half2(__ushort_as_half(sl)), k8), dh = __hmul2(__half2half2(__ushort_as_half(sh)), k8);
        a[ks][0] = hmul2u(hmul2u(nib2_to_h2(wl & 0x0f0fu), k4), dl);
        a[ks][1] = hmul2u(hmul2u(nib2_to_h2(wh & 0x0f0fu), k4), dh);
        a[ks][2] = hmul2u(hmul2u(nib2_to_h2((wl >> 4) & 0x0f0fu), k4), dl);
        a[ks][3] = hmul2u(hmul2u(nib2_to_h2((wh >> 4) & 0x0f0fu), k4), dh);
    }
}

// H: 0 f32 accumulation, 1 f16 per 64-k stage (K22-N2), 2 f16 per 32-k half stage (K22-N2c).
template <int WT, int H = 0>
__device__ __forceinline__ void gemm_mma4(const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh,
                                          float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,
                                          const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
                                          const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,
                                          const float* __restrict__ mat_scale, unsigned n_mats) {
    __shared__ __align__(128) G4Stage<WT> sm[G4_STAGES];
    __shared__ unsigned xrow[G4_TOK];
    constexpr unsigned AROW = G4Stage<WT>::AROW;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G4_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G4_TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    if (tid < G4_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned npairs = (count + 15u) / 16u;   // pairs of n-tiles with real tokens
    const unsigned kb32 = K >> 5;
    const u8* wbase = qs + e * mat_qs;
    const u8* abase = aux + e * mat_aux;
    const unsigned KT = K / 64u;

    auto load = [&](unsigned stage, unsigned kt) {
        G4Stage<WT>& S = sm[stage];
        const unsigned k0 = kt * 64u;
        constexpr unsigned CPR = AROW / 16u;   // 16-byte chunks per A row
        for (unsigned c = tid; c < G4_ROWS * CPR; c += blockDim.x) {
            const unsigned r = c / CPR, part = c % CPR;
            const u8* src = WT == 2 ? wbase + (u64)(row0 + r) * K + k0 + part * 16u : wbase + (u64)(row0 + r) * (K >> 1) + (k0 >> 1) + part * 16u;
            cp_async16(S.a + r * AROW + part * 16u, src);
        }
        if (tid < G4_ROWS) {
            const u8* src = WT == 2 ? abase + ((u64)(row0 + tid) * kb32 + (k0 >> 5)) * 2u : abase + (u64)(row0 + tid) * (K >> 4) + (k0 >> 4);
            cp_async4(S.da + tid * 4u, src);
        }
        for (unsigned c = tid; c < G4_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };

    float acc[16][4];
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    load(0, 0);
    cp_async_commit();
    const unsigned rl = warp * 16u + g, rh = rl + 8u;
    const __half2 k14 = __float2half2_rn(16384.0f), k8 = __float2half2_rn(256.0f);
    // ldmatrix.x4 lane roles: matrix q = lane / 8 -> (n-tile offset q / 2, k half q % 2), row lane % 8.
    const unsigned lm_q = lane >> 3, lm_r = lane & 7u;
    for (unsigned kt = 0; kt < KT; ++kt) {
        if (kt + 1 < KT) load((kt + 1) % G4_STAGES, kt + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const G4Stage<WT>& S = sm[kt % G4_STAGES];
        if constexpr (H) {
            static_assert(WT == 3, "K22-N2 f16 accumulation is wired for NVFP4 only");
            unsigned fh[4][4];
            g4h_frag_fp4<AROW>(fh, S.a, S.da, rl, rh, t);
            if constexpr (H == 2) g4h_stage_halves(acc, fh, S.b, lm_q, lm_r, npairs);
            else g4h_stage<4>(acc, fh, S.b, lm_q, lm_r, npairs, 0u);
        } else {
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            unsigned a[4];
            if constexpr (WT == 2) {
                const unsigned kb = ks >> 1;
                const __half2 dl = __half2half2(reinterpret_cast<const __half*>(S.da)[rl * 2u + kb]);
                const __half2 dh = __half2half2(reinterpret_cast<const __half*>(S.da)[rh * 2u + kb]);
                const unsigned char* al = S.a + rl * AROW + ks * 16u + 2u * t;
                const unsigned char* ah = S.a + rh * AROW + ks * 16u + 2u * t;
                a[0] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al)), dl);
                a[1] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah)), dh);
                a[2] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al + 8)), dl);
                a[3] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah + 8)), dh);
            } else {
                const unsigned wl = *reinterpret_cast<const unsigned*>(S.a + rl * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
                const unsigned wh = *reinterpret_cast<const unsigned*>(S.a + rh * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
                const unsigned short sl = (unsigned short)((unsigned)S.da[rl * 4u + ks] << 7), sh = (unsigned short)((unsigned)S.da[rh * 4u + ks] << 7);
                const __half2 dl = __hmul2(__half2half2(__ushort_as_half(sl)), k8), dh = __hmul2(__half2half2(__ushort_as_half(sh)), k8);
                a[0] = hmul2u(hmul2u(nib2_to_h2(wl & 0x0f0fu), k14), dl);
                a[1] = hmul2u(hmul2u(nib2_to_h2(wh & 0x0f0fu), k14), dh);
                a[2] = hmul2u(hmul2u(nib2_to_h2((wl >> 4) & 0x0f0fu), k14), dl);
                a[3] = hmul2u(hmul2u(nib2_to_h2((wh >> 4) & 0x0f0fu), k14), dh);
            }
#pragma unroll
            for (unsigned np = 0; np < 8; ++np) {
                if (np < npairs) {
                    const unsigned tok = (np * 2u + (lm_q >> 1)) * 8u + lm_r;
                    const unsigned chunk = ks * 2u + (lm_q & 1u);
                    unsigned b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, S.b + tok * 64u + ((chunk ^ (tok & 7u)) * 8u));
                    mma_f16(acc[2 * np], a, b0, b1);
                    mma_f16(acc[2 * np + 1], a, b2, b3);
                }
            }
        }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * (H ? G4H_FP4_SHIFT : 1.0f);
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) {
        const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
        if (j0 < count) {
            float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
            yr[r_lo] = acc[nt][0] * ms;
            yr[r_hi] = acc[nt][2] * ms;
        }
        if (j1 < count) {
            float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
            yr[r_lo] = acc[nt][1] * ms;
            yr[r_hi] = acc[nt][3] * ms;
        }
    }
}

// =============================================================================================
// K22-E: dense Q8_0 prefill on the v4 tile. gemm_mma4<2> would need 49 KB of static shared memory
// (padded weight rows, staged block scales and token rows); this kernel keeps two stages of 128 x 64
// weight bytes and 128 x 64 f16 activations (48 KB, so two blocks fit an sm_89 SM) and holds the
// rest in registers: chunk c (16 bytes) of weight row r is stored at c ^ ((r >> 1) & 3), which makes
// the fragment reads conflict-free without padding; each lane reads the two f16 block scales of its
// rows from global memory one stage ahead; the token row of every activation chunk a thread copies
// stays in a register. Dequantisation, MMAs, K order and matrix scale per output are those of
// gemm_mma3<2>, so the outputs are bit-identical to v3 wherever v3 does not split K.
// grid = (N / 128, n_items), 256 threads; N % 128 == 0, K % 64 == 0, items of <= 128 tokens.
struct G4QStage {
    unsigned char a[G4_ROWS * 64];
    __half b[G4_TOK * 64];   // swizzled as in G4Stage
};

template <bool H>
__device__ __forceinline__ void q8_mma4_body(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
    const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale,
    unsigned n_mats) {
    __shared__ __align__(128) G4QStage sm[G4_STAGES];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G4_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G4_TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    // Activation chunk c = tid + 256 i holds token row c / 8 = tid / 8 + 32 i (rows past count repeat the last).
    unsigned xr[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) xr[i] = min(xidx[start + min((tid >> 3) + 32u * i, count - 1u)], x_rows - 1u);
    const unsigned npairs = (count + 15u) / 16u;   // pairs of n-tiles with real tokens
    const unsigned kb32 = K >> 5;
    const u8* wbase = qs + e * mat_qs;
    const u8* abase = aux + e * mat_aux;
    const unsigned KT = K / 64u;
    const unsigned rl = warp * 16u + g, rh = rl + 8u;
    const unsigned sw = (g >> 1) & 3u;   // chunk swizzle of rows rl and rh
    // The two f16 scales (32-value blocks) of a row for stage kt: word kt of the row's scales (K % 64 == 0).
    const unsigned* dlp = reinterpret_cast<const unsigned*>(abase + (u64)(row0 + rl) * kb32 * 2u);
    const unsigned* dhp = reinterpret_cast<const unsigned*>(abase + (u64)(row0 + rh) * kb32 * 2u);

    auto load = [&](unsigned stage, unsigned kt) {
        G4QStage& S = sm[stage];
        const unsigned k0 = kt * 64u;
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned c = tid + 256u * i, r = c >> 2, part = c & 3u;
            cp_async16(S.a + r * 64u + ((part ^ ((r >> 1) & 3u)) * 16u), wbase + (u64)(row0 + r) * K + k0 + part * 16u);
        }
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned j = (tid >> 3) + 32u * i, part = tid & 7u;
            // K22-N2: the f16acc form re-reads its token rows each stage instead of holding xr (4 registers less:
            // without that, ptxas spills at the 128-register cap of two blocks per SM).
            const unsigned row = H ? min(__ldg(xidx + start + min(j, count - 1u)), x_rows - 1u) : xr[i];
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)row * K + k0 + part * 8u);
        }
    };

    float acc[16][4];
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    unsigned dcl = __ldg(dlp), dch = __ldg(dhp);
    load(0, 0);
    cp_async_commit();
    // ldmatrix.x4 lane roles: matrix q = lane / 8 -> (n-tile offset q / 2, k half q % 2), row lane % 8.
    const unsigned lm_q = lane >> 3, lm_r = lane & 7u;
    for (unsigned kt = 0; kt < KT; ++kt) {
        unsigned ncl = 0, nch = 0;
        // K22-N2: the f16acc form reads this stage's scales here instead of carrying them over (2 registers less).
        const unsigned hcl = H ? __ldg(dlp + kt) : 0u, hch = H ? __ldg(dhp + kt) : 0u;
        if (kt + 1 < KT) {
            load((kt + 1) % G4_STAGES, kt + 1);
            if constexpr (!H) {
                ncl = __ldg(dlp + kt + 1);
                nch = __ldg(dhp + kt + 1);
            }
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const G4QStage& S = sm[kt % G4_STAGES];
        if constexpr (H) {
#pragma unroll
            for (unsigned kb = 0; kb < 2; ++kb) {   // one 32-value scale block per half
                const __half2 dl = __half2half2(__ushort_as_half((unsigned short)(kb ? hcl >> 16 : hcl & 0xffffu)));
                const __half2 dh = __half2half2(__ushort_as_half((unsigned short)(kb ? hch >> 16 : hch & 0xffffu)));
                unsigned fh[2][4];
#pragma unroll
                for (unsigned u = 0; u < 2; ++u) {
                    const unsigned ks = kb * 2u + u;
                    const unsigned char* pl = S.a + rl * 64u + ((ks ^ sw) * 16u) + 2u * t;
                    const unsigned char* ph = S.a + rh * 64u + ((ks ^ sw) * 16u) + 2u * t;
                    fh[u][0] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(pl)), dl);
                    fh[u][1] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ph)), dh);
                    fh[u][2] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(pl + 8)), dl);
                    fh[u][3] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ph + 8)), dh);
                }
                g4h_stage<2>(acc, fh, S.b, lm_q, lm_r, npairs, kb * 2u);
            }
        } else {
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            const unsigned kb = ks >> 1;
            const __half2 dl = __half2half2(__ushort_as_half((unsigned short)(kb ? dcl >> 16 : dcl & 0xffffu)));
            const __half2 dh = __half2half2(__ushort_as_half((unsigned short)(kb ? dch >> 16 : dch & 0xffffu)));
            const unsigned char* al = S.a + rl * 64u + ((ks ^ sw) * 16u) + 2u * t;
            const unsigned char* ah = S.a + rh * 64u + ((ks ^ sw) * 16u) + 2u * t;
            unsigned a[4];
            a[0] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al)), dl);
            a[1] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah)), dh);
            a[2] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al + 8)), dl);
            a[3] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah + 8)), dh);
#pragma unroll
            for (unsigned np = 0; np < 8; ++np) {
                if (np < npairs) {
                    const unsigned tok = (np * 2u + (lm_q >> 1)) * 8u + lm_r;
                    const unsigned chunk = ks * 2u + (lm_q & 1u);
                    unsigned b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, S.b + tok * 64u + ((chunk ^ (tok & 7u)) * 8u));
                    mma_f16(acc[2 * np], a, b0, b1);
                    mma_f16(acc[2 * np + 1], a, b2, b3);
                }
            }
        }
        }
        __syncthreads();
        dcl = ncl;
        dch = nch;
    }
    cp_async_wait<0>();
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) {
        const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
        if (j0 < count) {
            float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
            yr[r_lo] = acc[nt][0] * ms;
            yr[r_hi] = acc[nt][2] * ms;
        }
        if (j1 < count) {
            float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
            yr[r_lo] = acc[nt][1] * ms;
            yr[r_hi] = acc[nt][3] * ms;
        }
    }
}
// K22-N2: the f32-accumulating (default) and f16-accumulating (ASTRAL_F16ACC=1) entries.
extern "C" __global__ void __launch_bounds__(256, 2) astral_gemm_q8_0_mma4(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
    const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale,
    unsigned n_mats) { PDL_WAIT();
    q8_mma4_body<false>(qs, aux, xh, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats);
}
extern "C" __global__ void __launch_bounds__(256, 2) astral_gemm_q8_0_mma4h(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
    const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale,
    unsigned n_mats) { PDL_WAIT();
    q8_mma4_body<true>(qs, aux, xh, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats);
}

#define GEMM_MMA4_ENTRY(NAME, WT, H)                                                                                \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh,                       \
        float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, \
        const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows,     \
        unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();                                    \
        gemm_mma4<WT, H>(qs, aux, xh, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, \
                      n_mats);                                                                                      \
    }
// (Q8_0 would need 49 KB of static shared memory: dense Q8_0 prefill stays on v3.)
GEMM_MMA4_ENTRY(astral_gemm_nvfp4_mma4, 3, 0)
GEMM_MMA4_ENTRY(astral_gemm_nvfp4_mma4h, 3, 1)   // K22-N2 (ASTRAL_F16ACC=1)
GEMM_MMA4_ENTRY(astral_gemm_nvfp4_mma4h32, 3, 2)   // K22-N2c (ASTRAL_F16ACC=fp4h32)

// =============================================================================================
// K22-C: gate_up GEMM of the NVFP4 experts with SiTU and the int8 / f16 quantisation of its output in
// the epilogue (replaces gemm_nvfp4_mma4 on gate_up + astral_ink_situ_q8: no f32 gate_up round trip).
// Block = 8 warps = 64 features x 128 tokens. Tile rows 0..63 hold gate rows f0..f0+63 and rows
// 64..127 the up rows n_ff+f0.., so warp w's MMA rows g / g+8 are gate / up of feature f0 + 8w + g.
// Each gate / up output is computed exactly as in gemm_mma4 (same f16 dequantisation, m16n8k16 sequence
// over K from a zero accumulator, final matrix scale), then SiTU and q8_store exactly as in inkling.cu.
// grid = (n_ff / 64, n_items), 256 threads; n_ff % 64 == 0, K % 64 == 0.
__device__ __forceinline__ void q8_store_g(float v, signed char* __restrict__ xq, float* __restrict__ xd, unsigned blk, unsigned lane,
                                           __half* __restrict__ xh) {   // = q8_store in inkling.cu
    if (xh) xh[blk * 32u + lane] = __float2half_rn(v);
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a * (1.0f / 127.0f);
    xq[blk * 32u + lane] = (signed char)(a == 0.0f ? 0 : __float2int_rn(v / d));
    if (lane == 0) xd[blk] = d;
}
__device__ __forceinline__ float situ_g(float g, float u, float beta, float lb) {   // = astral_ink_situ_q8
    const float a = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    return a * (lb > 0.0f ? lb * tanhf(u / lb) : u);
}
#define G4S_LD 65u   // SiTU tile row stride in floats (128 tokens x 64 features, padded)
template <int H>   // as gemm_mma4
__device__ __forceinline__ void situ_mma4_body(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, signed char* __restrict__ oq,
    float* __restrict__ od, __half* __restrict__ oh, unsigned n_ff, unsigned K, u64 mat_qs, u64 mat_aux,
    const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
    unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, float beta, float lb) {
    __shared__ __align__(128) G4Stage<3> sm[G4_STAGES];
    __shared__ unsigned xrow[G4_TOK];
    static_assert(sizeof(G4Stage<3>) * G4_STAGES >= G4_TOK * G4S_LD * sizeof(float), "SiTU tile must fit the stage buffers");
    constexpr unsigned AROW = G4Stage<3>::AROW;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned f0 = blockIdx.x * 64u;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G4_TOK), idx_len - start);
    if (count == 0 || f0 >= n_ff) return;
    if (tid < G4_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned npairs = (count + 15u) / 16u;
    const u8* wbase = qs + e * mat_qs;
    const u8* abase = aux + e * mat_aux;
    const unsigned KT = K / 64u;
    auto wrow = [&](unsigned r) { return r < 64u ? f0 + r : n_ff + f0 + (r - 64u); };   // tile row -> weight row
    auto load = [&](unsigned stage, unsigned kt) {
        G4Stage<3>& S = sm[stage];
        const unsigned k0 = kt * 64u;
        constexpr unsigned CPR = AROW / 16u;
        for (unsigned c = tid; c < G4_ROWS * CPR; c += blockDim.x) {
            const unsigned r = c / CPR, part = c % CPR;
            cp_async16(S.a + r * AROW + part * 16u, wbase + (u64)wrow(r) * (K >> 1) + (k0 >> 1) + part * 16u);
        }
        if (tid < G4_ROWS) cp_async4(S.da + tid * 4u, abase + (u64)wrow(tid) * (K >> 4) + (k0 >> 4));
        for (unsigned c = tid; c < G4_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };

    float acc[16][4];
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    load(0, 0);
    cp_async_commit();
    const unsigned rl = warp * 8u + g, rh = 64u + warp * 8u + g;   // gate / up tile rows of feature f0 + rl
    const __half2 k14 = __float2half2_rn(16384.0f), k8 = __float2half2_rn(256.0f);
    const unsigned lm_q = lane >> 3, lm_r = lane & 7u;
    for (unsigned kt = 0; kt < KT; ++kt) {
        if (kt + 1 < KT) load((kt + 1) % G4_STAGES, kt + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const G4Stage<3>& S = sm[kt % G4_STAGES];
        if constexpr (H) {
            unsigned fh[4][4];
            g4h_frag_fp4<AROW>(fh, S.a, S.da, rl, rh, t);
            if constexpr (H == 2) g4h_stage_halves(acc, fh, S.b, lm_q, lm_r, npairs);
            else g4h_stage<4>(acc, fh, S.b, lm_q, lm_r, npairs, 0u);
        } else {
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            unsigned a[4];
            const unsigned wl = *reinterpret_cast<const unsigned*>(S.a + rl * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
            const unsigned wh = *reinterpret_cast<const unsigned*>(S.a + rh * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
            const unsigned short sl = (unsigned short)((unsigned)S.da[rl * 4u + ks] << 7), sh = (unsigned short)((unsigned)S.da[rh * 4u + ks] << 7);
            const __half2 dl = __hmul2(__half2half2(__ushort_as_half(sl)), k8), dh = __hmul2(__half2half2(__ushort_as_half(sh)), k8);
            a[0] = hmul2u(hmul2u(nib2_to_h2(wl & 0x0f0fu), k14), dl);
            a[1] = hmul2u(hmul2u(nib2_to_h2(wh & 0x0f0fu), k14), dh);
            a[2] = hmul2u(hmul2u(nib2_to_h2((wl >> 4) & 0x0f0fu), k14), dl);
            a[3] = hmul2u(hmul2u(nib2_to_h2((wh >> 4) & 0x0f0fu), k14), dh);
#pragma unroll
            for (unsigned np = 0; np < 8; ++np) {
                if (np < npairs) {
                    const unsigned tok = (np * 2u + (lm_q >> 1)) * 8u + lm_r;
                    const unsigned chunk = ks * 2u + (lm_q & 1u);
                    unsigned b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, S.b + tok * 64u + ((chunk ^ (tok & 7u)) * 8u));
                    mma_f16(acc[2 * np], a, b0, b1);
                    mma_f16(acc[2 * np + 1], a, b2, b3);
                }
            }
        }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    __syncthreads();   // the stage buffers now hold the SiTU tile
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * (H ? G4H_FP4_SHIFT : 1.0f);
    float* sv = reinterpret_cast<float*>(&sm[0]);
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) {
        const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
        if (j0 < count) sv[j0 * G4S_LD + rl] = situ_g(acc[nt][0] * ms, acc[nt][2] * ms, beta, lb);
        if (j1 < count) sv[j1 * G4S_LD + rl] = situ_g(acc[nt][1] * ms, acc[nt][3] * ms, beta, lb);
    }
    __syncthreads();
    // One warp per (token, 32-feature block), as astral_ink_situ_q8 quantises.
    for (unsigned task = warp; task < count * 2u; task += 8u) {
        const unsigned j = task >> 1, b = task & 1u;
        const u64 p = min(yidx[start + j], y_rows - 1u);
        q8_store_g(sv[j * G4S_LD + b * 32u + lane], oq + p * n_ff, od + p * (n_ff >> 5), (f0 >> 5) + b, lane, oh ? oh + p * n_ff : nullptr);
    }
}
// K22-N2: the f32-accumulating (default) and f16-accumulating (ASTRAL_F16ACC=1) entries.
extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_mma4_situ(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, signed char* __restrict__ oq,
    float* __restrict__ od, __half* __restrict__ oh, unsigned n_ff, unsigned K, u64 mat_qs, u64 mat_aux,
    const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
    unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, float beta, float lb) { PDL_WAIT();
    situ_mma4_body<0>(qs, aux, xh, oq, od, oh, n_ff, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats, beta, lb);
}
extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_mma4h_situ(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, signed char* __restrict__ oq,
    float* __restrict__ od, __half* __restrict__ oh, unsigned n_ff, unsigned K, u64 mat_qs, u64 mat_aux,
    const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
    unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, float beta, float lb) { PDL_WAIT();
    situ_mma4_body<1>(qs, aux, xh, oq, od, oh, n_ff, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats, beta, lb);
}
extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_mma4h32_situ(   // K22-N2c (ASTRAL_F16ACC=fp4h32)
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, signed char* __restrict__ oq,
    float* __restrict__ od, __half* __restrict__ oh, unsigned n_ff, unsigned K, u64 mat_qs, u64 mat_aux,
    const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
    unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, float beta, float lb) { PDL_WAIT();
    situ_mma4_body<2>(qs, aux, xh, oq, od, oh, n_ff, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats, beta, lb);
}

// =============================================================================================
// Tensor-core GEMM v5 (prefill, NVFP4 in the fragment layout of astral_quant::nvfp4_frag_layout).
// Block = 8 warps = 128 rows x 128 tokens; warp w owns row tile w (16 rows) x all 128 tokens.
// Per 64-column stage a lane reads one 16-byte word quad (its A fragments for 4 k-steps) and 8
// scale bytes; each k-step decodes 4 f16 pairs with 2-3 bit ops each and ONE hmul2 by the
// UE4M3 scale -- e2m1 * 2^-14 * scale is exact in f16 (an integer multiple of 2^-24, far below
// the f16 maximum) -- and the 2^14 is applied once to the f32 result. B as in v4.
// grid = (N / 128, n_items), 256 threads; N % 128 == 0, K % 64 == 0, items of <= 128 tokens.
#define G5_ROWS 128
#define G5_TOK 128

struct G5Stage {
    uint4 a[G5_ROWS / 16 * 32];   // 8 row tiles x 32 lanes x 16 bytes
    uint2 sc[G5_ROWS / 16 * 8];   // 8 row tiles x 8 groups x 8 bytes
    __half b[G5_TOK * 64];        // swizzled, 128 bytes per token row
};

__device__ __forceinline__ unsigned fp4pair(unsigned w) {   // codes at bits 12-15 and 28-31 -> f16 pair * 2^-14
    return (w & 0x80008000u) | ((w >> 3) & 0x0e000e00u);
}

extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_mma5(
    const u8* __restrict__ frag, const u8* __restrict__ fscale, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,
    unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, unsigned kc_per_split) { PDL_WAIT();
    // blockIdx.z selects K stages [z * kc_per_split, ..); with more than one split the partial sums
    // are atomically added into y, which the caller has zeroed.
    __shared__ __align__(128) G5Stage sm[2];
    __shared__ unsigned xrow[G5_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t = lane & 3u, g = lane >> 2;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G5_TOK), idx_len - start);
    const unsigned row0 = blockIdx.x * G5_ROWS;
    if (count == 0 || row0 >= N) return;
    if (tid < G5_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned KC = K / 64u, NT = N / 16u;
    const unsigned kc0 = blockIdx.z * kc_per_split;
    if (kc0 >= KC) return;
    const unsigned KCS = min(kc_per_split, KC - kc0);
    const bool split = gridDim.z > 1;
    const uint4* fa = reinterpret_cast<const uint4*>(frag) + ((u64)e * NT + blockIdx.x * 8u) * KC * 32u;
    const uint2* fs = reinterpret_cast<const uint2*>(fscale) + ((u64)e * NT + blockIdx.x * 8u) * KC * 8u;

    auto load = [&](unsigned stage, unsigned kcl) {
        G5Stage& S = sm[stage];
        const unsigned kc = kc0 + kcl;
        // A: thread tid -> row tile tid / 32, lane tid % 32 (one 16-byte copy each).
        cp_async16(&S.a[tid], fa + ((u64)(tid >> 5) * KC + kc) * 32u + (tid & 31u));
        if (tid < 32) cp_async16(reinterpret_cast<uint4*>(S.sc) + tid, reinterpret_cast<const uint4*>(fs + ((u64)(tid >> 2) * KC + kc) * 8u) + (tid & 3u));
        const unsigned k0 = kc * 64u;
        for (unsigned c = tid; c < G5_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };

    float acc[16][4];
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    load(0, 0);
    cp_async_commit();
    // ldmatrix.x4 lane roles: matrix q = lane / 8 -> (n-tile offset q / 2, k half q % 2), row lane % 8.
    const unsigned lm_q = lane >> 3, lm_r = lane & 7u;
    const unsigned boff = ((lm_q >> 1) * 8u + lm_r) * 64u;   // halves: token row of this lane, pair 0
    unsigned bx[4];
#pragma unroll
    for (unsigned ks = 0; ks < 4; ++ks) bx[ks] = (((ks * 2u + (lm_q & 1u)) ^ lm_r) * 8u);
    const __half2 k8 = __float2half2_rn(256.0f);
    for (unsigned kc = 0; kc < KCS; ++kc) {
        if (kc + 1 < KCS) load((kc + 1) & 1u, kc + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const G5Stage& S = sm[kc & 1u];
        const uint4 wq = S.a[warp * 32u + lane];
        const uint2 sb = S.sc[warp * 8u + g];
        const unsigned w4[4] = {wq.x, wq.y, wq.z, wq.w};
        const unsigned s4[2] = {sb.x, sb.y};
        const __half* bbase = S.b + boff;
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            // Scales of (row g, ks) and (row g + 8, ks) as an exact f16 pair.
            const unsigned sbytes = (s4[ks >> 1] >> ((ks & 1u) * 16u)) & 0xffffu;
            const unsigned sbits = ((sbytes & 0xffu) << 7) | ((sbytes >> 8) << 23);
            const __half2 s2 = __hmul2(*reinterpret_cast<const __half2*>(&sbits), k8);
            const __half2 dl = __low2half2(s2), dh = __high2half2(s2);
            const unsigned w = w4[ks];
            unsigned a[4];
            a[0] = hmul2u(fp4pair(w), dl);
            a[1] = hmul2u(fp4pair(w << 4), dh);
            a[2] = hmul2u(fp4pair(w << 8), dl);
            a[3] = hmul2u(fp4pair(w << 12), dh);
#pragma unroll
            for (unsigned np = 0; np < 8; ++np) {
                unsigned b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, bbase + np * 16u * 64u + bx[ks]);
                mma_f16(acc[2 * np], a, b0, b1);
                mma_f16(acc[2 * np + 1], a, b2, b3);
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * 16384.0f;
    const unsigned r_lo = row0 + warp * 16u + g, r_hi = r_lo + 8u;
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) {
        const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
        if (j0 < count) {
            float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
            if (split) { atomicAdd(yr + r_lo, acc[nt][0] * ms); atomicAdd(yr + r_hi, acc[nt][2] * ms); }
            else { yr[r_lo] = acc[nt][0] * ms; yr[r_hi] = acc[nt][2] * ms; }
        }
        if (j1 < count) {
            float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
            if (split) { atomicAdd(yr + r_lo, acc[nt][1] * ms); atomicAdd(yr + r_hi, acc[nt][3] * ms); }
            else { yr[r_lo] = acc[nt][1] * ms; yr[r_hi] = acc[nt][3] * ms; }
        }
    }
}

// v6: v5 with a 32-row x 64-token warp tile (4 x 2 warps per 128 x 128 block). Each B fragment
// (ldmatrix.x4 = 2 n-tiles) feeds 4 MMAs (2 row tiles), halving shared-memory traffic per MMA;
// A fragments are decoded for 2 row tiles. Same parameters, layout and limits as v5.
extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_mma6(
    const u8* __restrict__ frag, const u8* __restrict__ fscale, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,
    unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();
    __shared__ __align__(128) G5Stage sm[2];
    __shared__ unsigned xrow[G5_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t = lane & 3u, g = lane >> 2;
    const unsigned wm = warp & 3u, wn = warp >> 2;   // row tiles 2wm, 2wm+1; tokens 64wn..64wn+63
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G5_TOK), idx_len - start);
    const unsigned row0 = blockIdx.x * G5_ROWS;
    if (count == 0 || row0 >= N) return;
    if (tid < G5_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned KC = K / 64u, NT = N / 16u;
    const uint4* fa = reinterpret_cast<const uint4*>(frag) + ((u64)e * NT + blockIdx.x * 8u) * KC * 32u;
    const uint2* fs = reinterpret_cast<const uint2*>(fscale) + ((u64)e * NT + blockIdx.x * 8u) * KC * 8u;
    auto load = [&](unsigned stage, unsigned kc) {
        G5Stage& S = sm[stage];
        cp_async16(&S.a[tid], fa + ((u64)(tid >> 5) * KC + kc) * 32u + (tid & 31u));
        if (tid < 32) cp_async16(reinterpret_cast<uint4*>(S.sc) + tid, reinterpret_cast<const uint4*>(fs + ((u64)(tid >> 2) * KC + kc) * 8u) + (tid & 3u));
        const unsigned k0 = kc * 64u;
        for (unsigned c = tid; c < G5_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };
    float acc[2][8][4];
#pragma unroll
    for (unsigned m = 0; m < 2; ++m)
#pragma unroll
        for (unsigned nt = 0; nt < 8; ++nt) acc[m][nt][0] = acc[m][nt][1] = acc[m][nt][2] = acc[m][nt][3] = 0.0f;
    load(0, 0);
    cp_async_commit();
    const unsigned lm_q = lane >> 3, lm_r = lane & 7u;
    const unsigned boff = (wn * 64u + (lm_q >> 1) * 8u + lm_r) * 64u;
    unsigned bx[4];
#pragma unroll
    for (unsigned ks = 0; ks < 4; ++ks) bx[ks] = (((ks * 2u + (lm_q & 1u)) ^ lm_r) * 8u);
    const __half2 k8 = __float2half2_rn(256.0f);
    for (unsigned kc = 0; kc < KC; ++kc) {
        if (kc + 1 < KC) load((kc + 1) & 1u, kc + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const G5Stage& S = sm[kc & 1u];
        uint4 wq[2];
        uint2 sb[2];
#pragma unroll
        for (unsigned m = 0; m < 2; ++m) {
            wq[m] = S.a[(2u * wm + m) * 32u + lane];
            sb[m] = S.sc[(2u * wm + m) * 8u + g];
        }
        const __half* bbase = S.b + boff;
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            unsigned a[2][4];
#pragma unroll
            for (unsigned m = 0; m < 2; ++m) {
                const unsigned s2w = (ks < 2 ? sb[m].x : sb[m].y);
                const unsigned sbytes = (s2w >> ((ks & 1u) * 16u)) & 0xffffu;
                const unsigned sbits = ((sbytes & 0xffu) << 7) | ((sbytes >> 8) << 23);
                const __half2 s2 = __hmul2(*reinterpret_cast<const __half2*>(&sbits), k8);
                const __half2 dl = __low2half2(s2), dh = __high2half2(s2);
                const unsigned w = ks == 0 ? wq[m].x : ks == 1 ? wq[m].y : ks == 2 ? wq[m].z : wq[m].w;
                a[m][0] = hmul2u(fp4pair(w), dl);
                a[m][1] = hmul2u(fp4pair(w << 4), dh);
                a[m][2] = hmul2u(fp4pair(w << 8), dl);
                a[m][3] = hmul2u(fp4pair(w << 12), dh);
            }
#pragma unroll
            for (unsigned np = 0; np < 4; ++np) {
                unsigned b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, bbase + np * 16u * 64u + bx[ks]);
#pragma unroll
                for (unsigned m = 0; m < 2; ++m) {
                    mma_f16(acc[m][2 * np], a[m], b0, b1);
                    mma_f16(acc[m][2 * np + 1], a[m], b2, b3);
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * 16384.0f;
#pragma unroll
    for (unsigned m = 0; m < 2; ++m) {
        const unsigned r_lo = row0 + (2u * wm + m) * 16u + g, r_hi = r_lo + 8u;
#pragma unroll
        for (unsigned nt = 0; nt < 8; ++nt) {
            const unsigned j0 = wn * 64u + nt * 8u + 2u * t, j1 = j0 + 1u;
            if (j0 < count) {
                float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
                yr[r_lo] = acc[m][nt][0] * ms;
                yr[r_hi] = acc[m][nt][2] * ms;
            }
            if (j1 < count) {
                float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
                yr[r_lo] = acc[m][nt][1] * ms;
                yr[r_hi] = acc[m][nt][3] * ms;
            }
        }
    }
}

// =============================================================================================
// Native MXFP4 decode GEMV: values in the NVFP4 nibble layout (`qs`, K/2 bytes per row), one
// E8M0 scale byte per 32 values (`es`, K/32 bytes per row: the checkpoint's own scales). Same
// structure as gemv_fp4_smem (activations staged in shared memory, weights streamed): one scale
// per 16-byte unit, 2^(e - 128) from the exponent bits (the extra 2^-1 undoes the doubled
// E2M1 table). Same parameters as GEMV_Q_ENTRY (aux = es, mat_aux = n * K / 32); mat_scale
// is ignored (the scales are absolute).
__device__ __forceinline__ float warp_sum_f(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ unsigned ld_stream_u8(const void* p) {
    unsigned short r;
    asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];\n" : "=h"(r) : "l"(p));
    return r;
}

template <unsigned U>
__device__ __forceinline__ void gemv_mx4_smem(const u8* __restrict__ qs, const u8* __restrict__ es, const signed char* __restrict__ xq,
                                              const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                              u64 mat_es, unsigned xq_shared, const int* __restrict__ ids, unsigned n_mats) {
    extern __shared__ uint4 smem4[];
    const unsigned s = blockIdx.y;
    const unsigned sx = xq_shared ? 0u : s;
    uint4* sq = smem4;
    float* sd = reinterpret_cast<float*>(reinterpret_cast<signed char*>(smem4) + K);
    {
        const uint4* gq = reinterpret_cast<const uint4*>(xq + (u64)sx * K);
        for (unsigned i = threadIdx.x; i < (K >> 4); i += blockDim.x) sq[i] = __ldg(gq + i);
        const float* gd = xd + (u64)sx * (K >> 5);
        for (unsigned i = threadIdx.x; i < (K >> 5); i += blockDim.x) sd[i] = __ldg(gd + i);
    }
    __syncthreads();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= N) return;
    const unsigned e = ids ? min((unsigned)ids[s], n_mats - 1u) : s;
    const u8* w = qs + e * mat_qs + (u64)n * (K >> 1);
    const u8* we = es + e * mat_es + (u64)n * (K >> 5);
    const unsigned units = K >> 5;
    float acc = 0.0f;
    for (unsigned base = 0; base < units; base += 32u * U) {
        uint4 wv[U];
        unsigned sc[U];
#pragma unroll
        for (unsigned i = 0; i < U; ++i) {
            const unsigned u = base + lane + 32u * i;
            if (u < units) {
                wv[i] = ld_stream16(w + (u64)u * 16u);
                sc[i] = ld_stream_u8(we + u);
            }
        }
#pragma unroll
        for (unsigned i = 0; i < U; ++i) {
            const unsigned u = base + lane + 32u * i;
            if (u < units) {
                const uint4 x0 = sq[2u * u], x1 = sq[2u * u + 1u];
                const int2 a0 = table16((int)wv[i].x, k_e2m1x2), a1 = table16((int)wv[i].y, k_e2m1x2);
                const int2 b0 = table16((int)wv[i].z, k_e2m1x2), b1 = table16((int)wv[i].w, k_e2m1x2);
                int t = __dp4a(a0.x, (int)x0.x, 0);
                t = __dp4a(a1.x, (int)x0.y, t);
                t = __dp4a(a0.y, (int)x0.z, t);
                t = __dp4a(a1.y, (int)x0.w, t);
                t = __dp4a(b0.x, (int)x1.x, t);
                t = __dp4a(b1.x, (int)x1.y, t);
                t = __dp4a(b0.y, (int)x1.z, t);
                t = __dp4a(b1.y, (int)x1.w, t);
                const float f = sc[i] >= 2u ? __int_as_float((int)((sc[i] - 1u) << 23)) : 0.0f;   // 2^(e - 128)
                acc = fmaf((float)t, f * sd[u], acc);
            }
        }
    }
    acc = warp_sum_f(acc);
    if (lane == 0) y[(u64)s * N + n] = acc;
}

extern "C" __global__ void __launch_bounds__(256) astral_gemv_mx4_s1(
    const u8* __restrict__ qs, const u8* __restrict__ es, const signed char* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_es, unsigned xq_shared, const int* __restrict__ ids,
    const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();
    (void)mat_scale;
    gemv_mx4_smem<6>(qs, es, xq, xd, y, N, K, mat_qs, mat_es, xq_shared, ids, n_mats);
}

// =============================================================================================
// Tensor-core GEMM v7 (prefill, NVFP4 fragment layout): Hopper warpgroup MMA (wgmma, sm_90a).
// Block = 2 warpgroups = 128 rows x 128 tokens. A (weights) is dequantised exactly as in v5 into
// the per-warp m16n8k16 A-fragment registers, which is also wgmma's register-A layout; B (f16
// activations) is read by the tensor cores straight from shared memory through a descriptor
// (K-major, 128-byte swizzle: the v5 tile layout, 1024-byte aligned). One
// wgmma.m64n128k16 per warpgroup per 16-column step: no ldmatrix, no per-warp MMA issue.
// Same parameters, layout and limits as v5. sm_90a only (traps elsewhere).
struct __align__(1024) G7Stage {
    __half b[G5_TOK * 64];        // swizzled, 128 bytes per token row (1024-byte aligned)
    uint4 a[G5_ROWS / 16 * 32];
    uint2 sc[G5_ROWS / 16 * 8];
};

__device__ __forceinline__ unsigned long long wgmma_desc(const void* smem) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem);
    unsigned long long d = (unsigned long long)((addr & 0x3ffffu) >> 4);
    d |= 1ull << 16;                    // leading byte offset (unused for swizzled K-major)
    d |= (unsigned long long)(1024 >> 4) << 32;   // stride byte offset: 8 rows x 128 B
    d |= 1ull << 62;                    // 128-byte swizzle
    return d;
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void wgmma_m64n128k16(float (&d)[64], const unsigned (&a)[4], unsigned long long db) {
    asm volatile("{\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
                 "}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
#endif

extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_wgmma(
    const u8* __restrict__ frag, const u8* __restrict__ fscale, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,
    unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, unsigned kc_per_split) { PDL_WAIT();
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    __shared__ G7Stage sm[2];
    __shared__ unsigned xrow[G5_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t = lane & 3u, g = lane >> 2;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G5_TOK), idx_len - start);
    const unsigned row0 = blockIdx.x * G5_ROWS;
    if (count == 0 || row0 >= N) return;
    if (tid < G5_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned KC = K / 64u, NT = N / 16u;
    const unsigned kc0 = blockIdx.z * kc_per_split;
    if (kc0 >= KC) return;
    const unsigned KCS = min(kc_per_split, KC - kc0);
    const bool split = gridDim.z > 1;
    const uint4* fa = reinterpret_cast<const uint4*>(frag) + ((u64)e * NT + blockIdx.x * 8u) * KC * 32u;
    const uint2* fs = reinterpret_cast<const uint2*>(fscale) + ((u64)e * NT + blockIdx.x * 8u) * KC * 8u;
    auto load = [&](unsigned stage, unsigned kcl) {
        G7Stage& S = sm[stage];
        const unsigned kc = kc0 + kcl;
        cp_async16(&S.a[tid], fa + ((u64)(tid >> 5) * KC + kc) * 32u + (tid & 31u));
        if (tid < 32) cp_async16(reinterpret_cast<uint4*>(S.sc) + tid, reinterpret_cast<const uint4*>(fs + ((u64)(tid >> 2) * KC + kc) * 8u) + (tid & 3u));
        const unsigned k0 = kc * 64u;
        for (unsigned c = tid; c < G5_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };
    float d[64];
#pragma unroll
    for (unsigned i = 0; i < 64; ++i) d[i] = 0.0f;
    load(0, 0);
    cp_async_commit();
    const __half2 k8 = __float2half2_rn(256.0f);
    for (unsigned kc = 0; kc < KCS; ++kc) {
        if (kc + 1 < KCS) load((kc + 1) & 1u, kc + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // cp.async data -> async proxy (wgmma)
        const G7Stage& S = sm[kc & 1u];
        const uint4 wq = S.a[warp * 32u + lane];
        const uint2 sb = S.sc[warp * 8u + g];
        const unsigned w4[4] = {wq.x, wq.y, wq.z, wq.w};
        const unsigned s4[2] = {sb.x, sb.y};
        unsigned a[4][4];
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            const unsigned sbytes = (s4[ks >> 1] >> ((ks & 1u) * 16u)) & 0xffffu;
            const unsigned sbits = ((sbytes & 0xffu) << 7) | ((sbytes >> 8) << 23);
            const __half2 s2 = __hmul2(*reinterpret_cast<const __half2*>(&sbits), k8);
            const __half2 dl = __low2half2(s2), dh = __high2half2(s2);
            const unsigned w = w4[ks];
            a[ks][0] = hmul2u(fp4pair(w), dl);
            a[ks][1] = hmul2u(fp4pair(w << 4), dh);
            a[ks][2] = hmul2u(fp4pair(w << 8), dl);
            a[ks][3] = hmul2u(fp4pair(w << 12), dh);
        }
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const unsigned long long db = wgmma_desc(S.b);
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) wgmma_m64n128k16(d, a[ks], db + (unsigned long long)(ks * 2u));   // +32 bytes per k16
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        __syncthreads();
    }
    cp_async_wait<0>();
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * 16384.0f;
    const unsigned r_lo = row0 + warp * 16u + g, r_hi = r_lo + 8u;
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) {
        const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
        if (j0 < count) {
            float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
            if (split) { atomicAdd(yr + r_lo, d[4 * nt] * ms); atomicAdd(yr + r_hi, d[4 * nt + 2] * ms); }
            else { yr[r_lo] = d[4 * nt] * ms; yr[r_hi] = d[4 * nt + 2] * ms; }
        }
        if (j1 < count) {
            float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
            if (split) { atomicAdd(yr + r_lo, d[4 * nt + 1] * ms); atomicAdd(yr + r_hi, d[4 * nt + 3] * ms); }
            else { yr[r_lo] = d[4 * nt + 1] * ms; yr[r_hi] = d[4 * nt + 3] * ms; }
        }
    }
#else
    __trap();
#endif
}

// v8: v7 with one wgmma group in flight: 3 shared-memory stages (dynamic, 3 x 21 KB), A
// registers double-buffered (the K loop unrolled by 2), and wgmma.wait_group 1 before a stage
// is reused, so the next stage's dequant overlaps the tensor cores. Same parameters as v7.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void g8_dequant(const G7Stage& S, unsigned warp, unsigned lane, unsigned g, unsigned (&a)[4][4]) {
    const __half2 k8 = __float2half2_rn(256.0f);
    const uint4 wq = S.a[warp * 32u + lane];
    const uint2 sb = S.sc[warp * 8u + g];
    const unsigned w4[4] = {wq.x, wq.y, wq.z, wq.w};
    const unsigned s4[2] = {sb.x, sb.y};
#pragma unroll
    for (unsigned ks = 0; ks < 4; ++ks) {
        const unsigned sbytes = (s4[ks >> 1] >> ((ks & 1u) * 16u)) & 0xffffu;
        const unsigned sbits = ((sbytes & 0xffu) << 7) | ((sbytes >> 8) << 23);
        const __half2 s2 = __hmul2(*reinterpret_cast<const __half2*>(&sbits), k8);
        const __half2 dl = __low2half2(s2), dh = __high2half2(s2);
        const unsigned w = w4[ks];
        a[ks][0] = hmul2u(fp4pair(w), dl);
        a[ks][1] = hmul2u(fp4pair(w << 4), dh);
        a[ks][2] = hmul2u(fp4pair(w << 8), dl);
        a[ks][3] = hmul2u(fp4pair(w << 12), dh);
    }
}
#endif

extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_wgmma2(
    const u8* __restrict__ frag, const u8* __restrict__ fscale, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,
    unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, unsigned kc_per_split) { PDL_WAIT();
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    extern __shared__ __align__(1024) unsigned char g8smem[];
    G7Stage* sm = reinterpret_cast<G7Stage*>(g8smem);
    __shared__ unsigned xrow[G5_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t = lane & 3u, g = lane >> 2;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G5_TOK), idx_len - start);
    const unsigned row0 = blockIdx.x * G5_ROWS;
    if (count == 0 || row0 >= N) return;
    if (tid < G5_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned KC = K / 64u, NT = N / 16u;
    const unsigned kc0 = blockIdx.z * kc_per_split;
    if (kc0 >= KC) return;
    const unsigned KCS = min(kc_per_split, KC - kc0);
    const bool split = gridDim.z > 1;
    const uint4* fa = reinterpret_cast<const uint4*>(frag) + ((u64)e * NT + blockIdx.x * 8u) * KC * 32u;
    const uint2* fs = reinterpret_cast<const uint2*>(fscale) + ((u64)e * NT + blockIdx.x * 8u) * KC * 8u;
    auto load = [&](unsigned stage, unsigned kcl) {
        G7Stage& S = sm[stage];
        const unsigned kc = kc0 + kcl;
        cp_async16(&S.a[tid], fa + ((u64)(tid >> 5) * KC + kc) * 32u + (tid & 31u));
        if (tid < 32) cp_async16(reinterpret_cast<uint4*>(S.sc) + tid, reinterpret_cast<const uint4*>(fs + ((u64)(tid >> 2) * KC + kc) * 8u) + (tid & 3u));
        const unsigned k0 = kc * 64u;
        for (unsigned c = tid; c < G5_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };
    float d[64];
#pragma unroll
    for (unsigned i = 0; i < 64; ++i) d[i] = 0.0f;
    load(0, 0);
    cp_async_commit();
    if (KCS > 1) load(1, 1);
    cp_async_commit();
    unsigned a0[4][4], a1[4][4];
    // One K step: wait for its stage, dequant into A, issue its 4 wgmmas, keep 1 group in flight,
    // then refill the stage two steps ahead (the one the previous group just released).
    auto step = [&](unsigned kc, unsigned (&a)[4][4]) {
        cp_async_wait<1>();
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        const G7Stage& S = sm[kc % 3u];
        g8_dequant(S, warp, lane, g, a);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const unsigned long long db = wgmma_desc(S.b);
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) wgmma_m64n128k16(d, a[ks], db + (unsigned long long)(ks * 2u));
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        __syncthreads();   // both warpgroups released stage kc - 1
        if (kc + 2 < KCS) load((kc + 2) % 3u, kc + 2);
        cp_async_commit();
    };
    unsigned kc = 0;
    for (; kc + 1 < KCS; kc += 2) {
        step(kc, a0);
        step(kc + 1, a1);
    }
    if (kc < KCS) step(kc, a0);
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    cp_async_wait<0>();
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * 16384.0f;
    const unsigned r_lo = row0 + warp * 16u + g, r_hi = r_lo + 8u;
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) {
        const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
        if (j0 < count) {
            float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
            if (split) { atomicAdd(yr + r_lo, d[4 * nt] * ms); atomicAdd(yr + r_hi, d[4 * nt + 2] * ms); }
            else { yr[r_lo] = d[4 * nt] * ms; yr[r_hi] = d[4 * nt + 2] * ms; }
        }
        if (j1 < count) {
            float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
            if (split) { atomicAdd(yr + r_lo, d[4 * nt + 1] * ms); atomicAdd(yr + r_hi, d[4 * nt + 3] * ms); }
            else { yr[r_lo] = d[4 * nt + 1] * ms; yr[r_hi] = d[4 * nt + 3] * ms; }
        }
    }
#else
    __trap();
#endif
}

// Native MXFP4 decode GEMV with each row's K split over WR warps (8 / WR rows per block),
// partial sums reduced in shared memory: more blocks and fewer dependent load rounds for short,
// wide matrices (N <= 8192, e.g. 5120 x 17408). Same parameters as astral_gemv_mx4_s1.
template <unsigned U, unsigned WR>
__device__ __forceinline__ void gemv_mx4_split(const u8* __restrict__ qs, const u8* __restrict__ es, const signed char* __restrict__ xq,
                                               const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                               u64 mat_es, unsigned xq_shared, const int* __restrict__ ids, unsigned n_mats) {
    extern __shared__ uint4 smem4[];
    __shared__ float part[8];
    const unsigned s = blockIdx.y;
    const unsigned sx = xq_shared ? 0u : s;
    uint4* sq = smem4;
    float* sd = reinterpret_cast<float*>(reinterpret_cast<signed char*>(smem4) + K);
    {
        const uint4* gq = reinterpret_cast<const uint4*>(xq + (u64)sx * K);
        for (unsigned i = threadIdx.x; i < (K >> 4); i += blockDim.x) sq[i] = __ldg(gq + i);
        const float* gd = xd + (u64)sx * (K >> 5);
        for (unsigned i = threadIdx.x; i < (K >> 5); i += blockDim.x) sd[i] = __ldg(gd + i);
    }
    __syncthreads();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned rpb = (blockDim.x >> 5) / WR;               // rows per block
    const unsigned r = warp / WR, piece = warp % WR;
    const unsigned n = blockIdx.x * rpb + r;
    const unsigned units = K >> 5;
    const unsigned u0 = piece * units / WR, u1 = (piece + 1) * units / WR;
    float acc = 0.0f;
    if (n < N) {
        const unsigned e = ids ? min((unsigned)ids[s], n_mats - 1u) : s;
        const u8* w = qs + e * mat_qs + (u64)n * (K >> 1);
        const u8* we = es + e * mat_es + (u64)n * (K >> 5);
        for (unsigned base = u0; base < u1; base += 32u * U) {
            uint4 wv[U];
            unsigned sc[U];
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + lane + 32u * i;
                if (u < u1) {
                    wv[i] = ld_stream16(w + (u64)u * 16u);
                    sc[i] = ld_stream_u8(we + u);
                }
            }
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + lane + 32u * i;
                if (u < u1) {
                    const uint4 x0 = sq[2u * u], x1 = sq[2u * u + 1u];
                    const int2 a0 = table16((int)wv[i].x, k_e2m1x2), a1 = table16((int)wv[i].y, k_e2m1x2);
                    const int2 b0 = table16((int)wv[i].z, k_e2m1x2), b1 = table16((int)wv[i].w, k_e2m1x2);
                    int t = __dp4a(a0.x, (int)x0.x, 0);
                    t = __dp4a(a1.x, (int)x0.y, t);
                    t = __dp4a(a0.y, (int)x0.z, t);
                    t = __dp4a(a1.y, (int)x0.w, t);
                    t = __dp4a(b0.x, (int)x1.x, t);
                    t = __dp4a(b1.x, (int)x1.y, t);
                    t = __dp4a(b0.y, (int)x1.z, t);
                    t = __dp4a(b1.y, (int)x1.w, t);
                    const float f = sc[i] >= 2u ? __int_as_float((int)((sc[i] - 1u) << 23)) : 0.0f;
                    acc = fmaf((float)t, f * sd[u], acc);
                }
            }
        }
    }
    acc = warp_sum_f(acc);
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (piece == 0 && lane == 0 && n < N) {
        float tot = 0.0f;
#pragma unroll
        for (unsigned q = 0; q < WR; ++q) tot += part[r * WR + q];
        y[(u64)s * N + n] = tot;
    }
}

#define GEMV_MX4_SPLIT_ENTRY(NAME, WR)                                                                              \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ es, const signed char* __restrict__ xq,                  \
        const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_es,        \
        unsigned xq_shared, const int* __restrict__ ids, const float* __restrict__ mat_scale, unsigned n_mats) {    \
        PDL_WAIT();                                                                                                 \
        (void)mat_scale;                                                                                            \
        gemv_mx4_split<6, WR>(qs, es, xq, xd, y, N, K, mat_qs, mat_es, xq_shared, ids, n_mats);                     \
    }
GEMV_MX4_SPLIT_ENTRY(astral_gemv_mx4_w2, 2)
GEMV_MX4_SPLIT_ENTRY(astral_gemv_mx4_w4, 4)

// =============================================================================================
// Q4-14d (P1 prefill, opt-in, ASTRAL_P1_PREFILL): routed-expert work items for launch_mma (GEMM v3, f16 activations)
// from astral_moe_sort_slots' output. Expert e's sorted slots become items [e, start, count] of up to MMA_TOK slots in
// expert order; the list is padded with empty items up to max_items (launch_mma's grid; empty items return at once).
// idx receives the sorted slots, clamped to the launch, as launch_mma's xidx and yidx. One block.
extern "C" __global__ void __launch_bounds__(1024) astral_moe_mma_items(const int* __restrict__ order, const int* __restrict__ start,
                                                                     unsigned slots, unsigned n_mats, unsigned max_items,
                                                                     unsigned* __restrict__ items, unsigned* __restrict__ idx, unsigned tok) { PDL_WAIT();
    __shared__ unsigned first[1025];
    if (threadIdx.x == 0) {
        unsigned a = 0u;
        for (unsigned e = 0; e < n_mats; ++e) {
            first[e] = a;
            const unsigned b = min((unsigned)start[e], slots), c = max(min((unsigned)start[e + 1], slots), b);
            a += (c - b + tok - 1u) / tok;
        }
        first[n_mats] = min(a, max_items);
    }
    __syncthreads();
    for (unsigned e = threadIdx.x; e < n_mats; e += blockDim.x) {
        const unsigned b = min((unsigned)start[e], slots), c = max(min((unsigned)start[e + 1], slots), b);
        for (unsigned j = first[e], s = b; s < c && j < max_items; ++j, s += tok) {
            items[3u * j] = e;
            items[3u * j + 1u] = s;
            items[3u * j + 2u] = min(tok, c - s);
        }
    }
    for (unsigned j = first[n_mats] + threadIdx.x; j < max_items; j += blockDim.x) {
        items[3u * j] = 0u;
        items[3u * j + 1u] = 0u;
        items[3u * j + 2u] = 0u;
    }
    for (unsigned s = threadIdx.x; s < slots; s += blockDim.x) idx[s] = min((unsigned)order[s], slots - 1u);
}

// Q4-14d (P1 prefill, opt-in): a BF16 matrix times T rows of f32 activations on tensor cores, mma m16n8k8 TF32
// accumulating in f32: y[t * N + n] = sum_k x[t * x_stride + k] W[n, k] (times mat_scale[0] when given) for t < T.
// A BF16 weight is exact in TF32 (its bits << 16); an activation is rounded to TF32 (cvt.rna, 10-bit mantissa). Every
// output sums K in stages of 32, each as four k8 mma steps in order, whatever T, the tile shape or the tile it falls in,
// so a row's outputs do not depend on the launch it shares or on which entry ran; they differ from the GEMV's (P0).
// A block is 4 warps (2 x 2) of MI m16 tiles by NJ n8 tiles each, so BM = 32 MI rows of x by BN = 16 NJ rows of W; K is
// double-buffered with cp.async, rows past T or N zero-filled. Entries: astral_gemm_bf16_tf32 (64 x 64) and
// astral_gemm_bf16_tf32_s (32 x 32, for launches whose 64 x 64 grid would not fill the GPU). Needs K % 32 == 0,
// x_stride % 4 == 0 and 16-byte aligned x (Gemv::launch_tf32 checks). grid = (ceil(N / BN), ceil(T / BM)).
#define TF_BK 32
#define TF_XP 36   // f32 activation smem row: 32 + 4 pad (conflict-free fragment reads)
#define TF_WP 40   // bf16 weight smem row: 32 + 8 pad
__device__ __forceinline__ void tf_cp16(void* smem, const void* g, bool ok) {
    const unsigned sp = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sp), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ unsigned tf32_rna(float v) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(v));
    return r;
}
__device__ __forceinline__ void mma_tf32(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <unsigned MI, unsigned NJ>
__device__ __forceinline__ void gemm_bf16_tf32(const u8* __restrict__ qs, const float* __restrict__ x, float* __restrict__ y, unsigned N,
                                               unsigned K, unsigned x_stride, unsigned T, const float* __restrict__ mat_scale) {
    constexpr unsigned BM = 32u * MI, BN = 16u * NJ;
    __shared__ __align__(16) float xs[2][BM][TF_XP];
    __shared__ __align__(16) u16 ws[2][BN][TF_WP];
    const u16* w = reinterpret_cast<const u16*>(qs);
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const unsigned wm = (warp >> 1) * 16u * MI, wn = (warp & 1u) * 8u * NJ;
    auto stage = [&](unsigned buf, unsigned k0) {
        for (unsigned c = tid; c < BM * 8u; c += blockDim.x) {   // BM rows x 8 chunks of 4 floats
            const unsigned r = c >> 3, col = (c & 7u) * 4u;
            const bool ok = m0 + r < T;
            tf_cp16(&xs[buf][r][col], x + (u64)(ok ? m0 + r : 0u) * x_stride + k0 + col, ok);
        }
        for (unsigned c = tid; c < BN * 4u; c += blockDim.x) {   // BN rows x 4 chunks of 8 bf16
            const unsigned r = c >> 2, col = (c & 3u) * 8u;
            const bool ok = n0 + r < N;
            tf_cp16(&ws[buf][r][col], w + (u64)(ok ? n0 + r : 0u) * K + k0 + col, ok);
        }
        cp_async_commit();
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (unsigned i = 0; i < MI; ++i)
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    const unsigned nk = K / TF_BK;
    stage(0u, 0u);
    for (unsigned kt = 0; kt < nk; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < nk) {
            stage(buf ^ 1u, (kt + 1u) * TF_BK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (unsigned kk = 0; kk < TF_BK; kk += 8u) {
            unsigned a[MI][4], b[NJ][2];
#pragma unroll
            for (unsigned i = 0; i < MI; ++i) {
                const unsigned r = wm + i * 16u + g;
                a[i][0] = tf32_rna(xs[buf][r][kk + t4]);
                a[i][1] = tf32_rna(xs[buf][r + 8u][kk + t4]);
                a[i][2] = tf32_rna(xs[buf][r][kk + t4 + 4u]);
                a[i][3] = tf32_rna(xs[buf][r + 8u][kk + t4 + 4u]);
            }
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) {
                const unsigned c = wn + j * 8u + g;
                b[j][0] = (unsigned)ws[buf][c][kk + t4] << 16;
                b[j][1] = (unsigned)ws[buf][c][kk + t4 + 4u] << 16;
            }
#pragma unroll
            for (unsigned i = 0; i < MI; ++i)
#pragma unroll
                for (unsigned j = 0; j < NJ; ++j) mma_tf32(acc[i][j], a[i], b[j][0], b[j][1]);
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < MI; ++i) {
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                const float v0 = acc[i][j][2u * h], v1 = acc[i][j][2u * h + 1u];
                if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
                if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
            }
        }
    }
}
#define GEMM_TF32_ENTRY(NAME, MI, NJ)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(const u8* __restrict__ qs, const float* __restrict__ x,     \
                                                           float* __restrict__ y, unsigned N, unsigned K,              \
                                                           unsigned x_stride, unsigned T, const float* __restrict__ mat_scale) { \
        PDL_WAIT();                                                                                                    \
        gemm_bf16_tf32<MI, NJ>(qs, x, y, N, K, x_stride, T, mat_scale);                                                \
    }
GEMM_TF32_ENTRY(astral_gemm_bf16_tf32, 2, 4)
GEMM_TF32_ENTRY(astral_gemm_bf16_tf32_s, 1, 2)

// Q4-17a (dense Q8_0, opt-in ASTRAL_Q4_DENSE=q8): gemm_bf16_tf32 for a Q8_0 matrix (value plane: K int8 per row; scale
// plane: K / 32 f16 per row, astral_quant::repack_q8_0). TF_BK is the Q8_0 block, so a stage of 32 k is one block per
// weight row: its four k8 mma steps run on the int8 values (exact in TF32) into a zeroed partial, which is then
// multiplied by the row's block scale and added to the f32 sum (one fmaf per output and block, in k order). Activations
// are rounded to TF32 as in gemm_bf16_tf32, so a row's outputs do not depend on T, the tile or the entry; they differ
// from the Q8_0 GEMV's (P0) by the activations' TF32 rounding and the order of the sums. Grid and limits as there.
#define TF_QP 48   // int8 weight smem row: 32 + 16 pad (16-byte aligned rows; a quad's bytes share one word)
template <unsigned MI, unsigned NJ>
__device__ __forceinline__ void gemm_q8_tf32(const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x,
                                             float* __restrict__ y, unsigned N, unsigned K, unsigned x_stride, unsigned T,
                                             const float* __restrict__ mat_scale) {
    constexpr unsigned BM = 32u * MI, BN = 16u * NJ;
    __shared__ __align__(16) float xs[2][BM][TF_XP];
    __shared__ __align__(16) signed char wq[2][BN][TF_QP];
    __shared__ float wd[2][BN];
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K / TF_BK;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const unsigned wm = (warp >> 1) * 16u * MI, wn = (warp & 1u) * 8u * NJ;
    auto stage = [&](unsigned buf, unsigned k0) {
        for (unsigned c = tid; c < BM * 8u; c += blockDim.x) {   // BM rows x 8 chunks of 4 floats
            const unsigned r = c >> 3, col = (c & 7u) * 4u;
            const bool ok = m0 + r < T;
            tf_cp16(&xs[buf][r][col], x + (u64)(ok ? m0 + r : 0u) * x_stride + k0 + col, ok);
        }
        for (unsigned c = tid; c < BN * 2u; c += blockDim.x) {   // BN rows x 2 chunks of 16 int8
            const unsigned r = c >> 1, col = (c & 1u) * 16u;
            const bool ok = n0 + r < N;
            tf_cp16(&wq[buf][r][col], qs + (u64)(ok ? n0 + r : 0u) * K + k0 + col, ok);
        }
        // The previous reader of wd[buf] finished before the loop's trailing __syncthreads.
        for (unsigned r = tid; r < BN; r += blockDim.x)
            wd[buf][r] = n0 + r < N ? __half2float(__ushort_as_half(__ldg(sc + (u64)(n0 + r) * kb + k0 / TF_BK))) : 0.0f;
        cp_async_commit();
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (unsigned i = 0; i < MI; ++i)
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    stage(0u, 0u);
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < kb) {
            stage(buf ^ 1u, (kt + 1u) * TF_BK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        float part[MI][NJ][4];
#pragma unroll
        for (unsigned i = 0; i < MI; ++i)
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) part[i][j][0] = part[i][j][1] = part[i][j][2] = part[i][j][3] = 0.0f;
#pragma unroll
        for (unsigned kk = 0; kk < TF_BK; kk += 8u) {
            unsigned a[MI][4], b[NJ][2];
#pragma unroll
            for (unsigned i = 0; i < MI; ++i) {
                const unsigned r = wm + i * 16u + g;
                a[i][0] = tf32_rna(xs[buf][r][kk + t4]);
                a[i][1] = tf32_rna(xs[buf][r + 8u][kk + t4]);
                a[i][2] = tf32_rna(xs[buf][r][kk + t4 + 4u]);
                a[i][3] = tf32_rna(xs[buf][r + 8u][kk + t4 + 4u]);
            }
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) {
                const unsigned c = wn + j * 8u + g;
                b[j][0] = __float_as_uint((float)wq[buf][c][kk + t4]);
                b[j][1] = __float_as_uint((float)wq[buf][c][kk + t4 + 4u]);
            }
#pragma unroll
            for (unsigned i = 0; i < MI; ++i)
#pragma unroll
                for (unsigned j = 0; j < NJ; ++j) mma_tf32(part[i][j], a[i], b[j][0], b[j][1]);
        }
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) {
            const unsigned c = wn + j * 8u + 2u * t4;   // C fragment: elements 0 / 2 in column c, 1 / 3 in c + 1
            const float d0 = wd[buf][c], d1 = wd[buf][c + 1u];
#pragma unroll
            for (unsigned i = 0; i < MI; ++i) {
                acc[i][j][0] = __fmaf_rn(part[i][j][0], d0, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(part[i][j][1], d1, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(part[i][j][2], d0, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(part[i][j][3], d1, acc[i][j][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < MI; ++i) {
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                const float v0 = acc[i][j][2u * h], v1 = acc[i][j][2u * h + 1u];
                if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
                if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
            }
        }
    }
}
#define GEMM_Q8_TF32_ENTRY(NAME, MI, NJ)                                                                               \
    extern "C" __global__ void __launch_bounds__(128) NAME(const u8* __restrict__ qs, const u8* __restrict__ aux,      \
                                                           const float* __restrict__ x, float* __restrict__ y,         \
                                                           unsigned N, unsigned K, unsigned x_stride, unsigned T,      \
                                                           const float* __restrict__ mat_scale) {                      \
        PDL_WAIT();                                                                                                    \
        gemm_q8_tf32<MI, NJ>(qs, aux, x, y, N, K, x_stride, T, mat_scale);                                             \
    }
GEMM_Q8_TF32_ENTRY(astral_gemm_q8_0_tf32, 2, 4)
GEMM_Q8_TF32_ENTRY(astral_gemm_q8_0_tf32_s, 1, 2)

// M4-C (opt-in ASTRAL_Q4_DENSE_MMA=f16): gemm_q8_tf32 on mma m16n8k16 with F16 operands and f32 sums. A Q8_0 value is
// exact in f16; an activation is rounded to f16 (cvt.rn: the 10-bit mantissa of TF32, but a 5-bit exponent, so |x|
// above 65,504 overflows and |x| below 2^-14 loses bits). A stage of 32 k (one Q8_0 block) is two k16 mma steps into a
// zeroed partial, then one fmaf by the row's block scale per output, in k order, so a row's outputs do not depend on T,
// the tile or the entry; they differ from gemm_q8_tf32's by the activations' rounding and the mma's internal sums. On
// SM89 the f16 mma with f32 sums has twice the TF32 rate. Grid, staging and limits as gemm_q8_tf32.
#define TF_XP16 40   // f32 activation smem row of the f16 entries: 32 + 8 pad (conflict-free 8-byte fragment reads)
// (mma_f16, the m16n8k16 f16 mma with f32 sums, is defined above for the NVFP4 / Q8_0 f16 GEMMs.)
// Two f32 to f16 (round to nearest even), lo in the low half.
__device__ __forceinline__ unsigned f16x2_rn(float2 v) {
    const __half2 h = __floats2half2_rn(v.x, v.y);
    return *reinterpret_cast<const unsigned*>(&h);
}
// The two int8 in bytes 0 and 1 of v to f16, exactly: 0x64XX with XX = b ^ 0x80 is 1024 + (b + 128) in f16; minus 1152.
__device__ __forceinline__ unsigned i8x2_f16x2(unsigned v) {
    const unsigned x = __byte_perm(v ^ 0x8080u, 0x6464u, 0x5140u);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&x), __float2half2_rn(1152.0f));
    return *reinterpret_cast<const unsigned*>(&h);
}
template <unsigned MI, unsigned NJ, bool Q6 = false>
__device__ __forceinline__ void gemm_q8_f16(const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x,
                                            float* __restrict__ y, unsigned N, unsigned K, unsigned x_stride, unsigned T,
                                            const float* __restrict__ mat_scale) {
    constexpr unsigned BM = 32u * MI, BN = 16u * NJ;
    __shared__ __align__(16) float xs[2][BM][TF_XP16];
    __shared__ __align__(16) signed char wq[2][BN][TF_QP];
    __shared__ float wd[2][BN];
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K / TF_BK;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const unsigned wm = (warp >> 1) * 16u * MI, wn = (warp & 1u) * 8u * NJ;
    auto stage = [&](unsigned buf, unsigned k0) {
        for (unsigned c = tid; c < BM * 8u; c += blockDim.x) {   // BM rows x 8 chunks of 4 floats
            const unsigned r = c >> 3, col = (c & 7u) * 4u;
            const bool ok = m0 + r < T;
            tf_cp16(&xs[buf][r][col], x + (u64)(ok ? m0 + r : 0u) * x_stride + k0 + col, ok);
        }
        for (unsigned c = tid; c < BN * 2u; c += blockDim.x) {   // BN rows x 2 chunks of 16 int8
            const unsigned r = c >> 1, col = (c & 1u) * 16u;
            const bool ok = n0 + r < N;
            if constexpr (Q6) {
                // L4: two six-bit groups (8 bytes of nibbles, 4 of bit pairs) unpacked to the 16 int8 a Q8_0 row holds there,
                // stored directly (zeros past N, as tf_cp16 fills); wq[buf] is free, as for the cp.async form.
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    const u8* row = qs + (u64)(n0 + r) * (3u * (K >> 2));
                    const unsigned i2 = (k0 + col) >> 4;   // pair of groups
                    const uint2 lo = __ldg(reinterpret_cast<const uint2*>(row) + i2);
                    const unsigned hi = __ldg(reinterpret_cast<const unsigned*>(row + (K >> 1)) + i2);
                    const uint2 a = q6_unpack8(lo.x, hi & 0xffffu), b = q6_unpack8(lo.y, hi >> 16);
                    v = make_uint4(a.x, a.y, b.x, b.y);
                }
                *reinterpret_cast<uint4*>(&wq[buf][r][col]) = v;
            } else {
                tf_cp16(&wq[buf][r][col], qs + (u64)(ok ? n0 + r : 0u) * K + k0 + col, ok);
            }
        }
        // The previous reader of wd[buf] finished before the loop's trailing __syncthreads.
        for (unsigned r = tid; r < BN; r += blockDim.x)
            wd[buf][r] = n0 + r < N ? __half2float(__ushort_as_half(__ldg(sc + (u64)(n0 + r) * kb + k0 / TF_BK))) : 0.0f;
        cp_async_commit();
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (unsigned i = 0; i < MI; ++i)
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    stage(0u, 0u);
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < kb) {
            stage(buf ^ 1u, (kt + 1u) * TF_BK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        float part[MI][NJ][4];
#pragma unroll
        for (unsigned i = 0; i < MI; ++i)
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) part[i][j][0] = part[i][j][1] = part[i][j][2] = part[i][j][3] = 0.0f;
#pragma unroll
        for (unsigned kk = 0; kk < TF_BK; kk += 16u) {
            unsigned a[MI][4], b[NJ][2];
#pragma unroll
            for (unsigned i = 0; i < MI; ++i) {
                const unsigned r = wm + i * 16u + g, c = kk + 2u * t4;
                a[i][0] = f16x2_rn(*reinterpret_cast<const float2*>(&xs[buf][r][c]));
                a[i][1] = f16x2_rn(*reinterpret_cast<const float2*>(&xs[buf][r + 8u][c]));
                a[i][2] = f16x2_rn(*reinterpret_cast<const float2*>(&xs[buf][r][c + 8u]));
                a[i][3] = f16x2_rn(*reinterpret_cast<const float2*>(&xs[buf][r + 8u][c + 8u]));
            }
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) {
                const unsigned c = wn + j * 8u + g, k = kk + 2u * t4;
                b[j][0] = i8x2_f16x2(*reinterpret_cast<const unsigned short*>(&wq[buf][c][k]));
                b[j][1] = i8x2_f16x2(*reinterpret_cast<const unsigned short*>(&wq[buf][c][k + 8u]));
            }
#pragma unroll
            for (unsigned i = 0; i < MI; ++i)
#pragma unroll
                for (unsigned j = 0; j < NJ; ++j) mma_f16(part[i][j], a[i], b[j][0], b[j][1]);
        }
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) {
            const unsigned c = wn + j * 8u + 2u * t4;   // C fragment: elements 0 / 2 in column c, 1 / 3 in c + 1
            const float d0 = wd[buf][c], d1 = wd[buf][c + 1u];
#pragma unroll
            for (unsigned i = 0; i < MI; ++i) {
                acc[i][j][0] = __fmaf_rn(part[i][j][0], d0, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(part[i][j][1], d1, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(part[i][j][2], d0, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(part[i][j][3], d1, acc[i][j][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < MI; ++i) {
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                const float v0 = acc[i][j][2u * h], v1 = acc[i][j][2u * h + 1u];
                if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
                if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
            }
        }
    }
}
#define GEMM_Q8_F16_ENTRY(NAME, MI, NJ)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(const u8* __restrict__ qs, const u8* __restrict__ aux,      \
                                                           const float* __restrict__ x, float* __restrict__ y,         \
                                                           unsigned N, unsigned K, unsigned x_stride, unsigned T,      \
                                                           const float* __restrict__ mat_scale) {                      \
        PDL_WAIT();                                                                                                    \
        gemm_q8_f16<MI, NJ>(qs, aux, x, y, N, K, x_stride, T, mat_scale);                                              \
    }
GEMM_Q8_F16_ENTRY(astral_gemm_q8_0_f16, 2, 4)
GEMM_Q8_F16_ENTRY(astral_gemm_q8_0_f16_s, 1, 2)
// L4 (v3.0.435): the same on six-bit dense rows (unpacked into the weight tile; the same sums).
#define GEMM_Q6_F16_ENTRY(NAME, MI, NJ)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(const u8* __restrict__ qs, const u8* __restrict__ aux,      \
                                                           const float* __restrict__ x, float* __restrict__ y,         \
                                                           unsigned N, unsigned K, unsigned x_stride, unsigned T,      \
                                                           const float* __restrict__ mat_scale) {                      \
        PDL_WAIT();                                                                                                    \
        gemm_q8_f16<MI, NJ, true>(qs, aux, x, y, N, K, x_stride, T, mat_scale);                                        \
    }
GEMM_Q6_F16_ENTRY(astral_gemm_q6_f16, 2, 4)
GEMM_Q6_F16_ENTRY(astral_gemm_q6_f16_s, 1, 2)

// L4 (v3.0.442, B class, ASTRAL_Q4_DENSE_TC_MIN): y[t] = W x[t] for t < T <= 8 of a six-bit dense matrix (upload_q6) on tensor
// cores: m16n8k16 with the 16 rows of a block as A (unpacked from the packed row straight into the fragment), the tokens as the
// 8 columns of B (f16 activations, as the prefill's f16 GEMM), f32 sums. Eight warps split K by Q8_0 block (warp w: blocks w,
// w + 8, ...); each block's two mma are scaled by the rows' block scales, then the warps' sums add in warp order through shared
// memory, so a row's outputs depend on neither T nor the other rows. grid (ceil(N / 16)), 32 W threads; K % 32 == 0, x_stride
// even and x 8-byte aligned.
// The f16 pair of values 2 t4, 2 t4 + 1 of an eight-value group (lo: its nibble word, hi: its 16 bits of high pairs): u6 ^ 32 in
// the low bits of 0x6400 (1024 + u in f16, exact), minus 1056, is (u6 ^ 32) - 32, the signed six-bit value.
__device__ __forceinline__ unsigned q6_pair_f16(unsigned lo, unsigned hi, unsigned t4) {
    const unsigned nb = (lo >> (8u * t4)) & 0xffu, h = (hi >> (4u * t4)) & 0xfu;
    const unsigned ua = (nb & 0xfu) | (((h & 3u) ^ 2u) << 4), ub = (nb >> 4) | ((((h >> 2) & 3u) ^ 2u) << 4);
    const unsigned v = (0x6400u | ua) | ((0x6400u | ub) << 16);
    const __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&v), __float2half2_rn(1056.0f));
    return *reinterpret_cast<const unsigned*>(&r);
}
// W warps per block (8: the HX50 form; 16 / 32 under ASTRAL_Q4_Q6MMA_WIDE for matrices of few row blocks, other sums): warp w takes
// blocks w, w + W, ...; the loop is unrolled by two so each warp has two blocks' loads in flight (the same sums in the same order).
template <unsigned W>
__device__ __forceinline__ void gemv_q6_mma(const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x,
                                            float* __restrict__ y, unsigned N, unsigned K, unsigned x_stride, unsigned T,
                                            const float* __restrict__ mat_scale) {
    __shared__ float red[W][16][8];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned n0 = blockIdx.x * 16u, kb = K >> 5;
    const unsigned ra = min(n0 + g, N - 1u), rb = min(n0 + g + 8u, N - 1u);   // rows past N repeat the last (not written)
    const u8* pa = qs + (u64)ra * (3u * (K >> 2));
    const u8* pb = qs + (u64)rb * (3u * (K >> 2));
    const unsigned short* sc = reinterpret_cast<const unsigned short*>(aux);
    const bool tok = g < T;
    const float* xr = x + (u64)(tok ? g : 0u) * x_stride;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 2
    for (unsigned b = warp; b < kb; b += W) {
        const uint2 la0 = __ldg(reinterpret_cast<const uint2*>(pa) + 2u * b), la1 = __ldg(reinterpret_cast<const uint2*>(pa) + 2u * b + 1u);
        const uint2 lb0 = __ldg(reinterpret_cast<const uint2*>(pb) + 2u * b), lb1 = __ldg(reinterpret_cast<const uint2*>(pb) + 2u * b + 1u);
        const uint2 ha = __ldg(reinterpret_cast<const uint2*>(pa + (K >> 1)) + b), hb = __ldg(reinterpret_cast<const uint2*>(pb + (K >> 1)) + b);
        const float da = __half2float(__ushort_as_half(__ldg(sc + (u64)ra * kb + b)));
        const float db = __half2float(__ushort_as_half(__ldg(sc + (u64)rb * kb + b)));
        const float* xk = xr + 32u * b + 2u * t4;
        unsigned x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
        if (tok) {
            x0 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk)));
            x1 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk + 8)));
            x2 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk + 16)));
            x3 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk + 24)));
        }
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned a0[4] = {q6_pair_f16(la0.x, ha.x & 0xffffu, t4), q6_pair_f16(lb0.x, hb.x & 0xffffu, t4),
                                q6_pair_f16(la0.y, ha.x >> 16, t4), q6_pair_f16(lb0.y, hb.x >> 16, t4)};
        mma_f16(part, a0, x0, x1);
        const unsigned a1[4] = {q6_pair_f16(la1.x, ha.y & 0xffffu, t4), q6_pair_f16(lb1.x, hb.y & 0xffffu, t4),
                                q6_pair_f16(la1.y, ha.y >> 16, t4), q6_pair_f16(lb1.y, hb.y >> 16, t4)};
        mma_f16(part, a1, x2, x3);
        acc[0] = __fmaf_rn(part[0], da, acc[0]);
        acc[1] = __fmaf_rn(part[1], da, acc[1]);
        acc[2] = __fmaf_rn(part[2], db, acc[2]);
        acc[3] = __fmaf_rn(part[3], db, acc[3]);
    }
    // C fragment: rows g (0, 1) and g + 8 (2, 3), tokens 2 t4 (0, 2) and 2 t4 + 1 (1, 3).
    red[warp][g][2u * t4] = acc[0];
    red[warp][g][2u * t4 + 1u] = acc[1];
    red[warp][g + 8u][2u * t4] = acc[2];
    red[warp][g + 8u][2u * t4 + 1u] = acc[3];
    __syncthreads();
    if (threadIdx.x < 128u) {
        const unsigned r = threadIdx.x >> 3, t = threadIdx.x & 7u;
        float s = red[0][r][t];
#pragma unroll
        for (unsigned w = 1; w < W; ++w) s += red[w][r][t];
        if (n0 + r < N && t < T) y[(u64)t * N + n0 + r] = mat_scale ? s * mat_scale[0] : s;
    }
}
#define GEMV_Q6_MMA_ENTRY(NAME, W)                                                                                     \
    extern "C" __global__ void __launch_bounds__(32 * W) NAME(const u8* __restrict__ qs, const u8* __restrict__ aux,   \
                                                              const float* __restrict__ x, float* __restrict__ y,      \
                                                              unsigned N, unsigned K, unsigned x_stride, unsigned T,   \
                                                              const float* __restrict__ mat_scale) {                   \
        PDL_WAIT();                                                                                                    \
        gemv_q6_mma<W>(qs, aux, x, y, N, K, x_stride, T, mat_scale);                                                   \
    }
GEMV_Q6_MMA_ENTRY(astral_gemv_q6_mma, 8)
GEMV_Q6_MMA_ENTRY(astral_gemv_q6_mma16, 16)
GEMV_Q6_MMA_ENTRY(astral_gemv_q6_mma32, 32)

// L4 (v3.0.446, A class, ASTRAL_Q4_MMA_STAGE=1): astral_gemv_q6_mma with the block's 16 rows staged through shared memory, 8
// Q8_0 blocks (256 values) a stage, cp.async double buffered: one 16-byte copy a thread a stage (window 55: the per-warp 8-byte
// reads of 8 rows ran the 12288-row matrix at 27.5 us, the 1-token GEMV at 16.6). Warp w still takes blocks w, w + 8, ... in
// order with the same fragments, mma and sums: astral_gemv_q6_mma's bits. A staged row: 128 bytes of nibbles, 64 of high pairs,
// 16 of scales (208 bytes, 52 words: the 8 rows of a fragment read fall in distinct banks). K % 256 == 0.
#define Q6S_ROW 208u
extern "C" __global__ void __launch_bounds__(256) astral_gemv_q6_mma_st(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                       const float* __restrict__ x, float* __restrict__ y, unsigned N,
                                                                       unsigned K, unsigned x_stride, unsigned T,
                                                                       const float* __restrict__ mat_scale) {
    PDL_WAIT();
    __shared__ __align__(16) u8 stg[2][16u * Q6S_ROW];
    __shared__ float red[8][16][8];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned n0 = blockIdx.x * 16u, kb = K >> 5, nch = K >> 8, rowb = 3u * (K >> 2);
    const bool tok = g < T;
    const float* xr = x + (u64)(tok ? g : 0u) * x_stride;
    // copy c < 208: row c / 13 (rows past N repeat the last; not written), piece c % 13 (0-7 nibbles, 8-11 high pairs, 12 scales)
    const unsigned cr = threadIdx.x / 13u, cpc = threadIdx.x % 13u;
    const unsigned grow = min(n0 + cr, N - 1u);
    const u8* src0 = cpc < 8u ? qs + (u64)grow * rowb + 16u * cpc
                   : cpc < 12u ? qs + (u64)grow * rowb + (K >> 1) + 16u * (cpc - 8u)
                               : aux + (u64)grow * kb * 2u;
    const unsigned step = cpc < 8u ? 128u : cpc < 12u ? 64u : 16u;   // bytes a stage advances
    auto stage = [&](unsigned buf, unsigned ch) {
        if (threadIdx.x < 208u) tf_cp16(&stg[buf][cr * Q6S_ROW + 16u * cpc], src0 + (u64)step * ch, true);
        cp_async_commit();
    };
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    stage(0u, 0u);
    for (unsigned ch = 0; ch < nch; ++ch) {
        const unsigned buf = ch & 1u;
        if (ch + 1u < nch) {
            stage(buf ^ 1u, ch + 1u);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const unsigned b = 8u * ch + warp;
        const u8* sa = &stg[buf][g * Q6S_ROW];
        const u8* sb = &stg[buf][(g + 8u) * Q6S_ROW];
        const uint2 la0 = *reinterpret_cast<const uint2*>(sa + 16u * warp), la1 = *reinterpret_cast<const uint2*>(sa + 16u * warp + 8u);
        const uint2 lb0 = *reinterpret_cast<const uint2*>(sb + 16u * warp), lb1 = *reinterpret_cast<const uint2*>(sb + 16u * warp + 8u);
        const uint2 ha = *reinterpret_cast<const uint2*>(sa + 128u + 8u * warp), hb = *reinterpret_cast<const uint2*>(sb + 128u + 8u * warp);
        const float da = __half2float(*reinterpret_cast<const __half*>(sa + 192u + 2u * warp));
        const float db = __half2float(*reinterpret_cast<const __half*>(sb + 192u + 2u * warp));
        const float* xk = xr + 32u * b + 2u * t4;
        unsigned x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
        if (tok) {
            x0 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk)));
            x1 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk + 8)));
            x2 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk + 16)));
            x3 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk + 24)));
        }
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned a0[4] = {q6_pair_f16(la0.x, ha.x & 0xffffu, t4), q6_pair_f16(lb0.x, hb.x & 0xffffu, t4),
                                q6_pair_f16(la0.y, ha.x >> 16, t4), q6_pair_f16(lb0.y, hb.x >> 16, t4)};
        mma_f16(part, a0, x0, x1);
        const unsigned a1[4] = {q6_pair_f16(la1.x, ha.y & 0xffffu, t4), q6_pair_f16(lb1.x, hb.y & 0xffffu, t4),
                                q6_pair_f16(la1.y, ha.y >> 16, t4), q6_pair_f16(lb1.y, hb.y >> 16, t4)};
        mma_f16(part, a1, x2, x3);
        acc[0] = __fmaf_rn(part[0], da, acc[0]);
        acc[1] = __fmaf_rn(part[1], da, acc[1]);
        acc[2] = __fmaf_rn(part[2], db, acc[2]);
        acc[3] = __fmaf_rn(part[3], db, acc[3]);
        __syncthreads();   // buf is staged again two chunks on
    }
    red[warp][g][2u * t4] = acc[0];
    red[warp][g][2u * t4 + 1u] = acc[1];
    red[warp][g + 8u][2u * t4] = acc[2];
    red[warp][g + 8u][2u * t4 + 1u] = acc[3];
    __syncthreads();
    if (threadIdx.x < 128u) {
        const unsigned r = threadIdx.x >> 3, t = threadIdx.x & 7u;
        float s = red[0][r][t];
#pragma unroll
        for (unsigned w = 1; w < 8u; ++w) s += red[w][r][t];
        if (n0 + r < N && t < T) y[(u64)t * N + n0 + r] = mat_scale ? s * mat_scale[0] : s;
    }
}

// L4 (v3.0.478, A class, ASTRAL_Q4_Q6MMA_PIPE=1): astral_gemv_q6_mma for matrices of fewer than 256 row blocks, where one block an
// SM with two Q8_0 blocks' loads in flight a warp leaves DRAM idle (window v1w1: 2048 rows of 4096 at 8 tokens 17.0 us against 8.2
// us to stream them). The block's 16 rows and the tokens' x, 256 values a chunk, are staged by cp.async Q6P_STAGES chunks deep (one
// 16-byte copy per piece); warp w still takes blocks w, w + 8, ... in order with the same fragments, mma and sums, so the outputs
// are astral_gemv_q6_mma's bits. A staged row as in astral_gemv_q6_mma_st (208 bytes); a token's x chunk 256 floats and 8 of pad
// (1056 bytes: the fragment reads of a half warp fall in distinct banks). Dynamic shared memory Q6P_STAGES (3328 + 1056 T) + 4096
// bytes. K % 256 == 0, x 16-byte aligned, x_stride % 4 == 0.
#define Q6P_STAGES 4u
extern "C" __global__ void __launch_bounds__(256) astral_gemv_q6_mma_p(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                       const float* __restrict__ x, float* __restrict__ y, unsigned N,
                                                                       unsigned K, unsigned x_stride, unsigned T,
                                                                       const float* __restrict__ mat_scale) {
    PDL_WAIT();
    extern __shared__ __align__(16) u8 q6p_smem[];
    const unsigned SB = 16u * Q6S_ROW + T * 1056u;   // one stage: the rows, then the tokens' x
    float* red = reinterpret_cast<float*>(q6p_smem + Q6P_STAGES * SB);   // [8 warps][16 rows][8 tokens]
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned n0 = blockIdx.x * 16u, kb = K >> 5, nch = K >> 8, rowb = 3u * (K >> 2);
    const bool tok = g < T;
    // copy c: c < 208 row c / 13 (rows past N repeat the last; not written), piece c % 13 (0-7 nibbles, 8-11 high pairs, 12
    // scales); then token (c - 208) / 64, x piece (c - 208) % 64
    const unsigned ncp = 208u + 64u * T;
    auto stage = [&](unsigned buf, unsigned ch) {
        u8* sb = q6p_smem + buf * SB;
        for (unsigned c = threadIdx.x; c < ncp; c += 256u) {
            const u8* src;
            u8* dst;
            if (c < 208u) {
                const unsigned r = c / 13u, p = c - 13u * r, grow = min(n0 + r, N - 1u);
                src = p < 8u ? qs + (u64)grow * rowb + 128u * ch + 16u * p
                    : p < 12u ? qs + (u64)grow * rowb + (K >> 1) + 64u * ch + 16u * (p - 8u)
                              : aux + (u64)grow * kb * 2u + 16u * ch;
                dst = sb + r * Q6S_ROW + 16u * p;
            } else {
                const unsigned t = (c - 208u) >> 6, p = (c - 208u) & 63u;
                src = reinterpret_cast<const u8*>(x + (u64)t * x_stride + 256u * ch + 4u * p);
                dst = sb + 16u * Q6S_ROW + t * 1056u + 16u * p;
            }
            tf_cp16(dst, src, true);
        }
        cp_async_commit();
    };
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (unsigned s = 0; s + 1u < Q6P_STAGES; ++s) {
        if (s < nch) stage(s, s);
        else cp_async_commit();   // empty groups keep the wait count below uniform
    }
    for (unsigned ch = 0; ch < nch; ++ch) {
        cp_async_wait<Q6P_STAGES - 2>();
        __syncthreads();   // chunk ch landed for every thread; chunk ch - 1's buffer is free again
        if (ch + Q6P_STAGES - 1u < nch) stage((ch + Q6P_STAGES - 1u) % Q6P_STAGES, ch + Q6P_STAGES - 1u);
        else cp_async_commit();
        const u8* sb = q6p_smem + (ch % Q6P_STAGES) * SB;
        unsigned x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
        if (tok) {
            const float* xs = reinterpret_cast<const float*>(sb + 16u * Q6S_ROW + g * 1056u) + 32u * warp + 2u * t4;
            x0 = f16x2_rn(*reinterpret_cast<const float2*>(xs));
            x1 = f16x2_rn(*reinterpret_cast<const float2*>(xs + 8));
            x2 = f16x2_rn(*reinterpret_cast<const float2*>(xs + 16));
            x3 = f16x2_rn(*reinterpret_cast<const float2*>(xs + 24));
        }
        const u8* sa = sb + g * Q6S_ROW;
        const u8* sr = sa + 8u * Q6S_ROW;
        const uint2 la0 = *reinterpret_cast<const uint2*>(sa + 16u * warp), la1 = *reinterpret_cast<const uint2*>(sa + 16u * warp + 8u);
        const uint2 lb0 = *reinterpret_cast<const uint2*>(sr + 16u * warp), lb1 = *reinterpret_cast<const uint2*>(sr + 16u * warp + 8u);
        const uint2 ha = *reinterpret_cast<const uint2*>(sa + 128u + 8u * warp), hb = *reinterpret_cast<const uint2*>(sr + 128u + 8u * warp);
        const float da = __half2float(*reinterpret_cast<const __half*>(sa + 192u + 2u * warp));
        const float db = __half2float(*reinterpret_cast<const __half*>(sr + 192u + 2u * warp));
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned a0[4] = {q6_pair_f16(la0.x, ha.x & 0xffffu, t4), q6_pair_f16(lb0.x, hb.x & 0xffffu, t4),
                                q6_pair_f16(la0.y, ha.x >> 16, t4), q6_pair_f16(lb0.y, hb.x >> 16, t4)};
        mma_f16(part, a0, x0, x1);
        const unsigned a1[4] = {q6_pair_f16(la1.x, ha.y & 0xffffu, t4), q6_pair_f16(lb1.x, hb.y & 0xffffu, t4),
                                q6_pair_f16(la1.y, ha.y >> 16, t4), q6_pair_f16(lb1.y, hb.y >> 16, t4)};
        mma_f16(part, a1, x2, x3);
        acc[0] = __fmaf_rn(part[0], da, acc[0]);
        acc[1] = __fmaf_rn(part[1], da, acc[1]);
        acc[2] = __fmaf_rn(part[2], db, acc[2]);
        acc[3] = __fmaf_rn(part[3], db, acc[3]);
    }
    red[(warp * 16u + g) * 8u + 2u * t4] = acc[0];
    red[(warp * 16u + g) * 8u + 2u * t4 + 1u] = acc[1];
    red[(warp * 16u + g + 8u) * 8u + 2u * t4] = acc[2];
    red[(warp * 16u + g + 8u) * 8u + 2u * t4 + 1u] = acc[3];
    __syncthreads();
    if (threadIdx.x < 128u) {
        const unsigned r = threadIdx.x >> 3, t = threadIdx.x & 7u;
        float s = red[r * 8u + t];
#pragma unroll
        for (unsigned w = 1; w < 8u; ++w) s += red[(w * 16u + r) * 8u + t];
        if (n0 + r < N && t < T) y[(u64)t * N + n0 + r] = mat_scale ? s * mat_scale[0] : s;
    }
}

// L4 (v3.0.445, B class, ASTRAL_Q4_BF16_TC_MIN): y[t] = W x[t] for t < T <= 8 of a bf16 matrix (N rows of K) on tensor cores
// (the HC dz projection: 260 rows of 8192). A block takes 16 rows with 32 warps; warp w the 16-column chunks w, w + 32, ... of K.
// Lane t4 reads the 4 adjacent columns 4 t4 .. 4 t4 + 3 of a chunk (one 8-byte weight read a row, one 16-byte x read) and feeds
// them to the mma's k pairs 2 t4 and 2 t4 + 8, the same for A and B, so the products are the chunk's own. bf16 weights are exact
// in f16, activations rounded to f16, f32 sums; the warps add in order through shared memory, so a row's outputs depend on
// neither T nor the other rows. grid (ceil(N / 16)), 1024 threads; K % 512 == 0, x_stride % 4 == 0, x 16-byte aligned.
__device__ __forceinline__ unsigned bf16x2_f16x2(unsigned v) {
    const __half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
    return *reinterpret_cast<const unsigned*>(&h);
}
extern "C" __global__ void __launch_bounds__(1024) astral_gemv_bf16_mma(const u8* __restrict__ qs, const float* __restrict__ x,
                                                                        float* __restrict__ y, unsigned N, unsigned K, unsigned x_stride,
                                                                        unsigned T, const float* __restrict__ mat_scale) {
    PDL_WAIT();
    __shared__ float red[32][16][8];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned n0 = blockIdx.x * 16u;
    const unsigned ra = min(n0 + g, N - 1u), rb = min(n0 + g + 8u, N - 1u);   // rows past N repeat the last (not written)
    const unsigned short* pa = reinterpret_cast<const unsigned short*>(qs) + (u64)ra * K + 4u * t4;
    const unsigned short* pb = reinterpret_cast<const unsigned short*>(qs) + (u64)rb * K + 4u * t4;
    const bool tok = g < T;
    const float* xr = x + (u64)(tok ? g : 0u) * x_stride + 4u * t4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned nc = K >> 4;
#pragma unroll 4
    for (unsigned c = warp; c < nc; c += 32u) {
        const uint2 wa = __ldg(reinterpret_cast<const uint2*>(pa + 16u * c)), wb = __ldg(reinterpret_cast<const uint2*>(pb + 16u * c));
        unsigned b0 = 0u, b1 = 0u;
        if (tok) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + 16u * c));
            b0 = f16x2_rn(make_float2(xv.x, xv.y));
            b1 = f16x2_rn(make_float2(xv.z, xv.w));
        }
        const unsigned a[4] = {bf16x2_f16x2(wa.x), bf16x2_f16x2(wb.x), bf16x2_f16x2(wa.y), bf16x2_f16x2(wb.y)};
        mma_f16(acc, a, b0, b1);
    }
    red[warp][g][2u * t4] = acc[0];
    red[warp][g][2u * t4 + 1u] = acc[1];
    red[warp][g + 8u][2u * t4] = acc[2];
    red[warp][g + 8u][2u * t4 + 1u] = acc[3];
    __syncthreads();
    if (threadIdx.x < 128u) {
        const unsigned r = threadIdx.x >> 3, t = threadIdx.x & 7u;
        float s = red[0][r][t];
#pragma unroll
        for (unsigned w = 1; w < 32u; ++w) s += red[w][r][t];
        if (n0 + r < N && t < T) y[(u64)t * N + n0 + r] = mat_scale ? s * mat_scale[0] : s;
    }
}

// L4 (v3.0.446, A class, ASTRAL_Q4_MMA_STAGE=1): astral_gemv_bf16_mma with the block's 16 rows staged through shared memory, 512
// columns a stage (16 rows x 1024 bytes: one 16-byte cp.async a thread), double buffered. Warp w still takes the 16-column chunks
// w, w + 32, ... in order with the same fragments and sums: astral_gemv_bf16_mma's bits. Rows 1056 bytes apart (264 words: the
// 4 rows of a half-warp's 8-byte reads fall in distinct banks); the warps' sums reuse the stage buffer. 33792 bytes of dynamic
// shared memory; K % 512 == 0.
#define BFS_ROW 1056u
extern "C" __global__ void __launch_bounds__(1024) astral_gemv_bf16_mma_st(const u8* __restrict__ qs, const float* __restrict__ x,
                                                                           float* __restrict__ y, unsigned N, unsigned K,
                                                                           unsigned x_stride, unsigned T, const float* __restrict__ mat_scale) {
    PDL_WAIT();
    extern __shared__ __align__(16) u8 bst[];   // [2][16 * BFS_ROW]
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned n0 = blockIdx.x * 16u, nch = K >> 9;
    const bool tok = g < T;
    const float* xr = x + (u64)(tok ? g : 0u) * x_stride + 4u * t4;
    const unsigned cr = threadIdx.x >> 6, cpc = threadIdx.x & 63u;   // copy: row, 16-byte piece
    const u8* src0 = qs + (u64)min(n0 + cr, N - 1u) * K * 2u + 16u * cpc;   // rows past N repeat the last (not written)
    auto stage = [&](unsigned buf, unsigned ch) {
        tf_cp16(bst + buf * 16u * BFS_ROW + cr * BFS_ROW + 16u * cpc, src0 + (u64)1024u * ch, true);
        cp_async_commit();
    };
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    stage(0u, 0u);
    for (unsigned ch = 0; ch < nch; ++ch) {
        const unsigned buf = ch & 1u;
        if (ch + 1u < nch) {
            stage(buf ^ 1u, ch + 1u);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const unsigned c = 32u * ch + warp;
        const u8* s0 = bst + buf * 16u * BFS_ROW + 32u * warp + 8u * t4;
        const uint2 wa = *reinterpret_cast<const uint2*>(s0 + g * BFS_ROW), wb = *reinterpret_cast<const uint2*>(s0 + (g + 8u) * BFS_ROW);
        unsigned b0 = 0u, b1 = 0u;
        if (tok) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + 16u * c));
            b0 = f16x2_rn(make_float2(xv.x, xv.y));
            b1 = f16x2_rn(make_float2(xv.z, xv.w));
        }
        const unsigned a[4] = {bf16x2_f16x2(wa.x), bf16x2_f16x2(wb.x), bf16x2_f16x2(wa.y), bf16x2_f16x2(wb.y)};
        mma_f16(acc, a, b0, b1);
        __syncthreads();   // buf is staged again two chunks on
    }
    float (*red)[16][8] = reinterpret_cast<float (*)[16][8]>(bst);   // [32][16][8], after the last stage's reads
    red[warp][g][2u * t4] = acc[0];
    red[warp][g][2u * t4 + 1u] = acc[1];
    red[warp][g + 8u][2u * t4] = acc[2];
    red[warp][g + 8u][2u * t4 + 1u] = acc[3];
    __syncthreads();
    if (threadIdx.x < 128u) {
        const unsigned r = threadIdx.x >> 3, t = threadIdx.x & 7u;
        float s = red[0][r][t];
#pragma unroll
        for (unsigned w = 1; w < 32u; ++w) s += red[w][r][t];
        if (n0 + r < N && t < T) y[(u64)t * N + n0 + r] = mat_scale ? s * mat_scale[0] : s;
    }
}

// Q4-21 (opt-in ASTRAL_Q4_GEMM_L=1, launches of at least 256 rows): gemm_q8_f16 in 128 x 128 tiles of 8 warps (64 x 32
// each). A stage's activations are rounded to f16 and its int8 weights widened to f16 once, when they are stored to shared
// memory (from registers loaded during the previous stage's mma), and the fragments come by ldmatrix. Every output is the
// same sequence as in gemm_q8_f16 (per Q8_0 block a zeroed partial of two k16 mma steps on the same f16 operands, then one
// fmaf by the block scale, in k order), so the outputs are bit for bit gemm_q8_f16's. grid = (ceil(N / 128), ceil(T / 128)).
#define GL_BM 128
#define GL_BN 128
#define GL_LD 40   // f16 smem row: 32 + 8 pad (16-byte aligned rows; conflict-free ldmatrix)
extern "C" __global__ void __launch_bounds__(256) astral_gemm_q8_0_f16_l(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                         const float* __restrict__ x, float* __restrict__ y,
                                                                         unsigned N, unsigned K, unsigned x_stride, unsigned T,
                                                                         const float* __restrict__ mat_scale) { PDL_WAIT();
    __shared__ __align__(16) __half as[2][GL_BM][GL_LD];
    __shared__ __align__(16) __half bs[2][GL_BN][GL_LD];
    __shared__ float wd[2][GL_BN];
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K / TF_BK;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * GL_BM, n0 = blockIdx.x * GL_BN;
    const unsigned wm = (warp >> 2) * 64u, wn = (warp & 3u) * 32u;
    float4 ra[4];
    uint4 rb;
    float rd;
    auto load = [&](unsigned k0) {
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 3, c = (idx & 7u) * 4u;
            ra[i] = m0 + r < T ? *reinterpret_cast<const float4*>(x + (u64)(m0 + r) * x_stride + k0 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        const unsigned r = tid >> 1, c = (tid & 1u) * 16u;
        rb = n0 + r < N ? *reinterpret_cast<const uint4*>(qs + (u64)(n0 + r) * K + k0 + c) : make_uint4(0u, 0u, 0u, 0u);
        rd = tid < GL_BN && n0 + tid < N ? __half2float(__ushort_as_half(__ldg(sc + (u64)(n0 + tid) * kb + k0 / TF_BK))) : 0.0f;
    };
    auto store = [&](unsigned buf) {
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 3, c = (idx & 7u) * 4u;
            *reinterpret_cast<uint2*>(&as[buf][r][c]) = make_uint2(f16x2_rn(make_float2(ra[i].x, ra[i].y)), f16x2_rn(make_float2(ra[i].z, ra[i].w)));
        }
        const unsigned r = tid >> 1, c = (tid & 1u) * 16u;
        *reinterpret_cast<uint4*>(&bs[buf][r][c]) = make_uint4(i8x2_f16x2(rb.x), i8x2_f16x2(rb.x >> 16), i8x2_f16x2(rb.y), i8x2_f16x2(rb.y >> 16));
        *reinterpret_cast<uint4*>(&bs[buf][r][c + 8u]) = make_uint4(i8x2_f16x2(rb.z), i8x2_f16x2(rb.z >> 16), i8x2_f16x2(rb.w), i8x2_f16x2(rb.w >> 16));
        if (tid < GL_BN) wd[buf][tid] = rd;
    };
    float acc[4][4][4];
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    load(0u);
    store(0u);
    __syncthreads();
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < kb) load((kt + 1u) * TF_BK);
        float part[4][4][4];
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) part[i][j][0] = part[i][j][1] = part[i][j][2] = part[i][j][3] = 0.0f;
#pragma unroll
        for (unsigned kk = 0; kk < TF_BK; kk += 16u) {
            unsigned a[4][4], b[4][2];
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &as[buf][wm + i * 16u + (lane & 15u)][kk + (lane >> 4) * 8u]);
#pragma unroll
            for (unsigned jj = 0; jj < 2u; ++jj)
                ldsm_x4(b[2u * jj][0], b[2u * jj][1], b[2u * jj + 1u][0], b[2u * jj + 1u][1], &bs[buf][wn + jj * 16u + ((lane >> 4) << 3) + (lane & 7u)][kk + ((lane >> 3) & 1u) * 8u]);
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) mma_f16(part[i][j], a[i], b[j][0], b[j][1]);
        }
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned c = wn + j * 8u + 2u * t4;   // C fragment: elements 0 / 2 in column c, 1 / 3 in c + 1
            const float d0 = wd[buf][c], d1 = wd[buf][c + 1u];
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) {
                acc[i][j][0] = __fmaf_rn(part[i][j][0], d0, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(part[i][j][1], d1, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(part[i][j][2], d0, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(part[i][j][3], d1, acc[i][j][3]);
            }
        }
        if (kt + 1u < kb) store(buf ^ 1u);
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                const float v0 = acc[i][j][2u * h], v1 = acc[i][j][2u * h + 1u];
                if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
                if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
            }
        }
    }
}

// Q4-21 (opt-in ASTRAL_Q4_DENSE_S8=1, P1 launches of at least 256 rows, N >= 1024): Q8_0 matrices on int8 mma in the tiles of
// astral_gemm_q8_0_f16_l (128 tokens x 128 rows, 8 warps of 64 x 32). The activations come quantised by astral_quantize_x_q8
// (int8 per 32 values, d = amax / 127); each 32-wide block is one m16n8k32 step whose integer sum, times (weight scale x activation
// scale), is added to an f32 sum in k order: every output is the same sequence as astral_gemm_q8_0_mma's (P0), so the outputs are
// bit for bit P0's. Values reach shared memory by cp.async (double buffered) and the fragments by ldmatrix (int8 pairs as b16).
// K % 32 == 0; rows past T or N read clamped rows and are not stored. grid = (ceil(N / 128), ceil(T / 128)), 256 threads.
#define S8_LD 48   // int8 smem row: 32 + 16 pad (16-byte aligned rows; conflict-free ldmatrix)
extern "C" __global__ void __launch_bounds__(256) astral_gemm_q8_0_s8_l(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                        const signed char* __restrict__ xq, const float* __restrict__ xd,
                                                                        float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                                        const float* __restrict__ mat_scale) { PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) signed char as[2][GL_BM][S8_LD];
    __shared__ __align__(16) u8 bs[2][GL_BN][S8_LD];
    __shared__ float xs[2][GL_BM];
    __shared__ float ws[2][GL_BN];
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K >> 5;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * GL_BM, n0 = blockIdx.x * GL_BN;
    const unsigned wm = (warp >> 2) * 64u, wn = (warp & 3u) * 32u;
    const unsigned lr = tid >> 1, lc = (tid & 1u) * 16u, sr = tid & 127u;
    const signed char* ga = xq + (u64)min(m0 + lr, T - 1u) * K + lc;
    const u8* gb = qs + (u64)min(n0 + lr, N - 1u) * K + lc;
    const float* gx = xd + (u64)min(m0 + sr, T - 1u) * kb;
    const u16* gw = sc + (u64)min(n0 + sr, N - 1u) * kb;
    auto issue = [&](unsigned buf, unsigned k) {
        cp_async16(&as[buf][lr][lc], ga + (u64)k * 32u);
        cp_async16(&bs[buf][lr][lc], gb + (u64)k * 32u);
        if (tid < 128u) cp_async4(&xs[buf][sr], gx + k);
        cp_async_commit();
    };
    float acc[4][4][4];
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    issue(0u, 0u);
    if (tid >= 128u) ws[0][sr] = __half2float(__ushort_as_half(__ldg(gw)));
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        unsigned short nw = 0;
        if (kt + 1u < kb) {
            issue(buf ^ 1u, kt + 1u);
            if (tid >= 128u) nw = __ldg(gw + kt + 1u);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        unsigned a[4][4], b[4][2];
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &as[buf][wm + i * 16u + (lane & 15u)][(lane >> 4) * 16u]);
#pragma unroll
        for (unsigned jj = 0; jj < 2u; ++jj)
            ldsm_x4(b[2u * jj][0], b[2u * jj][1], b[2u * jj + 1u][0], b[2u * jj + 1u][1], &bs[buf][wn + jj * 16u + ((lane >> 4) << 3) + (lane & 7u)][((lane >> 3) & 1u) * 16u]);
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned c = wn + j * 8u + 2u * t4;   // C fragment: elements 0 / 2 in column c, 1 / 3 in c + 1
            const float w0 = ws[buf][c], w1 = ws[buf][c + 1u];
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) {
                const unsigned r = wm + i * 16u + g;   // elements 0 / 1 in token r, 2 / 3 in r + 8
                const float x0 = xs[buf][r], x1 = xs[buf][r + 8u];
                int s[4];
                mma_k32m(s, a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                acc[i][j][0] = fmaf(m2f(s[0]), w0 * x0, acc[i][j][0]);
                acc[i][j][1] = fmaf(m2f(s[1]), w1 * x0, acc[i][j][1]);
                acc[i][j][2] = fmaf(m2f(s[2]), w0 * x1, acc[i][j][2]);
                acc[i][j][3] = fmaf(m2f(s[3]), w1 * x1, acc[i][j][3]);
            }
        }
        if (kt + 1u < kb && tid >= 128u) ws[buf ^ 1u][sr] = __half2float(__ushort_as_half(nw));
        __syncthreads();
    }
    const float ms = mat_scale ? mat_scale[0] : 1.0f;
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                if (n < N) yr[n] = acc[i][j][2u * h] * ms;
                if (n + 1u < N) yr[n + 1u] = acc[i][j][2u * h + 1u] * ms;
            }
        }
    }
#endif
}

// Q4-21 (opt-in ASTRAL_Q4_S8_SC=1, K % 256 == 0): astral_gemm_q8_0_s8_l with the activation and weight scales of eight stages
// read at once (cp.async of each row's 32- / 16-byte runs into a two-chunk ring); the same products in the same order, so the
// same bits. A chunk's buffer is rewritten by the issue of stage 8c + 8 only after every thread passed the barrier that ends
// stage 8c - 1, the last reader of that buffer (chunks c - 1 and c + 1 share it).
#define S8C_XLD 12   // f32 per token row: 8 + 4 pad (48 bytes: 16-byte aligned, conflict-free across the 8 tokens a warp reads)
extern "C" __global__ void __launch_bounds__(256) astral_gemm_q8_0_s8_lc(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                        const signed char* __restrict__ xq, const float* __restrict__ xd,
                                                                        float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                                        const float* __restrict__ mat_scale) { PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) signed char as[2][GL_BM][S8_LD];
    __shared__ __align__(16) u8 bs[2][GL_BN][S8_LD];
    __shared__ __align__(16) float xs[2][GL_BM][S8C_XLD];           // [chunk buffer][token][stage in chunk]
    __shared__ __align__(16) unsigned short ws[2][GL_BN][8];   // [chunk buffer][row][stage in chunk], f16 bits
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K >> 5;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * GL_BM, n0 = blockIdx.x * GL_BN;
    const unsigned wm = (warp >> 2) * 64u, wn = (warp & 3u) * 32u;
    const unsigned lr = tid >> 1, lc = (tid & 1u) * 16u, sr = tid & 127u;
    const signed char* ga = xq + (u64)min(m0 + lr, T - 1u) * K + lc;
    const u8* gb = qs + (u64)min(n0 + lr, N - 1u) * K + lc;
    const float* gx = xd + (u64)min(m0 + sr, T - 1u) * kb;
    const u16* gw = sc + (u64)min(n0 + sr, N - 1u) * kb;
    // The scales of eight stages at once, with the stage that starts their chunk: one 32-byte activation run and one 16-byte
    // weight run per row (the per-stage 4- and 2-byte reads left most of every 32-byte sector unused, ncu1).
    auto issue = [&](unsigned buf, unsigned k) {
        cp_async16(&as[buf][lr][lc], ga + (u64)k * 32u);
        cp_async16(&bs[buf][lr][lc], gb + (u64)k * 32u);
        if ((k & 7u) == 0u) {
            const unsigned cb = (k >> 3) & 1u;
            if (tid < 128u) {
                cp_async16(&xs[cb][sr][0], gx + k);
                cp_async16(&xs[cb][sr][4], gx + k + 4u);
            } else {
                cp_async16(&ws[cb][sr][0], gw + k);
            }
        }
        cp_async_commit();
    };
    float acc[4][4][4];
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    issue(0u, 0u);
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u, cb = (kt >> 3) & 1u, ks = kt & 7u;
        if (kt + 1u < kb) {
            issue(buf ^ 1u, kt + 1u);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        unsigned a[4][4], b[4][2];
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &as[buf][wm + i * 16u + (lane & 15u)][(lane >> 4) * 16u]);
#pragma unroll
        for (unsigned jj = 0; jj < 2u; ++jj)
            ldsm_x4(b[2u * jj][0], b[2u * jj][1], b[2u * jj + 1u][0], b[2u * jj + 1u][1], &bs[buf][wn + jj * 16u + ((lane >> 4) << 3) + (lane & 7u)][((lane >> 3) & 1u) * 16u]);
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned c = wn + j * 8u + 2u * t4;   // C fragment: elements 0 / 2 in column c, 1 / 3 in c + 1
            const float w0 = __half2float(__ushort_as_half(ws[cb][c][ks])), w1 = __half2float(__ushort_as_half(ws[cb][c + 1u][ks]));
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) {
                const unsigned r = wm + i * 16u + g;   // elements 0 / 1 in token r, 2 / 3 in r + 8
                const float x0 = xs[cb][r][ks], x1 = xs[cb][r + 8u][ks];
                int s[4];
                mma_k32m(s, a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                acc[i][j][0] = fmaf(m2f(s[0]), w0 * x0, acc[i][j][0]);
                acc[i][j][1] = fmaf(m2f(s[1]), w1 * x0, acc[i][j][1]);
                acc[i][j][2] = fmaf(m2f(s[2]), w0 * x1, acc[i][j][2]);
                acc[i][j][3] = fmaf(m2f(s[3]), w1 * x1, acc[i][j][3]);
            }
        }
        __syncthreads();
    }
    const float ms = mat_scale ? mat_scale[0] : 1.0f;
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                if (n < N) yr[n] = acc[i][j][2u * h] * ms;
                if (n + 1u < N) yr[n + 1u] = acc[i][j][2u * h + 1u] * ms;
            }
        }
    }
#endif
}

// Q4-21 (opt-in ASTRAL_Q4_S8_LW=1, K % 256 == 0): astral_gemm_q8_0_s8_lc with two Q8_0 blocks (64 bytes of every row) per pipeline
// stage, loaded four threads to a row, so each warp-wide cp.async reads 8 rows x 64 contiguous bytes (8 requests of 2 sectors) instead
// of 16 rows x 32 bytes (16 requests of 1 sector): ncu3 found s8_lc bound by L2 tag requests (93%, sectors 46%). The scales come in
// chunks of four blocks (one 16-byte run per token, one 8-byte run per row). The same products in the same order: the same bits.
// A chunk's buffer is rewritten by the issue of stage 2c + 4 (at iteration 2c + 3) after every thread passed the barrier ending
// iteration 2c + 1, its last reader. 47 KB of static shared memory: two blocks per SM.
#define S8W_LD 80   // int8 smem row: 64 + 16 pad (16-byte aligned; 8 rows of an ldmatrix phase hit distinct banks)
template <bool Q6 = false>
__device__ __forceinline__ void gemm_q8_0_s8_lw(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                                const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                const float* __restrict__ mat_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) signed char as[2][GL_BM][S8W_LD];
    __shared__ __align__(16) u8 bs[2][GL_BN][S8W_LD];
    __shared__ __align__(16) float xs[2][GL_BM][4];            // [chunk buffer][token][block in chunk]
    __shared__ __align__(16) unsigned short ws[2][GL_BN][4];   // [chunk buffer][row][block in chunk], f16 bits
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K >> 5, ns = kb >> 1;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * GL_BM, n0 = blockIdx.x * GL_BN;
    const unsigned wm = (warp >> 2) * 64u, wn = (warp & 3u) * 32u;
    const unsigned lr = tid >> 2, lc = (tid & 3u) * 16u, sr = tid & 127u;   // rows lr and lr + 64, bytes lc .. lc + 15 of the stage
    const signed char* ga0 = xq + (u64)min(m0 + lr, T - 1u) * K + lc;
    const signed char* ga1 = xq + (u64)min(m0 + lr + 64u, T - 1u) * K + lc;
    const u64 rb = Q6 ? 3u * (K >> 2) : K;   // L4: a six-bit row is 3 K / 4 bytes (nibbles, then bit pairs)
    const u8* gb0 = qs + (u64)min(n0 + lr, N - 1u) * rb + (Q6 ? 0u : lc);
    const u8* gb1 = qs + (u64)min(n0 + lr + 64u, N - 1u) * rb + (Q6 ? 0u : lc);
    // L4 (Q6): the 16 values lc .. lc + 15 of stage s of rows lr and lr + 64: 8 bytes of nibbles, 4 of bit pairs each, loaded
    // into registers one stage ahead and stored unpacked (the int8 bytes cp.async brings for Q8_0) after the stage before it.
    uint2 l0 = make_uint2(0u, 0u), l1 = make_uint2(0u, 0u);
    unsigned h0 = 0u, h1 = 0u;
    auto load6 = [&](unsigned s) {
        const unsigned lo = s * 32u + (lc >> 1), hi = (K >> 1) + s * 16u + (lc >> 2);
        l0 = __ldg(reinterpret_cast<const uint2*>(gb0 + lo)); h0 = __ldg(reinterpret_cast<const unsigned*>(gb0 + hi));
        l1 = __ldg(reinterpret_cast<const uint2*>(gb1 + lo)); h1 = __ldg(reinterpret_cast<const unsigned*>(gb1 + hi));
    };
    auto store6 = [&](unsigned buf) {
        uint2 a = q6_unpack8(l0.x, h0 & 0xffffu), b = q6_unpack8(l0.y, h0 >> 16);
        *reinterpret_cast<uint4*>(&bs[buf][lr][lc]) = make_uint4(a.x, a.y, b.x, b.y);
        a = q6_unpack8(l1.x, h1 & 0xffffu); b = q6_unpack8(l1.y, h1 >> 16);
        *reinterpret_cast<uint4*>(&bs[buf][lr + 64u][lc]) = make_uint4(a.x, a.y, b.x, b.y);
    };
    const float* gx = xd + (u64)min(m0 + sr, T - 1u) * kb;
    const u16* gw = sc + (u64)min(n0 + sr, N - 1u) * kb;
    auto issue = [&](unsigned buf, unsigned s) {
        const u64 o = (u64)s * 64u;
        cp_async16(&as[buf][lr][lc], ga0 + o);
        cp_async16(&as[buf][lr + 64u][lc], ga1 + o);
        if constexpr (!Q6) {
            cp_async16(&bs[buf][lr][lc], gb0 + o);
            cp_async16(&bs[buf][lr + 64u][lc], gb1 + o);
        }
        if ((s & 1u) == 0u) {   // blocks 2s .. 2s + 3: chunk s / 2
            const unsigned cb = (s >> 1) & 1u, k = 2u * s;
            if (tid < 128u) cp_async16(&xs[cb][sr][0], gx + k);
            else cp_async8(&ws[cb][sr][0], gw + k);
        }
        cp_async_commit();
    };
    float acc[4][4][4];
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    issue(0u, 0u);
    if constexpr (Q6) {
        load6(0u);
        store6(0u);
    }
    for (unsigned st = 0; st < ns; ++st) {
        const unsigned buf = st & 1u, cb = (st >> 1) & 1u;
        if (st + 1u < ns) {
            issue(buf ^ 1u, st + 1u);
            if constexpr (Q6) load6(st + 1u);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (unsigned q = 0; q < 2u; ++q) {
            const unsigned ks = (st & 1u) * 2u + q;   // block 2 st + q, place in its chunk
            unsigned a[4][4], b[4][2];
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &as[buf][wm + i * 16u + (lane & 15u)][q * 32u + (lane >> 4) * 16u]);
#pragma unroll
            for (unsigned jj = 0; jj < 2u; ++jj)
                ldsm_x4(b[2u * jj][0], b[2u * jj][1], b[2u * jj + 1u][0], b[2u * jj + 1u][1],
                        &bs[buf][wn + jj * 16u + ((lane >> 4) << 3) + (lane & 7u)][q * 32u + ((lane >> 3) & 1u) * 16u]);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const unsigned c = wn + j * 8u + 2u * t4;   // C fragment: elements 0 / 2 in column c, 1 / 3 in c + 1
                const float w0 = __half2float(__ushort_as_half(ws[cb][c][ks])), w1 = __half2float(__ushort_as_half(ws[cb][c + 1u][ks]));
#pragma unroll
                for (unsigned i = 0; i < 4u; ++i) {
                    const unsigned r = wm + i * 16u + g;   // elements 0 / 1 in token r, 2 / 3 in r + 8
                    const float x0 = xs[cb][r][ks], x1 = xs[cb][r + 8u][ks];
                    int s[4];
                    mma_k32m(s, a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                    acc[i][j][0] = fmaf(m2f(s[0]), w0 * x0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(m2f(s[1]), w1 * x0, acc[i][j][1]);
                    acc[i][j][2] = fmaf(m2f(s[2]), w0 * x1, acc[i][j][2]);
                    acc[i][j][3] = fmaf(m2f(s[3]), w1 * x1, acc[i][j][3]);
                }
            }
        }
        // bs[buf ^ 1] was last read in iteration st - 1, which every thread finished at its closing barrier.
        if constexpr (Q6) {
            if (st + 1u < ns) store6(buf ^ 1u);
        }
        __syncthreads();
    }
    const float ms = mat_scale ? mat_scale[0] : 1.0f;
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                if (n < N) yr[n] = acc[i][j][2u * h] * ms;
                if (n + 1u < N) yr[n + 1u] = acc[i][j][2u * h + 1u] * ms;
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256) astral_gemm_q8_0_s8_lw(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                        const signed char* __restrict__ xq, const float* __restrict__ xd,
                                                                        float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                                        const float* __restrict__ mat_scale) { PDL_WAIT();
    gemm_q8_0_s8_lw(qs, aux, xq, xd, y, N, K, T, mat_scale);
}
// L4 (v3.0.435): the same on six-bit dense rows (unpacked into the weight tile; the same bits).
extern "C" __global__ void __launch_bounds__(256) astral_gemm_q6_s8_lw(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                      const signed char* __restrict__ xq, const float* __restrict__ xd,
                                                                      float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                                      const float* __restrict__ mat_scale) { PDL_WAIT();
    gemm_q8_0_s8_lw<true>(qs, aux, xq, xd, y, N, K, T, mat_scale);
}

// Q4-21 (opt-in ASTRAL_Q4_S8_LWN=1): astral_gemm_q8_0_s8_lw on 128-token x 256-row tiles (warp tiles 64 x 64), so each block's token
// tile is read once per 256 weight rows: ncu8 found s8_lw's large shapes bound by L2 throughput (85%, issue 34%); A traffic halves.
// Shared memory is dynamic (66 KB). The same products in the same order per output: the same bits.
__device__ __forceinline__ void gemm_q8_0_s8_lwn(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                                const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                const float* __restrict__ mat_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Dynamic shared memory (S8_LWN_SMEM in ops.rs): as, bs (256 rows), xs, ws.
    extern __shared__ __align__(16) unsigned char lwn_smem[];
    typedef signed char AsT[2][GL_BM][S8W_LD];
    typedef u8 BsT[2][256][S8W_LD];
    typedef float XsT[2][GL_BM][4];
    typedef unsigned short WsT[2][256][4];
    AsT& as = *reinterpret_cast<AsT*>(lwn_smem);
    BsT& bs = *reinterpret_cast<BsT*>(lwn_smem + sizeof(AsT));
    XsT& xs = *reinterpret_cast<XsT*>(lwn_smem + sizeof(AsT) + sizeof(BsT));
    WsT& ws = *reinterpret_cast<WsT*>(lwn_smem + sizeof(AsT) + sizeof(BsT) + sizeof(XsT));
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K >> 5, ns = kb >> 1;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * GL_BM, n0 = blockIdx.x * 256u;
    const unsigned wm = (warp >> 2) * 64u, wn = (warp & 3u) * 64u;
    const unsigned lr = tid >> 2, lc = (tid & 3u) * 16u, sr = tid & 127u;   // rows lr and lr + 64, bytes lc .. lc + 15 of the stage
    const signed char* ga0 = xq + (u64)min(m0 + lr, T - 1u) * K + lc;
    const signed char* ga1 = xq + (u64)min(m0 + lr + 64u, T - 1u) * K + lc;
    const u8* gb0 = qs + (u64)min(n0 + lr, N - 1u) * K + lc;
    const u8* gb1 = qs + (u64)min(n0 + lr + 64u, N - 1u) * K + lc;
    const u8* gb2 = qs + (u64)min(n0 + lr + 128u, N - 1u) * K + lc;
    const u8* gb3 = qs + (u64)min(n0 + lr + 192u, N - 1u) * K + lc;
    const float* gx = xd + (u64)min(m0 + sr, T - 1u) * kb;
    const u16* gw = sc + (u64)min(n0 + sr, N - 1u) * kb;
    const u16* gw1 = sc + (u64)min(n0 + sr + 128u, N - 1u) * kb;
    auto issue = [&](unsigned buf, unsigned s) {
        const u64 o = (u64)s * 64u;
        cp_async16(&as[buf][lr][lc], ga0 + o);
        cp_async16(&as[buf][lr + 64u][lc], ga1 + o);
        cp_async16(&bs[buf][lr][lc], gb0 + o);
        cp_async16(&bs[buf][lr + 64u][lc], gb1 + o);
        cp_async16(&bs[buf][lr + 128u][lc], gb2 + o);
        cp_async16(&bs[buf][lr + 192u][lc], gb3 + o);
        if ((s & 1u) == 0u) {   // blocks 2s .. 2s + 3: chunk s / 2
            const unsigned cb = (s >> 1) & 1u, k = 2u * s;
            if (tid < 128u) cp_async16(&xs[cb][sr][0], gx + k);
            else {
                cp_async8(&ws[cb][sr][0], gw + k);
                cp_async8(&ws[cb][sr + 128u][0], gw1 + k);
            }
        }
        cp_async_commit();
    };
    float acc[4][8][4];
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    issue(0u, 0u);
    for (unsigned st = 0; st < ns; ++st) {
        const unsigned buf = st & 1u, cb = (st >> 1) & 1u;
        if (st + 1u < ns) {
            issue(buf ^ 1u, st + 1u);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (unsigned q = 0; q < 2u; ++q) {
            const unsigned ks = (st & 1u) * 2u + q;   // block 2 st + q, place in its chunk
            unsigned a[4][4];
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &as[buf][wm + i * 16u + (lane & 15u)][q * 32u + (lane >> 4) * 16u]);
            // The 64 columns in two halves of four n8 tiles (fewer live B fragments: register pressure).
#pragma unroll
            for (unsigned jh = 0; jh < 2u; ++jh) {
                unsigned b[4][2];
#pragma unroll
                for (unsigned jj = 0; jj < 2u; ++jj)
                    ldsm_x4(b[2u * jj][0], b[2u * jj][1], b[2u * jj + 1u][0], b[2u * jj + 1u][1],
                            &bs[buf][wn + jh * 32u + jj * 16u + ((lane >> 4) << 3) + (lane & 7u)][q * 32u + ((lane >> 3) & 1u) * 16u]);
#pragma unroll
                for (unsigned jl = 0; jl < 4u; ++jl) {
                    const unsigned j = jh * 4u + jl;
                    const unsigned c = wn + j * 8u + 2u * t4;   // C fragment: elements 0 / 2 in column c, 1 / 3 in c + 1
                    const float w0 = __half2float(__ushort_as_half(ws[cb][c][ks])), w1 = __half2float(__ushort_as_half(ws[cb][c + 1u][ks]));
#pragma unroll
                    for (unsigned i = 0; i < 4u; ++i) {
                        const unsigned r = wm + i * 16u + g;   // elements 0 / 1 in token r, 2 / 3 in r + 8
                        const float x0 = xs[cb][r][ks], x1 = xs[cb][r + 8u][ks];
                        int s[4];
                        mma_k32m(s, a[i][0], a[i][1], a[i][2], a[i][3], b[jl][0], b[jl][1]);
                        acc[i][j][0] = fmaf(m2f(s[0]), w0 * x0, acc[i][j][0]);
                        acc[i][j][1] = fmaf(m2f(s[1]), w1 * x0, acc[i][j][1]);
                        acc[i][j][2] = fmaf(m2f(s[2]), w0 * x1, acc[i][j][2]);
                        acc[i][j][3] = fmaf(m2f(s[3]), w1 * x1, acc[i][j][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    const float ms = mat_scale ? mat_scale[0] : 1.0f;
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                if (n < N) yr[n] = acc[i][j][2u * h] * ms;
                if (n + 1u < N) yr[n + 1u] = acc[i][j][2u * h + 1u] * ms;
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256, 1) astral_gemm_q8_0_s8_lwn(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                           const signed char* __restrict__ xq, const float* __restrict__ xd,
                                                                           float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                                           const float* __restrict__ mat_scale) { PDL_WAIT();
    gemm_q8_0_s8_lwn(qs, aux, xq, xd, y, N, K, T, mat_scale);
}

// Q4-21 (ASTRAL_Q4_S8_LW=2): the same kernel held to 128 registers so two blocks fit an SM (ncu4: s8_lw ran one block per SM,
// 16.6% occupancy). The same code: the same bits.
extern "C" __global__ void __launch_bounds__(256, 2) astral_gemm_q8_0_s8_lw2(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                           const signed char* __restrict__ xq, const float* __restrict__ xd,
                                                                           float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                                           const float* __restrict__ mat_scale) { PDL_WAIT();
    gemm_q8_0_s8_lw(qs, aux, xq, xd, y, N, K, T, mat_scale);
}

// Q4-21 (opt-in ASTRAL_Q4_S8_LWS=3 / 4 with ASTRAL_Q4_S8_LW=1, K % 256 == 0): astral_gemm_q8_0_s8_lw with an NS-stage cp.async
// pipeline instead of two (ncu7 at 204,800: one block of 8 warps per SM by registers, issue every 2.4 cycles, long-scoreboard and
// barrier stalls). Each stage carries its own two blocks' scales (8 bytes per token, 4 per row). Stages s + 1 .. s + NS - 1 are in
// flight while stage s is multiplied; the buffer of stage s + NS - 1 is the one stage s - 1 used, free once every thread passed
// this iteration's barrier. The same products in the same order: the same bits. Dynamic shared memory: NS x 22,016 bytes.
#define S8WS_STAGE (2u * GL_BM * S8W_LD + GL_BM * 8u + GL_BN * 4u)
template <unsigned NS>
__device__ __forceinline__ void gemm_q8_0_s8_lws(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                                 const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                 const float* __restrict__ mat_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char s8ws_smem[];
    auto as = [&](unsigned b) { return reinterpret_cast<signed char (*)[S8W_LD]>(s8ws_smem + b * S8WS_STAGE); };
    auto bs = [&](unsigned b) { return reinterpret_cast<u8 (*)[S8W_LD]>(s8ws_smem + b * S8WS_STAGE + GL_BM * S8W_LD); };
    auto xs = [&](unsigned b) { return reinterpret_cast<float (*)[2]>(s8ws_smem + b * S8WS_STAGE + 2u * GL_BM * S8W_LD); };
    auto ws = [&](unsigned b) { return reinterpret_cast<unsigned short (*)[2]>(s8ws_smem + b * S8WS_STAGE + 2u * GL_BM * S8W_LD + GL_BM * 8u); };
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K >> 5, ns = kb >> 1;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * GL_BM, n0 = blockIdx.x * GL_BN;
    const unsigned wm = (warp >> 2) * 64u, wn = (warp & 3u) * 32u;
    const unsigned lr = tid >> 2, lc = (tid & 3u) * 16u, sr = tid & 127u;
    const signed char* ga0 = xq + (u64)min(m0 + lr, T - 1u) * K + lc;
    const signed char* ga1 = xq + (u64)min(m0 + lr + 64u, T - 1u) * K + lc;
    const u8* gb0 = qs + (u64)min(n0 + lr, N - 1u) * K + lc;
    const u8* gb1 = qs + (u64)min(n0 + lr + 64u, N - 1u) * K + lc;
    const float* gx = xd + (u64)min(m0 + sr, T - 1u) * kb;
    const u16* gw = sc + (u64)min(n0 + sr, N - 1u) * kb;
    auto issue = [&](unsigned s) {   // stage s into buffer s % NS; always one commit group
        if (s < ns) {
            const unsigned b = s % NS;
            const u64 o = (u64)s * 64u;
            cp_async16(&as(b)[lr][lc], ga0 + o);
            cp_async16(&as(b)[lr + 64u][lc], ga1 + o);
            cp_async16(&bs(b)[lr][lc], gb0 + o);
            cp_async16(&bs(b)[lr + 64u][lc], gb1 + o);
            if (tid < 128u) cp_async8(&xs(b)[sr][0], gx + 2u * s);
            else cp_async4(&ws(b)[sr][0], gw + 2u * s);
        }
        cp_async_commit();
    };
    float acc[4][4][4];
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
#pragma unroll
    for (unsigned s = 0; s + 1u < NS; ++s) issue(s);
    for (unsigned st = 0; st < ns; ++st) {
        const unsigned buf = st % NS;
        cp_async_wait<NS - 2>();   // stage st has landed (this thread's part)
        __syncthreads();           // ... every thread's, and stage st - 1's buffer is free
        issue(st + NS - 1u);
        auto A = as(buf);
        auto B = bs(buf);
        auto X = xs(buf);
        auto W = ws(buf);
#pragma unroll
        for (unsigned q = 0; q < 2u; ++q) {   // block 2 st + q
            unsigned a[4][4], b[4][2];
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &A[wm + i * 16u + (lane & 15u)][q * 32u + (lane >> 4) * 16u]);
#pragma unroll
            for (unsigned jj = 0; jj < 2u; ++jj)
                ldsm_x4(b[2u * jj][0], b[2u * jj][1], b[2u * jj + 1u][0], b[2u * jj + 1u][1],
                        &B[wn + jj * 16u + ((lane >> 4) << 3) + (lane & 7u)][q * 32u + ((lane >> 3) & 1u) * 16u]);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const unsigned c = wn + j * 8u + 2u * t4;
                const float w0 = __half2float(__ushort_as_half(W[c][q])), w1 = __half2float(__ushort_as_half(W[c + 1u][q]));
#pragma unroll
                for (unsigned i = 0; i < 4u; ++i) {
                    const unsigned r = wm + i * 16u + g;
                    const float x0 = X[r][q], x1 = X[r + 8u][q];
                    int s[4];
                    mma_k32m(s, a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                    acc[i][j][0] = fmaf(m2f(s[0]), w0 * x0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(m2f(s[1]), w1 * x0, acc[i][j][1]);
                    acc[i][j][2] = fmaf(m2f(s[2]), w0 * x1, acc[i][j][2]);
                    acc[i][j][3] = fmaf(m2f(s[3]), w1 * x1, acc[i][j][3]);
                }
            }
        }
    }
    cp_async_wait<0>();
    const float ms = mat_scale ? mat_scale[0] : 1.0f;
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                if (n < N) yr[n] = acc[i][j][2u * h] * ms;
                if (n + 1u < N) yr[n + 1u] = acc[i][j][2u * h + 1u] * ms;
            }
        }
    }
#endif
}
extern "C" __global__ void __launch_bounds__(256) astral_gemm_q8_0_s8_lws3(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                          const signed char* __restrict__ xq, const float* __restrict__ xd,
                                                                          float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                                          const float* __restrict__ mat_scale) { PDL_WAIT();
    gemm_q8_0_s8_lws<3>(qs, aux, xq, xd, y, N, K, T, mat_scale);
}
extern "C" __global__ void __launch_bounds__(256) astral_gemm_q8_0_s8_lws4(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                          const signed char* __restrict__ xq, const float* __restrict__ xd,
                                                                          float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                                          const float* __restrict__ mat_scale) { PDL_WAIT();
    gemm_q8_0_s8_lws<4>(qs, aux, xq, xd, y, N, K, T, mat_scale);
}

// Q4-21 (opt-in ASTRAL_Q4_S8_LW=4, K % 256 == 0): astral_gemm_q8_0_s8_lw with four Q8_0 blocks (128 bytes, one whole L2 line of every
// row) per stage, eight threads to a row: a warp-wide cp.async reads 4 rows x 128 bytes (4 requests of 4 sectors). Each stage carries
// its own scales (one 16-byte run per token, one 8-byte run per row). Dynamic shared memory (S8W4_SMEM bytes): one block per SM.
// The same products in the same order: the same bits.
#define S8W4_LD 144   // int8 smem row: 128 + 16 pad (16-byte aligned; 8 rows of an ldmatrix phase hit distinct banks)
extern "C" __global__ void __launch_bounds__(256) astral_gemm_q8_0_s8_lw4(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                         const signed char* __restrict__ xq, const float* __restrict__ xd,
                                                                         float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                                         const float* __restrict__ mat_scale) { PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char s8w4_smem[];
    auto as = reinterpret_cast<signed char (*)[GL_BM][S8W4_LD]>(s8w4_smem);                                  // [2][GL_BM][LD]
    auto bs = reinterpret_cast<u8 (*)[GL_BN][S8W4_LD]>(s8w4_smem + 2u * GL_BM * S8W4_LD);                     // [2][GL_BN][LD]
    auto xs = reinterpret_cast<float (*)[GL_BM][4]>(s8w4_smem + 2u * (GL_BM + GL_BN) * S8W4_LD);              // [2][GL_BM][4]
    auto ws = reinterpret_cast<unsigned short (*)[GL_BN][4]>(s8w4_smem + 2u * (GL_BM + GL_BN) * S8W4_LD + 2u * GL_BM * 16u);
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K >> 5, ns = kb >> 2;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * GL_BM, n0 = blockIdx.x * GL_BN;
    const unsigned wm = (warp >> 2) * 64u, wn = (warp & 3u) * 32u;
    const unsigned lr = tid >> 3, lc = (tid & 7u) * 16u, sr = tid & 127u;   // rows lr + 32 p (p < 4), bytes lc .. lc + 15 of the stage
    const signed char* ga = xq + (u64)min(m0 + lr, T - 1u) * K + lc;
    const u8* gb = qs + (u64)min(n0 + lr, N - 1u) * K + lc;
    u64 da[4], db[4];   // row offsets of rows lr + 32 p from row lr (clamped)
#pragma unroll
    for (unsigned p = 0; p < 4u; ++p) {
        da[p] = ((u64)min(m0 + lr + 32u * p, T - 1u) - min(m0 + lr, T - 1u)) * K;
        db[p] = ((u64)min(n0 + lr + 32u * p, N - 1u) - min(n0 + lr, N - 1u)) * K;
    }
    const float* gx = xd + (u64)min(m0 + sr, T - 1u) * kb;
    const u16* gw = sc + (u64)min(n0 + sr, N - 1u) * kb;
    auto issue = [&](unsigned buf, unsigned s) {
        const u64 o = (u64)s * 128u;
#pragma unroll
        for (unsigned p = 0; p < 4u; ++p) {
            cp_async16(&as[buf][lr + 32u * p][lc], ga + da[p] + o);
            cp_async16(&bs[buf][lr + 32u * p][lc], gb + db[p] + o);
        }
        if (tid < 128u) cp_async16(&xs[buf][sr][0], gx + 4u * s);
        else cp_async8(&ws[buf][sr][0], gw + 4u * s);
        cp_async_commit();
    };
    float acc[4][4][4];
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    issue(0u, 0u);
    for (unsigned st = 0; st < ns; ++st) {
        const unsigned buf = st & 1u;
        if (st + 1u < ns) {
            issue(buf ^ 1u, st + 1u);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (unsigned q = 0; q < 4u; ++q) {   // block 4 st + q
            unsigned a[4][4], b[4][2];
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &as[buf][wm + i * 16u + (lane & 15u)][q * 32u + (lane >> 4) * 16u]);
#pragma unroll
            for (unsigned jj = 0; jj < 2u; ++jj)
                ldsm_x4(b[2u * jj][0], b[2u * jj][1], b[2u * jj + 1u][0], b[2u * jj + 1u][1],
                        &bs[buf][wn + jj * 16u + ((lane >> 4) << 3) + (lane & 7u)][q * 32u + ((lane >> 3) & 1u) * 16u]);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const unsigned c = wn + j * 8u + 2u * t4;   // C fragment: elements 0 / 2 in column c, 1 / 3 in c + 1
                const float w0 = __half2float(__ushort_as_half(ws[buf][c][q])), w1 = __half2float(__ushort_as_half(ws[buf][c + 1u][q]));
#pragma unroll
                for (unsigned i = 0; i < 4u; ++i) {
                    const unsigned r = wm + i * 16u + g;   // elements 0 / 1 in token r, 2 / 3 in r + 8
                    const float x0 = xs[buf][r][q], x1 = xs[buf][r + 8u][q];
                    int s[4];
                    mma_k32m(s, a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                    acc[i][j][0] = fmaf(m2f(s[0]), w0 * x0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(m2f(s[1]), w1 * x0, acc[i][j][1]);
                    acc[i][j][2] = fmaf(m2f(s[2]), w0 * x1, acc[i][j][2]);
                    acc[i][j][3] = fmaf(m2f(s[3]), w1 * x1, acc[i][j][3]);
                }
            }
        }
        __syncthreads();
    }
    const float ms = mat_scale ? mat_scale[0] : 1.0f;
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                if (n < N) yr[n] = acc[i][j][2u * h] * ms;
                if (n + 1u < N) yr[n + 1u] = acc[i][j][2u * h + 1u] * ms;
            }
        }
    }
#endif
}

// Q4-21 (opt-in ASTRAL_Q4_S8_KS=2 or 4, with ASTRAL_Q4_DENSE_S8): astral_gemm_q8_0_s8_l with KS Q8_0 blocks (32 KS values of k) per
// pipeline stage instead of one, so a stage's two barriers and its cp.async wait cover KS times the mma work. Each output is still
// the same per-block sequence in k order: bit for bit astral_gemm_q8_0_s8_l's. K % (32 KS) == 0. Dynamic shared memory
// (gemm_s8_ks_smem(KS) bytes). grid = (ceil(N / 128), ceil(T / 128)), 256 threads.
template <unsigned KS>
__device__ __forceinline__ void gemm_q8_0_s8_ks(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                                const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                                const float* __restrict__ mat_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr unsigned LD = 32u * KS + 16u;   // int8 smem row (16-byte aligned; conflict-free ldmatrix for KS 2 and 4)
    extern __shared__ __align__(16) unsigned char s8ks_smem[];
    signed char* as = reinterpret_cast<signed char*>(s8ks_smem);                 // [2][GL_BM][LD]
    u8* bs = s8ks_smem + 2u * GL_BM * LD;                                         // [2][GL_BN][LD]
    float* xs = reinterpret_cast<float*>(s8ks_smem + 2u * (GL_BM + GL_BN) * LD); // [2][KS][GL_BM]
    float* ws = xs + 2u * KS * GL_BM;                                              // [2][KS][GL_BN]
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K >> 5, ks = kb / KS;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * GL_BM, n0 = blockIdx.x * GL_BN;
    const unsigned wm = (warp >> 2) * 64u, wn = (warp & 3u) * 32u;
    const unsigned lr = tid >> 1, lc = (tid & 1u) * 16u, sr = tid & 127u;
    const signed char* ga = xq + (u64)min(m0 + lr, T - 1u) * K + lc;
    const u8* gb = qs + (u64)min(n0 + lr, N - 1u) * K + lc;
    const float* gx = xd + (u64)min(m0 + sr, T - 1u) * kb;
    const u16* gw = sc + (u64)min(n0 + sr, N - 1u) * kb;
    auto issue = [&](unsigned buf, unsigned s) {
#pragma unroll
        for (unsigned q = 0; q < KS; ++q) {
            cp_async16(as + (buf * GL_BM + lr) * LD + q * 32u + lc, ga + (u64)(s * KS + q) * 32u);
            cp_async16(bs + (buf * GL_BN + lr) * LD + q * 32u + lc, gb + (u64)(s * KS + q) * 32u);
            if (tid < 128u) cp_async4(xs + (buf * KS + q) * GL_BM + sr, gx + s * KS + q);
        }
        cp_async_commit();
    };
    float acc[4][4][4];
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    issue(0u, 0u);
    if (tid >= 128u) {
#pragma unroll
        for (unsigned q = 0; q < KS; ++q) ws[q * GL_BN + sr] = __half2float(__ushort_as_half(__ldg(gw + q)));
    }
    for (unsigned st = 0; st < ks; ++st) {
        const unsigned buf = st & 1u;
        unsigned short nw[KS];
#pragma unroll
        for (unsigned q = 0; q < KS; ++q) nw[q] = 0;
        if (st + 1u < ks) {
            issue(buf ^ 1u, st + 1u);
            if (tid >= 128u) {
#pragma unroll
                for (unsigned q = 0; q < KS; ++q) nw[q] = __ldg(gw + (st + 1u) * KS + q);
            }
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (unsigned q = 0; q < KS; ++q) {
            unsigned a[4][4], b[4][2];
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i)
                ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], as + (buf * GL_BM + wm + i * 16u + (lane & 15u)) * LD + q * 32u + (lane >> 4) * 16u);
#pragma unroll
            for (unsigned jj = 0; jj < 2u; ++jj)
                ldsm_x4(b[2u * jj][0], b[2u * jj][1], b[2u * jj + 1u][0], b[2u * jj + 1u][1],
                        bs + (buf * GL_BN + wn + jj * 16u + ((lane >> 4) << 3) + (lane & 7u)) * LD + q * 32u + ((lane >> 3) & 1u) * 16u);
            const float* xq_ = xs + (buf * KS + q) * GL_BM;
            const float* wq_ = ws + (buf * KS + q) * GL_BN;
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const unsigned c = wn + j * 8u + 2u * t4;
                const float w0 = wq_[c], w1 = wq_[c + 1u];
#pragma unroll
                for (unsigned i = 0; i < 4u; ++i) {
                    const unsigned r = wm + i * 16u + g;
                    const float x0 = xq_[r], x1 = xq_[r + 8u];
                    int s[4];
                    mma_k32m(s, a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                    acc[i][j][0] = fmaf(m2f(s[0]), w0 * x0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(m2f(s[1]), w1 * x0, acc[i][j][1]);
                    acc[i][j][2] = fmaf(m2f(s[2]), w0 * x1, acc[i][j][2]);
                    acc[i][j][3] = fmaf(m2f(s[3]), w1 * x1, acc[i][j][3]);
                }
            }
        }
        if (st + 1u < ks && tid >= 128u) {
#pragma unroll
            for (unsigned q = 0; q < KS; ++q) ws[((buf ^ 1u) * KS + q) * GL_BN + sr] = __half2float(__ushort_as_half(nw[q]));
        }
        __syncthreads();
    }
    const float ms = mat_scale ? mat_scale[0] : 1.0f;
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                if (n < N) yr[n] = acc[i][j][2u * h] * ms;
                if (n + 1u < N) yr[n + 1u] = acc[i][j][2u * h + 1u] * ms;
            }
        }
    }
#endif
}
#define GEMM_S8_KS_ENTRY(NAME, KS)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME(const u8* __restrict__ qs, const u8* __restrict__ aux,                \
                                                           const signed char* __restrict__ xq, const float* __restrict__ xd,   \
                                                           float* __restrict__ y, unsigned N, unsigned K, unsigned T,          \
                                                           const float* __restrict__ mat_scale) {                               \
        PDL_WAIT();                                                                                                             \
        gemm_q8_0_s8_ks<KS>(qs, aux, xq, xd, y, N, K, T, mat_scale);                                                            \
    }
GEMM_S8_KS_ENTRY(astral_gemm_q8_0_s8_k2, 2)
GEMM_S8_KS_ENTRY(astral_gemm_q8_0_s8_k4, 4)

// Q4-21 (ASTRAL_Q4_DENSE=q8b, P1): Q8_0 matrices whose four block scales in every 128 values of k are equal (loaded by
// bf16_rows_q8_0_b128) times activations quantised with one scale per 128 values (astral_quantize_x_q8_b128). The tiles and
// pipeline of astral_gemm_q8_0_s8_k{KS}; the KS m16n8k32 steps of a stage add into one int32 sum (at most 128 x 127 x 127 < 2^22,
// so i2f_small is exact), then one fmaf by (weight scale x activation scale) of the stage's first block: KS times fewer
// conversions and scalings than astral_gemm_q8_0_s8_l. KS is 2 or 4 (KS 2: one scaling per 64 values). K % 128 == 0.
__device__ __forceinline__ void mma_k32_acc(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <unsigned KS>
__device__ __forceinline__ void gemm_q8_0_s8_g(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                               const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, unsigned T,
                                               const float* __restrict__ mat_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr unsigned LD = 32u * KS + 16u;
    extern __shared__ __align__(16) unsigned char s8g_smem[];
    signed char* as = reinterpret_cast<signed char*>(s8g_smem);                 // [2][GL_BM][LD]
    u8* bs = s8g_smem + 2u * GL_BM * LD;                                         // [2][GL_BN][LD]
    float* xs = reinterpret_cast<float*>(s8g_smem + 2u * (GL_BM + GL_BN) * LD); // [2][GL_BM]
    float* ws = xs + 2u * GL_BM;                                                  // [2][GL_BN]
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K >> 5, ks = kb / KS;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * GL_BM, n0 = blockIdx.x * GL_BN;
    const unsigned wm = (warp >> 2) * 64u, wn = (warp & 3u) * 32u;
    const unsigned lr = tid >> 1, lc = (tid & 1u) * 16u, sr = tid & 127u;
    const signed char* ga = xq + (u64)min(m0 + lr, T - 1u) * K + lc;
    const u8* gb = qs + (u64)min(n0 + lr, N - 1u) * K + lc;
    const float* gx = xd + (u64)min(m0 + sr, T - 1u) * kb;
    const u16* gw = sc + (u64)min(n0 + sr, N - 1u) * kb;
    auto issue = [&](unsigned buf, unsigned s) {
#pragma unroll
        for (unsigned q = 0; q < KS; ++q) {
            cp_async16(as + (buf * GL_BM + lr) * LD + q * 32u + lc, ga + (u64)(s * KS + q) * 32u);
            cp_async16(bs + (buf * GL_BN + lr) * LD + q * 32u + lc, gb + (u64)(s * KS + q) * 32u);
        }
        if (tid < 128u) cp_async4(xs + buf * GL_BM + sr, gx + s * KS);
        cp_async_commit();
    };
    float acc[4][4][4];
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    issue(0u, 0u);
    if (tid >= 128u) ws[sr] = __half2float(__ushort_as_half(__ldg(gw)));
    for (unsigned st = 0; st < ks; ++st) {
        const unsigned buf = st & 1u;
        unsigned short nw = 0;
        if (st + 1u < ks) {
            issue(buf ^ 1u, st + 1u);
            if (tid >= 128u) nw = __ldg(gw + (st + 1u) * KS);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        unsigned b[KS][4][2];
#pragma unroll
        for (unsigned q = 0; q < KS; ++q)
#pragma unroll
            for (unsigned jj = 0; jj < 2u; ++jj)
                ldsm_x4(b[q][2u * jj][0], b[q][2u * jj][1], b[q][2u * jj + 1u][0], b[q][2u * jj + 1u][1],
                        bs + (buf * GL_BN + wn + jj * 16u + ((lane >> 4) << 3) + (lane & 7u)) * LD + q * 32u + ((lane >> 3) & 1u) * 16u);
        const float* xq_ = xs + buf * GL_BM;
        const float* wq_ = ws + buf * GL_BN;
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            unsigned a[KS][4];
#pragma unroll
            for (unsigned q = 0; q < KS; ++q)
                ldsm_x4(a[q][0], a[q][1], a[q][2], a[q][3], as + (buf * GL_BM + wm + i * 16u + (lane & 15u)) * LD + q * 32u + (lane >> 4) * 16u);
            const unsigned r = wm + i * 16u + g;
            const float x0 = xq_[r], x1 = xq_[r + 8u];
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const unsigned c = wn + j * 8u + 2u * t4;
                const float w0 = wq_[c], w1 = wq_[c + 1u];
                int s[4];
                mma_k32m(s, a[0][0], a[0][1], a[0][2], a[0][3], b[0][j][0], b[0][j][1]);
#pragma unroll
                for (unsigned q = 1; q < KS; ++q) mma_k32_acc(s, a[q][0], a[q][1], a[q][2], a[q][3], b[q][j][0], b[q][j][1]);
                acc[i][j][0] = fmaf(m2f(s[0]), w0 * x0, acc[i][j][0]);
                acc[i][j][1] = fmaf(m2f(s[1]), w1 * x0, acc[i][j][1]);
                acc[i][j][2] = fmaf(m2f(s[2]), w0 * x1, acc[i][j][2]);
                acc[i][j][3] = fmaf(m2f(s[3]), w1 * x1, acc[i][j][3]);
            }
        }
        if (st + 1u < ks && tid >= 128u) ws[(buf ^ 1u) * GL_BN + sr] = __half2float(__ushort_as_half(nw));
        __syncthreads();
    }
    const float ms = mat_scale ? mat_scale[0] : 1.0f;
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                if (n < N) yr[n] = acc[i][j][2u * h] * ms;
                if (n + 1u < N) yr[n + 1u] = acc[i][j][2u * h + 1u] * ms;
            }
        }
    }
#endif
}
#define GEMM_S8_G_ENTRY(NAME, KS)                                                                                               \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME(const u8* __restrict__ qs, const u8* __restrict__ aux,                \
                                                           const signed char* __restrict__ xq, const float* __restrict__ xd,   \
                                                           float* __restrict__ y, unsigned N, unsigned K, unsigned T,          \
                                                           const float* __restrict__ mat_scale) {                               \
        PDL_WAIT();                                                                                                             \
        gemm_q8_0_s8_g<KS>(qs, aux, xq, xd, y, N, K, T, mat_scale);                                                             \
    }
GEMM_S8_G_ENTRY(astral_gemm_q8_0_s8_g2, 2)
GEMM_S8_G_ENTRY(astral_gemm_q8_0_s8_g4, 4)

// Q4-21 diagnostic: tensor-core throughput of mma.sync alone (no memory): each warp runs 8 independent chains of `iters`
// m16n8k32 s8 (mode 0), m16n8k16 f16 with f32 sums (1) or f16 sums (2), or m16n8k32 e4m3 with f32 sums (3). out gets one
// float per thread (so nothing is optimised away). grid = any, 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_bench_mma(unsigned mode, unsigned iters, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const unsigned t = threadIdx.x + 1u;
    const unsigned a0 = t * 0x01010101u, a1 = a0 ^ 0x02020202u, a2 = a0 ^ 0x04040404u, a3 = a0 ^ 0x08080808u, b0 = a0 ^ 0x10101010u, b1 = a0 ^ 0x20202020u;
    float r = 0.0f;
    if (mode == 0u) {
        int c[8][4] = {};
        for (unsigned it = 0; it < iters; ++it)
#pragma unroll
            for (unsigned u = 0; u < 8u; ++u) mma_k32_acc(c[u], a0, a1, a2, a3, b0, b1);
#pragma unroll
        for (unsigned u = 0; u < 8u; ++u) r += (float)(c[u][0] + c[u][1] + c[u][2] + c[u][3]);
    } else if (mode == 1u) {
        float c[8][4] = {};
        for (unsigned it = 0; it < iters; ++it)
#pragma unroll
            for (unsigned u = 0; u < 8u; ++u)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(c[u][0]), "+f"(c[u][1]), "+f"(c[u][2]), "+f"(c[u][3])
                             : "r"(a0 & 0x3BFF3BFFu), "r"(a1 & 0x3BFF3BFFu), "r"(a2 & 0x3BFF3BFFu), "r"(a3 & 0x3BFF3BFFu), "r"(b0 & 0x3BFF3BFFu), "r"(b1 & 0x3BFF3BFFu));
#pragma unroll
        for (unsigned u = 0; u < 8u; ++u) r += c[u][0] + c[u][1] + c[u][2] + c[u][3];
    } else if (mode == 2u) {
        unsigned c[8][2] = {};
        for (unsigned it = 0; it < iters; ++it)
#pragma unroll
            for (unsigned u = 0; u < 8u; ++u)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                             : "+r"(c[u][0]), "+r"(c[u][1])
                             : "r"(a0 & 0x1BFF1BFFu), "r"(a1 & 0x1BFF1BFFu), "r"(a2 & 0x1BFF1BFFu), "r"(a3 & 0x1BFF1BFFu), "r"(b0 & 0x1BFF1BFFu), "r"(b1 & 0x1BFF1BFFu));
#pragma unroll
        for (unsigned u = 0; u < 8u; ++u) r += __half2float(__ushort_as_half((unsigned short)c[u][0])) + __half2float(__ushort_as_half((unsigned short)c[u][1]));
    } else {
        float c[8][4] = {};
        for (unsigned it = 0; it < iters; ++it)
#pragma unroll
            for (unsigned u = 0; u < 8u; ++u)
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(c[u][0]), "+f"(c[u][1]), "+f"(c[u][2]), "+f"(c[u][3])
                             : "r"(a0 & 0x37373737u), "r"(a1 & 0x37373737u), "r"(a2 & 0x37373737u), "r"(a3 & 0x37373737u), "r"(b0 & 0x37373737u), "r"(b1 & 0x37373737u));
#pragma unroll
        for (unsigned u = 0; u < 8u; ++u) r += c[u][0] + c[u][1] + c[u][2] + c[u][3];
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = r;
#endif
}

// Q4-21 (ASTRAL_Q4_DENSE=q8b): astral_quantize_x_q8 with one scale per 128 values (d = amax / 127 over the 128, stored in all
// four of their per-32 slots, so per-32 readers see a valid Q8_0 activation). One warp per 128 values, 4 per lane; K % 128 == 0.
extern "C" __global__ void __launch_bounds__(256) astral_quantize_x_q8_b128(const float* __restrict__ x, signed char* __restrict__ xq,
                                                                             float* __restrict__ xd, __half* __restrict__ xh, unsigned K,
                                                                             unsigned x_stride, unsigned total_groups) { PDL_WAIT();
    const unsigned b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (b >= total_groups) return;
    const unsigned per = K >> 7, s = b / per, kg = b - s * per;
    const float4 v = *reinterpret_cast<const float4*>(x + (u64)s * x_stride + kg * 128u + lane * 4u);
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a * (1.0f / 127.0f);
    const auto qz = [&](float f) { return (unsigned)(unsigned char)(signed char)(a == 0.0f ? 0 : __float2int_rn(f / d)); };
    *reinterpret_cast<unsigned*>(xq + (u64)s * K + kg * 128u + lane * 4u) = qz(v.x) | (qz(v.y) << 8) | (qz(v.z) << 16) | (qz(v.w) << 24);
    if (lane < 4u) xd[(u64)b * 4u + lane] = d;
    if (xh) {
        __half* o = xh + (u64)s * K + kg * 128u + lane * 4u;
        o[0] = __float2half_rn(v.x);
        o[1] = __float2half_rn(v.y);
        o[2] = __float2half_rn(v.z);
        o[3] = __float2half_rn(v.w);
    }
}

// Q4-21 (opt-in ASTRAL_Q4_BF16_L=1, P1, launches of more than 16 rows): BF16 matrices of launch_tf32 on f16 mma in the tiles of
// astral_gemm_q8_0_f16_l. Activations are rounded to f16 and the BF16 weights converted to f16 (exact unless below f16's normal
// range) when stored to shared memory; f32 sums in k order. TF32 mma (gemm_bf16_tf32) runs at half the f16 rate on sm_89.
// BM tokens x BN outputs per block of 256 threads: warps of WTM x 32 (WTM = BM / (8 / (BN / 32))).
// NRM (Q4-21 ASTRAL_Q4_HC_LAZY): x holds un-normalised streams of 2048 and the A operand is (x ninv[t][k / 2048]) nw[k % nwp], the
// product astral_q4_rms_groups_2048 / hc_inject_rms_2048 would have stored (K % 2048 == 0, x_stride == K, nwp % 4 == 0).
template <unsigned BM, unsigned BN, bool NRM = false, typename XT = float>
__device__ __forceinline__ void gemm_bf16_f16_t(const u8* __restrict__ qs, const XT* __restrict__ x, float* __restrict__ y, unsigned N,
                                                unsigned K, unsigned x_stride, unsigned T, const float* __restrict__ mat_scale,
                                                const float* __restrict__ ninv = nullptr, const float* __restrict__ nw = nullptr,
                                                unsigned nwp = 0u) {
    constexpr unsigned WNW = BN / 32u, WMW = 8u / WNW, WTM = BM / WMW, MI = WTM / 16u, AL = BM / 32u, BL = BN / 64u;
    static_assert(WNW * WMW == 8u && MI >= 1u && AL >= 1u && BL >= 1u, "tile");
    __shared__ __align__(16) __half as[2][BM][GL_LD];
    __shared__ __align__(16) __half bs[2][BN][GL_LD];
    const u16* w = reinterpret_cast<const u16*>(qs);
    const unsigned kb = K / 32u;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const unsigned wm = (warp / WNW) * WTM, wn = (warp % WNW) * 32u;
    float4 ra[AL];
    uint4 rb[BL];
    float niv[NRM ? AL : 1];
    float4 nwv[NRM ? AL : 1];
    auto load = [&](unsigned k0) {
#pragma unroll
        for (unsigned i = 0; i < AL; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 3, c = (idx & 7u) * 4u;
            ra[i] = m0 + r < T ? ldx4(x + (u64)(m0 + r) * x_stride + k0 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            if constexpr (NRM) {   // applied in store, so the loads stay in flight across the mma steps
                niv[i] = m0 + r < T ? ninv[(u64)(m0 + r) * (K >> 11) + ((k0 + c) >> 11)] : 0.0f;
                nwv[i] = *reinterpret_cast<const float4*>(nw + (k0 + c) % nwp);
            }
        }
#pragma unroll
        for (unsigned i = 0; i < BL; ++i) {   // BN rows x 4 chunks of 8 BF16
            const unsigned idx = tid + 256u * i, r = idx >> 2, part = idx & 3u;
            rb[i] = n0 + r < N ? *reinterpret_cast<const uint4*>(w + (u64)(n0 + r) * K + k0 + part * 8u) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto bf2h = [](unsigned v) -> unsigned {   // two BF16 (lo, hi) to two f16
        return f16x2_rn(make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)));
    };
    auto store = [&](unsigned buf) {
#pragma unroll
        for (unsigned i = 0; i < AL; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 3, c = (idx & 7u) * 4u;
            float4 v = ra[i];
            if constexpr (NRM) {
                const float iv = niv[i];
                const float4 wv = nwv[i];
                v = make_float4(v.x * iv * wv.x, v.y * iv * wv.y, v.z * iv * wv.z, v.w * iv * wv.w);
            }
            *reinterpret_cast<uint2*>(&as[buf][r][c]) = make_uint2(f16x2_rn(make_float2(v.x, v.y)), f16x2_rn(make_float2(v.z, v.w)));
        }
#pragma unroll
        for (unsigned i = 0; i < BL; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 2, part = idx & 3u;
            *reinterpret_cast<uint4*>(&bs[buf][r][part * 8u]) = make_uint4(bf2h(rb[i].x), bf2h(rb[i].y), bf2h(rb[i].z), bf2h(rb[i].w));
        }
    };
    float acc[MI][4][4];
#pragma unroll
    for (unsigned i = 0; i < MI; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    load(0u);
    store(0u);
    __syncthreads();
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < kb) load((kt + 1u) * 32u);
#pragma unroll
        for (unsigned kk = 0; kk < 32u; kk += 16u) {
            unsigned a[MI][4], b[4][2];
#pragma unroll
            for (unsigned i = 0; i < MI; ++i) ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &as[buf][wm + i * 16u + (lane & 15u)][kk + (lane >> 4) * 8u]);
#pragma unroll
            for (unsigned jj = 0; jj < 2u; ++jj)
                ldsm_x4(b[2u * jj][0], b[2u * jj][1], b[2u * jj + 1u][0], b[2u * jj + 1u][1], &bs[buf][wn + jj * 16u + ((lane >> 4) << 3) + (lane & 7u)][kk + ((lane >> 3) & 1u) * 8u]);
#pragma unroll
            for (unsigned i = 0; i < MI; ++i)
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) mma_f16(acc[i][j], a[i], b[j][0], b[j][1]);
        }
        if (kt + 1u < kb) store(buf ^ 1u);
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < MI; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                const float v0 = acc[i][j][2u * h], v1 = acc[i][j][2u * h + 1u];
                if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
                if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) astral_gemm_bf16_f16_l(const u8* __restrict__ qs, const float* __restrict__ x,
                                                                        float* __restrict__ y, unsigned N, unsigned K,
                                                                        unsigned x_stride, unsigned T,
                                                                        const float* __restrict__ mat_scale) { PDL_WAIT();
    gemm_bf16_f16_t<GL_BM, GL_BN>(qs, x, y, N, K, x_stride, T, mat_scale);
}

// Q4-21 (opt-in ASTRAL_Q4_BF16_M=1): the same in 64 x 64 tiles, for launches whose 128 x 128 grid has fewer than 128 blocks (the
// HC / router / GDN a-b matrices: 16 - 48 blocks on 128 SMs). Every output is the same sequence of mma steps: the same bits.
extern "C" __global__ void __launch_bounds__(256) astral_gemm_bf16_f16_m(const u8* __restrict__ qs, const float* __restrict__ x,
                                                                        float* __restrict__ y, unsigned N, unsigned K,
                                                                        unsigned x_stride, unsigned T,
                                                                        const float* __restrict__ mat_scale) { PDL_WAIT();
    gemm_bf16_f16_t<64u, 64u>(qs, x, y, N, K, x_stride, T, mat_scale);
}

// Q4-21 (opt-in ASTRAL_Q4_HC_LAZY=1): astral_gemm_bf16_f16_m on streams normalised as they are loaded (see gemm_bf16_f16_t's NRM):
// the same f16 values in the same mma order as _m / _l on the stored normalised streams, so the same bits.
extern "C" __global__ void __launch_bounds__(256) astral_gemm_bf16_f16_mn(const u8* __restrict__ qs, const float* __restrict__ x,
                                                                         float* __restrict__ y, unsigned N, unsigned K,
                                                                         unsigned x_stride, unsigned T,
                                                                         const float* __restrict__ mat_scale, const float* __restrict__ ninv,
                                                                         const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    gemm_bf16_f16_t<64u, 64u, true>(qs, x, y, N, K, x_stride, T, mat_scale, ninv, nw, nwp);
}

// Q4-21 (opt-in ASTRAL_Q4_BF16_MW=1): astral_gemm_bf16_f16_mn with each block making 32 rows x every output (N <= 320: 8 warps x 5
// n8 tiles), so each block reads its rows' f32 streams once instead of once per 64 outputs (5 x on the 320 x 8192 dz matrix). Each
// output is the same sequence of mma steps on the same f16 values: the same bits. Dynamic shared memory: 2 stages of 32 + 320 rows of
// GL_LD halves (BF16_MW_SMEM in ops.rs). grid = ceil(T / 32).
#define MW_BM 32u
#define MW_NT 5u
#define MW_BN (8u * MW_NT * 8u)
// REV (Q4-21 ASTRAL_Q4_BF16_MW=2): blocks take the row tiles from the last one down, so the first blocks read the rows the inject
// kernel wrote last (still in L2) and the last ones leave the first rows in L2 for hc_mix, which reads from the first row up. Only the
// order of the blocks changes: the same bits.
template <bool REV, typename XT = float>
__device__ __forceinline__ void gemm_bf16_f16_mw_t(const u8* __restrict__ qs, const XT* __restrict__ x, float* __restrict__ y, unsigned N,
                                                   unsigned K, unsigned x_stride, unsigned T, const float* __restrict__ mat_scale,
                                                   const float* __restrict__ ninv, const float* __restrict__ nw, unsigned nwp) {
    extern __shared__ __align__(16) unsigned char mw_smem[];
    typedef __half MwRow[GL_LD];
    MwRow* as = reinterpret_cast<MwRow*>(mw_smem);   // [2][MW_BM]
    MwRow* bs = as + 2u * MW_BM;                        // [2][MW_BN]
    const u16* w = reinterpret_cast<const u16*>(qs);
    const unsigned kb = K / 32u;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = (REV ? gridDim.x - 1u - blockIdx.x : blockIdx.x) * MW_BM, wn = warp * (MW_NT * 8u);
    const unsigned ar = tid >> 3, ac = (tid & 7u) * 4u;
    float4 ra, nwv;
    float niv;
    uint4 rb[MW_NT];
    auto load = [&](unsigned k0) {
        ra = m0 + ar < T ? ldx4(x + (u64)(m0 + ar) * x_stride + k0 + ac) : make_float4(0.f, 0.f, 0.f, 0.f);
        niv = m0 + ar < T ? ninv[(u64)(m0 + ar) * (K >> 11) + ((k0 + ac) >> 11)] : 0.0f;
        nwv = *reinterpret_cast<const float4*>(nw + (k0 + ac) % nwp);
#pragma unroll
        for (unsigned i = 0; i < MW_NT; ++i) {   // MW_BN rows x 4 chunks of 8 BF16
            const unsigned idx = tid + 256u * i, r = idx >> 2, part = idx & 3u;
            rb[i] = r < N ? *reinterpret_cast<const uint4*>(w + (u64)r * K + k0 + part * 8u) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto bf2h = [](unsigned v) -> unsigned {   // two BF16 (lo, hi) to two f16
        return f16x2_rn(make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)));
    };
    auto store = [&](unsigned buf) {
        const float4 v = make_float4(ra.x * niv * nwv.x, ra.y * niv * nwv.y, ra.z * niv * nwv.z, ra.w * niv * nwv.w);
        *reinterpret_cast<uint2*>(&as[buf * MW_BM + ar][ac]) = make_uint2(f16x2_rn(make_float2(v.x, v.y)), f16x2_rn(make_float2(v.z, v.w)));
#pragma unroll
        for (unsigned i = 0; i < MW_NT; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 2, part = idx & 3u;
            *reinterpret_cast<uint4*>(&bs[buf * MW_BN + r][part * 8u]) = make_uint4(bf2h(rb[i].x), bf2h(rb[i].y), bf2h(rb[i].z), bf2h(rb[i].w));
        }
    };
    float acc[2][MW_NT][4];
#pragma unroll
    for (unsigned i = 0; i < 2u; ++i)
#pragma unroll
        for (unsigned j = 0; j < MW_NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    load(0u);
    store(0u);
    __syncthreads();
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < kb) load((kt + 1u) * 32u);
        unsigned b[MW_NT][4];   // n8 tile j: k 0-7, 8-15 (the first k16 step), 16-23, 24-31 (the second)
#pragma unroll
        for (unsigned j = 0; j < MW_NT; ++j) ldsm_x4(b[j][0], b[j][1], b[j][2], b[j][3], &bs[buf * MW_BN + wn + j * 8u + (lane & 7u)][(lane >> 3) * 8u]);
#pragma unroll
        for (unsigned s = 0; s < 2u; ++s) {
            unsigned a[2][4];
#pragma unroll
            for (unsigned i = 0; i < 2u; ++i) ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &as[buf * MW_BM + i * 16u + (lane & 15u)][s * 16u + (lane >> 4) * 8u]);
#pragma unroll
            for (unsigned i = 0; i < 2u; ++i)
#pragma unroll
                for (unsigned j = 0; j < MW_NT; ++j) mma_f16(acc[i][j], a[i], b[j][2u * s], b[j][2u * s + 1u]);
        }
        if (kt + 1u < kb) store(buf ^ 1u);
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < 2u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < MW_NT; ++j) {
            const unsigned n = wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                const float v0 = acc[i][j][2u * h], v1 = acc[i][j][2u * h + 1u];
                if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
                if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(256, 1) astral_gemm_bf16_f16_mw(const u8* __restrict__ qs, const float* __restrict__ x,
                                                                            float* __restrict__ y, unsigned N, unsigned K,
                                                                            unsigned x_stride, unsigned T,
                                                                            const float* __restrict__ mat_scale, const float* __restrict__ ninv,
                                                                            const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    gemm_bf16_f16_mw_t<false>(qs, x, y, N, K, x_stride, T, mat_scale, ninv, nw, nwp);
}
extern "C" __global__ void __launch_bounds__(256, 1) astral_gemm_bf16_f16_mwr(const u8* __restrict__ qs, const float* __restrict__ x,
                                                                             float* __restrict__ y, unsigned N, unsigned K,
                                                                             unsigned x_stride, unsigned T,
                                                                             const float* __restrict__ mat_scale, const float* __restrict__ ninv,
                                                                             const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    gemm_bf16_f16_mw_t<true>(qs, x, y, N, K, x_stride, T, mat_scale, ninv, nw, nwp);
}
// L4 (opt-in ASTRAL_Q4_PF_BF16S=1): _mn / _mw / _mwr on BF16 residual streams (each value widened exactly as it is loaded).
extern "C" __global__ void __launch_bounds__(256) astral_gemm_bf16_f16_mnb(const u8* __restrict__ qs, const u16* __restrict__ x,
                                                                          float* __restrict__ y, unsigned N, unsigned K,
                                                                          unsigned x_stride, unsigned T,
                                                                          const float* __restrict__ mat_scale, const float* __restrict__ ninv,
                                                                          const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    gemm_bf16_f16_t<64u, 64u, true, u16>(qs, x, y, N, K, x_stride, T, mat_scale, ninv, nw, nwp);
}
extern "C" __global__ void __launch_bounds__(256, 1) astral_gemm_bf16_f16_mwb(const u8* __restrict__ qs, const u16* __restrict__ x,
                                                                             float* __restrict__ y, unsigned N, unsigned K,
                                                                             unsigned x_stride, unsigned T,
                                                                             const float* __restrict__ mat_scale, const float* __restrict__ ninv,
                                                                             const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    gemm_bf16_f16_mw_t<false, u16>(qs, x, y, N, K, x_stride, T, mat_scale, ninv, nw, nwp);
}
extern "C" __global__ void __launch_bounds__(256, 1) astral_gemm_bf16_f16_mwrb(const u8* __restrict__ qs, const u16* __restrict__ x,
                                                                              float* __restrict__ y, unsigned N, unsigned K,
                                                                              unsigned x_stride, unsigned T,
                                                                              const float* __restrict__ mat_scale, const float* __restrict__ ninv,
                                                                              const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    gemm_bf16_f16_mw_t<true, u16>(qs, x, y, N, K, x_stride, T, mat_scale, ninv, nw, nwp);
}
// L4 (opt-in ASTRAL_Q4_PF_F16S=1): the same on f16 residual streams.
extern "C" __global__ void __launch_bounds__(256) astral_gemm_bf16_f16_mnh(const u8* __restrict__ qs, const __half* __restrict__ x,
                                                                          float* __restrict__ y, unsigned N, unsigned K,
                                                                          unsigned x_stride, unsigned T,
                                                                          const float* __restrict__ mat_scale, const float* __restrict__ ninv,
                                                                          const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    gemm_bf16_f16_t<64u, 64u, true, __half>(qs, x, y, N, K, x_stride, T, mat_scale, ninv, nw, nwp);
}
extern "C" __global__ void __launch_bounds__(256, 1) astral_gemm_bf16_f16_mwh(const u8* __restrict__ qs, const __half* __restrict__ x,
                                                                             float* __restrict__ y, unsigned N, unsigned K,
                                                                             unsigned x_stride, unsigned T,
                                                                             const float* __restrict__ mat_scale, const float* __restrict__ ninv,
                                                                             const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    gemm_bf16_f16_mw_t<false, __half>(qs, x, y, N, K, x_stride, T, mat_scale, ninv, nw, nwp);
}
extern "C" __global__ void __launch_bounds__(256, 1) astral_gemm_bf16_f16_mwrh(const u8* __restrict__ qs, const __half* __restrict__ x,
                                                                              float* __restrict__ y, unsigned N, unsigned K,
                                                                              unsigned x_stride, unsigned T,
                                                                              const float* __restrict__ mat_scale, const float* __restrict__ ninv,
                                                                              const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    gemm_bf16_f16_mw_t<true, __half>(qs, x, y, N, K, x_stride, T, mat_scale, ninv, nw, nwp);
}

// Q4-21 (opt-in ASTRAL_Q4_BF16_MW=4): astral_gemm_bf16_f16_mw with 16 warps (512 threads): warp w makes rows 16 (w / 8) .. + 15 of the
// block's 32 x outputs 40 (w % 8) .. + 39 (ncu10: _mw at 8 warps per SM, 53% DRAM, latency bound). The block's tiles, their staging
// (the same products and roundings) and each output's mma steps are those of _mw: the same bits. Dynamic shared memory BF16_MW_SMEM.
// grid = ceil(T / 32).
extern "C" __global__ void __launch_bounds__(512, 1) astral_gemm_bf16_f16_mw16(const u8* __restrict__ qs, const float* __restrict__ x,
                                                                              float* __restrict__ y, unsigned N, unsigned K,
                                                                              unsigned x_stride, unsigned T,
                                                                              const float* __restrict__ mat_scale, const float* __restrict__ ninv,
                                                                              const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    extern __shared__ __align__(16) unsigned char mw_smem[];
    typedef __half MwRow[GL_LD];
    MwRow* as = reinterpret_cast<MwRow*>(mw_smem);   // [2][MW_BM]
    MwRow* bs = as + 2u * MW_BM;                        // [2][MW_BN]
    const u16* w = reinterpret_cast<const u16*>(qs);
    const unsigned kb = K / 32u;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.x * MW_BM, wn = (warp & 7u) * (MW_NT * 8u), wi = warp >> 3;
    const unsigned ar = tid >> 4, ac = (tid & 15u) * 2u;   // 32 rows x 16 pairs of f32
    float2 ra, nwv;
    float niv;
    uint4 rb[3];   // MW_BN rows x 4 chunks of 8 BF16 = 1280 chunks: tid + 512 i < 1280
    auto load = [&](unsigned k0) {
        ra = m0 + ar < T ? *reinterpret_cast<const float2*>(x + (u64)(m0 + ar) * x_stride + k0 + ac) : make_float2(0.f, 0.f);
        niv = m0 + ar < T ? ninv[(u64)(m0 + ar) * (K >> 11) + ((k0 + ac) >> 11)] : 0.0f;
        nwv = *reinterpret_cast<const float2*>(nw + (k0 + ac) % nwp);
#pragma unroll
        for (unsigned i = 0; i < 3u; ++i) {
            const unsigned idx = tid + 512u * i, r = idx >> 2, part = idx & 3u;
            if (idx < MW_BN * 4u) rb[i] = r < N ? *reinterpret_cast<const uint4*>(w + (u64)r * K + k0 + part * 8u) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto bf2h = [](unsigned v) -> unsigned {   // two BF16 (lo, hi) to two f16
        return f16x2_rn(make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)));
    };
    auto store = [&](unsigned buf) {
        const float2 v = make_float2(ra.x * niv * nwv.x, ra.y * niv * nwv.y);
        *reinterpret_cast<unsigned*>(&as[buf * MW_BM + ar][ac]) = f16x2_rn(v);
#pragma unroll
        for (unsigned i = 0; i < 3u; ++i) {
            const unsigned idx = tid + 512u * i, r = idx >> 2, part = idx & 3u;
            if (idx < MW_BN * 4u) *reinterpret_cast<uint4*>(&bs[buf * MW_BN + r][part * 8u]) = make_uint4(bf2h(rb[i].x), bf2h(rb[i].y), bf2h(rb[i].z), bf2h(rb[i].w));
        }
    };
    float acc[MW_NT][4];
#pragma unroll
    for (unsigned j = 0; j < MW_NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    load(0u);
    store(0u);
    __syncthreads();
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < kb) load((kt + 1u) * 32u);
        unsigned b[MW_NT][4];
#pragma unroll
        for (unsigned j = 0; j < MW_NT; ++j) ldsm_x4(b[j][0], b[j][1], b[j][2], b[j][3], &bs[buf * MW_BN + wn + j * 8u + (lane & 7u)][(lane >> 3) * 8u]);
#pragma unroll
        for (unsigned s = 0; s < 2u; ++s) {
            unsigned a[4];
            ldsm_x4(a[0], a[1], a[2], a[3], &as[buf * MW_BM + wi * 16u + (lane & 15u)][s * 16u + (lane >> 4) * 8u]);
#pragma unroll
            for (unsigned j = 0; j < MW_NT; ++j) mma_f16(acc[j], a, b[j][2u * s], b[j][2u * s + 1u]);
        }
        if (kt + 1u < kb) store(buf ^ 1u);
        __syncthreads();
    }
#pragma unroll
    for (unsigned j = 0; j < MW_NT; ++j) {
        const unsigned n = wn + j * 8u + 2u * t4;
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            const unsigned r = m0 + wi * 16u + g + 8u * h;
            if (r >= T) continue;
            float* yr = y + (u64)r * N;
            const float v0 = acc[j][2u * h], v1 = acc[j][2u * h + 1u];
            if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
            if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
        }
    }
}

// Q4-21 (opt-in ASTRAL_Q4_BF16_MW=3): astral_gemm_bf16_f16_mw with the BF16 weights in a 3-stage cp.async pipeline: raw BF16 in shared
// memory, each fragment converted to f16 after ldmatrix (the same f16 values as converting before the store: the same bits). The
// activations stay staged through registers, loaded two steps ahead. Dynamic shared memory BF16_MW3_SMEM. grid = ceil(T / 32).
#define MW3_ST 3u
extern "C" __global__ void __launch_bounds__(256, 1) astral_gemm_bf16_f16_mw3(const u8* __restrict__ qs, const float* __restrict__ x,
                                                                             float* __restrict__ y, unsigned N, unsigned K,
                                                                             unsigned x_stride, unsigned T,
                                                                             const float* __restrict__ mat_scale, const float* __restrict__ ninv,
                                                                             const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    extern __shared__ __align__(16) unsigned char mw_smem[];
    typedef __half MwRow[GL_LD];
    typedef u16 MwRaw[GL_LD];
    MwRow* as = reinterpret_cast<MwRow*>(mw_smem);           // [2][MW_BM] f16
    MwRaw* bs = reinterpret_cast<MwRaw*>(as + 2u * MW_BM);   // [MW3_ST][MW_BN] raw BF16
    const u16* w = reinterpret_cast<const u16*>(qs);
    const unsigned kb = K / 32u;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.x * MW_BM, wn = warp * (MW_NT * 8u);
    const unsigned ar = tid >> 3, ac = (tid & 7u) * 4u;
    // Rows past N are never copied: zero them once (their outputs are not stored either).
    for (unsigned idx = tid; idx < MW3_ST * (MW_BN - min(N, MW_BN)) * 4u; idx += 256u) {
        const unsigned per = (MW_BN - N) * 4u, st = idx / per, rem = idx % per;
        *reinterpret_cast<uint4*>(&bs[st * MW_BN + N + (rem >> 2)][(rem & 3u) * 8u]) = make_uint4(0u, 0u, 0u, 0u);
    }
    auto load_b = [&](unsigned kt) {
        if (kt < kb) {
            const unsigned st = kt % MW3_ST, k0 = kt * 32u;
#pragma unroll
            for (unsigned i = 0; i < MW_NT; ++i) {
                const unsigned idx = tid + 256u * i, r = idx >> 2, part = idx & 3u;
                if (r < N) cp_async16(&bs[st * MW_BN + r][part * 8u], w + (u64)r * K + k0 + part * 8u);
            }
        }
        cp_async_commit();
    };
    float4 ra, nwv;
    float niv;
    auto load_a = [&](unsigned k0) {
        ra = m0 + ar < T ? *reinterpret_cast<const float4*>(x + (u64)(m0 + ar) * x_stride + k0 + ac) : make_float4(0.f, 0.f, 0.f, 0.f);
        niv = m0 + ar < T ? ninv[(u64)(m0 + ar) * (K >> 11) + ((k0 + ac) >> 11)] : 0.0f;
        nwv = *reinterpret_cast<const float4*>(nw + (k0 + ac) % nwp);
    };
    auto store_a = [&](unsigned buf) {
        const float4 v = make_float4(ra.x * niv * nwv.x, ra.y * niv * nwv.y, ra.z * niv * nwv.z, ra.w * niv * nwv.w);
        *reinterpret_cast<uint2*>(&as[buf * MW_BM + ar][ac]) = make_uint2(f16x2_rn(make_float2(v.x, v.y)), f16x2_rn(make_float2(v.z, v.w)));
    };
    auto bf2h = [](unsigned v) -> unsigned {   // two BF16 (lo, hi) to two f16
        return f16x2_rn(make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)));
    };
    float acc[2][MW_NT][4];
#pragma unroll
    for (unsigned i = 0; i < 2u; ++i)
#pragma unroll
        for (unsigned j = 0; j < MW_NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
#pragma unroll
    for (unsigned s = 0; s + 1u < MW3_ST; ++s) load_b(s);
    load_a(0u);
    store_a(0u);
    if (kb > 1u) load_a(32u);
    for (unsigned kt = 0; kt < kb; ++kt) {
        cp_async_wait<MW3_ST - 2>();   // this thread's copies of step kt landed; the barrier publishes everyone's (and as[kt & 1])
        __syncthreads();
        load_b(kt + MW3_ST - 1u);       // into the stage read at step kt - 1, which every thread has finished
        const unsigned buf = kt & 1u, st = kt % MW3_ST;
        unsigned b[MW_NT][4];   // n8 tile j: k 0-7, 8-15 (the first k16 step), 16-23, 24-31 (the second)
#pragma unroll
        for (unsigned j = 0; j < MW_NT; ++j) {
            ldsm_x4(b[j][0], b[j][1], b[j][2], b[j][3], &bs[st * MW_BN + wn + j * 8u + (lane & 7u)][(lane >> 3) * 8u]);
#pragma unroll
            for (unsigned q = 0; q < 4u; ++q) b[j][q] = bf2h(b[j][q]);
        }
#pragma unroll
        for (unsigned s = 0; s < 2u; ++s) {
            unsigned a[2][4];
#pragma unroll
            for (unsigned i = 0; i < 2u; ++i) ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &as[buf * MW_BM + i * 16u + (lane & 15u)][s * 16u + (lane >> 4) * 8u]);
#pragma unroll
            for (unsigned i = 0; i < 2u; ++i)
#pragma unroll
                for (unsigned j = 0; j < MW_NT; ++j) mma_f16(acc[i][j], a[i], b[j][2u * s], b[j][2u * s + 1u]);
        }
        if (kt + 1u < kb) {
            store_a(buf ^ 1u);   // as[buf ^ 1] was read at step kt - 1
            if (kt + 2u < kb) load_a((kt + 2u) * 32u);
        }
    }
    cp_async_wait<0>();
#pragma unroll
    for (unsigned i = 0; i < 2u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < MW_NT; ++j) {
            const unsigned n = wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                const float v0 = acc[i][j][2u * h], v1 = acc[i][j][2u * h + 1u];
                if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
                if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
            }
        }
    }
}

// Q4-21 (opt-in ASTRAL_Q4_HC_FUSE=1, P1, with ASTRAL_Q4_HC_MMA): the gated-residual mix's dot products d = up a and its combine in one
// kernel. A block makes 128 rows (tokens) x 32 hidden units x the S = 4 streams: its B tile row c is weight row (c / 32) H + h0 +
// c % 32, and warp w's n8 tile j covers stream j, units h0 + 8 (w % 4) .. + 7, so a thread holds every stream's dot product of its
// two units and rows: in[t][h] = (sum over k of sigm(d_k) n[t][k][h]) / S, k in order. Weights (BF16) and activations go to f16 when
// staged (f16 mma, f32 sums), as astral_gemm_q8_0_f16_l. K % 32 == 0, H % 32 == 0, 4 streams. grid = (H / 32, ceil(T / 128)).
// NRM (Q4-21 ASTRAL_Q4_HC_LAZY, H == 2048): n holds the un-normalised streams and each value is taken as (n ninv[t][k]) nw[(k H + h) % nwp].
// Q (Q4-21 ASTRAL_Q4_MIX_Q): also each output row's per-32 int8 quantisation into xq / xd (and the f16 copy into xh when non-null), as
// astral_quantize_x_q8 makes it from the stored values (a block's 32 units are one group): the same bits, without reading out again.
template <bool NRM, bool Q = false, unsigned BM = GL_BM, typename XT = float>
__device__ __forceinline__ void hc_mix_mma_t(const u16* __restrict__ up, const float* __restrict__ a, const XT* __restrict__ n,
                                             float* __restrict__ out, unsigned H, unsigned K, unsigned T, const float* __restrict__ ninv,
                                             const float* __restrict__ nw, unsigned nwp, signed char* __restrict__ xq = nullptr,
                                             float* __restrict__ xd = nullptr, __half* __restrict__ xh = nullptr) {
    __shared__ __align__(16) __half as[2][BM][GL_LD];
    __shared__ __align__(16) __half bs[2][GL_BN][GL_LD];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * BM, h0 = blockIdx.x * 32u;
    const unsigned wm = (warp >> 2) * (BM / 2u), wq = warp & 3u;
    float4 ra[BM / 32u];
    uint4 rb[2];
    auto load = [&](unsigned k0) {
#pragma unroll
        for (unsigned i = 0; i < BM / 32u; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 3, c = (idx & 7u) * 4u;
            ra[i] = m0 + r < T ? *reinterpret_cast<const float4*>(a + (u64)(m0 + r) * K + k0 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (unsigned i = 0; i < 2u; ++i) {   // 128 rows x 4 chunks of 8 BF16
            const unsigned idx = tid + 256u * i, c = idx >> 2, part = idx & 3u;
            const unsigned row = (c >> 5) * H + h0 + (c & 31u);
            rb[i] = *reinterpret_cast<const uint4*>(up + (u64)row * K + k0 + part * 8u);
        }
    };
    auto bf2h = [](unsigned v) -> unsigned {   // two BF16 (lo, hi) to two f16
        return f16x2_rn(make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)));
    };
    auto store = [&](unsigned buf) {
#pragma unroll
        for (unsigned i = 0; i < BM / 32u; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 3, c = (idx & 7u) * 4u;
            *reinterpret_cast<uint2*>(&as[buf][r][c]) = make_uint2(f16x2_rn(make_float2(ra[i].x, ra[i].y)), f16x2_rn(make_float2(ra[i].z, ra[i].w)));
        }
#pragma unroll
        for (unsigned i = 0; i < 2u; ++i) {
            const unsigned idx = tid + 256u * i, c = idx >> 2, part = idx & 3u;
            *reinterpret_cast<uint4*>(&bs[buf][c][part * 8u]) = make_uint4(bf2h(rb[i].x), bf2h(rb[i].y), bf2h(rb[i].z), bf2h(rb[i].w));
        }
    };
    float acc[BM / 32u][4][4];
#pragma unroll
    for (unsigned i = 0; i < BM / 32u; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    const unsigned kb = K / 32u;
    load(0u);
    store(0u);
    __syncthreads();
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < kb) load((kt + 1u) * 32u);
#pragma unroll
        for (unsigned kk = 0; kk < 32u; kk += 16u) {
            unsigned af[BM / 32u][4], b[4][2];
#pragma unroll
            for (unsigned i = 0; i < BM / 32u; ++i) ldsm_x4(af[i][0], af[i][1], af[i][2], af[i][3], &as[buf][wm + i * 16u + (lane & 15u)][kk + (lane >> 4) * 8u]);
#pragma unroll
            for (unsigned jj = 0; jj < 2u; ++jj)
                ldsm_x4(b[2u * jj][0], b[2u * jj][1], b[2u * jj + 1u][0], b[2u * jj + 1u][1],
                        &bs[buf][(2u * jj + (lane >> 4)) * 32u + wq * 8u + (lane & 7u)][kk + ((lane >> 3) & 1u) * 8u]);
#pragma unroll
            for (unsigned i = 0; i < BM / 32u; ++i)
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) mma_f16(acc[i][j], af[i], b[j][0], b[j][1]);
        }
        if (kt + 1u < kb) store(buf ^ 1u);
        __syncthreads();
    }
    // acc[i][j][2 h + e]: row m0 + wm + 16 i + g + 8 h, stream j, unit h0 + 8 wq + 2 t4 + e.
    if constexpr (Q) {
        // The loop ended on a barrier: as is free. am[wq][row of the block]: |max| of the row over warp wq's 8 units.
        float* am = reinterpret_cast<float*>(&as[0][0][0]);
        float vq[BM / 32u][2][2];
#pragma unroll
        for (unsigned i = 0; i < BM / 32u; ++i)
#pragma unroll
            for (unsigned h = 0; h < 2u; ++h) {
                const unsigned rl = wm + i * 16u + g + 8u * h, r = m0 + rl;
                const unsigned u = h0 + wq * 8u + 2u * t4;
                float s0 = 0.0f, s1 = 0.0f;
                if (r < T) {
                    const XT* nr = n + (u64)r * 4u * H + u;
#pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) {
                        float2 nv = ldx2(nr + (u64)j * H);
                        if constexpr (NRM) {
                            const float iv = ninv[(u64)r * 4u + j];
                            const float2 wv = *reinterpret_cast<const float2*>(nw + (j * H + u) % nwp);
                            nv = make_float2(nv.x * iv * wv.x, nv.y * iv * wv.y);
                        }
                        s0 = fmaf(1.0f / (1.0f + expf(-acc[i][j][2u * h])), nv.x, s0);
                        s1 = fmaf(1.0f / (1.0f + expf(-acc[i][j][2u * h + 1u])), nv.y, s1);
                    }
                    *reinterpret_cast<float2*>(out + (u64)r * H + u) = make_float2(s0 * 0.25f, s1 * 0.25f);
                }
                vq[i][h][0] = s0 * 0.25f;
                vq[i][h][1] = s1 * 0.25f;
                float m = fmaxf(fabsf(vq[i][h][0]), fabsf(vq[i][h][1]));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                if (t4 == 0u) am[wq * BM + rl] = m;
            }
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < BM / 32u; ++i)
#pragma unroll
            for (unsigned h = 0; h < 2u; ++h) {
                const unsigned rl = wm + i * 16u + g + 8u * h, r = m0 + rl;
                if (r >= T) continue;
                const unsigned u = h0 + wq * 8u + 2u * t4;
                const float m = fmaxf(fmaxf(am[rl], am[BM + rl]), fmaxf(am[2u * BM + rl], am[3u * BM + rl]));
                const float d = m * (1.0f / 127.0f);
                const float v0 = vq[i][h][0], v1 = vq[i][h][1];
                const int q0 = m == 0.0f ? 0 : __float2int_rn(v0 / d), q1 = m == 0.0f ? 0 : __float2int_rn(v1 / d);
                *reinterpret_cast<char2*>(xq + (u64)r * H + u) = make_char2((signed char)q0, (signed char)q1);
                if (xh) *reinterpret_cast<__half2*>(xh + (u64)r * H + u) = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
                if (wq == 0u && t4 == 0u) xd[(u64)r * (H >> 5) + blockIdx.x] = d;
            }
        return;
    }
#pragma unroll
    for (unsigned i = 0; i < BM / 32u; ++i)
#pragma unroll
        for (unsigned h = 0; h < 2u; ++h) {
            const unsigned r = m0 + wm + i * 16u + g + 8u * h;
            if (r >= T) continue;
            const unsigned u = h0 + wq * 8u + 2u * t4;
            const XT* nr = n + (u64)r * 4u * H + u;
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                float2 nv = ldx2(nr + (u64)j * H);
                if constexpr (NRM) {
                    const float iv = ninv[(u64)r * 4u + j];
                    const float2 wv = *reinterpret_cast<const float2*>(nw + (j * H + u) % nwp);
                    nv = make_float2(nv.x * iv * wv.x, nv.y * iv * wv.y);
                }
                s0 = fmaf(1.0f / (1.0f + expf(-acc[i][j][2u * h])), nv.x, s0);
                s1 = fmaf(1.0f / (1.0f + expf(-acc[i][j][2u * h + 1u])), nv.y, s1);
            }
            *reinterpret_cast<float2*>(out + (u64)r * H + u) = make_float2(s0 * 0.25f, s1 * 0.25f);
        }
}

extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_mix_mma(const u16* __restrict__ up, const float* __restrict__ a,
                                                                       const float* __restrict__ n, float* __restrict__ out,
                                                                       unsigned H, unsigned K, unsigned T) { PDL_WAIT();
    hc_mix_mma_t<false>(up, a, n, out, H, K, T, nullptr, nullptr, 0u);
}

// Q4-21 (opt-in ASTRAL_Q4_HC_MIX2=1): the same kernel held to 128 registers, two blocks per SM (ncu1: 157 registers, one block per
// SM, long scoreboard 7.85 per issue). The same code: the same bits.
extern "C" __global__ void __launch_bounds__(256, 2) astral_q4_hc_mix_mma2(const u16* __restrict__ up, const float* __restrict__ a,
                                                                          const float* __restrict__ n, float* __restrict__ out,
                                                                          unsigned H, unsigned K, unsigned T) { PDL_WAIT();
    hc_mix_mma_t<false>(up, a, n, out, H, K, T, nullptr, nullptr, 0u);
}

// Q4-21 (opt-in ASTRAL_Q4_HC_LAZY=1): _mma / _mma2 on un-normalised streams x (normalised as they are read; the same bits).
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_mix_mma_n(const u16* __restrict__ up, const float* __restrict__ a,
                                                                         const float* __restrict__ x, float* __restrict__ out,
                                                                         unsigned H, unsigned K, unsigned T, const float* __restrict__ ninv,
                                                                         const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    hc_mix_mma_t<true>(up, a, x, out, H, K, T, ninv, nw, nwp);
}
extern "C" __global__ void __launch_bounds__(256, 2) astral_q4_hc_mix_mma2n(const u16* __restrict__ up, const float* __restrict__ a,
                                                                            const float* __restrict__ x, float* __restrict__ out,
                                                                            unsigned H, unsigned K, unsigned T, const float* __restrict__ ninv,
                                                                            const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    hc_mix_mma_t<true>(up, a, x, out, H, K, T, ninv, nw, nwp);
}

// Q4-21 (opt-in ASTRAL_Q4_MIX_Q=1): _mma / _mma2 / _mma_n / _mma2n that also quantise each output row per 32 (hc_mix_mma_t's Q).
#define HC_MIX_Q_ENTRY(NAME, LB, NRM)                                                                                            \
    extern "C" __global__ void LB NAME(const u16* __restrict__ up, const float* __restrict__ a, const float* __restrict__ n,      \
                                       float* __restrict__ out, unsigned H, unsigned K, unsigned T, const float* __restrict__ ninv,\
                                       const float* __restrict__ nw, unsigned nwp, signed char* __restrict__ xq,                  \
                                       float* __restrict__ xd, __half* __restrict__ xh) { PDL_WAIT();                             \
        hc_mix_mma_t<NRM, true>(up, a, n, out, H, K, T, ninv, nw, nwp, xq, xd, xh);                                             \
    }
#define HC_MIX_LB1 __launch_bounds__(256)
#define HC_MIX_LB2 __launch_bounds__(256, 2)
HC_MIX_Q_ENTRY(astral_q4_hc_mix_mma_q, HC_MIX_LB1, false)
HC_MIX_Q_ENTRY(astral_q4_hc_mix_mma2q, HC_MIX_LB2, false)
HC_MIX_Q_ENTRY(astral_q4_hc_mix_mma_nq, HC_MIX_LB1, true)
HC_MIX_Q_ENTRY(astral_q4_hc_mix_mma2nq, HC_MIX_LB2, true)

// Q4-21 (opt-in ASTRAL_Q4_HC_MIX64=1, with MIX_Q): _mma2q / _mma2nq with 64-row blocks (ncu10: _mma2nq at 58% DRAM, 20.6 cycles per
// issue, the streams read only after the GEMM): twice the blocks, half the accumulators, three blocks per SM. The same bits.
#define HC_MIX_Q64_ENTRY(NAME, NRM)                                                                                               \
    extern "C" __global__ void __launch_bounds__(256, 3) NAME(const u16* __restrict__ up, const float* __restrict__ a,            \
                                                              const float* __restrict__ n, float* __restrict__ out, unsigned H,   \
                                                              unsigned K, unsigned T, const float* __restrict__ ninv,             \
                                                              const float* __restrict__ nw, unsigned nwp, signed char* __restrict__ xq, \
                                                              float* __restrict__ xd, __half* __restrict__ xh) { PDL_WAIT();      \
        hc_mix_mma_t<NRM, true, 64u>(up, a, n, out, H, K, T, ninv, nw, nwp, xq, xd, xh);                                         \
    }
HC_MIX_Q64_ENTRY(astral_q4_hc_mix_mma64q, false)
HC_MIX_Q64_ENTRY(astral_q4_hc_mix_mma64nq, true)

// L4 (opt-in ASTRAL_Q4_PF_BF16S=1): the lazy (NRM) mixes and the dz GEMMs on BF16 residual streams x, each value widened exactly as it
// is read; everything else as in their f32 forms.
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_mix_mma_nb(const u16* __restrict__ up, const float* __restrict__ a,
                                                                          const u16* __restrict__ x, float* __restrict__ out,
                                                                          unsigned H, unsigned K, unsigned T, const float* __restrict__ ninv,
                                                                          const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    hc_mix_mma_t<true, false, GL_BM, u16>(up, a, x, out, H, K, T, ninv, nw, nwp);
}
extern "C" __global__ void __launch_bounds__(256, 2) astral_q4_hc_mix_mma2nb(const u16* __restrict__ up, const float* __restrict__ a,
                                                                             const u16* __restrict__ x, float* __restrict__ out,
                                                                             unsigned H, unsigned K, unsigned T, const float* __restrict__ ninv,
                                                                             const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    hc_mix_mma_t<true, false, GL_BM, u16>(up, a, x, out, H, K, T, ninv, nw, nwp);
}
#define HC_MIX_QB_ENTRY(NAME, LB, BM)                                                                                            \
    extern "C" __global__ void LB NAME(const u16* __restrict__ up, const float* __restrict__ a, const u16* __restrict__ x,        \
                                       float* __restrict__ out, unsigned H, unsigned K, unsigned T, const float* __restrict__ ninv,\
                                       const float* __restrict__ nw, unsigned nwp, signed char* __restrict__ xq,                  \
                                       float* __restrict__ xd, __half* __restrict__ xh) { PDL_WAIT();                             \
        hc_mix_mma_t<true, true, BM, u16>(up, a, x, out, H, K, T, ninv, nw, nwp, xq, xd, xh);                                    \
    }
HC_MIX_QB_ENTRY(astral_q4_hc_mix_mma_nqb, HC_MIX_LB1, GL_BM)
HC_MIX_QB_ENTRY(astral_q4_hc_mix_mma2nqb, HC_MIX_LB2, GL_BM)
HC_MIX_QB_ENTRY(astral_q4_hc_mix_mma64nqb, __launch_bounds__(256, 3), 64u)
// L4 (opt-in ASTRAL_Q4_PF_F16S=1): the same on f16 residual streams.
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_mix_mma_nh(const u16* __restrict__ up, const float* __restrict__ a,
                                                                          const __half* __restrict__ x, float* __restrict__ out,
                                                                          unsigned H, unsigned K, unsigned T, const float* __restrict__ ninv,
                                                                          const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    hc_mix_mma_t<true, false, GL_BM, __half>(up, a, x, out, H, K, T, ninv, nw, nwp);
}
extern "C" __global__ void __launch_bounds__(256, 2) astral_q4_hc_mix_mma2nh(const u16* __restrict__ up, const float* __restrict__ a,
                                                                             const __half* __restrict__ x, float* __restrict__ out,
                                                                             unsigned H, unsigned K, unsigned T, const float* __restrict__ ninv,
                                                                             const float* __restrict__ nw, unsigned nwp) { PDL_WAIT();
    hc_mix_mma_t<true, false, GL_BM, __half>(up, a, x, out, H, K, T, ninv, nw, nwp);
}
#define HC_MIX_QH_ENTRY(NAME, LB, BM)                                                                                            \
    extern "C" __global__ void LB NAME(const u16* __restrict__ up, const float* __restrict__ a, const __half* __restrict__ x,        \
                                       float* __restrict__ out, unsigned H, unsigned K, unsigned T, const float* __restrict__ ninv,\
                                       const float* __restrict__ nw, unsigned nwp, signed char* __restrict__ xq,                  \
                                       float* __restrict__ xd, __half* __restrict__ xh) { PDL_WAIT();                             \
        hc_mix_mma_t<true, true, BM, __half>(up, a, x, out, H, K, T, ninv, nw, nwp, xq, xd, xh);                                    \
    }
HC_MIX_QH_ENTRY(astral_q4_hc_mix_mma_nqh, HC_MIX_LB1, GL_BM)
HC_MIX_QH_ENTRY(astral_q4_hc_mix_mma2nqh, HC_MIX_LB2, GL_BM)
HC_MIX_QH_ENTRY(astral_q4_hc_mix_mma64nqh, __launch_bounds__(256, 3), 64u)
