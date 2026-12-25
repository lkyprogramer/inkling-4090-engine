// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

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
// L4 (ASTRAL_Q4_PF_F16S): residual-stream values from f32 or f16 (__half) storage, widened exactly
// (element 0 in the low half).
__device__ __forceinline__ float4 ldx4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float2 ldx2(const float* p) { return *reinterpret_cast<const float2*>(p); }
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

template <int WT>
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
        for (unsigned i = lane; i < (K >> 2); i += 32u) {
            const uint2 a = __ldg(w + i);
            const float4 b = __ldg(xv + i);
            acc = fmaf(bf16f(a.x & 0xffffu), b.x, acc); acc = fmaf(bf16f(a.x >> 16), b.y, acc);
            acc = fmaf(bf16f(a.y & 0xffffu), b.z, acc); acc = fmaf(bf16f(a.y >> 16), b.w, acc);
        }
    } else if constexpr (WT == 2) {  // Q8_0, K % 32 == 0: each lane takes 8 values (a quarter block)
        const u8* wq = qs + e * mat_qs + (u64)n * K;
        const u16* wd = reinterpret_cast<const u16*>(aux + e * mat_aux) + (u64)n * (K >> 5);
        for (unsigned i = lane; i < (K >> 3); i += 32u) {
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
