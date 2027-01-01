// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

// Q4-17Q H2a: routed experts as raw GGUF IQ blocks (256 elements a block; aux unused; F = 4 IQ1_M, 5 IQ2_XXS,
// 6 IQ2_XS, 7 IQ2_S, 8 IQ3_XXS, 9 IQ3_S, 10 IQ4_XS, 11 Q4_K, GemvType's order). One warp per output row as gemv<WT>; a lane takes the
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
template <> struct IqBlock<10> { static constexpr unsigned B = 136; };
template <> struct IqBlock<11> { static constexpr unsigned B = 144; };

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

// IQ4_XS (136 bytes: f16 d, u16 high scale bits, 4 bytes of low scale nibbles, 128 value bytes; a row's blocks are 8-byte aligned).
// Its 16 values (ggml's kvalues_iq4nl: -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113) for nibble h (0 low, 1 high) of
// the 4 bytes of w, as 4 signed bytes: the low 3 bits pick a byte of the negative and of the positive half, bit 3 the half.
__device__ __forceinline__ unsigned iq4nl4(unsigned w, unsigned h) {
    const unsigned a = (w >> (4u * h)) & 0x0f0f0f0fu;
    const unsigned hi = ((a >> 3) & 0x01010101u) * 0xffu;
    unsigned s = a & 0x07070707u;
    s = (s | (s >> 4)) & 0x00ff00ffu;
    s = (s | (s >> 8)) & 0xffffu;
    return (__byte_perm(0xbfad9881u, 0xf6eaddcfu, s) & ~hi) | (__byte_perm(0x26190d01u, 0x71594535u, s) & hi);
}
// The scale of 32-group g from the u16 of high bits and the byte of low nibbles: d (s - 32), s of 6 bits.
__device__ __forceinline__ float iq4_xs_scale(unsigned d, unsigned sh, unsigned sl, unsigned g) {
    const unsigned s = ((sl >> (4u * (g & 1u))) & 0xfu) | (((sh >> (2u * g)) & 3u) << 4);
    return iq_f16(d) * (float)((int)s - 32);
}
__device__ __forceinline__ unsigned iq4_xs_word(const u8* b, unsigned g, unsigned i) { return __ldg(reinterpret_cast<const unsigned*>(b + 8u + 16u * g) + i); }

// Q4_K (144 bytes, 16-byte aligned: f16 d, f16 dmin, 12 bytes of 6-bit scales s and offsets m of the 8 32-groups, 128 bytes of 4-bit
// values q): a weight is d s q - dmin m. Of 64 values the first 32 are in the low nibbles, the others in the high ones.
struct Q4kScale { float sc, off; };   // d s, -(dmin m)
__device__ __forceinline__ Q4kScale q4k_scale(unsigned dd, unsigned s0, unsigned s1, unsigned s2, unsigned g) {
    const unsigned r = 8u * (g & 3u);
    const unsigned s = g < 4u ? (s0 >> r) & 63u : ((s2 >> r) & 0xfu) | (((s0 >> (r + 6u)) & 3u) << 4);
    const unsigned m = g < 4u ? (s1 >> r) & 63u : ((s2 >> (r + 4u)) & 0xfu) | (((s1 >> (r + 6u)) & 3u) << 4);
    return {iq_f16(dd & 0xffffu) * (float)s, -(iq_f16(dd >> 16) * (float)m)};
}
// The 4 values of word i (0..7) of 32-group g, the block's words from w.
__device__ __forceinline__ unsigned q4k_vals(unsigned word, unsigned g) { return (word >> (4u * (g & 1u))) & 0x0f0f0f0fu; }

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
    } else if constexpr (F == 10) {  // IQ4_XS: elements 0-15 of a 32-group in the low nibbles, 16-31 in the high ones
#pragma unroll
        for (unsigned q = 0; q < 4; ++q) {
            const unsigned v = iq4nl4(iq4_xs_word(b, g, q), h) ^ 0x80808080u;
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) w[4u * q + j] = iq_u8f((v >> (8u * j)) & 0xffu) - 128.0f;
        }
        return iq4_xs_scale(iq_u16(b, 0), iq_u16(b, 2), __ldg(b + 4u + (g >> 1)), g);
    } else if constexpr (F == 11) {  // Q4_K: the weights themselves (the offset included), scale 1
        const uint4 hd = __ldg(reinterpret_cast<const uint4*>(b)), qw = __ldg(reinterpret_cast<const uint4*>(b + 16u + 32u * (g >> 1) + 16u * h));
        const Q4kScale sc = q4k_scale(hd.x, hd.y, hd.z, hd.w, g);
        const unsigned v[4] = {q4k_vals(qw.x, g), q4k_vals(qw.y, g), q4k_vals(qw.z, g), q4k_vals(qw.w, g)};
#pragma unroll
        for (unsigned j = 0; j < 16; ++j) w[j] = fmaf(sc.sc, iq_u8f((v[j >> 2] >> (8u * (j & 3u))) & 0xffu), sc.off);
        return 1.0f;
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
GEMV_IQ_ENTRY(astral_gemv_iq4_xs, 10)
GEMV_IQ_ENTRY(astral_gemv_q4_k, 11)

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
GEMV_IQ_GROUP_ENTRIES(iq4_xs, 10)
GEMV_IQ_GROUP_ENTRIES(q4_k, 11)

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
GEMV_IQ_MRX_ENTRIES(iq4_xs, 10)
GEMV_IQ_MRX_ENTRIES(q4_k, 11)

// L1 (v3.0.425, B class, ASTRAL_Q4_IQ_DQ=1): the routed-expert IQ3_XXS / IQ3_S GEMV of a verify or decode (1 to 64 slots) with
// int8 activations, astral_quantize_x_q8's per-32 values and scales (as the prefill int8 kernels): each unit's 16 weights decode
// to 4 words of signed int8 grid values (iq_unit_q: iq_unit's values and scale), 4 dp4a per slot, and (weight scale x
// activation scale) x the integer sum goes into the f32 sum in iq_grouped_mrx's order (its grouping, 2 rows a warp, slots in
// passes of 2). The x row of slot s is s / xdiv (xdiv = top-k: the token's quantised input, no rep_rows copies). Lossy against
// astral_gemv_<iq> by the activations' int8 rounding (tools/q4/l1_iq_dp4a_bench.cu, IQ3_S at the Qwen4 shapes: rms relative
// error 0.54%; 40 layers 0.69 -> 0.63, 1.27 -> 1.06, 1.95 -> 1.61, 3.34 -> 2.69 ms at 1, 2, 4, 8 tokens).
template <int F>
__device__ __forceinline__ float iq_unit_q(const u8* b, unsigned g, unsigned h, int* wq) {
    static_assert(F == 8 || F == 9, "iq_unit_q: IQ3_XXS and IQ3_S (IQ4_XS below)");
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
template <>
__device__ __forceinline__ float iq_unit_q<10>(const u8* b, unsigned g, unsigned h, int* wq) {
#pragma unroll
    for (unsigned q = 0; q < 4u; ++q) wq[q] = (int)iq4nl4(iq4_xs_word(b, g, q), h);
    return iq4_xs_scale(iq_u16(b, 0), iq_u16(b, 2), __ldg(b + 4u + (g >> 1)), g);
}
template <int F, int R, int P>
__device__ __forceinline__ void iq_grouped_dq(const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd,
                                              float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, unsigned xdiv,
                                              const int* __restrict__ ids, const float* __restrict__ mat_scale, unsigned n_mats,
                                              unsigned slots, const float* __restrict__ xsum = nullptr) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R;
    if (n0 >= N) return;
    const unsigned s = blockIdx.y, top = n_mats - 1u;
    const unsigned e = min((unsigned)ids[s], top);
    const bool in_a = lane < slots && min((unsigned)ids[lane], top) == e;
    const bool in_b = lane + 32u < slots && min((unsigned)ids[lane + 32u], top) == e;
    u64 m = (u64)__ballot_sync(0xffffffffu, in_a) | ((u64)__ballot_sync(0xffffffffu, in_b) << 32);
    if ((unsigned)(__ffsll((long long)m) - 1) != s) return;
    const unsigned bpr = K >> 8, kb = K >> 5, ks = K >> 4;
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
        for (unsigned u0 = 0; u0 < 16u * bpr; u0 += 32u) {
            const unsigned u = u0 + lane;
            const bool valid = u < 16u * bpr;
            int4 xv[P];
            float dx[P];
            float xs[P];   // Q4_K: the unit's activations summed, once for all rows
#pragma unroll
            for (int i = 0; i < P; ++i) {
                const bool active = valid && (unsigned)i < rc;
                xv[i] = active ? __ldg(reinterpret_cast<const int4*>(xq + (u64)xr[i] * K + (u64)u * 16u)) : make_int4(0, 0, 0, 0);
                dx[i] = active ? __ldg(xd + (u64)xr[i] * kb + (u >> 1)) : 0.0f;
                if constexpr (F == 11) {
                    if (active) {
                        if (xsum) {
                            xs[i] = __ldg(xsum + (u64)xr[i] * ks + u);
                        } else {
                            const int s1 = __dp4a(0x01010101, xv[i].y, __dp4a(0x01010101, xv[i].x, 0));
                            xs[i] = dx[i] * (float)__dp4a(0x01010101, xv[i].w, __dp4a(0x01010101, xv[i].z, s1));
                        }
                    } else {
                        xs[i] = 0.0f;
                    }
                }
            }
            (void)xs;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if ((unsigned)r < nr) {
                    int wq[4];
                    float scale = 0.0f, off = 0.0f;
                    const u8* blk = row + r * rb + (u >> 4) * IqBlock<F>::B;
                    if constexpr (F == 11) {
                        uint4 hd = make_uint4(0u, 0u, 0u, 0u);
                        if (valid && (lane & 15u) == 0u) hd = __ldg(reinterpret_cast<const uint4*>(blk));
                        const unsigned src = lane & 16u;
                        const unsigned hd0 = __shfl_sync(0xffffffffu, hd.x, src);
                        const unsigned hd1 = __shfl_sync(0xffffffffu, hd.y, src);
                        const unsigned hd2 = __shfl_sync(0xffffffffu, hd.z, src);
                        const unsigned hd3 = __shfl_sync(0xffffffffu, hd.w, src);
                        const unsigned g = (u >> 1) & 7u;
                        Q4kScale q = {0.0f, 0.0f};
                        if (valid && (lane & 1u) == 0u) q = q4k_scale(hd0, hd1, hd2, hd3, g);
                        scale = __shfl_sync(0xffffffffu, q.sc, lane & ~1u);
                        off = __shfl_sync(0xffffffffu, q.off, lane & ~1u);
                        if (valid) {
                            const uint4 qw = __ldg(reinterpret_cast<const uint4*>(blk + 16u + 32u * (g >> 1) + 16u * (u & 1u)));
                            wq[0] = (int)q4k_vals(qw.x, g); wq[1] = (int)q4k_vals(qw.y, g);
                            wq[2] = (int)q4k_vals(qw.z, g); wq[3] = (int)q4k_vals(qw.w, g);
                        }
                    } else if (valid) {
                        scale = iq_unit_q<F>(blk, (u >> 1) & 7u, u & 1u, wq);
                    }
                    (void)off;
                    if (valid) {
#pragma unroll
                        for (int i = 0; i < P; ++i) {
                            if ((unsigned)i < rc) {
                                int sm = __dp4a(wq[0], xv[i].x, 0);
                                sm = __dp4a(wq[1], xv[i].y, sm);
                                sm = __dp4a(wq[2], xv[i].z, sm);
                                sm = __dp4a(wq[3], xv[i].w, sm);
                                acc[r][i] = fmaf(scale * dx[i], (float)sm, acc[r][i]);
                                if constexpr (F == 11) acc[r][i] = fmaf(off, xs[i], acc[r][i]);
                            }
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
GEMV_IQ_DQ_ENTRY(iq4_xs, 10)
extern "C" __global__ void __launch_bounds__(256, 4) astral_gemv_q4_k_dq(
    const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y,
    unsigned N, unsigned K, u64 mat_qs, unsigned xdiv, const int* __restrict__ ids, const float* __restrict__ mat_scale,
    unsigned n_mats, unsigned slots, const float* __restrict__ xs) { PDL_WAIT();
    iq_grouped_dq<11, 2, 2>(qs, xq, xd, y, N, K, mat_qs, xdiv, ids, mat_scale, n_mats, slots, xs);
}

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

// grid (N / (8 (32 / L) R), slots), 256 threads; N % (8 (32 / L) R) == 0, K % 512 == 0, slots <= 64.
template <int L, int R, int P>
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
    const u64 rb = (u64)bpr * IqBlock<9>::B;
    const u8* row = qs + e * mat_qs + (u64)n0 * rb;
    unsigned ob[T], oq[T], oqh[T], os[T], osc[T], scsh[T], qsh[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const unsigned v = j + (unsigned)(L * t), g = (v >> 1) & 7u, h = v & 1u, base = (v >> 4) * IqBlock<9>::B;
        ob[t] = base; oq[t] = base + 2u + 8u * g + 4u * h;
        oqh[t] = base + 66u + g; os[t] = base + 74u + 4u * g + 2u * h; osc[t] = base + 106u + (g >> 1); scsh[t] = (g & 1u) * 4u; qsh[t] = 4u * h;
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
            const u8* pk = row + (u64)k * (2u * IqBlock<9>::B);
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
                    const float scale = iq3s_unit_h(pk + r * rb, ob[t], oq[t], oqh[t], os[t], osc[t], scsh[t], qsh[t], wq);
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
#define GEMV_IQ3_DQ3_ENTRY(T, V, L, R, P)                                                                            \
    extern "C" __global__ void __launch_bounds__(256, 4) astral_gemv_##T##_dq3##V(                                   \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, \
        unsigned N, unsigned K, u64 mat_qs, unsigned xdiv, const int* __restrict__ ids, const float* __restrict__ mat_scale, \
        unsigned n_mats, unsigned slots) { PDL_WAIT();                                                             \
        iq3_grouped_dq3<L, R, P>(qs, xq, xd, y, N, K, mat_qs, xdiv, ids, mat_scale, n_mats, slots);            \
    }
GEMV_IQ3_DQ3_ENTRY(iq3_s, a, 32, 2, 2)
GEMV_IQ3_DQ3_ENTRY(iq3_s, b, 32, 2, 3)
GEMV_IQ3_DQ3_ENTRY(iq3_s, c, 8, 1, 2)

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
