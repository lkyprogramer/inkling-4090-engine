// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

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

// L4 (opt-in ASTRAL_Q4_PF_F16S=1): the lazy (NRM) mixes and the dz GEMMs on f16 residual streams x, each value widened exactly as it
// is read; everything else as in their f32 forms.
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
