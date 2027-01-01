// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

// Shared lazy-RMSNorm activation load/scale/pack helpers for the BF16 GEMM family below.
template <typename Vec>
__device__ __forceinline__ void bf16_load_nrm(const float* __restrict__ ninv, const float* __restrict__ nw, unsigned nwp,
                                              unsigned row, unsigned col, unsigned K, unsigned T, float& niv, Vec& nwv) {
    niv = row < T ? ninv[(u64)row * (K >> 11) + (col >> 11)] : 0.0f;
    nwv = *reinterpret_cast<const Vec*>(nw + col % nwp);
}
template <bool NRM = true, typename Vec>
__device__ __forceinline__ void bf16_store_act(__half* dst, Vec v, float iv = 0.0f, Vec wv = {}) {
    if constexpr (sizeof(Vec) == sizeof(float4)) {
        if constexpr (NRM) v = make_float4(v.x * iv * wv.x, v.y * iv * wv.y, v.z * iv * wv.z, v.w * iv * wv.w);
        *reinterpret_cast<uint2*>(dst) = make_uint2(f16x2_rn(make_float2(v.x, v.y)), f16x2_rn(make_float2(v.z, v.w)));
    } else {
        if constexpr (NRM) v = make_float2(v.x * iv * wv.x, v.y * iv * wv.y);
        *reinterpret_cast<unsigned*>(dst) = f16x2_rn(v);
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
            if constexpr (NRM)   // applied in store, so the loads stay in flight across the mma steps
                bf16_load_nrm(ninv, nw, nwp, m0 + r, k0 + c, K, T, niv[i], nwv[i]);
        }
#pragma unroll
        for (unsigned i = 0; i < BL; ++i) {   // BN rows x 4 chunks of 8 BF16
            const unsigned idx = tid + 256u * i, r = idx >> 2, part = idx & 3u;
            rb[i] = n0 + r < N ? *reinterpret_cast<const uint4*>(w + (u64)(n0 + r) * K + k0 + part * 8u) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store = [&](unsigned buf) {
#pragma unroll
        for (unsigned i = 0; i < AL; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 3, c = (idx & 7u) * 4u;
            if constexpr (NRM) bf16_store_act(&as[buf][r][c], ra[i], niv[i], nwv[i]);
            else bf16_store_act<false>(&as[buf][r][c], ra[i]);
        }
#pragma unroll
        for (unsigned i = 0; i < BL; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 2, part = idx & 3u;
            *reinterpret_cast<uint4*>(&bs[buf][r][part * 8u]) = make_uint4(bf16x2_f16x2(rb[i].x), bf16x2_f16x2(rb[i].y), bf16x2_f16x2(rb[i].z), bf16x2_f16x2(rb[i].w));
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
    mma_store_epilogue(acc, y, N, T, mat_scale, m0 + wm, n0 + wn, g, t4);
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
template <bool ConvertBf16 = false, unsigned MI, typename BT>
__device__ __forceinline__ void bf16_mw_mma(float (&acc)[MI][MW_NT][4], __half (*as_stage)[GL_LD], BT (*bs_stage)[GL_LD],
                                            unsigned lane) {
    unsigned b[MW_NT][4];   // n8 tile j: k 0-7, 8-15 (the first k16 step), 16-23, 24-31 (the second)
#pragma unroll
    for (unsigned j = 0; j < MW_NT; ++j) {
        ldsm_x4(b[j][0], b[j][1], b[j][2], b[j][3], &bs_stage[j * 8u + (lane & 7u)][(lane >> 3) * 8u]);
        if constexpr (ConvertBf16) {
#pragma unroll
            for (unsigned q = 0; q < 4u; ++q) b[j][q] = bf16x2_f16x2(b[j][q]);
        }
    }
#pragma unroll
    for (unsigned s = 0; s < 2u; ++s) {
        unsigned a[MI][4];
#pragma unroll
        for (unsigned i = 0; i < MI; ++i)
            ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &as_stage[i * 16u + (lane & 15u)][s * 16u + (lane >> 4) * 8u]);
#pragma unroll
        for (unsigned i = 0; i < MI; ++i)
#pragma unroll
            for (unsigned j = 0; j < MW_NT; ++j) mma_f16(acc[i][j], a[i], b[j][2u * s], b[j][2u * s + 1u]);
    }
}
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
        bf16_load_nrm(ninv, nw, nwp, m0 + ar, k0 + ac, K, T, niv, nwv);
#pragma unroll
        for (unsigned i = 0; i < MW_NT; ++i) {   // MW_BN rows x 4 chunks of 8 BF16
            const unsigned idx = tid + 256u * i, r = idx >> 2, part = idx & 3u;
            rb[i] = r < N ? *reinterpret_cast<const uint4*>(w + (u64)r * K + k0 + part * 8u) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store = [&](unsigned buf) {
        bf16_store_act(&as[buf * MW_BM + ar][ac], ra, niv, nwv);
#pragma unroll
        for (unsigned i = 0; i < MW_NT; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 2, part = idx & 3u;
            *reinterpret_cast<uint4*>(&bs[buf * MW_BN + r][part * 8u]) = make_uint4(bf16x2_f16x2(rb[i].x), bf16x2_f16x2(rb[i].y), bf16x2_f16x2(rb[i].z), bf16x2_f16x2(rb[i].w));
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
        bf16_mw_mma(acc, as + buf * MW_BM, bs + buf * MW_BN + wn, lane);
        if (kt + 1u < kb) store(buf ^ 1u);
        __syncthreads();
    }
    mma_store_epilogue(acc, y, N, T, mat_scale, m0, wn, g, t4);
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
// L4 (opt-in ASTRAL_Q4_PF_F16S=1): _mn / _mw / _mwr on f16 residual streams (each value widened exactly as it is loaded).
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
        bf16_load_nrm(ninv, nw, nwp, m0 + ar, k0 + ac, K, T, niv, nwv);
#pragma unroll
        for (unsigned i = 0; i < 3u; ++i) {
            const unsigned idx = tid + 512u * i, r = idx >> 2, part = idx & 3u;
            if (idx < MW_BN * 4u) rb[i] = r < N ? *reinterpret_cast<const uint4*>(w + (u64)r * K + k0 + part * 8u) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store = [&](unsigned buf) {
        bf16_store_act(&as[buf * MW_BM + ar][ac], ra, niv, nwv);
#pragma unroll
        for (unsigned i = 0; i < 3u; ++i) {
            const unsigned idx = tid + 512u * i, r = idx >> 2, part = idx & 3u;
            if (idx < MW_BN * 4u) *reinterpret_cast<uint4*>(&bs[buf * MW_BN + r][part * 8u]) = make_uint4(bf16x2_f16x2(rb[i].x), bf16x2_f16x2(rb[i].y), bf16x2_f16x2(rb[i].z), bf16x2_f16x2(rb[i].w));
        }
    };
    float acc[1][MW_NT][4];
#pragma unroll
    for (unsigned j = 0; j < MW_NT; ++j) acc[0][j][0] = acc[0][j][1] = acc[0][j][2] = acc[0][j][3] = 0.0f;
    load(0u);
    store(0u);
    __syncthreads();
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < kb) load((kt + 1u) * 32u);
        bf16_mw_mma(acc, as + buf * MW_BM + wi * 16u, bs + buf * MW_BN + wn, lane);
        if (kt + 1u < kb) store(buf ^ 1u);
        __syncthreads();
    }
    mma_store_epilogue(acc, y, N, T, mat_scale, m0 + wi * 16u, wn, g, t4);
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
        bf16_load_nrm(ninv, nw, nwp, m0 + ar, k0 + ac, K, T, niv, nwv);
    };
    auto store_a = [&](unsigned buf) {
        bf16_store_act(&as[buf * MW_BM + ar][ac], ra, niv, nwv);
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
        bf16_mw_mma<true>(acc, as + buf * MW_BM, bs + st * MW_BN + wn, lane);
        if (kt + 1u < kb) {
            store_a(buf ^ 1u);   // as[buf ^ 1] was read at step kt - 1
            if (kt + 2u < kb) load_a((kt + 2u) * 32u);
        }
    }
    cp_async_wait<0>();
    mma_store_epilogue(acc, y, N, T, mat_scale, m0, wn, g, t4);
}
