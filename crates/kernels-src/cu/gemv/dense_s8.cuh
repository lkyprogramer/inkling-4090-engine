// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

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

// One m16n8k32 int8 product added to int32 sums.
__device__ __forceinline__ void mma_k32_acc(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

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
