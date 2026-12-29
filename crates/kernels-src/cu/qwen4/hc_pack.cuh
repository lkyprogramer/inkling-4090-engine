// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of qwen4.cu, which includes it in order.

// ASTRAL_Q4_HC_PACK: the gated residual's matrices in 12 bits a value: w 2^s as f16 (s per matrix, |w 2^s| < 2) without its bit 14 and
// its three low mantissa bits, which are zero: a byte with the exponent's lowest bit over the 7 mantissa bits, and a nibble with the
// sign over the exponent's other 3 bits. The layouts (qwen4_pack.rs) put the 8 bytes and 4 nibble bytes of a lane's 8 values into aligned
// words, so that two values become an f16x2 fragment word with shifts and masks. scale = 2^-s undoes s in the f32 sums.
// w: a byte word, half-words of (value 2 P, value 2 P + 1); n: its nibbles, field I.
template <unsigned P, unsigned I> __device__ __forceinline__ unsigned hc_dec(unsigned w, unsigned n) {
    const unsigned m = (P ? w >> 5 : w << 3) & 0x07f807f8u;
    const unsigned e = I == 3u ? n >> 1 : n << ((11u - 4u * I) & 31u), g = n << (12u - 4u * I);
    return m | (e & 0x38003800u) | (g & 0x80008000u);
}
// The four f16x2 words of byte words (wa, wb) and nibbles (na, nb) of two rows, the odd or the even word of a nibble word.
__device__ __forceinline__ void hc_frag(unsigned (&a)[4], unsigned wa, unsigned wb, unsigned na, unsigned nb, bool odd) {
    a[0] = odd ? hc_dec<0, 2>(wa, na) : hc_dec<0, 0>(wa, na);
    a[1] = odd ? hc_dec<0, 2>(wb, nb) : hc_dec<0, 0>(wb, nb);
    a[2] = odd ? hc_dec<1, 3>(wa, na) : hc_dec<1, 1>(wa, na);
    a[3] = odd ? hc_dec<1, 3>(wb, nb) : hc_dec<1, 1>(wb, nb);
}
__device__ __forceinline__ unsigned hc_f2h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

// astral_gemv_bf16_mma (gemv.cu) on packed rows of K = 8192, the same bits for the same values: y[t] = W x[t]. A block takes 16 rows and
// 8 tokens. grid (ceil(N / 16), ceil(T / 8)), 1024 threads; x_stride % 4 == 0, x 16-byte aligned.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_hc_down_p(const u8* __restrict__ qs, const float* __restrict__ x, float* __restrict__ y,
                                                                       unsigned N, unsigned x_stride, unsigned T, float scale) { PDL_WAIT();
    __shared__ float red[32][16][8];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u, n0 = blockIdx.x * 16u, t0 = blockIdx.y * 8u;
    const unsigned ra = min(n0 + g, N - 1u), rb = min(n0 + g + 8u, N - 1u);   // rows past N repeat the last (not written)
    const u8 *pa = qs + (u64)ra * 12288u, *pb = qs + (u64)rb * 12288u;
    const bool tok = t0 + g < T;
    const float* xr = x + (u64)(tok ? t0 + g : 0u) * x_stride + 4u * t4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) {
        const unsigned q = j * 32u + warp, lo = q * 64u + t4 * 16u, hi = 8192u + q * 32u + t4 * 8u;
        const uint4 la = __ldg(reinterpret_cast<const uint4*>(pa + lo)), lb = __ldg(reinterpret_cast<const uint4*>(pb + lo));
        const uint2 ha = __ldg(reinterpret_cast<const uint2*>(pa + hi)), hb = __ldg(reinterpret_cast<const uint2*>(pb + hi));
        float4 xv[4];
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i)
            xv[i] = tok ? __ldg(reinterpret_cast<const float4*>(xr + 16u * ((4u * j + i) * 32u + warp))) : make_float4(0.f, 0.f, 0.f, 0.f);
        const unsigned wa[4] = {la.x, la.y, la.z, la.w}, wb[4] = {lb.x, lb.y, lb.z, lb.w};
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            unsigned a[4];
            hc_frag(a, wa[i], wb[i], i < 2u ? ha.x : ha.y, i < 2u ? hb.x : hb.y, (i & 1u) != 0u);
            hc_mma16816(acc, a, hc_f2h2(xv[i].x, xv[i].y), hc_f2h2(xv[i].z, xv[i].w));
        }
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
        if (n0 + r < N && t0 + t < T) y[(u64)(t0 + t) * N + n0 + r] = s * scale;
    }
}

// astral_q4_hc_mix_s4r256_tc on packed rows, the same bits for the same values, in blocks of 8 tokens. grid (H / 16, ceil(T / 8)).
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_up_p(const float* __restrict__ n, const float* __restrict__ dz, unsigned dz_stride,
                                                                    const u8* __restrict__ up, float* __restrict__ in, float* __restrict__ inj,
                                                                    unsigned H, unsigned T, float scale) { PDL_WAIT();
    __shared__ __align__(16) __half at[8][264];   // SiLU table, token-major (264: conflict-free fragment reads)
    __shared__ float dot[2][4][16][8];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u, i0 = blockIdx.x * 16u;
    const unsigned k = warp >> 1, h = warp & 1u, t0 = blockIdx.y * 8u, nt = min(8u, T - t0);
    const u8* pa = up + ((u64)k * H + i0 + g) * 384u + 192u * h;
    const u8* pb = pa + 8u * 384u;
    const uint4 l[4] = {__ldg(reinterpret_cast<const uint4*>(pa + 32u * t4)), __ldg(reinterpret_cast<const uint4*>(pa + 32u * t4 + 16u)),
                        __ldg(reinterpret_cast<const uint4*>(pb + 32u * t4)), __ldg(reinterpret_cast<const uint4*>(pb + 32u * t4 + 16u))};
    const uint4 ha = __ldg(reinterpret_cast<const uint4*>(pa + 128u + 16u * t4)), hb = __ldg(reinterpret_cast<const uint4*>(pb + 128u + 16u * t4));
    for (unsigned c = threadIdx.x; c < 8u * 256u; c += 256u) {
        const unsigned tt = c >> 8, r = c & 255u;
        at[tt][r] = __float2half_rn(tt < nt ? silu(dz[(u64)(t0 + tt) * dz_stride + r] * 0.25f) : 0.0f);
    }
    if (blockIdx.x == 0 && threadIdx.x < 32u) {
        const unsigned tt = threadIdx.x >> 2, kk = threadIdx.x & 3u;
        if (tt < nt) inj[(u64)(t0 + tt) * 4u + kk] = 2.0f * sigm(dz[(u64)(t0 + tt) * dz_stride + 256u + kk] * 0.25f);
    }
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned wa[8] = {l[0].x, l[0].y, l[0].z, l[0].w, l[1].x, l[1].y, l[1].z, l[1].w};
    const unsigned wb[8] = {l[2].x, l[2].y, l[2].z, l[2].w, l[3].x, l[3].y, l[3].z, l[3].w};
    const unsigned na[4] = {ha.x, ha.y, ha.z, ha.w}, nb[4] = {hb.x, hb.y, hb.z, hb.w};
#pragma unroll
    for (unsigned s = 0; s < 8u; ++s) {
        const unsigned cb = 128u * h + 16u * s + 2u * t4;
        unsigned a[4];
        hc_frag(a, wa[s], wb[s], na[s >> 1], nb[s >> 1], (s & 1u) != 0u);
        hc_mma16816(acc, a, *reinterpret_cast<const unsigned*>(&at[g][cb]), *reinterpret_cast<const unsigned*>(&at[g][cb + 8u]));
    }
    dot[h][k][g][2u * t4] = acc[0];
    dot[h][k][g][2u * t4 + 1u] = acc[1];
    dot[h][k][g + 8u][2u * t4] = acc[2];
    dot[h][k][g + 8u][2u * t4 + 1u] = acc[3];
    __syncthreads();
    if (threadIdx.x < 128u) {
        const unsigned r = threadIdx.x >> 3, t = threadIdx.x & 7u;
        if (t < nt) {
            float o = 0.0f;
#pragma unroll
            for (unsigned kk = 0; kk < 4u; ++kk) o = fmaf(sigm((dot[0][kk][r][t] + dot[1][kk][r][t]) * scale), n[((u64)(t0 + t) * 4u + kk) * H + i0 + r], o);
            in[(u64)(t0 + t) * H + i0 + r] = o * 0.25f;
        }
    }
}

// The packed values back as BF16 (exact), for the launches whose kernels read BF16. DOWN: rows of 8192, a thread the 16 values of group
// (q, t4); else rows of 256, a thread the 32 of (h, t4). grid (ceil(rows (DOWN ? 512 : 8) / 256)).
__device__ __forceinline__ unsigned hc_h2bf2(unsigned v, float scale) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
    return (__float_as_uint(f.x * scale) >> 16) | (__float_as_uint(f.y * scale) & 0xffff0000u);
}
template <bool DOWN> __device__ __forceinline__ void hc_unpack(const u8* __restrict__ qs, u16* __restrict__ out, unsigned rows, float scale) {
    const u64 u = (u64)blockIdx.x * 256u + threadIdx.x;
    const unsigned per = DOWN ? 512u : 8u, j = (unsigned)(u % per), t4 = j & 3u, q = j >> 2;
    const u64 row = u / per;
    if (row >= rows) return;
    const u8* p = qs + row * (DOWN ? 12288u : 384u);
    u16* o = out + row * (DOWN ? 8192u : 256u);
    if constexpr (DOWN) {
        const uint4 l = __ldg(reinterpret_cast<const uint4*>(p + q * 64u + t4 * 16u));
        const uint2 n = __ldg(reinterpret_cast<const uint2*>(p + 8192u + q * 32u + t4 * 8u));
        const unsigned w[4] = {l.x, l.y, l.z, l.w};
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            unsigned a[4];
            hc_frag(a, w[i], w[i], i < 2u ? n.x : n.y, i < 2u ? n.x : n.y, (i & 1u) != 0u);
            const unsigned ch = ((q >> 5) * 4u + i) * 32u + (q & 31u);
            *reinterpret_cast<uint2*>(o + 16u * ch + 4u * t4) = make_uint2(hc_h2bf2(a[0], scale), hc_h2bf2(a[2], scale));
        }
    } else {
        const uint4 l0 = __ldg(reinterpret_cast<const uint4*>(p + 192u * q + 32u * t4)), l1 = __ldg(reinterpret_cast<const uint4*>(p + 192u * q + 32u * t4 + 16u));
        const uint4 n = __ldg(reinterpret_cast<const uint4*>(p + 192u * q + 128u + 16u * t4));
        const unsigned w[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w}, nn[4] = {n.x, n.y, n.z, n.w};
#pragma unroll
        for (unsigned s = 0; s < 8u; ++s) {
            unsigned a[4];
            hc_frag(a, w[s], w[s], nn[s >> 1], nn[s >> 1], (s & 1u) != 0u);
            const unsigned c = 128u * q + 16u * s + 2u * t4;
            *reinterpret_cast<unsigned*>(o + c) = hc_h2bf2(a[0], scale);
            *reinterpret_cast<unsigned*>(o + c + 8u) = hc_h2bf2(a[2], scale);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_unpack_down(const u8* __restrict__ qs, u16* __restrict__ out, unsigned rows, float scale) { PDL_WAIT();
    hc_unpack<true>(qs, out, rows, scale);
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_unpack_up(const u8* __restrict__ qs, u16* __restrict__ out, unsigned rows, float scale) { PDL_WAIT();
    hc_unpack<false>(qs, out, rows, scale);
}
