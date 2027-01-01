// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of qwen4.cu, which includes it in order.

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

// ASTRAL_Q4_COMB_RMS=1 (at most 8 tokens, with HC_IRMS): astral_q4_moe_combine kept in registers, then astral_q4_hc_inject_rms_2048: the same
// fmaf chains and sums, so the same bits, without the combined row in memory. Every stream's block combines the row itself.
// grid = (S, T), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_q4_moe_combine_inject_rms_2048(
    float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w, unsigned k, const float* __restrict__ sy,
    const float* __restrict__ sg, unsigned sg_stride, const float* __restrict__ inj, const float* __restrict__ nw, unsigned w_period,
    float* __restrict__ n, unsigned S, float eps) { PDL_WAIT();
    const unsigned g = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    float* xr = x + ((u64)t * S + g) * 2048u;
    const float* sr = sy + (u64)t * 2048u;
    float v[8], wv[8], sv[8], o[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) { v[j] = xr[i + 256u * j]; sv[j] = sr[i + 256u * j]; wv[j] = nw[((u64)g * 2048u + i + 256u * j) % w_period]; o[j] = 0.0f; }
    const float gate = sg[(u64)t * sg_stride], sj = inj[(u64)t * S + g];
    for (unsigned e0 = 0; e0 < k; e0 += 4u) {   // four rows' loads at a time
        float we[4], ye[4][8];
#pragma unroll
        for (unsigned e = 0; e < 4u; ++e) {
            const bool in = e0 + e < k;
            const u64 r = (u64)t * k + e0 + e;
            we[e] = in ? w[r] : 0.0f;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) ye[e][j] = in ? y[r * 2048u + i + 256u * j] : 0.0f;
        }
#pragma unroll
        for (unsigned e = 0; e < 4u; ++e)
            if (e0 + e < k)
#pragma unroll
                for (unsigned j = 0; j < 8u; ++j) o[j] = fmaf(we[e], ye[e][j], o[j]);
    }
    const float gs = sigm(gate);
    float ss = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) {
        v[j] = fmaf(fmaf(gs, sv[j], o[j]), sj, v[j]);
        xr[i + 256u * j] = v[j];
        ss = fmaf(v[j], v[j], ss);
    }
    const float inv = rsqrtf(block_sum(ss) / 2048.0f + eps);
    float* nr = n + ((u64)t * S + g) * 2048u;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) nr[i + 256u * j] = v[j] * inv * wv[j];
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
                                             unsigned* __restrict__ cnt, signed char* __restrict__ xq, float* __restrict__ xd, __half* __restrict__ xh,
                                             float* __restrict__ xsum) {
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
            const signed char q = (signed char)(a == 0.0f ? 0 : __float2int_rn(v / d));
            xq[(u64)s * K + kb * 32u + lane] = q;
            if (lane == 0) xd[(u64)s * per + kb] = d;
            if (xh) xh[(u64)s * K + kb * 32u + lane] = __float2half_rn(v);
            if (xsum) {
                int sum = (int)q;
                for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                if ((lane & 15u) == 0u) xsum[((u64)s * per + kb) * 2u + (lane >> 4)] = d * (float)sum;
            }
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
        signed char* __restrict__ xq, float* __restrict__ xd, __half* __restrict__ xh, float* __restrict__ xsum) { PDL_WAIT(); \
        router_fused<J, SEL>(wr, x, x_stride, logits, E, K, k, norm, ids, w, cnt, xq, xd, xh, xsum);                            \
    }
ROUTER_FUSED(astral_q4_router_fused_r4, 4, false)
ROUTER_FUSED(astral_q4_router_fused_r8, 8, false)
ROUTER_FUSED(astral_q4_router_fused_r16, 16, false)
// L1 (v3.0.425, ASTRAL_Q4_ROUTER_FUSE=2): the same kernels with the redux.sync picks (the same ids and weights).
ROUTER_FUSED(astral_q4_router_fused_x4, 4, true)
ROUTER_FUSED(astral_q4_router_fused_x8, 8, true)
ROUTER_FUSED(astral_q4_router_fused_x16, 16, true)
