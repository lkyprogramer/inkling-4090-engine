// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of qwen4.cu, which includes it in order.

// Q4-21 (opt-in ASTRAL_Q4_ATTN_MMA=1, launches of more than 16 tokens): astral_q4_attn_sparse8_g on tensor cores (P1: the
// partials differ). One block of 4 warps per (KV head, split, token) stages the split's up to 64 slots (K bytes by slot, V
// bytes by dim, zero past the split); warp w scores slots [16 w, 16 w + 16) of all the group's heads with
// mma.m16n8k16 (K bytes exact in f16, the queries rounded to f16, f32 sums), times the K scale and the softmax scale. The
// split's max per head M and p = exp(s - M) rounded to f16 (L sums the rounded p) feed the second product: warp w makes
// dims [64 w, 64 w + 64) of sum over slots of p V (V bytes times the V scale in f32, then rounded to f16). The partials
// {M, L, acc} go where astral_q4_attn_sparse8_g puts them (heads per KV head at most 8, c at most 4).
#define SPARSE_KST 272
#define SPARSE_VST 72
__device__ __forceinline__ unsigned q4_h2u(__half2 h) { return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ unsigned q4_e4m3x2_h(unsigned short v) {
    return q4_h2u(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v, __NV_E4M3)));
}
__device__ __forceinline__ unsigned q4_e4m3x2_scaled(unsigned short v, float s0, float s1) {
    const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v, __NV_E4M3)));
    return q4_h2u(__floats2half2_rn(f.x * s0, f.y * s1));
}
__device__ __forceinline__ void q4_mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8_mma(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_splits) { PDL_WAIT();
    __shared__ __align__(16) u8 kb[SPARSE_SB * 4 * SPARSE_KST];
    __shared__ __align__(16) u8 vt[Q4_HD * SPARSE_VST];
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, sp = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    if (sp >= sparse_splits(nk, nb, c, pos) || sp >= max_splits) return;
    const int* kbl = kept + (u64)z * K;
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8], vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one; V: word (w 8 + i) % 16 of 32 slots.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)], rv = rows[(tk >> 4) * 32u + l];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = kr[i];
            const u8* b = reinterpret_cast<const u8*>(&vr[i]);
            const unsigned sv = (tk >> 4) * 32u + l, d0 = (tk & 15u) * 16u;
#pragma unroll
            for (unsigned e = 0; e < 16u; ++e) vt[(d0 + e) * SPARSE_VST + sv] = b[e];
        }
    }
    __syncthreads();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll 4
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned d0 = kk * 16u + t4 * 2u;
            const unsigned a[4] = {q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0 + 8u)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0 + 8u))};
            unsigned b0 = 0u, b1 = 0u;
            if (live) {
                const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
                b0 = q4_h2u(__floats2half2_rn(x.x, x.y));
                b1 = q4_h2u(__floats2half2_rn(y.x, y.y));
            }
            q4_mma16816(sc, a, b0, b1);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) mh[threadIdx.x] = fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x]));
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima) and has written its p
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned a[4] = {q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl + 8u), v8, v9),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl + 8u), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_splits + sp) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_splits + sp) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]);
    }
}

// Q4-21 (opt-in ASTRAL_Q4_ATTN_NS=n, with ASTRAL_Q4_ATTN_MMA): astral_q4_attn_sparse8_mma over `ns` consecutive splits per block with
// an online softmax (running max per head; p = exp(s - running max) rounded to f16, the accumulators and L rescaled when the max
// moves), so a block writes one partial per group of splits and astral_q4_attn_sparse_merge_g reads ns times fewer. Same products
// as sparse8_mma; the combination differs in rounding. grid = (kvh, ceil(max_splits / ns), T).
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8_mma_g(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    __shared__ __align__(16) u8 kb[SPARSE_SB * 4 * SPARSE_KST];
    __shared__ __align__(16) u8 vt[Q4_HD * SPARSE_VST];
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8], vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one; V: word (w 8 + i) % 16 of 32 slots.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)], rv = rows[(tk >> 4) * 32u + l];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = kr[i];
            const u8* b = reinterpret_cast<const u8*>(&vr[i]);
            const unsigned sv = (tk >> 4) * 32u + l, d0 = (tk & 15u) * 16u;
#pragma unroll
            for (unsigned e = 0; e < 16u; ++e) vt[(d0 + e) * SPARSE_VST + sv] = b[e];
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll 4
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned d0 = kk * 16u + t4 * 2u;
            const unsigned a[4] = {q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0 + 8u)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0 + 8u))};
            unsigned b0 = 0u, b1 = 0u;
            if (live) {
                const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
                b0 = q4_h2u(__floats2half2_rn(x.x, x.y));
                b1 = q4_h2u(__floats2half2_rn(y.x, y.y));
            }
            q4_mma16816(sc, a, b0, b1);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima) and has written its p
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned a[4] = {q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl + 8u), v8, v9),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl + 8u), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 (opt-in ASTRAL_Q4_ATTN_KV1=1, with ATTN_NS > 1): astral_q4_attn_sparse8_mma_g with one shared buffer for a split's K and then
// its transposed V (V is read once every warp is past its QK): about 21 KB of shared memory instead of 38, so four blocks per SM
// instead of two (ncu1: latency-bound, 0.29 eligible warps per scheduler). The same products in the same order: the same bits.
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8_mma_g1(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = kr[i];
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll 4
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned d0 = kk * 16u + t4 * 2u;
            const unsigned a[4] = {q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0 + 8u)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0 + 8u))};
            unsigned b0 = 0u, b1 = 0u;
            if (live) {
                const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
                b0 = q4_h2u(__floats2half2_rn(x.x, x.y));
                b1 = q4_h2u(__floats2half2_rn(y.x, y.y));
            }
            q4_mma16816(sc, a, b0, b1);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            const u64 rv = rows[(tk >> 4) * 32u + l];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            const u8* b = reinterpret_cast<const u8*>(&vr[i]);
            const unsigned sv = (tk >> 4) * 32u + l, d0 = (tk & 15u) * 16u;
#pragma unroll
            for (unsigned e = 0; e < 16u; ++e) vt[(d0 + e) * SPARSE_VST + sv] = b[e];
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned a[4] = {q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl + 8u), v8, v9),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl + 8u), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 (opt-in ASTRAL_Q4_ATTN_VT=1, with ATTN_KV1): astral_q4_attn_sparse8_mma_g1 with (a) the queries' f16 B fragments made once
// per block in registers instead of re-read and re-rounded every split, and (b) V transposed in registers (3 shuffles over each
// 4 lanes, then __byte_perm) and stored as 4 words instead of 16 bytes per 16-byte load (ncu5: MIO throttle). The same shared
// bytes and products in the same order: the same bits. Four blocks per SM (at most 128 registers).
extern "C" __global__ void __launch_bounds__(128, 4) astral_q4_attn_sparse8_mma_g1t(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    unsigned qf[2u * (Q4_HD / 16u)];
#pragma unroll
    for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
        const unsigned d0 = kk * 16u + t4 * 2u;
        qf[2u * kk] = qf[2u * kk + 1u] = 0u;
        if (live) {
            const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
            qf[2u * kk] = q4_h2u(__floats2half2_rn(x.x, x.y));
            qf[2u * kk + 1u] = q4_h2u(__floats2half2_rn(y.x, y.y));
        }
    }
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = kr[i];
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned d0 = kk * 16u + t4 * 2u;
            const unsigned a[4] = {q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0 + 8u)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0 + 8u))};
            q4_mma16816(sc, a, qf[2u * kk], qf[2u * kk + 1u]);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            const u64 rv = rows[(tk >> 4) * 32u + l];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
        // Lanes 4 q .. 4 q + 3 hold slots 4 q .. + 3 (of 32); lane 4 q + r collects word r (dims 4 r .. + 3 of the 16) of the four
        // and stores, per dim, the four slots' bytes as one word.
        const unsigned r = l & 3u, lb = l & ~3u;
        auto pick = [](const uint4& v, unsigned j) { return j == 0u ? v.x : j == 1u ? v.y : j == 2u ? v.z : v.w; };
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            unsigned x[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                // Round k: send word (r - k) & 3 (what lane (r - k) & 3 wants), take word r of lane (r + k) & 3.
                const unsigned got = __shfl_sync(0xffffffffu, pick(vr[i], (r - k) & 3u), lb | ((r + k) & 3u));
                const unsigned s = (r + k) & 3u;
                x[0] = s == 0u ? got : x[0];
                x[1] = s == 1u ? got : x[1];
                x[2] = s == 2u ? got : x[2];
                x[3] = s == 3u ? got : x[3];
            }
            const unsigned lo01 = __byte_perm(x[0], x[1], 0x5140u), lo23 = __byte_perm(x[2], x[3], 0x5140u);
            const unsigned hi01 = __byte_perm(x[0], x[1], 0x7362u), hi23 = __byte_perm(x[2], x[3], 0x7362u);
            const unsigned sv = (tk >> 4) * 32u + lb, d0 = (tk & 15u) * 16u + 4u * r;
            *reinterpret_cast<unsigned*>(vt + (d0 + 0u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x7632u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 2u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 3u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x7632u);
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned a[4] = {q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl + 8u), v8, v9),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl + 8u), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 (ASTRAL_Q4_ATTN_VT=2, with ATTN_KV1): astral_q4_attn_sparse8_mma_g1t with the split's V loads issued right after its K loads
// (held in registers through QK and the softmax, ncu5: long-scoreboard stalls), stored transposed once every warp is past QK.
// The same bits.
extern "C" __global__ void __launch_bounds__(128, 4) astral_q4_attn_sparse8_mma_g1p(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    unsigned qf[2u * (Q4_HD / 16u)];
#pragma unroll
    for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
        const unsigned d0 = kk * 16u + t4 * 2u;
        qf[2u * kk] = qf[2u * kk + 1u] = 0u;
        if (live) {
            const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
            qf[2u * kk] = q4_h2u(__floats2half2_rn(x.x, x.y));
            qf[2u * kk + 1u] = q4_h2u(__floats2half2_rn(y.x, y.y));
        }
    }
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = kr[i];
        }
    }
    uint4 vr[8];   // the split's V words (stored transposed after QK)
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            const u64 rv = rows[(tk >> 4) * 32u + l];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned d0 = kk * 16u + t4 * 2u;
            const unsigned a[4] = {q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r0 + d0 + 8u)),
                                   q4_e4m3x2_h(*reinterpret_cast<const unsigned short*>(r1 + d0 + 8u))};
            q4_mma16816(sc, a, qf[2u * kk], qf[2u * kk + 1u]);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        // Lanes 4 q .. 4 q + 3 hold slots 4 q .. + 3 (of 32); lane 4 q + r collects word r (dims 4 r .. + 3 of the 16) of the four
        // and stores, per dim, the four slots' bytes as one word.
        const unsigned r = l & 3u, lb = l & ~3u;
        auto pick = [](const uint4& v, unsigned j) { return j == 0u ? v.x : j == 1u ? v.y : j == 2u ? v.z : v.w; };
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            unsigned x[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                // Round k: send word (r - k) & 3 (what lane (r - k) & 3 wants), take word r of lane (r + k) & 3.
                const unsigned got = __shfl_sync(0xffffffffu, pick(vr[i], (r - k) & 3u), lb | ((r + k) & 3u));
                const unsigned s = (r + k) & 3u;
                x[0] = s == 0u ? got : x[0];
                x[1] = s == 1u ? got : x[1];
                x[2] = s == 2u ? got : x[2];
                x[3] = s == 3u ? got : x[3];
            }
            const unsigned lo01 = __byte_perm(x[0], x[1], 0x5140u), lo23 = __byte_perm(x[2], x[3], 0x5140u);
            const unsigned hi01 = __byte_perm(x[0], x[1], 0x7362u), hi23 = __byte_perm(x[2], x[3], 0x7362u);
            const unsigned sv = (tk >> 4) * 32u + lb, d0 = (tk & 15u) * 16u + 4u * r;
            *reinterpret_cast<unsigned*>(vt + (d0 + 0u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x7632u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 2u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 3u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x7632u);
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned a[4] = {q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl), v0, v1),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r0 + sl + 8u), v8, v9),
                                   q4_e4m3x2_scaled(*reinterpret_cast<const unsigned short*>(r1 + sl + 8u), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 (ASTRAL_Q4_ATTN_VT=3, with ATTN_KV1): astral_q4_attn_sparse8_mma_g1t with K's dims and V's slots stored in the order
// 0 1 8 9 2 3 10 11 4 5 12 13 6 7 14 15 within each 16 (K by __byte_perm, V by which lane loads which slot), so a thread's two
// fp8 pairs of an mma fragment row (k 2 t4 and 2 t4 + 8) are one 32-bit shared load instead of two 16-bit ones. The same values
// in the same products: the same bits.
__device__ __forceinline__ uint4 q4_perm16(uint4 v) {
    return make_uint4(__byte_perm(v.x, v.z, 0x5410u), __byte_perm(v.x, v.z, 0x7632u), __byte_perm(v.y, v.w, 0x5410u), __byte_perm(v.y, v.w, 0x7632u));
}
extern "C" __global__ void __launch_bounds__(128, 4) astral_q4_attn_sparse8_mma_g1u(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    unsigned qf[2u * (Q4_HD / 16u)];
#pragma unroll
    for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
        const unsigned d0 = kk * 16u + t4 * 2u;
        qf[2u * kk] = qf[2u * kk + 1u] = 0u;
        if (live) {
            const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
            qf[2u * kk] = q4_h2u(__floats2half2_rn(x.x, x.y));
            qf[2u * kk + 1u] = q4_h2u(__floats2half2_rn(y.x, y.y));
        }
    }
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = q4_perm16(kr[i]);
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned w0 = *reinterpret_cast<const unsigned*>(r0 + kk * 16u + t4 * 4u), w1 = *reinterpret_cast<const unsigned*>(r1 + kk * 16u + t4 * 4u);
            const unsigned a[4] = {q4_e4m3x2_h((unsigned short)w0), q4_e4m3x2_h((unsigned short)w1), q4_e4m3x2_h((unsigned short)(w0 >> 16)),
                                   q4_e4m3x2_h((unsigned short)(w1 >> 16))};
            q4_mma16816(sc, a, qf[2u * kk], qf[2u * kk + 1u]);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            // Lane l loads slot 2 t + (l & 1) + 8 ((l >> 1) & 1) of its 16 (t = (l >> 2) & 3): the transposed words hold the slots in
            // the permuted order.
            const u64 rv = rows[(tk >> 4) * 32u + (l & 16u) + 2u * ((l >> 2) & 3u) + (l & 1u) + 8u * ((l >> 1) & 1u)];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
        // Lanes 4 q .. 4 q + 3 hold slots 4 q .. + 3 (of 32); lane 4 q + r collects word r (dims 4 r .. + 3 of the 16) of the four
        // and stores, per dim, the four slots' bytes as one word.
        const unsigned r = l & 3u, lb = l & ~3u;
        auto pick = [](const uint4& v, unsigned j) { return j == 0u ? v.x : j == 1u ? v.y : j == 2u ? v.z : v.w; };
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            unsigned x[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                // Round k: send word (r - k) & 3 (what lane (r - k) & 3 wants), take word r of lane (r + k) & 3.
                const unsigned got = __shfl_sync(0xffffffffu, pick(vr[i], (r - k) & 3u), lb | ((r + k) & 3u));
                const unsigned s = (r + k) & 3u;
                x[0] = s == 0u ? got : x[0];
                x[1] = s == 1u ? got : x[1];
                x[2] = s == 2u ? got : x[2];
                x[3] = s == 3u ? got : x[3];
            }
            const unsigned lo01 = __byte_perm(x[0], x[1], 0x5140u), lo23 = __byte_perm(x[2], x[3], 0x5140u);
            const unsigned hi01 = __byte_perm(x[0], x[1], 0x7362u), hi23 = __byte_perm(x[2], x[3], 0x7362u);
            const unsigned sv = (tk >> 4) * 32u + lb, d0 = (tk & 15u) * 16u + 4u * r;
            *reinterpret_cast<unsigned*>(vt + (d0 + 0u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x7632u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 2u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 3u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x7632u);
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned w0 = *reinterpret_cast<const unsigned*>(r0 + kq * 16u + t4 * 4u), w1 = *reinterpret_cast<const unsigned*>(r1 + kq * 16u + t4 * 4u);
            const unsigned a[4] = {q4_e4m3x2_scaled((unsigned short)w0, v0, v1), q4_e4m3x2_scaled((unsigned short)w1, v0, v1),
                                   q4_e4m3x2_scaled((unsigned short)(w0 >> 16), v8, v9), q4_e4m3x2_scaled((unsigned short)(w1 >> 16), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 DIAGNOSTIC ONLY (ASTRAL_Q4_ATTN_VT=8 / 9; wrong results, never for inference): astral_q4_attn_sparse8_mma_g1u without its QK
// products (_dq: constant scores) or without its PV products (_dp), to time each phase's share of the kernel (selftest timing).
extern "C" __global__ void __launch_bounds__(128, 4) astral_q4_attn_sparse8_mma_g1u_dq(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    unsigned qf[2u * (Q4_HD / 16u)];
#pragma unroll
    for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
        const unsigned d0 = kk * 16u + t4 * 2u;
        qf[2u * kk] = qf[2u * kk + 1u] = 0u;
        if (live) {
            const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
            qf[2u * kk] = q4_h2u(__floats2half2_rn(x.x, x.y));
            qf[2u * kk + 1u] = q4_h2u(__floats2half2_rn(y.x, y.y));
        }
    }
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = q4_perm16(kr[i]);
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
        sc[0] = sc[1] = sc[2] = sc[3] = (float)(warp + 1u) * 1e-3f;   // diagnostic: no QK
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            // Lane l loads slot 2 t + (l & 1) + 8 ((l >> 1) & 1) of its 16 (t = (l >> 2) & 3): the transposed words hold the slots in
            // the permuted order.
            const u64 rv = rows[(tk >> 4) * 32u + (l & 16u) + 2u * ((l >> 2) & 3u) + (l & 1u) + 8u * ((l >> 1) & 1u)];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
        // Lanes 4 q .. 4 q + 3 hold slots 4 q .. + 3 (of 32); lane 4 q + r collects word r (dims 4 r .. + 3 of the 16) of the four
        // and stores, per dim, the four slots' bytes as one word.
        const unsigned r = l & 3u, lb = l & ~3u;
        auto pick = [](const uint4& v, unsigned j) { return j == 0u ? v.x : j == 1u ? v.y : j == 2u ? v.z : v.w; };
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            unsigned x[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                // Round k: send word (r - k) & 3 (what lane (r - k) & 3 wants), take word r of lane (r + k) & 3.
                const unsigned got = __shfl_sync(0xffffffffu, pick(vr[i], (r - k) & 3u), lb | ((r + k) & 3u));
                const unsigned s = (r + k) & 3u;
                x[0] = s == 0u ? got : x[0];
                x[1] = s == 1u ? got : x[1];
                x[2] = s == 2u ? got : x[2];
                x[3] = s == 3u ? got : x[3];
            }
            const unsigned lo01 = __byte_perm(x[0], x[1], 0x5140u), lo23 = __byte_perm(x[2], x[3], 0x5140u);
            const unsigned hi01 = __byte_perm(x[0], x[1], 0x7362u), hi23 = __byte_perm(x[2], x[3], 0x7362u);
            const unsigned sv = (tk >> 4) * 32u + lb, d0 = (tk & 15u) * 16u + 4u * r;
            *reinterpret_cast<unsigned*>(vt + (d0 + 0u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x7632u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 2u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 3u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x7632u);
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
#pragma unroll
    for (unsigned kq = 0; kq < SPARSE_SB * 4u / 16u; ++kq) {
        const unsigned sl = kq * 16u + t4 * 2u;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&pt[gq][sl]), b1 = *reinterpret_cast<const unsigned*>(&pt[gq][sl + 8u]);
        const float v0 = vss[sl], v1 = vss[sl + 1u], v8 = vss[sl + 8u], v9 = vss[sl + 9u];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const u8* r0 = vt + ((warp * 4u + mi) * 16u + gq) * SPARSE_VST;
            const u8* r1 = r0 + 8u * SPARSE_VST;
            const unsigned w0 = *reinterpret_cast<const unsigned*>(r0 + kq * 16u + t4 * 4u), w1 = *reinterpret_cast<const unsigned*>(r1 + kq * 16u + t4 * 4u);
            const unsigned a[4] = {q4_e4m3x2_scaled((unsigned short)w0, v0, v1), q4_e4m3x2_scaled((unsigned short)w1, v0, v1),
                                   q4_e4m3x2_scaled((unsigned short)(w0 >> 16), v8, v9), q4_e4m3x2_scaled((unsigned short)(w1 >> 16), v8, v9)};
            q4_mma16816(o[mi], a, b0, b1);
        }
    }
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}


extern "C" __global__ void __launch_bounds__(128, 4) astral_q4_attn_sparse8_mma_g1u_dp(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                             const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                             const float* __restrict__ vs, float* __restrict__ part,
                                                                             const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                             unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                             unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                             unsigned max_groups, unsigned ns) { PDL_WAIT();
    // One buffer for the split's K (QK) and then its transposed V (PV).
    __shared__ __align__(16) u8 kvb[SPARSE_SB * 4 * SPARSE_KST > Q4_HD * SPARSE_VST ? SPARSE_SB * 4 * SPARSE_KST : Q4_HD * SPARSE_VST];
    u8* const kb = kvb;
    u8* const vt = kvb;
    __shared__ __align__(16) __half pt[SPARSE_HG][SPARSE_SB * 4 + 8];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wred[4][SPARSE_HG], mh[SPARSE_HG], alph[SPARSE_HG], lrun[SPARSE_HG];
    __shared__ u64 rows[SPARSE_SB * 4];
    const unsigned g = blockIdx.x, gi = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nsp = sparse_splits(nk, nb, c, pos);
    if (gi * ns >= nsp || gi >= max_groups) return;
    const unsigned sp_end = min(gi * ns + ns, nsp);
    const int* kbl = kept + (u64)z * K;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    const bool live = gq < hg;
    const float* qh = q + ((u64)z * heads + g * hg + (live ? gq : 0u)) * Q4_HD;
    float o[4][4];
#pragma unroll
    for (unsigned mi = 0; mi < 4u; ++mi) o[mi][0] = o[mi][1] = o[mi][2] = o[mi][3] = 0.0f;
    unsigned qf[2u * (Q4_HD / 16u)];
#pragma unroll
    for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
        const unsigned d0 = kk * 16u + t4 * 2u;
        qf[2u * kk] = qf[2u * kk + 1u] = 0u;
        if (live) {
            const float2 x = *reinterpret_cast<const float2*>(qh + d0), y = *reinterpret_cast<const float2*>(qh + d0 + 8u);
            qf[2u * kk] = q4_h2u(__floats2half2_rn(x.x, x.y));
            qf[2u * kk + 1u] = q4_h2u(__floats2half2_rn(y.x, y.y));
        }
    }
    if (threadIdx.x < SPARSE_HG) {
        mh[threadIdx.x] = -INFINITY;
        lrun[threadIdx.x] = 0.0f;
    }
    for (unsigned sp = gi * ns; sp < sp_end; ++sp) {
    __syncthreads();   // the previous split's readers of rows, kss, vss, kb, vt, pt and wred are done
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    // The slots' KV rows first (~0 past the split), then every thread issues all its 16-byte loads before it stores any:
    // the split's 32 KB arrive in about one memory latency instead of one per loop trip.
    if (threadIdx.x < SPARSE_SB * 4u) {
        const unsigned s = threadIdx.x;
        u64 row = ~0ull;
        float a = 0.0f, b = 0.0f;
        if (s < nslot) {
            const unsigned j = tail ? nb * c + s : (unsigned)kbl[sp * SPARSE_SB + s / c] * c + s % c;
            row = (u64)j * kvh + g;
            a = ks[row];
            b = vs[row];
        }
        rows[s] = row;
        kss[s] = a;
        vss[s] = b;
    }
    __syncthreads();
    {
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 kr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            // K: task w 8 + i is slots 2 (w 8 + i) and + 1, a lane one 16-byte word of one.
            const unsigned tk = w * 8u + i;
            const u64 rk = rows[2u * tk + (l >> 4)];
            kr[i] = rk != ~0ull ? *reinterpret_cast<const uint4*>(kc + rk * Q4_HD + (l & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            *reinterpret_cast<uint4*>(kb + (2u * tk + (l >> 4)) * SPARSE_KST + (l & 15u) * 16u) = q4_perm16(kr[i]);
        }
    }
    __syncthreads();
    float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const u8* r0 = kb + (warp * 16u + gq) * SPARSE_KST;
        const u8* r1 = r0 + 8u * SPARSE_KST;
#pragma unroll
        for (unsigned kk = 0; kk < Q4_HD / 16u; ++kk) {
            const unsigned w0 = *reinterpret_cast<const unsigned*>(r0 + kk * 16u + t4 * 4u), w1 = *reinterpret_cast<const unsigned*>(r1 + kk * 16u + t4 * 4u);
            const unsigned a[4] = {q4_e4m3x2_h((unsigned short)w0), q4_e4m3x2_h((unsigned short)w1), q4_e4m3x2_h((unsigned short)(w0 >> 16)),
                                   q4_e4m3x2_h((unsigned short)(w1 >> 16))};
            q4_mma16816(sc, a, qf[2u * kk], qf[2u * kk + 1u]);
        }
    }
    // sc[0], sc[1]: slot s0, heads 2 t4 and 2 t4 + 1; sc[2], sc[3]: slot s0 + 8.
    const unsigned s0 = warp * 16u + gq;
    float v[4];
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned s = s0 + (e >> 1) * 8u;
        v[e] = s < nslot ? sc[e] * kss[s] * scale : -INFINITY;
    }
    float m0 = fmaxf(v[0], v[2]), m1 = fmaxf(v[1], v[3]);
    for (int o = 4; o < 32; o <<= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
    }
    if (gq == 0u) { wred[warp][2u * t4] = m0; wred[warp][2u * t4 + 1u] = m1; }
    __syncthreads();
    if (threadIdx.x < SPARSE_HG) {   // running max; alph rescales what the earlier splits left
        const float mo = mh[threadIdx.x];
        const float mn = fmaxf(mo, fmaxf(fmaxf(wred[0][threadIdx.x], wred[1][threadIdx.x]), fmaxf(wred[2][threadIdx.x], wred[3][threadIdx.x])));
        alph[threadIdx.x] = mo == -INFINITY ? 0.0f : expf(mo - mn);
        mh[threadIdx.x] = mn;
    }
    __syncthreads();
    float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (unsigned e = 0; e < 4u; ++e) {
        const unsigned hh = 2u * t4 + (e & 1u), s = s0 + (e >> 1) * 8u;
        const __half ph = __float2half_rn(v[e] == -INFINITY ? 0.0f : expf(v[e] - mh[hh]));
        pt[hh][s] = ph;
        if (e & 1u) l1 += __half2float(ph); else l0 += __half2float(ph);
    }
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();   // every warp is done with wred (maxima), with its QK reads of kb, and has written its p
    {
        // The split's V, transposed, into the buffer K held: word (w 8 + i) % 16 of 32 slots per lane.
        const unsigned w = threadIdx.x >> 5, l = threadIdx.x & 31u;
        uint4 vr[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            // Lane l loads slot 2 t + (l & 1) + 8 ((l >> 1) & 1) of its 16 (t = (l >> 2) & 3): the transposed words hold the slots in
            // the permuted order.
            const u64 rv = rows[(tk >> 4) * 32u + (l & 16u) + 2u * ((l >> 2) & 3u) + (l & 1u) + 8u * ((l >> 1) & 1u)];
            vr[i] = rv != ~0ull ? *reinterpret_cast<const uint4*>(vc + rv * Q4_HD + (tk & 15u) * 16u) : make_uint4(0u, 0u, 0u, 0u);
        }
        // Lanes 4 q .. 4 q + 3 hold slots 4 q .. + 3 (of 32); lane 4 q + r collects word r (dims 4 r .. + 3 of the 16) of the four
        // and stores, per dim, the four slots' bytes as one word.
        const unsigned r = l & 3u, lb = l & ~3u;
        auto pick = [](const uint4& v, unsigned j) { return j == 0u ? v.x : j == 1u ? v.y : j == 2u ? v.z : v.w; };
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned tk = w * 8u + i;
            unsigned x[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                // Round k: send word (r - k) & 3 (what lane (r - k) & 3 wants), take word r of lane (r + k) & 3.
                const unsigned got = __shfl_sync(0xffffffffu, pick(vr[i], (r - k) & 3u), lb | ((r + k) & 3u));
                const unsigned s = (r + k) & 3u;
                x[0] = s == 0u ? got : x[0];
                x[1] = s == 1u ? got : x[1];
                x[2] = s == 2u ? got : x[2];
                x[3] = s == 3u ? got : x[3];
            }
            const unsigned lo01 = __byte_perm(x[0], x[1], 0x5140u), lo23 = __byte_perm(x[2], x[3], 0x5140u);
            const unsigned hi01 = __byte_perm(x[0], x[1], 0x7362u), hi23 = __byte_perm(x[2], x[3], 0x7362u);
            const unsigned sv = (tk >> 4) * 32u + lb, d0 = (tk & 15u) * 16u + 4u * r;
            *reinterpret_cast<unsigned*>(vt + (d0 + 0u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 1u) * SPARSE_VST + sv) = __byte_perm(lo01, lo23, 0x7632u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 2u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x5410u);
            *reinterpret_cast<unsigned*>(vt + (d0 + 3u) * SPARSE_VST + sv) = __byte_perm(hi01, hi23, 0x7632u);
        }
    }
    __syncthreads();   // vt is complete
    if (gq == 0u) { wred[warp][2u * t4] = l0; wred[warp][2u * t4 + 1u] = l1; }
    {
        const float a0 = alph[2u * t4], a1 = alph[(2u * t4 + 1u) & (SPARSE_HG - 1u)];
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) { o[mi][0] *= a0; o[mi][1] *= a1; o[mi][2] *= a0; o[mi][3] *= a1; }
    }
    // diagnostic: no PV
    __syncthreads();   // wred holds this split's L partials
    if (threadIdx.x < SPARSE_HG)
        lrun[threadIdx.x] = fmaf(lrun[threadIdx.x], alph[threadIdx.x], (wred[0][threadIdx.x] + wred[1][threadIdx.x]) + (wred[2][threadIdx.x] + wred[3][threadIdx.x]));
    }
    // o[mi][0], o[mi][1]: dim (4 warp + mi) 16 + gq, heads 2 t4 and 2 t4 + 1; o[mi][2], o[mi][3]: dim + 8.
#pragma unroll
    for (unsigned e = 0; e < 2u; ++e) {
        const unsigned hh = 2u * t4 + e;
        if (hh >= hg) continue;
        float* out = part + (((u64)z * heads + g * hg + hh) * max_groups + gi) * (Q4_HD + 2);
#pragma unroll
        for (unsigned mi = 0; mi < 4u; ++mi) {
            const unsigned d = (warp * 4u + mi) * 16u + gq;
            out[2 + d] = o[mi][e];
            out[2 + d + 8u] = o[mi][2u + e];
        }
    }
    __syncthreads();
    if (threadIdx.x < hg) {
        float* out = part + (((u64)z * heads + g * hg + threadIdx.x) * max_groups + gi) * (Q4_HD + 2);
        out[0] = mh[threadIdx.x];
        out[1] = lrun[threadIdx.x];
    }
}

// Q4-21 (ASTRAL_Q4_ATTN_NS): astral_q4_attn_sparse_merge over the groups of ns splits astral_q4_attn_sparse8_mma_g leaves.
// grid = (heads, T), 256 threads.
extern "C" __global__ void astral_q4_attn_sparse_merge_g(const float* __restrict__ part, float* __restrict__ out, const int* __restrict__ nkept,
                                                         const int* __restrict__ pos_p, unsigned c, unsigned capacity, unsigned max_groups,
                                                         unsigned ns) { PDL_WAIT();
    const unsigned h = blockIdx.x, z = blockIdx.y, heads = gridDim.x;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned n_g = min((sparse_splits((unsigned)nkept[z], (pos + 1u) / c, c, pos) + ns - 1u) / ns, max_groups);
    const float* p = part + ((u64)z * heads + h) * max_groups * (Q4_HD + 2);
    float M = -INFINITY;
    for (unsigned s = 0; s < n_g; ++s) M = fmaxf(M, p[(u64)s * (Q4_HD + 2)]);
    for (unsigned d = threadIdx.x; d < Q4_HD; d += blockDim.x) {
        float L = 0.0f, acc = 0.0f;
        for (unsigned s = 0; s < n_g; ++s) {
            const float* ps = p + (u64)s * (Q4_HD + 2);
            const float f = ps[0] == -INFINITY ? 0.0f : expf(ps[0] - M);
            L = fmaf(ps[1], f, L);
            acc = fmaf(ps[2 + d], f, acc);
        }
        out[((u64)z * heads + h) * Q4_HD + d] = acc / L;
    }
}
// Q4-21 (opt-in ASTRAL_Q4_IDX_MMA=1, launches of more than 16 tokens; P1): astral_q4_idx_score on tensor cores. A block scores
// 64 query rows of the group against 64 block keys: per index head the 64 x 64 dot products by mma.m16n8k16 (queries and keys
// rounded to f16, f32 sums), relu, summed over the heads in order, then divided by sqrt(idim). idim 128. Each thread issues all
// its loads of a tile before it stores any. grid = (ceil(nbmax / 64), ceil(rows / 64)), 128 threads.
#define IDXM_LD 136
extern "C" __global__ void __launch_bounds__(128) astral_q4_idx_score_mma(const float* __restrict__ qi, const float* __restrict__ bkeys,
                                                                          float* __restrict__ scores, const int* __restrict__ pos_p,
                                                                          unsigned ih, unsigned idim, unsigned c, unsigned nbmax,
                                                                          unsigned t0, unsigned rows) { PDL_WAIT();
    __shared__ __align__(16) __half qs[64 * IDXM_LD];
    __shared__ __align__(16) __half ksm[64 * IDXM_LD];
    const unsigned r0 = blockIdx.y * 64u, b0 = blockIdx.x * 64u;
    if (r0 >= rows) return;
    const unsigned rn = min(64u, rows - r0);
    const unsigned p0 = (unsigned)pos_p[0] + t0;
    // The tile's last row sees the most blocks.
    if (b0 >= min((p0 + r0 + rn) / c, nbmax)) return;
    {
        float4 v[16];
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 128u * i, key = idx >> 5, c4 = idx & 31u;
            v[i] = b0 + key < nbmax ? *reinterpret_cast<const float4*>(bkeys + (u64)(b0 + key) * 128u + c4 * 4u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned idx = threadIdx.x + 128u * i, key = idx >> 5, c4 = idx & 31u;
            __half2* d = reinterpret_cast<__half2*>(ksm + key * IDXM_LD + c4 * 4u);
            d[0] = __floats2half2_rn(v[i].x, v[i].y);
            d[1] = __floats2half2_rn(v[i].z, v[i].w);
        }
    }
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, gq = lane >> 2, t4 = lane & 3u;
    float sum[8][4];
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.0f;
    for (unsigned h = 0; h < ih; ++h) {
        __syncthreads();   // the previous head's queries are consumed
        {
            float4 v[16];
#pragma unroll
            for (unsigned i = 0; i < 16u; ++i) {
                const unsigned idx = threadIdx.x + 128u * i, row = idx >> 5, c4 = idx & 31u;
                v[i] = row < rn ? *reinterpret_cast<const float4*>(qi + ((u64)(t0 + r0 + row) * ih + h) * 128u + c4 * 4u) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (unsigned i = 0; i < 16u; ++i) {
                const unsigned idx = threadIdx.x + 128u * i, row = idx >> 5, c4 = idx & 31u;
                __half2* d = reinterpret_cast<__half2*>(qs + row * IDXM_LD + c4 * 4u);
                d[0] = __floats2half2_rn(v[i].x, v[i].y);
                d[1] = __floats2half2_rn(v[i].z, v[i].w);
            }
        }
        __syncthreads();
        float acc[8][4];
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
#pragma unroll
        for (unsigned k0 = 0; k0 < 128u; k0 += 16u) {
            const __half* qa = qs + (warp * 16u + gq) * IDXM_LD + k0 + t4 * 2u;
            const unsigned a[4] = {*reinterpret_cast<const unsigned*>(qa), *reinterpret_cast<const unsigned*>(qa + 8u * IDXM_LD),
                                   *reinterpret_cast<const unsigned*>(qa + 8u), *reinterpret_cast<const unsigned*>(qa + 8u * IDXM_LD + 8u)};
#pragma unroll
            for (unsigned n = 0; n < 8u; ++n) {
                const __half* kb = ksm + (n * 8u + gq) * IDXM_LD + k0 + t4 * 2u;
                q4_mma16816(acc[n], a, *reinterpret_cast<const unsigned*>(kb), *reinterpret_cast<const unsigned*>(kb + 8u));
            }
        }
#pragma unroll
        for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e) sum[n][e] += fmaxf(acc[n][e], 0.0f);
    }
    const float scale = sqrtf((float)idim);
#pragma unroll
    for (unsigned n = 0; n < 8u; ++n)
#pragma unroll
        for (unsigned e = 0; e < 4u; ++e) {
            const unsigned row = warp * 16u + gq + (e >> 1) * 8u, b = b0 + n * 8u + t4 * 2u + (e & 1u), t = r0 + row;
            if (row < rn && b < nbmax && b < (p0 + t + 1u) / c) scores[(u64)t * nbmax + b] = sum[n][e] / scale;
        }
}

// grid = (heads, T), 256 threads.
template <bool TB>
__device__ __forceinline__ void astral_q4_attn_sparse_merge_b(const float* __restrict__ part, float* __restrict__ out, const int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned capacity, unsigned max_splits) {
    const unsigned h = blockIdx.x, z = blockIdx.y, heads = gridDim.x;
    const unsigned pos = min(row_pos<TB>(pos_p, z), capacity - 1u);
    const unsigned n_splits = min(sparse_splits((unsigned)nkept[z], (pos + 1u) / c, c, pos), max_splits);
    const float* p = part + ((u64)z * heads + h) * max_splits * (Q4_HD + 2);
    float M = -INFINITY;
    for (unsigned s = 0; s < n_splits; ++s) M = fmaxf(M, p[(u64)s * (Q4_HD + 2)]);
    for (unsigned d = threadIdx.x; d < Q4_HD; d += blockDim.x) {
        float L = 0.0f, acc = 0.0f;
        for (unsigned s = 0; s < n_splits; ++s) {
            const float* ps = p + (u64)s * (Q4_HD + 2);
            const float f = ps[0] == -INFINITY ? 0.0f : expf(ps[0] - M);
            L = fmaf(ps[1], f, L);
            acc = fmaf(ps[2 + d], f, acc);
        }
        out[((u64)z * heads + h) * Q4_HD + d] = acc / L;
    }
}
extern "C" __global__ void astral_q4_attn_sparse_merge(const float* __restrict__ part, float* __restrict__ out, const int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned capacity, unsigned max_splits) { PDL_WAIT();
    astral_q4_attn_sparse_merge_b<false>(part, out, nkept, pos_p, c, capacity, max_splits);
}
// KV-3: rows of a rows table.
extern "C" __global__ void astral_q4_attn_sparse_merge_l(const float* __restrict__ part, float* __restrict__ out, const int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned capacity, unsigned max_splits) { PDL_WAIT();
    astral_q4_attn_sparse_merge_b<true>(part, out, nkept, pos_p, c, capacity, max_splits);
}
// ASTRAL_Q4_ATTN_FUSE=1: astral_q4_attn_sparse8_l, _sparse_merge_l and astral_q4_mul_sigmoid (gate: the rows' gates) in one launch, the same
// bits: of a head's splits the one that ends last (cnt[z heads + h], back at 0 afterwards) merges them, reading them through L2.
// grid = (heads, max_splits, T), 128 threads, max_splits <= 64.
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8_fused_l(const float* __restrict__ q, const u8* __restrict__ kc, const u8* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs, float* __restrict__ part, const int* __restrict__ kept, const int* __restrict__ nkept, unsigned K, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, float scale, unsigned c, unsigned capacity, unsigned max_splits, float* __restrict__ out, const float* __restrict__ gate, unsigned* __restrict__ cnt) { PDL_WAIT();
    __shared__ unsigned last;
    __shared__ float ms[64], ls[64];
    const unsigned h = blockIdx.x, z = blockIdx.z, tid = threadIdx.x;
    const unsigned pos = min(row_pos<true>(pos_p, z), capacity - 1u);
    const unsigned n = min(sparse_splits((unsigned)nkept[z], (pos + 1u) / c, c, pos), max_splits);
    if (blockIdx.y >= n) return;
    astral_q4_attn_sparse8_b<true>(q, kc, vc, ks, vs, part, kept, nkept, K, pos_p, heads, kvh, scale, c, capacity, max_splits);
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(cnt + z * heads + h, 1u) == n - 1u ? 1u : 0u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const float* p = part + ((u64)z * heads + h) * max_splits * (Q4_HD + 2);
    if (tid < n) { ms[tid] = __ldcg(p + (u64)tid * (Q4_HD + 2)); ls[tid] = __ldcg(p + (u64)tid * (Q4_HD + 2) + 1); }
    __syncthreads();
    float M = -INFINITY;
    for (unsigned s = 0; s < n; ++s) M = fmaxf(M, ms[s]);
    float L = 0.0f, acc[2] = {0.0f, 0.0f};
    for (unsigned s = 0; s < n; ++s) {
        const float f = ms[s] == -INFINITY ? 0.0f : expf(ms[s] - M);
        const float* ps = p + (u64)s * (Q4_HD + 2) + 2 + tid;
        L = fmaf(ls[s], f, L);
        acc[0] = fmaf(__ldcg(ps), f, acc[0]);
        acc[1] = fmaf(__ldcg(ps + 128), f, acc[1]);
    }
    const u64 at = ((u64)z * heads + h) * Q4_HD + tid;
    out[at] = acc[0] / L * sigm(gate[at]);
    out[at + 128] = acc[1] / L * sigm(gate[at + 128]);
    if (tid == 0) cnt[z * heads + h] = 0u;
}

// ---------------------------------------------------------------------------------------------
// MoE (Q4-08). Router: softmax over E logits (f32), the top k (higher probability first, the
// lower expert on ties), weights renormalised over the k when norm != 0. One warp per token,
// E <= 1024. ids, w: [t][k].
extern "C" __global__ void astral_q4_router(const float* __restrict__ logits, unsigned E, unsigned k, unsigned norm, int* __restrict__ ids,
                                            float* __restrict__ w) { PDL_WAIT();
    const unsigned t = blockIdx.x, lane = threadIdx.x;
    const float* l = logits + (u64)t * E;
    float mx = -INFINITY;
    for (unsigned e = lane; e < E; e += 32u) mx = fmaxf(mx, l[e]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float z = 0.0f;
    for (unsigned e = lane; e < E; e += 32u) z += expf(l[e] - mx);
    z = warp_sum(z);
    unsigned taken = 0u;   // bit j: this lane's expert lane + 32 j is already picked (E <= 1024)
    float wsum = 0.0f, wv[16];
    int iv[16];
    for (unsigned r = 0; r < k && r < 16u; ++r) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (unsigned e = lane, j = 0; e < E; e += 32u, ++j) {
            if (taken & (1u << j)) continue;
            const float v = l[e];
            if (v > bv || (v == bv && (int)e < bi)) { bv = v; bi = (int)e; }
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
    if (lane == 0) {
        for (unsigned r = 0; r < k && r < 16u; ++r) {
            ids[(u64)t * k + r] = iv[r];
            w[(u64)t * k + r] = norm ? wv[r] / wsum : wv[r];
        }
    }
}
