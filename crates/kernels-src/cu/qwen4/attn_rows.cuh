// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of qwen4.cu, which includes it in order.

// ASTRAL_Q4_ATTN_SHARE=1: astral_q4_attn_sparse8_fused_l for 8 heads per KV head and c = 4, the same bits. A block takes a split for all heads of a
// KV head: each K and V byte is read and decoded once instead of once per head, every load is issued before the first is used, and the
// scores (all 64 slots x 8 heads) come before the sums. What decides the bits is kept: a score is each lane's chain over 8 dims, then
// warp_sum's tree (rs_level); the online softmax runs over slots w, w + 4, .. for w < 4; the four chains, then the splits, are merged in order.
// grid = (kvh, max_splits, T), 256 threads, max_splits <= 64, K a multiple of 16. cnt: a counter per row and KV head, 0 between launches.
#define ASH_H 8
#define ASH_N 64
__device__ __forceinline__ float2 q4_e4m3x2_f(unsigned w) {
    return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3)));
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_attn_sparse8_share_l(const float* __restrict__ q, const u8* __restrict__ kc, const u8* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs, float* __restrict__ part, const int* __restrict__ kept, const int* __restrict__ nkept, unsigned K, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, float scale, unsigned c, unsigned capacity, unsigned max_splits, float* __restrict__ out, const float* __restrict__ gate, unsigned* __restrict__ cnt) { PDL_WAIT();
    __shared__ __align__(16) float qs[ASH_H * Q4_HD];
    __shared__ float sc[ASH_H][ASH_N], em[ASH_H][4];
    __shared__ float2 cp[ASH_H][ASH_N], kv[ASH_N], ml[ASH_H];
    __shared__ unsigned last;
    const unsigned g = blockIdx.x, sp = blockIdx.y, z = blockIdx.z, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned pos = min(row_pos<true>(pos_p, z), capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned n = min(sparse_splits(nk, nb, c, pos), max_splits);
    if (sp >= n) return;
    kc = row_ptr<true>(kc, pos_p, z);
    vc = row_ptr<true>(vc, pos_p, z);
    ks = row_ptr<true>(ks, pos_p, z);
    vs = row_ptr<true>(vs, pos_p, z);
    const bool tail = sp == (nk + SPARSE_SB - 1u) / SPARSE_SB;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    const unsigned w = lane & 3u, dg = warp * 8u + (lane >> 2);   // of the sums: a chain of slots and 4 dims
    const u64 h0 = (u64)z * heads + g * ASH_H;
    {
        int b[SPARSE_SB];
        const int4* kb = reinterpret_cast<const int4*>(kept + (u64)z * K + sp * SPARSE_SB);
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            const int4 v = tail ? make_int4((int)nb, (int)nb, (int)nb, (int)nb) : kb[i];
            b[4 * i] = v.x; b[4 * i + 1] = v.y; b[4 * i + 2] = v.z; b[4 * i + 3] = v.w;
        }
        auto row_of = [&](unsigned s, unsigned bs) { return ((u64)bs * c + (s & 3u)) * kvh + g; };
        // The K of the warp's 8 slots, the V of the lane's 16, the queries and the scales: all issued here.
        uint2 kr[8];
        unsigned vr[16];
        const int2 b2 = tail ? make_int2((int)nb, (int)nb) : *reinterpret_cast<const int2*>(kept + (u64)z * K + sp * SPARSE_SB + warp * 2u);
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            const unsigned s = warp * 8u + j;
            kr[j] = s < nslot ? *reinterpret_cast<const uint2*>(kc + row_of(s, (unsigned)(j < 4u ? b2.x : b2.y)) * Q4_HD + lane * 8u) : make_uint2(0u, 0u);
        }
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned s = 4u * i + w;
            vr[i] = s < nslot ? *reinterpret_cast<const unsigned*>(vc + row_of(s, (unsigned)b[i]) * Q4_HD + dg * 4u) : 0u;
        }
        const float4* qg = reinterpret_cast<const float4*>(q + h0 * Q4_HD);
        const float4 q0 = qg[tid], q1 = qg[tid + 256u];
        float2 sk = make_float2(0.0f, 0.0f);
        if (tid < nslot) {
            const u64 row = tail ? ((u64)nb * c + tid) * kvh + g : ((u64)(unsigned)kept[(u64)z * K + sp * SPARSE_SB + (tid >> 2)] * c + (tid & 3u)) * kvh + g;
            sk = make_float2(ks[row], vs[row]);
        }
        reinterpret_cast<float4*>(qs)[tid] = q0;
        reinterpret_cast<float4*>(qs)[tid + 256u] = q1;
        if (tid < ASH_N) kv[tid] = sk;
        __syncthreads();
        // Scores: a pass of a warp is 8 heads x 4 slots.
#pragma unroll
        for (unsigned ps = 0; ps < 2u; ++ps) {
            float v[32];
#pragma unroll
            for (unsigned i = 0; i < 32u; ++i) v[i] = 0.0f;
#pragma unroll
            for (unsigned d = 0; d < 4u; ++d) {
                float2 kk[4], qq[ASH_H];
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) kk[j] = q4_e4m3x2_f((d < 2u ? kr[ps * 4u + j].x : kr[ps * 4u + j].y) >> (16u * (d & 1u)));
#pragma unroll
                for (unsigned h = 0; h < ASH_H; ++h) qq[h] = *reinterpret_cast<const float2*>(qs + h * Q4_HD + lane * 8u + d * 2u);
#pragma unroll
                for (unsigned h = 0; h < ASH_H; ++h)
#pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) v[h * 4u + j] = fmaf(qq[h].y, kk[j].y, fmaf(qq[h].x, kk[j].x, v[h * 4u + j]));
            }
            rs_level<16>(v, lane);
            rs_level<8>(v, lane);
            rs_level<4>(v, lane);
            rs_level<2>(v, lane);
            rs_level<1>(v, lane);
            const unsigned s = warp * 8u + ps * 4u + (lane & 3u);
            sc[lane >> 2][s] = v[0] * kv[s].x * scale;
        }
        __syncthreads();
        // The online softmax of the 32 chains (head, w), and the merge of a head's four.
        if (warp == 0u) {
            const unsigned h = lane >> 2;
            float m = -INFINITY, l = 0.0f;
#pragma unroll
            for (unsigned i = 0; i < 16u; ++i) {
                const unsigned s = 4u * i + w;
                if (s < nslot) {
                    const float x = sc[h][s];
                    const float mx = fmaxf(m, x);
                    const float cf = expf(m - mx), p = expf(x - mx);
                    l = l * cf + p;
                    cp[h][s] = make_float2(cf, p * kv[s].y);
                    m = mx;
                }
            }
            float M = m;
            M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
            M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
            const float e = m == -INFINITY ? 0.0f : expf(m - M);
            float L = 0.0f;
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) L = fmaf(__shfl_sync(0xffffffffu, l, (lane & 28u) + i), __shfl_sync(0xffffffffu, e, (lane & 28u) + i), L);
            em[h][w] = e;
            if (w == 0u) ml[h] = make_float2(M, L);
        }
        __syncthreads();
        float acc[ASH_H][4];
#pragma unroll
        for (unsigned h = 0; h < ASH_H; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            const unsigned s = 4u * i + w;
            if (s >= nslot) continue;
            const float2 a = q4_e4m3x2_f(vr[i]), d = q4_e4m3x2_f(vr[i] >> 16);
#pragma unroll
            for (unsigned h = 0; h < ASH_H; ++h) {
                const float2 t = cp[h][s];
                acc[h][0] = fmaf(t.y, a.x, acc[h][0] * t.x);
                acc[h][1] = fmaf(t.y, a.y, acc[h][1] * t.x);
                acc[h][2] = fmaf(t.y, d.x, acc[h][2] * t.x);
                acc[h][3] = fmaf(t.y, d.y, acc[h][3] * t.x);
            }
        }
        // Lane w of four holds chain w of 4 dims; it ends with dim w of the four chains.
        float2* pml = reinterpret_cast<float2*>(part + (u64)gridDim.z * heads * max_splits * Q4_HD);
#pragma unroll
        for (unsigned h = 0; h < ASH_H; ++h) {
            const bool b1 = (w & 2u) != 0u, b0 = (w & 1u) != 0u;
            const float k0 = b1 ? acc[h][2] : acc[h][0], k1 = b1 ? acc[h][3] : acc[h][1];
            const float r0 = __shfl_xor_sync(0xffffffffu, b1 ? acc[h][0] : acc[h][2], 2), r1 = __shfl_xor_sync(0xffffffffu, b1 ? acc[h][1] : acc[h][3], 2);
            const float own = b0 ? k1 : k0, far = b0 ? r1 : r0;                                                        // chains w, w ^ 2
            const float own1 = __shfl_xor_sync(0xffffffffu, b0 ? k0 : k1, 1), far1 = __shfl_xor_sync(0xffffffffu, b0 ? r0 : r1, 1);   // w ^ 1, w ^ 3
            const float lo0 = b1 ? far : own, lo1 = b1 ? far1 : own1, hi0 = b1 ? own : far, hi1 = b1 ? own1 : far1;       // by bit 1, then bit 0
            float a = fmaf(b0 ? lo1 : lo0, em[h][0], 0.0f);
            a = fmaf(b0 ? lo0 : lo1, em[h][1], a);
            a = fmaf(b0 ? hi1 : hi0, em[h][2], a);
            a = fmaf(b0 ? hi0 : hi1, em[h][3], a);
            part[((h0 + h) * max_splits + sp) * Q4_HD + dg * 4u + w] = a;
        }
        if (tid < ASH_H) pml[(h0 + tid) * max_splits + sp] = ml[tid];
        __threadfence();
        __syncthreads();
        if (tid == 0u) last = atomicAdd(cnt + z * kvh + g, 1u) == n - 1u ? 1u : 0u;
        __syncthreads();
        if (!last) return;
        __threadfence();
        for (unsigned i = tid; i < ASH_H * n; i += 256u) cp[i / n][i % n] = __ldcg(pml + (h0 + i / n) * max_splits + i % n);
        __syncthreads();
    }
    const unsigned grp = tid & 63u;
#pragma unroll
    for (unsigned t = 0; t < 2u; ++t) {
        const unsigned h = 4u * t + (tid >> 6);
        float M = -INFINITY, L = 0.0f;
        for (unsigned s = 0; s < n; ++s) M = fmaxf(M, cp[h][s].x);
        const float4* p = reinterpret_cast<const float4*>(part + (h0 + h) * max_splits * Q4_HD) + grp;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (unsigned s0 = 0; s0 < n; s0 += 8u) {
            float4 x[8];
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) x[j] = s0 + j < n ? __ldcg(p + (u64)(s0 + j) * (Q4_HD / 4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) {
                if (s0 + j >= n) continue;
                const float2 v = cp[h][s0 + j];
                const float f = v.x == -INFINITY ? 0.0f : expf(v.x - M);
                L = fmaf(v.y, f, L);
                a.x = fmaf(x[j].x, f, a.x);
                a.y = fmaf(x[j].y, f, a.y);
                a.z = fmaf(x[j].z, f, a.z);
                a.w = fmaf(x[j].w, f, a.w);
            }
        }
        const u64 at = (h0 + h) * Q4_HD + grp * 4u;
        const float4 gv = *reinterpret_cast<const float4*>(gate + at);
        *reinterpret_cast<float4*>(out + at) = make_float4(a.x / L * sigm(gv.x), a.y / L * sigm(gv.y), a.z / L * sigm(gv.z), a.w / L * sigm(gv.w));
    }
    if (tid == 0u) cnt[z * kvh + g] = 0u;
}
