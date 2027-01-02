// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of qwen4.cu, which includes it in order.

// L1 (v3.0.422, ASTRAL_Q4_DRAFT_ATTN2=1): astral_q4d_attn in two launches with its arithmetic. Block (w, t, kv) runs
// warp w of astral_q4d_attn's block (t, h) for every query head h of KV head kv, one warp each (heads / kv_heads <= 8),
// and keeps that warp's (m, l, acc) in part ([nblk][heads][Q4D_WARPS][Q4D_PS]); astral_q4d_attn_merge merges the
// Q4D_WARPS partials of each (t, h) in astral_q4d_attn's order. A warp loads and scores Q4D_U of its keys before their
// (serial) softmax updates, so the loads and the shuffle sums overlap instead of each key waiting on the last.
#define Q4D_PS (4 + Q4D_HD)
#define Q4D_U 8
template <bool TB>
__device__ __forceinline__ void q4d_attn_part_b(const float* __restrict__ q, unsigned q_stride, const float* kc, const float* vc, float* __restrict__ part,
                                                const int* __restrict__ pos_p, unsigned heads, unsigned kv_heads, unsigned window, unsigned rows, float scale) {
    const unsigned warp = blockIdx.x, t = blockIdx.y, kh = blockIdx.z, lane = threadIdx.x & 31u;
    const unsigned g = heads / kv_heads;
    if ((threadIdx.x >> 5) >= g) return;
    const unsigned h = kh * g + (threadIdx.x >> 5), kvw = kv_heads * Q4D_HD;
    const int hi = (int)row_pos<TB>(pos_p, t) + 1;
    const int lo = max(0, hi - (int)window);
    kc = row_ptr<TB>(kc, pos_p, t);
    vc = row_ptr<TB>(vc, pos_p, t);
    const float4 qv = *reinterpret_cast<const float4*>(q + (u64)t * q_stride + h * Q4D_HD + lane * 4);
    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    // Q4D_U keys of the warp at a time: their loads and scores first (none depends on the running max), then the
    // updates in key order, each as astral_q4d_attn's.
    for (int key = lo + (int)warp; key < hi; key += Q4D_WARPS * Q4D_U) {
        float4 kk[Q4D_U], vv[Q4D_U];
        float sj[Q4D_U];
#pragma unroll
        for (int j = 0; j < Q4D_U; j++) {
            const int kj = key + j * Q4D_WARPS;
            kk[j] = vv[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kj < hi) {
                const u64 off = (u64)((unsigned)kj % rows) * kvw + kh * Q4D_HD + lane * 4;
                kk[j] = *reinterpret_cast<const float4*>(kc + off);
                vv[j] = *reinterpret_cast<const float4*>(vc + off);
            }
        }
#pragma unroll
        for (int j = 0; j < Q4D_U; j++) sj[j] = warp_sum(qv.x * kk[j].x + qv.y * kk[j].y + qv.z * kk[j].z + qv.w * kk[j].w) * scale;
#pragma unroll
        for (int j = 0; j < Q4D_U; j++) {
            if (key + j * Q4D_WARPS >= hi) break;
            const float s = sj[j];
            const float4 v = vv[j];
            const float mn = fmaxf(m, s);
            const float corr = expf(m - mn), p = expf(s - mn);
            l = l * corr + p;
            a0 = a0 * corr + p * v.x;
            a1 = a1 * corr + p * v.y;
            a2 = a2 * corr + p * v.z;
            a3 = a3 * corr + p * v.w;
            m = mn;
        }
    }
    float* pr = part + (((u64)t * heads + h) * Q4D_WARPS + warp) * Q4D_PS;
    if (lane == 0) {
        pr[0] = m;
        pr[1] = l;
    }
    *reinterpret_cast<float4*>(pr + 4 + lane * 4) = make_float4(a0, a1, a2, a3);
}

extern "C" __global__ void __launch_bounds__(256) astral_q4d_attn_part(const float* __restrict__ q, unsigned q_stride, const float* __restrict__ kc,
                                                                  const float* __restrict__ vc, float* __restrict__ part, const int* __restrict__ pos_p,
                                                                  unsigned heads, unsigned kv_heads, unsigned window, unsigned rows, float scale) { PDL_WAIT();
    q4d_attn_part_b<false>(q, q_stride, kc, vc, part, pos_p, heads, kv_heads, window, rows, scale);
}
extern "C" __global__ void __launch_bounds__(256) astral_q4d_attn_part_l(const float* __restrict__ q, unsigned q_stride, const float* kc, const float* vc,
                                                                    float* __restrict__ part, const int* __restrict__ tab, unsigned heads, unsigned kv_heads,
                                                                    unsigned window, unsigned rows, float scale) { PDL_WAIT();
    q4d_attn_part_b<true>(q, q_stride, kc, vc, part, tab, heads, kv_heads, window, rows, scale);
}
extern "C" __global__ void __launch_bounds__(Q4D_HD) astral_q4d_attn_merge(const float* __restrict__ part, float* __restrict__ out, unsigned heads) { PDL_WAIT();
    const unsigned t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* pr = part + ((u64)t * heads + h) * Q4D_WARPS * Q4D_PS;
    float mm = -INFINITY;
    for (int w = 0; w < Q4D_WARPS; w++) mm = fmaxf(mm, pr[w * Q4D_PS]);
    float num = 0.0f, den = 0.0f;
    for (int w = 0; w < Q4D_WARPS; w++) {
        const float mw = pr[w * Q4D_PS];
        if (mw == -INFINITY) continue;
        const float c = expf(mw - mm);
        num += c * pr[w * Q4D_PS + 4 + d];
        den += c * pr[w * Q4D_PS + 1];
    }
    out[(u64)t * heads * Q4D_HD + h * Q4D_HD + d] = den > 0.0f ? num / den : 0.0f;
}
// ASTRAL_Q4_DRAFT_ATTN_TC=1: the draft's attention with each key read once for all rows and heads. Block (c, kv) takes 64 keys, those from 64 c of
// the union of a conversation's windows (rows of one conversation have consecutive positions), as f16 in shared memory; warp w makes the
// scores of heads 2 w and 2 w + 1 of KV head kv for the 8 rows with mma.m16n8k16 (queries, keys and values rounded to f16, f32 sums), masks a
// row's keys to its window, and with p = exp(s - m), rounded to f16, the partial sums of p V. Partials: [row][head][c][m, l, -, -, 128 sums];
// astral_q4d_attn_tc_merge adds a head's together. Conversations one after the other. grid = (ceil((window + 7) / 64), kv_heads), 128 threads,
// 8 heads per KV head, 8 rows, at most 64 blocks of keys. Other roundings than astral_q4d_attn_part's: only the drafts depend on them.
extern "C" __global__ void __launch_bounds__(128) astral_q4d_attn_tc_l(const float* __restrict__ q, unsigned q_stride, const float* kc, const float* vc,
                                                                       float* __restrict__ part, const int* __restrict__ tab, unsigned heads, unsigned kv_heads,
                                                                       unsigned window, unsigned ring, float scale) { PDL_WAIT();
    // Rows of 68 and 37 words: the reads of a fragment's 8 rows fall in distinct banks (nearly), the writes of vt's columns in 8.
    __shared__ __align__(16) __half ks[64][Q4D_HD + 8], vt[Q4D_HD][64 + 10];
    const unsigned c = blockIdx.x, nc = gridDim.x, kh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, lr = lane >> 2, lc = lane & 3u;
    const unsigned kvw = kv_heads * Q4D_HD, h0 = kh * 8u + 2u * warp;
    const RowT* rt = reinterpret_cast<const RowT*>(tab);
    unsigned aq[Q4D_HD / 16][4];
    {
        const float* qr = q + (u64)lr * q_stride + h0 * Q4D_HD + 2u * lc;
        float2 x[Q4D_HD / 16][4];
#pragma unroll
        for (unsigned s = 0; s < Q4D_HD / 16; ++s)
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e) x[s][e] = *reinterpret_cast<const float2*>(qr + 16u * s + (e & 1u) * Q4D_HD + (e >> 1) * 8u);
#pragma unroll
        for (unsigned s = 0; s < Q4D_HD / 16; ++s)
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e) aq[s][e] = q4_h2u(__floats2half2_rn(x[s][e].x, x[s][e].y));
    }
    for (unsigned u = 0; u < KV3_ROWS;) {
        unsigned end = u + 1u;
        while (end < KV3_ROWS && rt[end].seg == rt[u].seg) ++end;
        const unsigned p0 = rt[u].pos, hi = p0 + (end - u), k0 = (p0 + 1u > window ? p0 + 1u - window : 0u) + c * 64u;
        const bool mine = lr >= u && lr < end;
        float* pr = part + (((u64)lr * heads + h0) * nc + c) * Q4D_PS;
        if (k0 >= hi) {
            if (mine && lc == 0u) pr[0] = pr[nc * Q4D_PS] = -INFINITY;
        } else {
            const float* kb = reinterpret_cast<const float*>(rt[u].base + reinterpret_cast<u64>(kc)) + kh * Q4D_HD + lane * 4u;
            const float* vb = reinterpret_cast<const float*>(rt[u].base + reinterpret_cast<u64>(vc)) + kh * Q4D_HD + lane * 4u;
            float4 k[16], v[16];
#pragma unroll
            for (unsigned j = 0; j < 16u; ++j) {
                const unsigned key = k0 + 2u * warp + (j & 1u) + 8u * (j >> 1);
                k[j] = v[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (key < hi) {
                    const u64 at = (u64)(key % ring) * kvw;
                    k[j] = *reinterpret_cast<const float4*>(kb + at);
                    v[j] = *reinterpret_cast<const float4*>(vb + at);
                }
            }
            __syncthreads();
#pragma unroll
            for (unsigned j = 0; j < 16u; ++j) {
                const unsigned i = 2u * warp + (j & 1u) + 8u * (j >> 1);
                *reinterpret_cast<uint2*>(&ks[i][lane * 4u]) = make_uint2(q4_h2u(__floats2half2_rn(k[j].x, k[j].y)), q4_h2u(__floats2half2_rn(k[j].z, k[j].w)));
                if (j & 1u) {   // the values of two keys next to each other
                    *reinterpret_cast<unsigned*>(&vt[lane * 4u][i - 1u]) = q4_h2u(__floats2half2_rn(v[j - 1u].x, v[j].x));
                    *reinterpret_cast<unsigned*>(&vt[lane * 4u + 1u][i - 1u]) = q4_h2u(__floats2half2_rn(v[j - 1u].y, v[j].y));
                    *reinterpret_cast<unsigned*>(&vt[lane * 4u + 2u][i - 1u]) = q4_h2u(__floats2half2_rn(v[j - 1u].z, v[j].z));
                    *reinterpret_cast<unsigned*>(&vt[lane * 4u + 3u][i - 1u]) = q4_h2u(__floats2half2_rn(v[j - 1u].w, v[j].w));
                }
            }
            __syncthreads();
            // The scores: a lane has row lr of both heads and the keys 8 j + 2 lc and + 1.
            const unsigned top = p0 + (lr - u) + 1u, low = top > window ? top - window : 0u;
            float s[8][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) {
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (unsigned x = 0; x < Q4D_HD / 16; ++x)
                    q4_mma16816(d, aq[x], *reinterpret_cast<const unsigned*>(&ks[8u * j + lr][16u * x + 2u * lc]), *reinterpret_cast<const unsigned*>(&ks[8u * j + lr][16u * x + 8u + 2u * lc]));
#pragma unroll
                for (unsigned e = 0; e < 4u; ++e) {
                    const unsigned key = k0 + 8u * j + 2u * lc + (e & 1u);
                    s[j][e] = mine && key < top && key >= low ? d[e] * scale : -INFINITY;
                    m[e >> 1] = fmaxf(m[e >> 1], s[j][e]);
                }
            }
#pragma unroll
            for (unsigned e = 0; e < 2u; ++e) {
                m[e] = fmaxf(m[e], __shfl_xor_sync(0xffffffffu, m[e], 1));
                m[e] = fmaxf(m[e], __shfl_xor_sync(0xffffffffu, m[e], 2));
            }
            unsigned p[8][2];
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j)
#pragma unroll
                for (unsigned e = 0; e < 2u; ++e) {
                    const float a = s[j][2u * e], b = s[j][2u * e + 1u];
                    const __half2 h = __floats2half2_rn(a == -INFINITY ? 0.0f : expf(a - m[e]), b == -INFINITY ? 0.0f : expf(b - m[e]));
                    const float2 f = __half22float2(h);
                    l[e] += f.x + f.y;
                    p[j][e] = q4_h2u(h);
                }
#pragma unroll
            for (unsigned e = 0; e < 2u; ++e) {
                l[e] += __shfl_xor_sync(0xffffffffu, l[e], 1);
                l[e] += __shfl_xor_sync(0xffffffffu, l[e], 2);
            }
            if (mine && lc == 0u) {
                *reinterpret_cast<float2*>(pr) = make_float2(m[0], l[0]);
                *reinterpret_cast<float2*>(pr + nc * Q4D_PS) = make_float2(m[1], l[1]);
            }
#pragma unroll
            for (unsigned n = 0; n < Q4D_HD / 8; ++n) {
                float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (unsigned x = 0; x < 4u; ++x) {
                    const unsigned a[4] = {p[2u * x][0], p[2u * x][1], p[2u * x + 1u][0], p[2u * x + 1u][1]};
                    q4_mma16816(o, a, *reinterpret_cast<const unsigned*>(&vt[8u * n + lr][16u * x + 2u * lc]), *reinterpret_cast<const unsigned*>(&vt[8u * n + lr][16u * x + 8u + 2u * lc]));
                }
                if (mine) {
                    *reinterpret_cast<float2*>(pr + 4u + 8u * n + 2u * lc) = make_float2(o[0], o[1]);
                    *reinterpret_cast<float2*>(pr + nc * Q4D_PS + 4u + 8u * n + 2u * lc) = make_float2(o[2], o[3]);
                }
            }
        }
        u = end;
    }
}
// grid = (rows, heads), 128 threads, nc <= 64 partials a head.
extern "C" __global__ void __launch_bounds__(Q4D_HD) astral_q4d_attn_tc_merge(const float* __restrict__ part, float* __restrict__ out, unsigned heads, unsigned nc) { PDL_WAIT();
    __shared__ float ms[64], ls[64];
    const unsigned t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float* pr = part + ((u64)t * heads + h) * nc * Q4D_PS;
    if (d < nc) {
        const float2 x = *reinterpret_cast<const float2*>(pr + d * Q4D_PS);
        ms[d] = x.x;
        ls[d] = x.y;
    }
    __syncthreads();
    float mm = -INFINITY;
    for (unsigned c = 0; c < nc; ++c) mm = fmaxf(mm, ms[c]);
    float num = 0.0f, den = 0.0f;
    for (unsigned c = 0; c < nc; c += 8u) {
        float x[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) x[i] = c + i < nc && ms[c + i] != -INFINITY ? pr[(c + i) * Q4D_PS + 4u + d] : 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i)
            if (c + i < nc && ms[c + i] != -INFINITY) {
                const float f = expf(ms[c + i] - mm);
                num = fmaf(f, x[i], num);
                den = fmaf(f, ls[c + i], den);
            }
    }
    out[((u64)t * heads + h) * Q4D_HD + d] = den > 0.0f ? num / den : 0.0f;
}

// L1 (v3.0.422, ASTRAL_Q4_DRAFT_VOCAB): the draft's candidates over a subset of the LM head's rows back to token ids,
// ids[i] = map[ids[i]] for ids[i] in [0, m).
extern "C" __global__ void astral_q4d_remap(int* __restrict__ ids, const int* __restrict__ map, unsigned n, unsigned m) { PDL_WAIT();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int v = ids[i];
    if (v >= 0 && (unsigned)v < m) ids[i] = map[v];
}

// Requantise Q8_0 rows ([n][k] int8 values, [n][k / 32] f16 scales; k % 32 == 0) to six-bit two's complement
// ([n][3 k / 4]: k / 2 bytes of low nibbles then k / 4 bytes of high bit pairs, matching astral_quant::pack_q6_rows)
// and updated f16 scales. Four consecutive lanes handle one 32-weight block (8 weights per lane).
extern "C" __global__ void __launch_bounds__(256) astral_q4d_q8_to_q6(const u8* __restrict__ in_qs, const __half* __restrict__ in_aux,
                                                                     u8* __restrict__ out_qs, __half* __restrict__ out_aux,
                                                                     unsigned n, unsigned k) { PDL_WAIT();
    const u64 blocks_per_row = (u64)(k >> 5);
    const u64 total_blocks = (u64)n * blocks_per_row;
    const u64 tid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 blk = tid >> 2;
    const unsigned g = (unsigned)(tid & 3u);
    uint2 w = make_uint2(0u, 0u);
    unsigned amax = 0u;
    if (blk < total_blocks) {
        w = *reinterpret_cast<const uint2*>(in_qs + blk * 32u + g * 8u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned byte = (j < 4 ? (w.x >> (8 * j)) : (w.y >> (8 * (j - 4)))) & 0xffu;
            const int iv = (int)(signed char)byte;
            const unsigned av = (unsigned)(iv < 0 ? -iv : iv);
            amax = amax > av ? amax : av;
        }
    }
    amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (blk >= total_blocks) return;
    const float x = __fdiv_rn(31.0f, (float)(amax > 1u ? amax : 1u));
    unsigned lo32 = 0u;
    unsigned hi16 = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned byte = (j < 4 ? (w.x >> (8 * j)) : (w.y >> (8 * (j - 4)))) & 0xffu;
        const int iv = (int)(signed char)byte;
        const int qv = (int)roundf(__fmul_rn((float)iv, x));
        const unsigned u = (unsigned)qv & 0x3fu;
        lo32 |= (u & 0xfu) << (4 * j);
        hi16 |= (u >> 4) << (2 * j);
    }
    const u64 row = blk / blocks_per_row;
    const unsigned col_blk = (unsigned)(blk - row * blocks_per_row);
    u8* row_out = out_qs + row * ((u64)(k >> 2) * 3u);
    reinterpret_cast<unsigned*>(row_out)[4u * col_blk + g] = lo32;
    reinterpret_cast<u16*>(row_out + (k >> 1))[4u * col_blk + g] = (u16)hi16;
    if (g == 0u) {
        out_aux[blk] = __float2half_rn(__fdiv_rn(__half2float(in_aux[blk]), x));
    }
}

// Q4-17R: L2 weight read-ahead (after NInfer's weight_read_ahead). A side stream reads the given
// spans of 128-byte lines through L2 only (one word of every 32-byte sector), so the kernels that
// come to them find them in L2. Launches alternate between two lanes and take turns by `turn`:
// one that sees a later launch started stops. Reads only; the sink store keeps the loads.
#define Q4_AHEAD_SPANS 16
struct Q4AheadSpans { u64 data[Q4_AHEAD_SPANS]; long long lines[Q4_AHEAD_SPANS]; };
extern "C" __global__ void __launch_bounds__(128) astral_q4_read_ahead(Q4AheadSpans s, int count, unsigned* turn, unsigned id, unsigned* sink) {
    const long long step = (long long)gridDim.x * blockDim.x;
    const long long self = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (self == 0) asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(turn), "r"(id) : "memory");
    unsigned acc = 0, poll = 0;
    bool yield = false;
    for (int i = 0; i < count && !yield; ++i) {
        const u8* base = reinterpret_cast<const u8*>(s.data[i]);
        for (long long w = self; w < s.lines[i]; w += step) {
            if ((poll++ & 3u) == 0u) {
                unsigned seen;
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(seen) : "l"(turn));
                if (((seen - id) & 63u) - 1u < 31u) { yield = true; break; }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) acc ^= __ldcg(reinterpret_cast<const unsigned*>(base + w * 128 + 32 * r));
        }
    }
    if (acc == 0x9E3779B9u) *sink = acc;
}
