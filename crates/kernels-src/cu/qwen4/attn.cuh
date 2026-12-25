// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of qwen4.cu, which includes it in order.

// Attention over the kept positions (head_dim 256): the kept blocks' c positions each, then the
// tail [nb c, p]. Splits of SPARSE_SB kept blocks (SPARSE_SB c positions); the split after the
// last block split holds the tail. grid = (heads, max_splits, T), 4 warps, one warp per key at a
// time (lane = 8 dims), online softmax per warp, merged per block into
// part[t][h][split] = {m, l, acc[256]}; astral_q4_attn_sparse_merge combines the splits.
#define Q4_HD 256
#define SPARSE_SB 16
__device__ __forceinline__ unsigned sparse_splits(unsigned nk, unsigned nb, unsigned c, unsigned pos) {
    return (nk + SPARSE_SB - 1u) / SPARSE_SB + ((pos + 1u > nb * c) ? 1u : 0u);
}
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse(const float* __restrict__ q, const __half* __restrict__ kc,
                                                                        const __half* __restrict__ vc, float* __restrict__ part,
                                                                        const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                        unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                        unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                        unsigned max_splits) { PDL_WAIT();
    const unsigned h = blockIdx.x, sp = blockIdx.y, z = blockIdx.z;
    const unsigned g = h / (heads / kvh);
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    if (sp >= sparse_splits(nk, nb, c, pos) || sp >= max_splits) return;
    const int* kb = kept + (u64)z * K;
    // Slots of this split: kept blocks [sp SB, sp SB + SB) x c positions, or the tail.
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned width = kvh * Q4_HD;
    const float* qh = q + ((u64)z * heads + h) * Q4_HD + lane * 8u;
    float qv[8];
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) qv[d] = qh[d];
    float m = -INFINITY, l = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned s = warp; s < nslot; s += 4u) {
        const unsigned j = tail ? nb * c + s : (unsigned)kb[sp * SPARSE_SB + s / c] * c + s % c;
        const uint4 kr = *reinterpret_cast<const uint4*>(kc + (u64)j * width + (u64)g * Q4_HD + lane * 8u);
        const uint4 vr = *reinterpret_cast<const uint4*>(vc + (u64)j * width + (u64)g * Q4_HD + lane * 8u);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&kr);
        const __half2* vh2 = reinterpret_cast<const __half2*>(&vr);
        float sc = 0.0f;
#pragma unroll
        for (unsigned d = 0; d < 4; ++d) {
            const float2 kk = __half22float2(kh2[d]);
            sc = fmaf(qv[2 * d], kk.x, sc);
            sc = fmaf(qv[2 * d + 1], kk.y, sc);
        }
        sc = warp_sum(sc) * scale;
        const float mx = fmaxf(m, sc);
        const float cf = expf(m - mx), p = expf(sc - mx);
        l = l * cf + p;
#pragma unroll
        for (unsigned d = 0; d < 4; ++d) {
            const float2 vv = __half22float2(vh2[d]);
            acc[2 * d] = fmaf(p, vv.x, acc[2 * d] * cf);
            acc[2 * d + 1] = fmaf(p, vv.y, acc[2 * d + 1] * cf);
        }
        m = mx;
    }
    __shared__ float wm[4], wl[4], wacc[4][Q4_HD];
    if (lane == 0) { wm[warp] = m; wl[warp] = l; }
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) wacc[warp][lane * 8u + d] = acc[d];
    __syncthreads();
    const float M = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    float* out = part + (((u64)z * heads + h) * max_splits + sp) * (Q4_HD + 2);
    for (unsigned d = threadIdx.x; d < Q4_HD; d += blockDim.x) {
        float a = 0.0f;
        for (unsigned w = 0; w < 4; ++w) a = fmaf(wacc[w][d], wm[w] == -INFINITY ? 0.0f : expf(wm[w] - M), a);
        out[2 + d] = a;
    }
    if (threadIdx.x == 0) {
        float L = 0.0f;
        for (unsigned w = 0; w < 4; ++w) L = fmaf(wl[w], wm[w] == -INFINITY ? 0.0f : expf(wm[w] - M), L);
        out[0] = M;
        out[1] = L;
    }
}
// Q4-17b (opt-in ASTRAL_Q4_KV=fp8): QSA K / V in FP8 E4M3 with one f32 scale per (position, kv head) = amax / 448 of
// that row's head (Inkling's KV8 rule, so nothing saturates): bytes [capacity][kvh][256], scales [capacity][kvh].
__device__ float block_absmax(float v) {
    __shared__ float part[32];
    __shared__ float total;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = lane < (blockDim.x >> 5) ? part[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (lane == 0) total = t;
    }
    __syncthreads();
    return total;
}
// Four e4m3 (byte i = element i) to f32, exactly (through cvt.rn.f16x2.e4m3x2).
__device__ __forceinline__ float4 q4_e4m3x4(unsigned w) {
    const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xffffu), __NV_E4M3)));
    const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16), __NV_E4M3)));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
// astral_qw_attn_prep with the K and V rows stored in FP8: q and gate as there (bit for bit); a K or V row of a head is
// divided by its scale and rounded to e4m3 (satfinite, nearest).
template <bool TB>
__device__ __forceinline__ void astral_q4_attn_prep8_b(const float* __restrict__ qg, const float* __restrict__ k, const float* __restrict__ v, unsigned row_stride, const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ q_out, float* __restrict__ gate_out, u8* __restrict__ kc, u8* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, unsigned hd, unsigned rot, float theta, float eps, unsigned capacity) {
    const unsigned job = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const unsigned pos = min(row_pos<TB>(pos_p, t), capacity - 1u);
    __shared__ float xs[512];
    const bool is_v = job >= heads + kvh;
    unsigned h;
    float r;
    if (is_v) {
        h = job - heads - kvh;
        r = v[(u64)t * row_stride + (u64)h * hd + i];
    } else {
        const bool is_k = job >= heads;
        h = is_k ? job - heads : job;
        const float x = is_k ? k[(u64)t * row_stride + (u64)h * hd + i] : qg[(u64)t * row_stride + (u64)h * 2u * hd + i];
        if (!is_k) gate_out[((u64)t * heads + h) * hd + i] = qg[(u64)t * row_stride + (u64)h * 2u * hd + hd + i];
        const float inv = rsqrtf(block_sum(x * x) / (float)hd + eps);
        const float y = x * inv * (is_k ? kn[i] : qn[i]);
        xs[i] = y;
        __syncthreads();
        r = y;
        if (i < rot) {
            const unsigned half = rot / 2u, f = i % half;
            const float inv_freq = powf(theta, -2.0f * (float)f / (float)rot);
            float sn, cs;
            sincosf((float)pos * inv_freq, &sn, &cs);
            r = i < half ? y * cs - xs[i + half] * sn : y * cs + xs[i - half] * sn;
        }
        if (!is_k) {
            q_out[((u64)t * heads + h) * hd + i] = r;
            return;
        }
    }
    const float amax = block_absmax(fabsf(r));
    const float inv_s = amax > 0.0f ? 448.0f / amax : 0.0f;
    const u64 row = (u64)pos * kvh + h;
    row_ptr<TB>(is_v ? vc : kc, pos_p, t)[row * hd + i] = (u8)__nv_cvt_float_to_fp8(r * inv_s, __NV_SATFINITE, __NV_E4M3);
    if (i == 0) row_ptr<TB>(is_v ? vs : ks, pos_p, t)[row] = amax / 448.0f;
}
extern "C" __global__ void astral_q4_attn_prep8(const float* __restrict__ qg, const float* __restrict__ k, const float* __restrict__ v, unsigned row_stride, const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ q_out, float* __restrict__ gate_out, u8* __restrict__ kc, u8* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, unsigned hd, unsigned rot, float theta, float eps, unsigned capacity) { PDL_WAIT();
    astral_q4_attn_prep8_b<false>(qg, k, v, row_stride, qn, kn, q_out, gate_out, kc, vc, ks, vs, pos_p, heads, kvh, hd, rot, theta, eps, capacity);
}
// KV-3: rows of a rows table.
extern "C" __global__ void astral_q4_attn_prep8_l(const float* __restrict__ qg, const float* __restrict__ k, const float* __restrict__ v, unsigned row_stride, const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ q_out, float* __restrict__ gate_out, u8* __restrict__ kc, u8* __restrict__ vc, float* __restrict__ ks, float* __restrict__ vs, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, unsigned hd, unsigned rot, float theta, float eps, unsigned capacity) { PDL_WAIT();
    astral_q4_attn_prep8_b<true>(qg, k, v, row_stride, qn, kn, q_out, gate_out, kc, vc, ks, vs, pos_p, heads, kvh, hd, rot, theta, eps, capacity);
}
// astral_q4_attn_sparse on FP8 K / V: a lane reads 8 bytes of K and of V; a key's score is the dot product with the
// decoded bytes times the row's K scale (then the softmax scale), and its weight on V is p times the row's V scale.
// With power-of-two scales and values exact in f16 the outputs equal astral_q4_attn_sparse's bit for bit.
template <bool TB>
__device__ __forceinline__ void astral_q4_attn_sparse8_b(const float* __restrict__ q, const u8* __restrict__ kc, const u8* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs, float* __restrict__ part, const int* __restrict__ kept, const int* __restrict__ nkept, unsigned K, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, float scale, unsigned c, unsigned capacity, unsigned max_splits) {
    const unsigned h = blockIdx.x, sp = blockIdx.y, z = blockIdx.z;
    const unsigned g = h / (heads / kvh);
    const unsigned pos = min(row_pos<TB>(pos_p, z), capacity - 1u);
    if (TB) {
        kc = row_ptr<TB>(kc, pos_p, z);
        vc = row_ptr<TB>(vc, pos_p, z);
        ks = row_ptr<TB>(ks, pos_p, z);
        vs = row_ptr<TB>(vs, pos_p, z);
    }
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    if (sp >= sparse_splits(nk, nb, c, pos) || sp >= max_splits) return;
    const int* kb = kept + (u64)z * K;
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const float* qh = q + ((u64)z * heads + h) * Q4_HD + lane * 8u;
    float qv[8];
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) qv[d] = qh[d];
    float m = -INFINITY, l = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned s = warp; s < nslot; s += 4u) {
        const unsigned j = tail ? nb * c + s : (unsigned)kb[sp * SPARSE_SB + s / c] * c + s % c;
        const u64 row = (u64)j * kvh + g;
        const uint2 kr = *reinterpret_cast<const uint2*>(kc + row * Q4_HD + lane * 8u);
        const uint2 vr = *reinterpret_cast<const uint2*>(vc + row * Q4_HD + lane * 8u);
        const float4 k0 = q4_e4m3x4(kr.x), k1 = q4_e4m3x4(kr.y);
        const float kk[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        float sc = 0.0f;
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) sc = fmaf(qv[d], kk[d], sc);
        sc = warp_sum(sc) * ks[row] * scale;
        const float mx = fmaxf(m, sc);
        const float cf = expf(m - mx), p = expf(sc - mx);
        l = l * cf + p;
        const float pv = p * vs[row];
        const float4 v0 = q4_e4m3x4(vr.x), v1 = q4_e4m3x4(vr.y);
        const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) acc[d] = fmaf(pv, vv[d], acc[d] * cf);
        m = mx;
    }
    __shared__ float wm[4], wl[4], wacc[4][Q4_HD];
    if (lane == 0) { wm[warp] = m; wl[warp] = l; }
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) wacc[warp][lane * 8u + d] = acc[d];
    __syncthreads();
    const float M = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    float* out = part + (((u64)z * heads + h) * max_splits + sp) * (Q4_HD + 2);
    for (unsigned d = threadIdx.x; d < Q4_HD; d += blockDim.x) {
        float a = 0.0f;
        for (unsigned w = 0; w < 4; ++w) a = fmaf(wacc[w][d], wm[w] == -INFINITY ? 0.0f : expf(wm[w] - M), a);
        out[2 + d] = a;
    }
    if (threadIdx.x == 0) {
        float L = 0.0f;
        for (unsigned w = 0; w < 4; ++w) L = fmaf(wl[w], wm[w] == -INFINITY ? 0.0f : expf(wm[w] - M), L);
        out[0] = M;
        out[1] = L;
    }
}
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8(const float* __restrict__ q, const u8* __restrict__ kc, const u8* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs, float* __restrict__ part, const int* __restrict__ kept, const int* __restrict__ nkept, unsigned K, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, float scale, unsigned c, unsigned capacity, unsigned max_splits) { PDL_WAIT();
    astral_q4_attn_sparse8_b<false>(q, kc, vc, ks, vs, part, kept, nkept, K, pos_p, heads, kvh, scale, c, capacity, max_splits);
}
// KV-3: rows of a rows table.
extern "C" __global__ void __launch_bounds__(128) astral_q4_attn_sparse8_l(const float* __restrict__ q, const u8* __restrict__ kc, const u8* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs, float* __restrict__ part, const int* __restrict__ kept, const int* __restrict__ nkept, unsigned K, const int* __restrict__ pos_p, unsigned heads, unsigned kvh, float scale, unsigned c, unsigned capacity, unsigned max_splits) { PDL_WAIT();
    astral_q4_attn_sparse8_b<true>(q, kc, vc, ks, vs, part, kept, nkept, K, pos_p, heads, kvh, scale, c, capacity, max_splits);
}
// M4-D: astral_q4_attn_sparse8 for all the heads of one KV head (at most 8, c at most 4). grid = (kvh, max_splits, T),
// 128 x (heads / kvh) threads. The split's K / V bytes and scales are staged in shared memory once; warp 4 hh + w then
// does exactly what warp w of astral_q4_attn_sparse8's block for head g (heads / kvh) + hh does (slots w, w + 4, ...,
// the same operations in the same order), reading the bytes from shared memory, and the head's 128 threads merge its 4
// warps as there. The outputs are bit for bit astral_q4_attn_sparse8's; each KV row is read from L2 once per KV head
// instead of once per head.
#define SPARSE_HG 8
extern "C" __global__ void __launch_bounds__(1024) astral_q4_attn_sparse8_g(const float* __restrict__ q, const u8* __restrict__ kc,
                                                                           const u8* __restrict__ vc, const float* __restrict__ ks,
                                                                           const float* __restrict__ vs, float* __restrict__ part,
                                                                           const int* __restrict__ kept, const int* __restrict__ nkept,
                                                                           unsigned K, const int* __restrict__ pos_p, unsigned heads,
                                                                           unsigned kvh, float scale, unsigned c, unsigned capacity,
                                                                           unsigned max_splits) { PDL_WAIT();
    // K bytes then V bytes of up to SPARSE_SB x 4 slots; after the slots are read, the warps' accumulators.
    __shared__ __align__(16) float sm[SPARSE_HG * 4 * Q4_HD];
    __shared__ float kss[SPARSE_SB * 4], vss[SPARSE_SB * 4], wm[SPARSE_HG][4], wl[SPARSE_HG][4];
    const unsigned g = blockIdx.x, sp = blockIdx.y, z = blockIdx.z, hg = heads / kvh;
    const unsigned pos = min((unsigned)pos_p[0] + z, capacity - 1u);
    const unsigned nb = (pos + 1u) / c, nk = (unsigned)nkept[z];
    const unsigned bsplits = (nk + SPARSE_SB - 1u) / SPARSE_SB;
    if (sp >= sparse_splits(nk, nb, c, pos) || sp >= max_splits) return;
    const int* kb = kept + (u64)z * K;
    const bool tail = sp == bsplits;
    const unsigned nslot = tail ? pos + 1u - nb * c : min(SPARSE_SB, nk - sp * SPARSE_SB) * c;
    u8* kbuf = reinterpret_cast<u8*>(sm);
    u8* vbuf = kbuf + SPARSE_SB * 4u * Q4_HD;
    for (unsigned i = threadIdx.x; i < nslot * 64u; i += blockDim.x) {   // per slot: 32 8-byte words of K, then 32 of V
        const unsigned s = i >> 6, isv = (i >> 5) & 1u, wd = i & 31u;
        const unsigned j = tail ? nb * c + s : (unsigned)kb[sp * SPARSE_SB + s / c] * c + s % c;
        const u64 row = (u64)j * kvh + g;
        *reinterpret_cast<uint2*>((isv ? vbuf : kbuf) + s * Q4_HD + wd * 8u) = *reinterpret_cast<const uint2*>((isv ? vc : kc) + row * Q4_HD + wd * 8u);
        if (wd == 0u) (isv ? vss : kss)[s] = (isv ? vs : ks)[row];
    }
    __syncthreads();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, w = warp & 3u, hh = warp >> 2;
    const unsigned h = g * hg + hh;
    const float* qh = q + ((u64)z * heads + h) * Q4_HD + lane * 8u;
    float qv[8];
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) qv[d] = qh[d];
    float m = -INFINITY, l = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned s = w; s < nslot; s += 4u) {
        const uint2 kr = *reinterpret_cast<const uint2*>(kbuf + s * Q4_HD + lane * 8u);
        const uint2 vr = *reinterpret_cast<const uint2*>(vbuf + s * Q4_HD + lane * 8u);
        const float4 k0 = q4_e4m3x4(kr.x), k1 = q4_e4m3x4(kr.y);
        const float kk[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        float sc = 0.0f;
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) sc = fmaf(qv[d], kk[d], sc);
        sc = warp_sum(sc) * kss[s] * scale;
        const float mx = fmaxf(m, sc);
        const float cf = expf(m - mx), p = expf(sc - mx);
        l = l * cf + p;
        const float pv = p * vss[s];
        const float4 v0 = q4_e4m3x4(vr.x), v1 = q4_e4m3x4(vr.y);
        const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (unsigned d = 0; d < 8; ++d) acc[d] = fmaf(pv, vv[d], acc[d] * cf);
        m = mx;
    }
    __syncthreads();   // every warp is done with the K / V bytes: sm now holds the accumulators [hh][w][256]
    float* wacc = sm + hh * 4u * Q4_HD;
    if (lane == 0) { wm[hh][w] = m; wl[hh][w] = l; }
#pragma unroll
    for (unsigned d = 0; d < 8; ++d) wacc[w * Q4_HD + lane * 8u + d] = acc[d];
    __syncthreads();
    const unsigned ti = threadIdx.x & 127u;
    const float M = fmaxf(fmaxf(wm[hh][0], wm[hh][1]), fmaxf(wm[hh][2], wm[hh][3]));
    float* out = part + (((u64)z * heads + h) * max_splits + sp) * (Q4_HD + 2);
    for (unsigned d = ti; d < Q4_HD; d += 128u) {
        float a = 0.0f;
        for (unsigned u = 0; u < 4; ++u) a = fmaf(wacc[u * Q4_HD + d], wm[hh][u] == -INFINITY ? 0.0f : expf(wm[hh][u] - M), a);
        out[2 + d] = a;
    }
    if (ti == 0) {
        float L = 0.0f;
        for (unsigned u = 0; u < 4; ++u) L = fmaf(wl[hh][u], wm[hh][u] == -INFINITY ? 0.0f : expf(wm[hh][u] - M), L);
        out[0] = M;
        out[1] = L;
    }
}
