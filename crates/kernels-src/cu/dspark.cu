// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//
// Inkling 2 DSpark speculative decoding: the checkpoint's draft model (`mtp.safetensors`) and
// the verify-side bookkeeping. The draft runs a block of `nblk` tokens (anchor + masks) through
// a small dense transformer that attends to K/V built from mixed target hidden states, then a
// recurrent Markov head picks the drafted tokens one by one. All activations are f32; the
// draft's KV cache is `[rows][kv_heads * 128]`, f32 or f16 (`half`), with rows indexed by
// position, or by position modulo `rows` for the sliding-window layers (`ring`).
// Parameter lists are mirrored by the launchers in crates/kernels/src/dspark.rs.

#include <cuda_fp16.h>

// Programmatic dependent launch (see inkling.cu): wait for the predecessor's results first.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#if !defined(ASTRAL_PDL_LATE)
#define PDL_WAIT() asm volatile("griddepcontrol.wait;\n griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#endif
#else
#define PDL_WAIT() do {} while (0)
#endif

typedef unsigned long long u64;

#define DSP_HD 128      // draft head dim
#define DSP_MAXG 4      // query heads per KV head handled by astral_dsp_attn

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ float block_sum(float v) {
    __shared__ float part[32];
    __shared__ float total;
    v = warp_sum(v);
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = lane < (blockDim.x >> 5) ? part[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) total = t;
    }
    __syncthreads();
    return total;
}

// int8 quantisation of one 32-value block held one value per lane (as inkling.cu's q8_store).
__device__ __forceinline__ void q8_store(float v, signed char* __restrict__ xq, float* __restrict__ xd, unsigned blk, unsigned lane,
                                         __half* __restrict__ xh) {
    if (xh) xh[blk * 32u + lane] = __float2half_rn(v);
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a * (1.0f / 127.0f);
    xq[blk * 32u + lane] = (signed char)(a == 0.0f ? 0 : __float2int_rn(v / d));
    if (lane == 0) xd[blk] = d;
}

// One block per row t: r = x + add (add optional), stored to res when given; y = rms_norm(r) * w
// (y optional) and quantised into (xq, xd, xh) when xq is given.
extern "C" __global__ void __launch_bounds__(1024) astral_dsp_add_rms_q8(
    const float* __restrict__ x, const float* __restrict__ add, float* res, const float* __restrict__ w, float* __restrict__ y,
    signed char* __restrict__ xq, float* __restrict__ xd, __half* __restrict__ xh, unsigned dim, float eps) { PDL_WAIT();
    const unsigned t = blockIdx.x;
    const u64 o = (u64)t * dim;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = x[o + i] + (add ? add[o + i] : 0.0f);
        if (res) res[o + i] = v;
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss) / (float)dim + eps);
    const unsigned lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    for (unsigned b = threadIdx.x >> 5; b < (dim >> 5); b += nw) {
        const unsigned i = b * 32u + lane;
        const float r = res ? res[o + i] : x[o + i] + (add ? add[o + i] : 0.0f);
        const float v = r * inv * w[i];
        if (y) y[o + i] = v;
        if (xq) q8_store(v, xq + o, xd + (o >> 5), b, lane, xh ? xh + o : nullptr);
    }
}

// One block per row: quantise row t of x (stride x_stride) into (xq, xd, xh), token-major.
extern "C" __global__ void __launch_bounds__(1024) astral_dsp_quant(const float* __restrict__ x, unsigned x_stride, signed char* __restrict__ xq,
                                                                    float* __restrict__ xd, __half* __restrict__ xh, unsigned dim) { PDL_WAIT();
    const unsigned t = blockIdx.x, lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    const u64 o = (u64)t * dim;
    for (unsigned b = threadIdx.x >> 5; b < (dim >> 5); b += nw) {
        const unsigned i = b * 32u + lane;
        q8_store(x[(u64)t * x_stride + i], xq + o, xd + (o >> 5), b, lane, xh ? xh + o : nullptr);
    }
}

// out[t][c] = sum_tap alpha[tap] * feat[tap * tap_stride + (row0 + t) * dim + c], with
// row0 = *row_p when given (else 0). Grid (ceil(dim / 256), ntok).
extern "C" __global__ void astral_dsp_mix4(const float* __restrict__ feat, u64 tap_stride, const int* __restrict__ row_p,
                                           float a0, float a1, float a2, float a3, float* __restrict__ out, unsigned dim) { PDL_WAIT();
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= dim) return;
    const u64 r = (u64)(t + (row_p ? (unsigned)max(row_p[0], 0) : 0u)) * dim + c;
    out[(u64)t * dim + c] = a0 * feat[r] + a1 * feat[tap_stride + r] + a2 * feat[2 * tap_stride + r] + a3 * feat[3 * tap_stride + r];
}

// Per (token t, head h) of 128 values at src[t * src_stride + h * 128]: optional RMSNorm with
// weight w, optional neox RoPE at position pos_p[pos_idx] + t (theta), written to dst row t
// (or, when to_cache, row = position clamped to rows - 1, or position % rows when ring; f16 when
// half) at column h * 128. Grid (ntok, heads), block 64.
__device__ __forceinline__ void head_prep_row(const float* s, const float* __restrict__ w, unsigned rope, int pos, float theta, float eps, float* o1, float* o2) {
    const unsigned i = threadIdx.x;
    float x1 = s[i], x2 = s[i + 64];
    if (w) {
        const float inv = rsqrtf(block_sum(x1 * x1 + x2 * x2) / (float)DSP_HD + eps);
        x1 *= inv * w[i];
        x2 *= inv * w[i + 64];
    }
    if (rope) {
        const float inv_freq = 1.0f / powf(theta, (float)(2 * i) / (float)DSP_HD);
        float sn, cs;
        sincosf((float)pos * inv_freq, &sn, &cs);
        const float r1 = x1 * cs - x2 * sn, r2 = x2 * cs + x1 * sn;
        x1 = r1;
        x2 = r2;
    }
    *o1 = x1;
    *o2 = x2;
}
extern "C" __global__ void __launch_bounds__(64) astral_dsp_head_prep(const float* src, unsigned src_stride, float* dst, unsigned dst_stride,
                                                                      const float* __restrict__ w, unsigned rope, const int* __restrict__ pos_p,
                                                                      unsigned pos_idx, unsigned to_cache, unsigned rows, float theta, float eps, unsigned ring,
                                                                      unsigned half) { PDL_WAIT();
    const unsigned t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos = pos_p[pos_idx] + (int)t;
    float x1, x2;
    head_prep_row(src + (u64)t * src_stride + h * DSP_HD, w, rope, pos, theta, eps, &x1, &x2);
    const unsigned p = (unsigned)max(pos, 0);
    const u64 row = to_cache ? (u64)(ring ? p % rows : min(p, rows - 1u)) : (u64)t;
    if (half) {
        __half* d = reinterpret_cast<__half*>(dst) + row * dst_stride + h * DSP_HD;
        d[i] = __float2half_rn(x1);
        d[i + 64] = __float2half_rn(x2);
        return;
    }
    float* d = dst + row * dst_stride + h * DSP_HD;
    d[i] = x1;
    d[i + 64] = x2;
}

// KV-3 (ASTRAL_Q4_LAZY_DRAFT): a row of a proposal or of the context rows written before it: its conversation's state (0: no such row),
// its position, and the row of the block its conversation's part begins at. Same layout as RowT of qwen4.cu.
// After the block's 8 rows and the context's: a float2 per block row, how its draft is drawn (df2_select_walk).
struct DrRow { u64 base; int pos; unsigned b0; };

// astral_dsp_head_prep with a position per row; with to_cache dst is the ring's offset in the row's conversation's state.
extern "C" __global__ void __launch_bounds__(64) astral_dsp_head_prep_l(const float* __restrict__ src, unsigned src_stride, u64 dst, unsigned dst_stride,
                                                                        const float* __restrict__ w, unsigned rope, const DrRow* __restrict__ tab,
                                                                        unsigned to_cache, unsigned rows, float theta, float eps) { PDL_WAIT();
    const unsigned t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const DrRow r = tab[t];
    if (r.base == 0) return;
    float x1, x2;
    head_prep_row(src + (u64)t * src_stride + h * DSP_HD, w, rope, r.pos, theta, eps, &x1, &x2);
    const u64 row = to_cache ? (u64)((unsigned)max(r.pos, 0) % rows) : (u64)t;
    float* d = reinterpret_cast<float*>(to_cache ? r.base + dst : dst) + row * dst_stride + h * DSP_HD;
    d[i] = x1;
    d[i + 64] = x2;
}

// Block attention of the draft: query t (of nblk) of KV head kh, for its `g` query heads, over
// keys [lo, L) where L = pos_p[pos_idx] + nblk (the block's end, at most capacity) and
// lo = L - window (0 = all); key j is cache row j, or j % rows when ring (f16 when half). The
// keys are visited in the same order either way. No causal mask inside the block. Grid (nblk, kv_heads), block DSP_ATT_WARPS warps (split the keys).
#define DSP_ATT_WARPS 16
extern "C" __global__ void __launch_bounds__(32 * DSP_ATT_WARPS) astral_dsp_attn(const float* __restrict__ q, unsigned q_stride, const float* __restrict__ kc,
                                                                  const float* __restrict__ vc, float* __restrict__ out, const int* __restrict__ pos_p,
                                                                  unsigned pos_idx, unsigned nblk, unsigned heads, unsigned kv_heads,
                                                                  unsigned window, float scale, unsigned capacity, unsigned rows,
                                                                  unsigned ring, unsigned half, unsigned row_shift) { PDL_WAIT();
    const unsigned t = blockIdx.x, kh = blockIdx.y, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned g = heads / kv_heads;
    const int L = min(pos_p[pos_idx] + (int)nblk, (int)capacity);
    // row_shift (DFlash2): query t's own window, lo = L - window + t (window = W + nblk - 1 gives
    // keys p > pos(t) - W, the sliding-window rule of the draft's training).
    const int lo = window ? max(0, L - (int)window + (row_shift ? (int)t : 0)) : 0;
    const unsigned kvw = kv_heads * DSP_HD;
    float qr[DSP_MAXG][4], m[DSP_MAXG], l[DSP_MAXG], acc[DSP_MAXG][4];
#pragma unroll
    for (unsigned j = 0; j < DSP_MAXG; j++) {
        m[j] = -INFINITY;
        l[j] = 0.0f;
        for (int e = 0; e < 4; e++) { acc[j][e] = 0.0f; qr[j][e] = 0.0f; }
        if (j < g) {
            const float4 v = *reinterpret_cast<const float4*>(q + (u64)t * q_stride + (kh * g + j) * DSP_HD + lane * 4);
            qr[j][0] = v.x * scale; qr[j][1] = v.y * scale; qr[j][2] = v.z * scale; qr[j][3] = v.w * scale;
        }
    }
    for (int key = lo + (int)warp; key < L; key += DSP_ATT_WARPS) {
        const u64 off = (u64)(ring ? (unsigned)key % rows : (unsigned)key) * kvw + kh * DSP_HD + lane * 4;
        float4 k, v;
        if (half) {
            const uint2 kr = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(kc) + off);
            const uint2 vr = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(vc) + off);
            const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x)), k23 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
            const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x)), v23 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
            k = make_float4(k01.x, k01.y, k23.x, k23.y);
            v = make_float4(v01.x, v01.y, v23.x, v23.y);
        } else {
            k = *reinterpret_cast<const float4*>(kc + off);
            v = *reinterpret_cast<const float4*>(vc + off);
        }
#pragma unroll
        for (unsigned j = 0; j < DSP_MAXG; j++) {
            if (j >= g) break;
            const float s = warp_sum(qr[j][0] * k.x + qr[j][1] * k.y + qr[j][2] * k.z + qr[j][3] * k.w);
            const float mn = fmaxf(m[j], s);
            const float corr = __expf(m[j] - mn), p = __expf(s - mn);
            l[j] = l[j] * corr + p;
            acc[j][0] = acc[j][0] * corr + p * v.x;
            acc[j][1] = acc[j][1] * corr + p * v.y;
            acc[j][2] = acc[j][2] * corr + p * v.z;
            acc[j][3] = acc[j][3] * corr + p * v.w;
            m[j] = mn;
        }
    }
    __shared__ float sm[DSP_ATT_WARPS][DSP_MAXG], sl[DSP_ATT_WARPS][DSP_MAXG], sacc[DSP_ATT_WARPS][DSP_MAXG][DSP_HD];
#pragma unroll
    for (unsigned j = 0; j < DSP_MAXG; j++) {
        if (j >= g) break;
        if (lane == 0) { sm[warp][j] = m[j]; sl[warp][j] = l[j]; }
        for (int e = 0; e < 4; e++) sacc[warp][j][lane * 4 + e] = acc[j][e];
    }
    __syncthreads();
    const unsigned d = threadIdx.x;  // the first 128 threads = head dim
    if (d >= DSP_HD) return;
    for (unsigned j = 0; j < g; j++) {
        float mm = -INFINITY;
        for (int w = 0; w < DSP_ATT_WARPS; w++) mm = fmaxf(mm, sm[w][j]);
        float num = 0.0f, den = 0.0f;
        for (int w = 0; w < DSP_ATT_WARPS; w++) {
            if (sm[w][j] == -INFINITY) continue;
            const float c = __expf(sm[w][j] - mm);
            num += c * sacc[w][j][d];
            den += c * sl[w][j];
        }
        out[(u64)t * heads * DSP_HD + (kh * g + j) * DSP_HD + d] = den > 0.0f ? num / den : 0.0f;
    }
}

// One block per row: act = silu(gate) * up over gu = [gate (n_ff) | up (n_ff)], quantised.
extern "C" __global__ void __launch_bounds__(1024) astral_dsp_swiglu_q8(const float* __restrict__ gu, unsigned n_ff, signed char* __restrict__ xq,
                                                                        float* __restrict__ xd, __half* __restrict__ xh) { PDL_WAIT();
    const unsigned t = blockIdx.x, lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    const float* g = gu + (u64)t * 2 * n_ff;
    const u64 o = (u64)t * n_ff;
    for (unsigned b = threadIdx.x >> 5; b < (n_ff >> 5); b += nw) {
        const unsigned i = b * 32u + lane;
        const float a = g[i], u = g[n_ff + i];
        q8_store(a / (1.0f + expf(-a)) * u, xq + o, xd + (o >> 5), b, lane, xh ? xh + o : nullptr);
    }
}

// Markov step input: x = [state (rank) | w1[prev] (rank)], state taken as 0 when first. Block = rank.
extern "C" __global__ void astral_dsp_markov_in(const float* __restrict__ state, const float* __restrict__ w1, const int* __restrict__ prev,
                                                unsigned vocab, unsigned first, float* __restrict__ x) { PDL_WAIT();
    const unsigned i = threadIdx.x, r = blockDim.x;
    const unsigned p = (unsigned)min(max(prev[0], 0), (int)vocab - 1);
    x[i] = first ? 0.0f : state[i];
    x[r + i] = w1[(u64)p * r + i];
}

// Markov gate: raw (3 * rank) += ch + cf + bias; g, c, o = split; state = sig(g) * state +
// (1 - sig(g)) * tanh(c) (state 0 when first); latent = tanh(o), quantised. Block = rank.
extern "C" __global__ void astral_dsp_markov_gate(const float* __restrict__ raw, const float* __restrict__ ch, const float* __restrict__ cf,
                                                  const float* __restrict__ bias, float* __restrict__ state, unsigned first,
                                                  signed char* __restrict__ xq, float* __restrict__ xd) { PDL_WAIT();
    const unsigned i = threadIdx.x, r = blockDim.x;
    const float g = raw[i] + ch[i] + cf[i] + bias[i];
    const float c = raw[r + i] + ch[r + i] + cf[r + i] + bias[r + i];
    const float o = raw[2 * r + i] + ch[2 * r + i] + cf[2 * r + i] + bias[2 * r + i];
    const float gate = 1.0f / (1.0f + expf(-g));
    const float s = first ? 0.0f : state[i];
    state[i] = gate * s + (1.0f - gate) * tanhf(c);
    q8_store(tanhf(o), xq, xd, i >> 5, i & 31u, nullptr);
}

// out[0] = argmax_i (y[i] + base[i] + fb[i]) over i < n. One block of 1024.
extern "C" __global__ void __launch_bounds__(1024) astral_dsp_add_argmax(const float* __restrict__ y, const float* __restrict__ base,
                                                                         const float* __restrict__ fb, unsigned n, int* __restrict__ out) { PDL_WAIT();
    __shared__ float bv[32];
    __shared__ unsigned bi[32];
    float best = -INFINITY;
    unsigned idx = 0xffffffffu;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = y[i] + base[i] + fb[i];
        if (v > best) { best = v; idx = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const unsigned oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
    }
    if ((threadIdx.x & 31u) == 0) { bv[threadIdx.x >> 5] = best; bi[threadIdx.x >> 5] = idx; }
    __syncthreads();
    if (threadIdx.x < 32) {
        best = threadIdx.x < (blockDim.x >> 5) ? bv[threadIdx.x] : -INFINITY;
        idx = threadIdx.x < (blockDim.x >> 5) ? bi[threadIdx.x] : 0xffffffffu;
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ob > best || (ob == best && oi < idx)) { best = ob; idx = oi; }
        }
        if (threadIdx.x == 0) out[0] = (int)idx;
    }
}

// Greedy acceptance after verifying token[0..=k] (anchor + k drafts) at positions pos[0]..:
// j = leading drafts equal to the target's picks; emits out = [j + 1, d_1..d_j, g_j];
// token[0] = g_j (the next anchor); info = [n, j, n + j + 1]; pos[0] = n + j + 1. One thread.
// With `forced` (diagnostics), the reference is a fixed sequence by position instead:
// forced[n + i] is the token that must follow, and its next token is emitted.
extern "C" __global__ void astral_dsp_accept(const int* __restrict__ next_all, int* __restrict__ token, unsigned k, int* __restrict__ out,
                                             int* __restrict__ info, int* __restrict__ pos, const int* __restrict__ forced) { PDL_WAIT();
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int n = pos[0];
    unsigned j = 0;
    if (forced) {
        while (j < k && token[j + 1] == forced[n + 1 + j]) j++;
    } else {
        while (j < k && token[j + 1] == next_all[j]) j++;
    }
    const int next = forced ? forced[n + 1 + j] : next_all[j];
    out[0] = (int)j + 1;
    for (unsigned i = 0; i < j; i++) out[1 + i] = token[1 + i];
    out[1 + j] = next;
    token[0] = next;
    info[0] = n;
    info[1] = (int)j;
    info[2] = n + (int)j + 1;
    pos[0] = n + (int)j + 1;
}

// Short-conv state rollback after verification: for each entry (state, hist, channels) of the
// table, the new state holds the last three inputs of [old state; hist rows 0..info[1]] (the
// accepted tokens, info[1] + 1 of them). Grid (ceil(max_channels / 256), entries).
extern "C" __global__ void astral_dsp_conv_commit(const u64* __restrict__ table, const int* __restrict__ info) { PDL_WAIT();
    const u64* e = table + 3 * blockIdx.y;
    float* state = reinterpret_cast<float*>(e[0]);
    const float* hist = reinterpret_cast<const float*>(e[1]);
    const unsigned ch = (unsigned)e[2];
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int n = info[1] + 1;
    float v[3];
#pragma unroll
    for (int i = 0; i < 3; i++) {
        const int t = n - 3 + i;
        v[i] = t >= 0 ? hist[(u64)t * ch + c] : state[c * 3 + (unsigned)(3 + t)];
    }
    state[c * 3 + 0] = v[0];
    state[c * 3 + 1] = v[1];
    state[c * 3 + 2] = v[2];
}

// ---------------------------------------------------------------------------------------------
// Multi-block argmax. Partial kernels leave each block's best (value, index) in part_v / part_i
// (row r at r * nparts); astral_dsp_argmax_fin reduces them to out[r]. Ties keep the lowest index.

__device__ __forceinline__ void best_merge(float& bv, unsigned& bi, float ov, unsigned oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

// Block-wide (value, index) reduction of 256 threads; thread 0 returns the result.
__device__ __forceinline__ void block_best(float& best, unsigned& idx) {
    __shared__ float sv[8];
    __shared__ unsigned si[8];
    for (int o = 16; o > 0; o >>= 1) best_merge(best, idx, __shfl_xor_sync(0xffffffffu, best, o), __shfl_xor_sync(0xffffffffu, idx, o));
    if ((threadIdx.x & 31u) == 0) { sv[threadIdx.x >> 5] = best; si[threadIdx.x >> 5] = idx; }
    __syncthreads();
    if (threadIdx.x < 32) {
        best = threadIdx.x < (blockDim.x >> 5) ? sv[threadIdx.x] : -INFINITY;
        idx = threadIdx.x < (blockDim.x >> 5) ? si[threadIdx.x] : 0xffffffffu;
        for (int o = 16; o > 0; o >>= 1) best_merge(best, idx, __shfl_xor_sync(0xffffffffu, best, o), __shfl_xor_sync(0xffffffffu, idx, o));
    }
}

// Rows of x (stride x_stride), first n values each. Grid (nparts, rows), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_dsp_rowmax_part(const float* __restrict__ x, unsigned x_stride, unsigned n,
                                                                         float* __restrict__ part_v, unsigned* __restrict__ part_i) { PDL_WAIT();
    const unsigned r = blockIdx.y, np = gridDim.x;
    const unsigned chunk = (n + np - 1) / np, lo = blockIdx.x * chunk, hi = min(n, lo + chunk);
    const float* xr = x + (u64)r * x_stride;
    float best = -INFINITY;
    unsigned idx = 0xffffffffu;
    for (unsigned i = lo + threadIdx.x; i < hi; i += blockDim.x) best_merge(best, idx, xr[i], i);
    block_best(best, idx);
    if (threadIdx.x == 0) { part_v[r * np + blockIdx.x] = best; part_i[r * np + blockIdx.x] = idx; }
}

// Markov head logits + partial argmax in one pass: v = fold[i] . latent + base[i] + fb[i] for
// i < n, fold Q8_0 rows of 256 (repacked: int8 [rows][256], f16 scales [rows][8]), latent int8
// (256) with 8 scales. 4 lanes per row. Grid (nparts), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_dsp_fold_part(const unsigned char* __restrict__ fq, const unsigned short* __restrict__ fd,
                                                                       const signed char* __restrict__ lq, const float* __restrict__ ld,
                                                                       const float* __restrict__ base, const float* __restrict__ fb, unsigned n,
                                                                       float* __restrict__ part_v, unsigned* __restrict__ part_i) { PDL_WAIT();
    const unsigned np = gridDim.x, g = threadIdx.x & 3u;  // lane in the row's group: units 4g..4g+3
    const unsigned chunk = (n + np - 1) / np, lo = blockIdx.x * chunk, hi = min(n, lo + chunk);
    uint4 la[4];
    float ls[2];
#pragma unroll
    for (int j = 0; j < 4; j++) la[j] = reinterpret_cast<const uint4*>(lq)[4 * g + j];
    ls[0] = ld[2 * g];
    ls[1] = ld[2 * g + 1];
    float best = -INFINITY;
    unsigned idx = 0xffffffffu;
    for (unsigned row0 = lo; row0 < hi; row0 += blockDim.x / 4) {
        const unsigned row = row0 + (threadIdx.x >> 2);
        const bool ok = row < hi;
        float acc = 0.0f;
        if (ok) {
            const uint4* w = reinterpret_cast<const uint4*>(fq + (u64)row * 256u) + 4 * g;
            const unsigned short* d = fd + (u64)row * 8u + 2 * g;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint4 wv = __ldg(w + j);
                int s = __dp4a((int)wv.x, (int)la[j].x, 0);
                s = __dp4a((int)wv.y, (int)la[j].y, s);
                s = __dp4a((int)wv.z, (int)la[j].z, s);
                s = __dp4a((int)wv.w, (int)la[j].w, s);
                acc = fmaf((float)s, __half2float(__ushort_as_half(__ldg(d + (j >> 1)))) * ls[j >> 1], acc);
            }
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        if (ok && g == 0) best_merge(best, idx, acc + base[row] + fb[row], row);
    }
    block_best(best, idx);
    if (threadIdx.x == 0) { part_v[blockIdx.x] = best; part_i[blockIdx.x] = idx; }
}

// out[r * out_stride] = best of row r's nparts partials. Grid (rows), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_dsp_argmax_fin(const float* __restrict__ part_v, const unsigned* __restrict__ part_i,
                                                                        unsigned nparts, int* __restrict__ out, unsigned out_stride) { PDL_WAIT();
    const unsigned r = blockIdx.x;
    float best = -INFINITY;
    unsigned idx = 0xffffffffu;
    for (unsigned i = threadIdx.x; i < nparts; i += blockDim.x) best_merge(best, idx, part_v[r * nparts + i], part_i[r * nparts + i]);
    block_best(best, idx);
    if (threadIdx.x == 0) out[r * out_stride] = (int)idx;
}

// ---------------------------------------------------------------------------------------------
// DFlash2 draft (incoai/Inkling-2-Mini-DFlash2): context ingest from the concatenated taps, the
// two-tap dynamic convolutions around attention and MLP, top-16 of the head and the candidate
// selector's greedy path. Mirrors llama.cpp's dflash2 graph (src/models/dflash2.cpp, b12823).

// out[t][i * dim + c] = feat[i * tap_stride + t * dim + c] for the 4 taps. Grid (ceil(4 dim / 256), rows).
extern "C" __global__ void astral_df2_gather4(const float* __restrict__ feat, u64 tap_stride, float* __restrict__ out, unsigned dim) { PDL_WAIT();
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= 4 * dim) return;
    const unsigned i = j / dim, c = j - i * dim;
    out[(u64)t * 4 * dim + j] = feat[(u64)i * tap_stride + (u64)t * dim + c];
}

// Two-tap grouped dynamic convolution inside one block of rows (kernel size 2, group 16):
// y[t][c] = (base[side][0][c] + dyn[t][side][0][g]) x[t][c] + [t > 0] (base[side][1][c] + dyn[t][side][1][g]) x[t-1][c],
// g = c / 16, dyn rows of 4 * groups laid out [side][tap][group]. y to out (optional) and/or
// quantised into (xq, xd, xh). x and out must not alias. One block per row.
__device__ __forceinline__ void df2_conv_row(const float* __restrict__ x, const float* __restrict__ dyn, const float* __restrict__ base,
                                             unsigned side, float* __restrict__ out, signed char* __restrict__ xq,
                                             float* __restrict__ xd, __half* __restrict__ xh, unsigned dim, unsigned t0) {
    const unsigned t = blockIdx.x, lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    const unsigned groups = dim >> 4;
    const u64 o = (u64)t * dim;
    const float* dy = dyn + (u64)t * 4 * groups + 2 * side * groups;
    const float* b0 = base + (u64)(2 * side) * dim;
    const float* b1 = b0 + dim;
    for (unsigned b = threadIdx.x >> 5; b < (dim >> 5); b += nw) {
        const unsigned c = b * 32u + lane, g = c >> 4;
        float v = (b0[c] + dy[g]) * x[o + c];
        if (t > t0) v = fmaf(b1[c] + dy[groups + g], x[o - dim + c], v);
        if (out) out[o + c] = v;
        if (xq) q8_store(v, xq + o, xd + (o >> 5), b, lane, xh ? xh + o : nullptr);
    }
}
extern "C" __global__ void __launch_bounds__(1024) astral_df2_conv(const float* __restrict__ x, const float* __restrict__ dyn, const float* __restrict__ base,
                                                                   unsigned side, float* __restrict__ out, signed char* __restrict__ xq,
                                                                   float* __restrict__ xd, __half* __restrict__ xh, unsigned dim) { PDL_WAIT();
    df2_conv_row(x, dyn, base, side, out, xq, xd, xh, dim, 0u);
}
// KV-3: the rows of several conversations; each one's first has none before it.
extern "C" __global__ void __launch_bounds__(1024) astral_df2_conv_l(const float* __restrict__ x, const float* __restrict__ dyn, const float* __restrict__ base,
                                                                     unsigned side, float* __restrict__ out, signed char* __restrict__ xq,
                                                                     float* __restrict__ xd, __half* __restrict__ xh, unsigned dim,
                                                                     const DrRow* __restrict__ tab) { PDL_WAIT();
    df2_conv_row(x, dyn, base, side, out, xq, xd, xh, dim, tab[blockIdx.x].b0);
}

// ASTRAL_Q4_DRAFT_FUSE=1: astral_df2_conv_l of side 1 and the astral_dsp_add_rms_q8 after it in one launch, bit for bit (the same threads sum
// the same values): res += the convolution, y = rms_norm(res) * w. x, res and y must not alias. One block per row.
extern "C" __global__ void __launch_bounds__(1024) astral_df2_conv_rms_l(const float* __restrict__ x, const float* __restrict__ dyn, const float* __restrict__ base,
                                                                         float* __restrict__ res, const float* __restrict__ w, float* __restrict__ y,
                                                                         unsigned dim, const DrRow* __restrict__ tab, float eps) { PDL_WAIT();
    const unsigned t = blockIdx.x, groups = dim >> 4, n = blockDim.x;
    const bool first = t <= tab[t].b0;
    const u64 o = (u64)t * dim;
    const float* dy = dyn + (u64)t * 4 * groups + 2 * groups;
    const float* b0 = base + (u64)2 * dim;
    const float* b1 = b0 + dim;
    float r[4], ss = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) {
        const unsigned c = threadIdx.x + j * n, g = c >> 4;
        r[j] = 0.0f;
        if (c < dim) {
            float v = __fmul_rn(b0[c] + dy[g], x[o + c]);   // not contracted into the sum below
            if (!first) v = fmaf(b1[c] + dy[groups + g], x[o - dim + c], v);
            r[j] = res[o + c] + v;
            res[o + c] = r[j];
            ss = fmaf(r[j], r[j], ss);
        }
    }
    const float inv = rsqrtf(block_sum(ss) / (float)dim + eps);
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j) {
        const unsigned c = threadIdx.x + j * n;
        if (c < dim) y[o + c] = r[j] * inv * w[c];
    }
}

// ASTRAL_Q4_DRAFT_FUSE=1: the astral_dsp_head_prep_l launches of a layer in one: src rows of [heads queries][kv_heads keys][kv_heads values], the
// queries normalised and turned in place (none with heads 0), the keys (normalised, turned) and the values to their rings, given by their offsets
// in the row's conversation's state. Grid (rows, heads + 2 kv_heads), block 64.
extern "C" __global__ void __launch_bounds__(64) astral_dsp_head_prep3_l(float* src, unsigned src_stride, u64 kc, u64 vc, const float* __restrict__ qw,
                                                                         const float* __restrict__ kw, const DrRow* __restrict__ tab, unsigned heads,
                                                                         unsigned kv_heads, unsigned rows, float theta, float eps) { PDL_WAIT();
    const unsigned t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const DrRow r = tab[t];
    if (r.base == 0) return;
    float* s = src + (u64)t * src_stride + h * DSP_HD;
    const bool q = h < heads, v = h >= heads + kv_heads;
    float x1, x2;
    head_prep_row(s, v ? nullptr : q ? qw : kw, !v, r.pos, theta, eps, &x1, &x2);
    float* d = q ? s : reinterpret_cast<float*>(r.base + (v ? vc : kc)) + (u64)((unsigned)max(r.pos, 0) % rows) * (kv_heads * DSP_HD) + (h - heads - (v ? kv_heads : 0u)) * DSP_HD;
    d[i] = x1;
    d[i + 64] = x2;
}

#define DF2_TOPK 16
#define DF2_PARTS 64
#define DF2_CHUNK_MAX 4096
#define DF2_CHUNK_S 1024

// Block-wide argmax of (v, i) pairs (ties: lower index); returns the winner in every thread.
__device__ void df2_block_best(float v, unsigned i, float* bv, unsigned* bi) {
    __shared__ float wv[32];
    __shared__ unsigned wi[32];
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const unsigned oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) { wv[warp] = v; wi[warp] = i; }
    __syncthreads();
    if (warp == 0) {
        v = lane < (blockDim.x >> 5) ? wv[lane] : -INFINITY;
        i = lane < (blockDim.x >> 5) ? wi[lane] : 0xffffffffu;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const unsigned oi = __shfl_xor_sync(0xffffffffu, i, o);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0) { wv[0] = v; wi[0] = i; }
    }
    __syncthreads();
    *bv = wv[0];
    *bi = wi[0];
}

// Top-16 per row, part 1: block (part, row) takes its chunk of x[row][0..n) and writes its 16
// best (value, id) pairs, best first. Grid (DF2_PARTS, rows), block 256.
extern "C" __global__ void __launch_bounds__(256) astral_df2_topk_part(const float* __restrict__ x, unsigned x_stride, unsigned n,
                                                                       float* __restrict__ pv, unsigned* __restrict__ pi) { PDL_WAIT();
    __shared__ float sv[DF2_CHUNK_MAX];
    const unsigned part = blockIdx.x, row = blockIdx.y;
    const unsigned chunk = (n + DF2_PARTS - 1) / DF2_PARTS;
    const unsigned beg = part * chunk, end = min(n, beg + chunk);
    const unsigned len = end > beg ? end - beg : 0;
    const float* xr = x + (u64)row * x_stride + beg;
    for (unsigned j = threadIdx.x; j < len; j += blockDim.x) sv[j] = xr[j];
    __syncthreads();
    for (unsigned k = 0; k < DF2_TOPK; k++) {
        float v = -INFINITY;
        unsigned i = 0xffffffffu;
        for (unsigned j = threadIdx.x; j < len; j += blockDim.x)
            if (sv[j] > v) { v = sv[j]; i = j; }
        float bv;
        unsigned bi;
        df2_block_best(v, i, &bv, &bi);
        if (threadIdx.x == 0) {
            const u64 o = ((u64)row * DF2_PARTS + part) * DF2_TOPK + k;
            pv[o] = bv;
            pi[o] = bi == 0xffffffffu ? 0xffffffffu : beg + bi;
            if (bi != 0xffffffffu) sv[bi] = -INFINITY;
        }
        __syncthreads();
    }
}

// Top-16 per row, part 2: merge the DF2_PARTS x 16 partials of row blockIdx.x into cand_v /
// cand_i (16 per row, best first; ties: lower id). Block 256.
extern "C" __global__ void __launch_bounds__(256) astral_df2_topk_fin(const float* __restrict__ pv, const unsigned* __restrict__ pi,
                                                                      float* __restrict__ cand_v, int* __restrict__ cand_i) { PDL_WAIT();
    __shared__ float sv[DF2_PARTS * DF2_TOPK];
    __shared__ unsigned si[DF2_PARTS * DF2_TOPK];
    const unsigned row = blockIdx.x, m = DF2_PARTS * DF2_TOPK;
    for (unsigned j = threadIdx.x; j < m; j += blockDim.x) {
        sv[j] = pv[(u64)row * m + j];
        si[j] = pi[(u64)row * m + j];
    }
    __syncthreads();
    for (unsigned k = 0; k < DF2_TOPK; k++) {
        float v = -INFINITY;
        unsigned id = 0xffffffffu, at = 0xffffffffu;
        for (unsigned j = threadIdx.x; j < m; j += blockDim.x)
            if (si[j] != 0xffffffffu && (sv[j] > v || (sv[j] == v && si[j] < id))) { v = sv[j]; id = si[j]; at = j; }
        float bv;
        unsigned bid;
        df2_block_best(v, id, &bv, &bid);
        // the owner of the winning id retires it
        if (id == bid && at != 0xffffffffu) si[at] = 0xffffffffu;
        if (threadIdx.x == 0) {
            cand_v[row * DF2_TOPK + k] = bv;
            cand_i[row * DF2_TOPK + k] = bid == 0xffffffffu ? 0 : (int)bid;
        }
        __syncthreads();
    }
}

// ASTRAL_Q4_DRAFT_FUSE=1: astral_df2_topk_part and _fin with the same results and no synchronisation per rank, for chunks of at most
// DF2_CHUNK_S values (little shared memory: several blocks an SM). Part: every lane sorts its values
// of the chunk; every warp takes its 16 best, one reduction each; a value's place among the block's is its place in its warp's list and the
// number of better ones in the others. Fin: one warp merges the sorted lists, two a lane.
__device__ __forceinline__ bool df2_before(float v, unsigned i, float w, unsigned j) { return v > w || (v == w && i < j); }
__device__ __forceinline__ void df2_warp_best(float& v, unsigned& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const unsigned oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (df2_before(ov, oi, v, i)) { v = ov; i = oi; }
    }
}
extern "C" __global__ void __launch_bounds__(256) astral_df2_topk_part_s(const float* __restrict__ x, unsigned x_stride, unsigned n,
                                                                         float* __restrict__ pv, unsigned* __restrict__ pi) { PDL_WAIT();
    __shared__ float sv[DF2_CHUNK_S], wv[8][DF2_TOPK], ov[DF2_TOPK];
    __shared__ unsigned short si[DF2_CHUNK_S];
    __shared__ unsigned wi[8][DF2_TOPK], oi[DF2_TOPK];
    const unsigned part = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, warp = tid >> 5;
    const unsigned chunk = (n + DF2_PARTS - 1) / DF2_PARTS, beg = part * chunk, end = min(n, beg + chunk), len = end > beg ? end - beg : 0;
    const float* xr = x + (u64)row * x_stride + beg;
    // The lane's values, best first (sv, si at tid + 256 k).
    unsigned m = 0;
    for (unsigned j = tid; j < len; j += 256u) {
        const float v = xr[j];
        if (!(v > -INFINITY)) continue;
        unsigned k = m++;
        for (; k > 0 && v > sv[tid + 256u * (k - 1u)]; --k) {
            sv[tid + 256u * k] = sv[tid + 256u * (k - 1u)];
            si[tid + 256u * k] = si[tid + 256u * (k - 1u)];
        }
        sv[tid + 256u * k] = v;
        si[tid + 256u * k] = (unsigned short)j;
    }
    unsigned at = 0;
    float v = m ? sv[tid] : -INFINITY;
    unsigned i = m ? si[tid] : 0xffffffffu;
    for (unsigned k = 0; k < DF2_TOPK; ++k) {
        float bv = v;
        unsigned bi = i;
        df2_warp_best(bv, bi);
        if ((tid & 31u) == 0) { wv[warp][k] = bv; wi[warp][k] = bi; }
        if (bi == i && at < m) {
            ++at;
            v = at < m ? sv[tid + 256u * at] : -INFINITY;
            i = at < m ? si[tid + 256u * at] : 0xffffffffu;
        }
    }
    if (tid < DF2_TOPK) { ov[tid] = -INFINITY; oi[tid] = 0xffffffffu; }
    __syncthreads();
    if (tid < 8u * DF2_TOPK) {
        const unsigned a = tid / DF2_TOPK, k = tid % DF2_TOPK, id = wi[a][k];
        const float val = wv[a][k];
        unsigned place = k;
        if (id != 0xffffffffu) {
            for (unsigned b = 0; b < 8u && place < DF2_TOPK; ++b) {
                if (b == a) continue;
                for (unsigned e = 0; e < DF2_TOPK && df2_before(wv[b][e], wi[b][e], val, id); ++e) ++place;
            }
            if (place < DF2_TOPK) { ov[place] = val; oi[place] = beg + id; }
        }
    }
    __syncthreads();
    if (tid < DF2_TOPK) {
        const u64 o = ((u64)row * DF2_PARTS + part) * DF2_TOPK + tid;
        pv[o] = ov[tid];
        pi[o] = oi[tid];
    }
}
extern "C" __global__ void __launch_bounds__(256) astral_df2_topk_fin_s(const float* __restrict__ pv, const unsigned* __restrict__ pi,
                                                                        float* __restrict__ cand_v, int* __restrict__ cand_i) { PDL_WAIT();
    __shared__ float sv[DF2_PARTS * DF2_TOPK];
    __shared__ unsigned si[DF2_PARTS * DF2_TOPK];
    const unsigned row = blockIdx.x, m = DF2_PARTS * DF2_TOPK, tid = threadIdx.x;
    for (unsigned j = tid; j < m; j += blockDim.x) {
        sv[j] = pv[(u64)row * m + j];
        si[j] = pi[(u64)row * m + j];
    }
    __syncthreads();
    if (tid >= 32u) return;
    unsigned at[2] = {tid * DF2_TOPK, (tid + 32u) * DF2_TOPK};
    const unsigned stop[2] = {at[0] + DF2_TOPK, at[1] + DF2_TOPK};
    float v[2] = {sv[at[0]], sv[at[1]]};
    unsigned id[2] = {si[at[0]], si[at[1]]};
    for (unsigned k = 0; k < DF2_TOPK; ++k) {
        const unsigned h = df2_before(v[1], id[1], v[0], id[0]) ? 1u : 0u;
        float bv = v[h];
        unsigned bi = id[h];
        df2_warp_best(bv, bi);
        if (bi == id[h] && bi != 0xffffffffu) {
            const unsigned e = ++at[h];
            v[h] = e < stop[h] ? sv[e] : -INFINITY;
            id[h] = e < stop[h] ? si[e] : 0xffffffffu;
        }
        if (tid == 0) {
            cand_v[row * DF2_TOPK + k] = bv;
            cand_i[row * DF2_TOPK + k] = bi == 0xffffffffu ? 0 : (int)bi;
        }
    }
}

__device__ __forceinline__ float bf16f(unsigned short b) { return __uint_as_float((unsigned)b << 16); }

// Philox4x32-10, first output word of counter (c0, c1, 0, 0) under key (k0, k1). The same
// function as `philox` in inkling.cu (`astral_ink_sample`): the selector draws the target sampler's
// Gumbel noise from it, so the two copies must stay identical.
__device__ __forceinline__ unsigned df2_philox(unsigned c0, unsigned c1, unsigned k0, unsigned k1) {
    unsigned c2 = 0, c3 = 0;
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const u64 a = (u64)0xD2511F53u * c0, b = (u64)0xCD9E8D57u * c2;
        c0 = (unsigned)(b >> 32) ^ c1 ^ k0;
        c1 = (unsigned)b;
        c2 = (unsigned)(a >> 32) ^ c3 ^ k1;
        c3 = (unsigned)a;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

// Candidate selector (one block of 16 warps, one candidate per warp): for step t = 1..n,
// prev = token[t - 1] (token[0] is the anchor), score(c) = unary(c) +
// sum_r succ[c][r] pred[prev][r] gate[t-1][r], capped cap * tanh(score / cap) when cap > 0
// (softcap after the correction). Greedy (prm or start null, rho <= 0, or prm's 1 / temperature
// 0): token[t] = the best candidate (ties: the earlier, i.e. higher unary). C1K (T54) otherwise:
// token[t] = argmax_c((score(c) - best) * it / rho + g_c), with it = 1 / temperature from
// prm = {1 / T, top_p, seed lo, seed hi} (see astral_ink_sample) and g_c the Gumbel noise
// astral_ink_sample gives token c at position start[0] + t: the draft samples at temperature
// rho * T with the target sampler's noise for the same position, so the two agree more often;
// the target's samples, and so the output, do not change. chance[t-1] = softmax of the 16 capped
// scores at the pick. Codebooks are bf16 [vocab][rank].
// With tab (KV-3): token[b0] of every conversation's part of the block is its anchor; the walk starts again there.
__device__ __forceinline__ void df2_select_walk(const int* __restrict__ cand_i, const float* __restrict__ cand_v,
                                                const float* __restrict__ gate, const unsigned short* __restrict__ pred,
                                                const unsigned short* __restrict__ succ, unsigned rank, unsigned vocab,
                                                int* __restrict__ token, unsigned n, float cap, float* __restrict__ chance,
                                                const unsigned* __restrict__ prm, const int* __restrict__ start, float rho, const DrRow* __restrict__ tab,
                                                float* __restrict__ drawn) {
    __shared__ float sc[DF2_TOPK];
    __shared__ float gk[DF2_TOPK];
    __shared__ int prev_s;
    const unsigned lane = threadIdx.x & 31u, w = threadIdx.x >> 5;
    const float it = prm ? __uint_as_float(prm[0]) : 0.0f;
    const bool c1k = prm && start && rho > 0.0f && it > 0.0f;
    const float dit = c1k ? it / rho : 0.0f;
    if (threadIdx.x == 0) prev_s = token[0];
    __syncthreads();
    for (unsigned t = 1; t <= n; t++) {
        if (tab && tab[t].b0 == t) {
            if (threadIdx.x == 0) prev_s = token[t];
            __syncthreads();
            continue;
        }
        const unsigned prev = (unsigned)min(max(prev_s, 0), (int)vocab - 1);
        if (w < DF2_TOPK) {
            const unsigned c = (unsigned)min(max(cand_i[(t - 1) * DF2_TOPK + w], 0), (int)vocab - 1);
            const unsigned short* sp = succ + (u64)c * rank;
            const unsigned short* pp = pred + (u64)prev * rank;
            const float* gp = gate + (u64)(t - 1) * rank;
            float s = 0.0f;
            if (rank == 256u) {   // the loads all in flight
#pragma unroll
                for (unsigned r = 0; r < 256u; r += 32u) s = fmaf(bf16f(sp[r + lane]) * bf16f(pp[r + lane]), gp[r + lane], s);
            } else {
                for (unsigned r = lane; r < rank; r += 32) s = fmaf(bf16f(sp[r]) * bf16f(pp[r]), gp[r], s);
            }
            s = warp_sum(s) + cand_v[(t - 1) * DF2_TOPK + w];
            if (cap > 0.0f) s = cap * tanhf(s / cap);
            if (lane == 0) {
                sc[w] = s;
                if (c1k) {
                    // The same draw as astral_ink_sample's for token c at this position.
                    const unsigned p = (unsigned)(start[0] + (int)t);
                    const float v = fminf(((float)df2_philox(p, (unsigned)cand_i[(t - 1) * DF2_TOPK + w], prm[2], prm[3]) + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);
                    gk[w] = -logf(-log1pf(-v));
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned best = 0;
            for (unsigned j = 1; j < DF2_TOPK; j++)
                if (sc[j] > sc[best]) best = j;
            float z = 0.0f;
            for (unsigned j = 0; j < DF2_TOPK; j++) z += __expf(sc[j] - sc[best]);
            unsigned pick = best;
            if (c1k) {
                float bk = -INFINITY;
                for (unsigned j = 0; j < DF2_TOPK; j++) {
                    const float key = (sc[j] - sc[best]) * dit + gk[j];
                    if (key > bk) { bk = key; pick = j; }
                }
            }
            // ASTRAL_Q4_DRAFT_TEMP: a draw from the softmax of the scores times .y with the uniform .x (.y 0: the best).
            const float2 dw = tab ? ((const float2*)(tab + 16))[t] : make_float2(0.0f, 0.0f);
            if (dw.y > 0.0f) {
                float m = 0.0f, c = 0.0f;
                for (unsigned j = 0; j < DF2_TOPK; j++) m += __expf((sc[j] - sc[best]) * dw.y);
                m *= dw.x;
                for (unsigned j = 0; j < DF2_TOPK; j++) {
                    c += __expf((sc[j] - sc[best]) * dw.y);
                    if (m < c) { pick = j; break; }
                }
            }
            const int tok = cand_i[(t - 1) * DF2_TOPK + pick];
            token[t] = tok;
            prev_s = tok;
            if (drawn) {
                float* o = drawn + (t - 1) * (2 * DF2_TOPK + 2);
                o[0] = __int_as_float(tok);
                o[1] = 1.0f / z;
                for (unsigned j = 0; j < DF2_TOPK; j++) {
                    o[2 + j] = sc[j];
                    o[2 + DF2_TOPK + j] = __int_as_float(cand_i[(t - 1) * DF2_TOPK + j]);
                }
            }
            if (chance) chance[t - 1] = pick == best ? 1.0f / z : __expf(sc[pick] - sc[best]) / z;
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(512) astral_df2_select(const int* __restrict__ cand_i, const float* __restrict__ cand_v,
                                                                    const float* __restrict__ gate, const unsigned short* __restrict__ pred,
                                                                    const unsigned short* __restrict__ succ, unsigned rank, unsigned vocab,
                                                                    int* __restrict__ token, unsigned n, float cap, float* __restrict__ chance,
                                                                    const unsigned* __restrict__ prm, const int* __restrict__ start, float rho) { PDL_WAIT();
    df2_select_walk(cand_i, cand_v, gate, pred, succ, rank, vocab, token, n, cap, chance, prm, start, rho, nullptr, nullptr);
}
extern "C" __global__ void __launch_bounds__(512) astral_df2_select_l(const int* __restrict__ cand_i, const float* __restrict__ cand_v,
                                                                      const float* __restrict__ gate, const unsigned short* __restrict__ pred,
                                                                      const unsigned short* __restrict__ succ, unsigned rank, unsigned vocab,
                                                                      int* __restrict__ token, unsigned n, float* __restrict__ drawn,
                                                                      const DrRow* __restrict__ tab) { PDL_WAIT();
    df2_select_walk(cand_i, cand_v, gate, pred, succ, rank, vocab, token, n, 0.0f, nullptr, nullptr, nullptr, 0.0f, tab, drawn);
}
