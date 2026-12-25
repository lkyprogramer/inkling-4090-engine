// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of qwen4.cu, which includes it in order.

// out[r][i] = silu(gu[r][i]) * gu[r][n + i] for rows gu_stride apart. grid = (ceil(n / 256), rows).
extern "C" __global__ void astral_q4_swiglu(const float* __restrict__ gu, unsigned gu_stride, unsigned n, float* __restrict__ out) { PDL_WAIT();
    const unsigned r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* g = gu + (u64)r * gu_stride;
    out[(u64)r * n + i] = silu(g[i]) * g[n + i];
}

// out[t][i] = sum_j w[t][j] y[t k + j][i] + sigmoid(sg[t sg_stride]) sy[t][i] (routed experts in
// route order, then the gated shared expert). grid = (ceil(dim / 256), T).
extern "C" __global__ void astral_q4_moe_combine(const float* __restrict__ y, const float* __restrict__ w, unsigned k, const float* __restrict__ sy,
                                                 const float* __restrict__ sg, unsigned sg_stride, float* __restrict__ out, unsigned dim) { PDL_WAIT();
    const unsigned t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float acc = 0.0f;
    for (unsigned j = 0; j < k; ++j) acc = fmaf(w[(u64)t * k + j], y[((u64)t * k + j) * dim + i], acc);
    out[(u64)t * dim + i] = fmaf(sigm(sg[(u64)t * sg_stride]), sy[(u64)t * dim + i], acc);
}

// ---------------------------------------------------------------------------------------------
// Looped trunk (LQ-R01): the workspace entry and the cross-pass mixers of loop_math.py, the maths
// of crates/model/src/qwen4/loop_ref.rs. The gates arrive as tanh(gate) of one extra pass, folded
// on the host; the low-rank products run on the f32 GEMV.

// rms_match: each group of `group` values of u (rows u_stride apart) times sqrt(mean(r^2) + eps) /
// sqrt(mean(u^2) + eps) over the same group of r; with by_ref_only the second root is left out
// (s_hat_mode mul_ref_rms). y may be u. grid = (groups per row, T), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_q4_rms_match(const float* u, unsigned u_stride, const float* __restrict__ r, unsigned r_stride,
                                                                      float* y, unsigned y_stride, unsigned group, float eps, unsigned by_ref_only) { PDL_WAIT();
    const unsigned g = blockIdx.x, t = blockIdx.y;
    const float* ur = u + (u64)t * u_stride + (u64)g * group;
    const float* rr = r + (u64)t * r_stride + (u64)g * group;
    float su = 0.0f, sr = 0.0f;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) {
        su = fmaf(ur[i], ur[i], su);
        sr = fmaf(rr[i], rr[i], sr);
    }
    const float tu = block_sum(su);
    const float tr = block_sum(sr);
    const float ref = sqrtf(tr / (float)group + eps);
    const float k = by_ref_only ? ref : ref / sqrtf(tu / (float)group + eps);
    float* yr = y + (u64)t * y_stride + (u64)g * group;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) yr[i] = ur[i] * k;
}

// Workspace entry: y = a + tgs (s_hat - a) + tgm d over n = T width values, the gates [width]
// repeated on every row.
extern "C" __global__ void astral_q4_loop_entry(const float* __restrict__ a, const float* __restrict__ sh, const float* __restrict__ d,
                                                const float* __restrict__ tgs, const float* __restrict__ tgm, float* __restrict__ y, unsigned width,
                                                u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        const unsigned j = (unsigned)(i % width);
        y[i] = a[i] + tgs[j] * (sh[i] - a[i]) + tgm[j] * d[i];
    }
}

// Cross-pass mixer, in place: x = x + tdk x + tg d over n = T width values.
extern "C" __global__ void astral_q4_loop_mix(float* __restrict__ x, const float* __restrict__ d, const float* __restrict__ tdk,
                                              const float* __restrict__ tg, unsigned width, u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        const unsigned j = (unsigned)(i % width);
        const float v = x[i];
        x[i] = v + tdk[j] * v + tg[j] * d[i];
    }
}

// Q4-13: dst[t * dst_stride + c] = src[t * src_stride + c] for c < width (the draft's taps: one
// column block of each token's row). grid = (ceil(width / 256), T).
extern "C" __global__ void astral_q4_copy_cols(const float* __restrict__ src, unsigned src_stride, float* __restrict__ dst, unsigned dst_stride,
                                               unsigned width) { PDL_WAIT();
    const unsigned t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    dst[(u64)t * dst_stride + c] = src[(u64)t * src_stride + c];
}

// Q4-13: block attention of the RadixArk DFlash2 draft. Block (t, h) is query row t of the draft
// block, at position p = pos[0] + t, query head h (KV head h / (heads / kv_heads)); it reads the
// keys at positions [max(0, p + 1 - window), p]: the context before the block and the block's rows
// up to its own (causal inside the block), each row with its own sliding window. Key j is row
// j % rows of kc / vc ([rows][kv_heads * 128], f32). Q4D_WARPS warps split the keys, each with an
// online softmax, merged at the end. out is [nblk][heads * 128].
#define Q4D_HD 128
#define Q4D_WARPS 16
extern "C" __global__ void __launch_bounds__(32 * Q4D_WARPS) astral_q4d_attn(const float* __restrict__ q, unsigned q_stride, const float* __restrict__ kc,
                                                                    const float* __restrict__ vc, float* __restrict__ out, const int* __restrict__ pos_p,
                                                                    unsigned heads, unsigned kv_heads, unsigned window, unsigned rows, float scale) { PDL_WAIT();
    const unsigned t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned kh = h / (heads / kv_heads), kvw = kv_heads * Q4D_HD;
    const int hi = pos_p[0] + (int)t + 1;
    const int lo = max(0, hi - (int)window);
    const float4 qv = *reinterpret_cast<const float4*>(q + (u64)t * q_stride + h * Q4D_HD + lane * 4);
    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int key = lo + (int)warp; key < hi; key += Q4D_WARPS) {
        const u64 off = (u64)((unsigned)key % rows) * kvw + kh * Q4D_HD + lane * 4;
        const float4 k = *reinterpret_cast<const float4*>(kc + off);
        const float4 v = *reinterpret_cast<const float4*>(vc + off);
        const float s = warp_sum(qv.x * k.x + qv.y * k.y + qv.z * k.z + qv.w * k.w) * scale;
        const float mn = fmaxf(m, s);
        const float corr = expf(m - mn), p = expf(s - mn);
        l = l * corr + p;
        a0 = a0 * corr + p * v.x;
        a1 = a1 * corr + p * v.y;
        a2 = a2 * corr + p * v.z;
        a3 = a3 * corr + p * v.w;
        m = mn;
    }
    __shared__ float sm[Q4D_WARPS], sl[Q4D_WARPS], sacc[Q4D_WARPS][Q4D_HD];
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    sacc[warp][lane * 4] = a0;
    sacc[warp][lane * 4 + 1] = a1;
    sacc[warp][lane * 4 + 2] = a2;
    sacc[warp][lane * 4 + 3] = a3;
    __syncthreads();
    const unsigned d = threadIdx.x;
    if (d >= Q4D_HD) return;
    float mm = -INFINITY;
    for (int w = 0; w < Q4D_WARPS; w++) mm = fmaxf(mm, sm[w]);
    float num = 0.0f, den = 0.0f;
    for (int w = 0; w < Q4D_WARPS; w++) {
        if (sm[w] == -INFINITY) continue;
        const float c = expf(sm[w] - mm);
        num += c * sacc[w][d];
        den += c * sl[w];
    }
    out[(u64)t * heads * Q4D_HD + h * Q4D_HD + d] = den > 0.0f ? num / den : 0.0f;
}
