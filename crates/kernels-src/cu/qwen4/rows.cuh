// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of qwen4.cu, which includes it in order.

// ---------------------------------------------------------------------------------------------
// Q4-21 (ASTRAL_Q4_HC_MMA=1, P1, launches of more than 16 tokens): the gated-residual mix as astral_q4_hc_prep (a = silu(dz / S)
// and the inject scales, one block per token), a TF32 GEMM d = up a on the [S H][R] BF16 plane (astral_gemm_bf16_tf32) and
// astral_q4_hc_comb (in = sum over k of sigm(d) n, in astral_q4_hc_mix's order of k, times 1 / S). Only the dot products differ
// (TF32 activations, the GEMM's order of sums).
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_prep(const float* __restrict__ dz, unsigned dz_stride, float* __restrict__ a,
                                                                    float* __restrict__ inj, unsigned R, unsigned S) { PDL_WAIT();
    const unsigned t = blockIdx.x;
    const float inv_s = 1.0f / (float)S;
    const float* d = dz + (u64)t * dz_stride;
    for (unsigned r = threadIdx.x; r < R; r += blockDim.x) a[(u64)t * R + r] = silu(d[r] * inv_s);
    if (inj && threadIdx.x < S) inj[(u64)t * S + threadIdx.x] = 2.0f * sigm(d[R + threadIdx.x] * inv_s);
}

extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_comb(const float* __restrict__ n, const float* __restrict__ d, float* __restrict__ in,
                                                                    unsigned S, unsigned H) { PDL_WAIT();
    const unsigned t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    const float inv_s = 1.0f / (float)S;
    float acc = 0.0f;
    for (unsigned k = 0; k < S; ++k) {
        const u64 o = ((u64)t * S + k) * H + i;
        acc = fmaf(sigm(d[o]), n[o], acc);
    }
    in[(u64)t * H + i] = acc * inv_s;
}

// Q4-21 (ASTRAL_Q4_MOE_NOREP=1): out[i] = in[i] / d (a routed slot's token), so the P1 MoE reads each token's activations
// once instead of from k copies.
extern "C" __global__ void astral_q4_div_u32(const unsigned* __restrict__ in, unsigned* __restrict__ out, unsigned d, unsigned n) { PDL_WAIT();
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] / d;
}

// L4 (opt-in ASTRAL_Q4_PF_F16S=1, B class): prefill launches on the lazy HC path keep the four residual streams x in f16 instead of
// f32. A kernel that reads x widens each value exactly; one that updates it computes in f32 as its f32 form does and stores the value
// rounded to nearest even (saturated at +-65504, window 26 measured |x| <= 2475; NaN kept), and the 1 / rms it leaves (inv) sums the
// squares of the stored values, so the consumers normalise the streams they read. Decode and verify launches keep f32 streams (the
// streams do not outlive a launch). Entry points: bare (SF32) and _h (SF16).
struct SF32 {
    using Elem = float;
    static __device__ __forceinline__ float ld(float v) { return v; }
    static __device__ __forceinline__ float st(float f) { return f; }
};
struct SF16 {
    using Elem = u16;
    static __device__ __forceinline__ float ld(u16 v) { return __half2float(__ushort_as_half(v)); }
    static __device__ __forceinline__ u16 st(float f) { return __half_as_ushort(__float2half_rn(f != f ? f : fminf(fmaxf(f, -65504.0f), 65504.0f))); }
};
#define STREAM_ENTRIES(NAME, PARAMS_F32, PARAMS_F16, ARGS)                                                    \
    extern "C" __global__ void NAME PARAMS_F32 { PDL_WAIT(); NAME##_s<SF32> ARGS; }                           \
    extern "C" __global__ void NAME##_h PARAMS_F16 { PDL_WAIT(); NAME##_s<SF16> ARGS; }
#define STREAM_ENTRIES_LB(NAME, PARAMS_F32, PARAMS_F16, ARGS)                                                 \
    extern "C" __global__ void __launch_bounds__(256) NAME PARAMS_F32 { PDL_WAIT(); NAME##_s<SF32> ARGS; }    \
    extern "C" __global__ void __launch_bounds__(256) NAME##_h PARAMS_F16 { PDL_WAIT(); NAME##_s<SF16> ARGS; }

// Embedding rows (BF16, gathered on the host) repeated into every stream: x[t][s][i] = e[t][i].
// grid = (ceil(hidden / 256), T).
template <class SF>
__device__ __forceinline__ void astral_q4_embed_streams_s(const u16* __restrict__ e, typename SF::Elem* __restrict__ x, unsigned hidden, unsigned streams) {
    const unsigned t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const typename SF::Elem v = SF::st(bf16f(e[(u64)t * hidden + i]));
    for (unsigned s = 0; s < streams; ++s) x[((u64)t * streams + s) * hidden + i] = v;
}
STREAM_ENTRIES(astral_q4_embed_streams,
               (const u16* __restrict__ e, float* __restrict__ x, unsigned hidden, unsigned streams),
               (const u16* __restrict__ e, u16* __restrict__ x, unsigned hidden, unsigned streams),
               (e, x, hidden, streams))

// astral_q4_rms_groups for group == 2048 and 256 threads (x_stride in values).
template <class SF>
__device__ __forceinline__ void astral_q4_rms_groups_2048_s(const typename SF::Elem* __restrict__ x, unsigned x_stride, const float* __restrict__ w,
                                                            unsigned w_period, float* __restrict__ y, unsigned y_stride, unsigned group,
                                                            float eps) {
    const unsigned g = blockIdx.x, t = blockIdx.y;
    const typename SF::Elem* xr = x + (u64)t * x_stride + (u64)g * group;
    float v[8], wv[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) v[j] = SF::ld(xr[threadIdx.x + 256u * j]);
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
STREAM_ENTRIES_LB(astral_q4_rms_groups_2048,
                  (const float* __restrict__ x, unsigned x_stride, const float* __restrict__ w, unsigned w_period, float* __restrict__ y, unsigned y_stride, unsigned group, float eps),
                  (const u16* __restrict__ x, unsigned x_stride, const float* __restrict__ w, unsigned w_period, float* __restrict__ y, unsigned y_stride, unsigned group, float eps),
                  (x, x_stride, w, w_period, y, y_stride, group, eps))

// Per token and stream k: key = rms(key[t][k]) nk, query = rms(x[t][k]) nq, dot = key . query / sqrt(H),
// g = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))); gated[t][k][i] = g value[t][i] (the PLE output
// before the conv term) and line[t][k][i] = rms(gated[t][k]) nc (the conv input).
// grid = (S, T), 256 threads.
template <class SF>
__device__ __forceinline__ void astral_q4_ple_gate_s(const float* __restrict__ key, const typename SF::Elem* __restrict__ x, const float* __restrict__ value,
                                                     const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc,
                                                     float* __restrict__ gated, float* __restrict__ line, unsigned S, unsigned H, float eps) {
    const unsigned k = blockIdx.x, t = blockIdx.y;
    const u64 base = ((u64)t * S + k) * H;
    const float* kr = key + base;
    const typename SF::Elem* xr = x + base;
    const float* vr = value + (u64)t * H;
    float sk = 0.0f, sq = 0.0f, sv = 0.0f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) {
        sk = fmaf(kr[i], kr[i], sk);
        sq = fmaf(SF::ld(xr[i]), SF::ld(xr[i]), sq);
        sv = fmaf(vr[i], vr[i], sv);
    }
    const float ik = rsqrtf(block_sum(sk) / (float)H + eps), iq = rsqrtf(block_sum(sq) / (float)H + eps);
    const float mv = block_sum(sv) / (float)H;
    float dot = 0.0f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) dot = fmaf(kr[i] * ik * nk[(u64)k * H + i], SF::ld(xr[i]) * iq * nq[(u64)k * H + i], dot);
    dot = block_sum(dot) / sqrtf((float)H);
    const float sign = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);   // torch.sign(0) = 0
    const float g = sigm(sqrtf(fmaxf(fabsf(dot), 1e-6f)) * sign);
    const float ig = rsqrtf(g * g * mv + eps);
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = g * vr[i];
        gated[base + i] = v;
        line[base + i] = v * ig * nc[(u64)k * H + i];
    }
}
STREAM_ENTRIES_LB(astral_q4_ple_gate,
                  (const float* __restrict__ key, const float* __restrict__ x, const float* __restrict__ value, const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc, float* __restrict__ gated, float* __restrict__ line, unsigned S, unsigned H, float eps),
                  (const float* __restrict__ key, const u16* __restrict__ x, const float* __restrict__ value, const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc, float* __restrict__ gated, float* __restrict__ line, unsigned S, unsigned H, float eps),
                  (key, x, value, nk, nq, nc, gated, line, S, H, eps))

// x += y over n values.
template <class SF>
__device__ __forceinline__ void astral_q4_add_s(typename SF::Elem* __restrict__ x, const float* __restrict__ y, u64 n) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) x[i] = SF::st(SF::ld(x[i]) + y[i]);
}
STREAM_ENTRIES(astral_q4_add,
               (float* __restrict__ x, const float* __restrict__ y, u64 n),
               (u16* __restrict__ x, const float* __restrict__ y, u64 n),
               (x, y, n))

// x[t][k][i] += y[t][i] * inj[t][k]. grid = (ceil(S H / 256), T).
template <class SF>
__device__ __forceinline__ void astral_q4_hc_inject_s(typename SF::Elem* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, unsigned S, unsigned H) {
    const unsigned t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= S * H) return;
    typename SF::Elem* xc = x + (u64)t * S * H + c;
    *xc = SF::st(fmaf(y[(u64)t * H + c % H], inj[(u64)t * S + c / H], SF::ld(*xc)));
}
STREAM_ENTRIES(astral_q4_hc_inject,
               (float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, unsigned S, unsigned H),
               (u16* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, unsigned S, unsigned H),
               (x, y, inj, S, H))

// Q4-21 (opt-in ASTRAL_Q4_HC_LAZY=1): astral_q4_hc_inject_rms_2048 without the normalised streams: it stores x and each row's
// 1 / rms (inv[t][g], the value hc_inject_rms_2048 scales by), and the next step's consumers normalise x as they read it.
// grid = (S, T), 256 threads.
template <class SF>
__device__ __forceinline__ void astral_q4_hc_inject_inv_2048_s(typename SF::Elem* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj,
                                                               float* __restrict__ inv, unsigned S, float eps) {
    const unsigned g = blockIdx.x, t = blockIdx.y;
    typename SF::Elem* xr = x + ((u64)t * S + g) * 2048u;
    const float* yr = y + (u64)t * 2048u;
    const float sj = inj[(u64)t * S + g];
    float v[8];
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) {
        const typename SF::Elem b = SF::st(fmaf(yr[threadIdx.x + 256u * j], sj, SF::ld(xr[threadIdx.x + 256u * j])));
        xr[threadIdx.x + 256u * j] = b;
        v[j] = SF::ld(b);
    }
    float ss = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) ss = fmaf(v[j], v[j], ss);
    const float r = rsqrtf(block_sum(ss) / 2048.0f + eps);
    if (threadIdx.x == 0) inv[(u64)t * S + g] = r;
}
STREAM_ENTRIES_LB(astral_q4_hc_inject_inv_2048,
                  (float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, float* __restrict__ inv, unsigned S, float eps),
                  (u16* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, float* __restrict__ inv, unsigned S, float eps),
                  (x, y, inj, inv, S, eps))

// Q4-21 (opt-in ASTRAL_Q4_COMB_INJ=1, with HC_LAZY): astral_q4_moe_combine of row t (k routed rows in route order, then the gated
// shared row) kept in registers, then astral_q4_hc_inject_inv_2048 of each of the S streams: the same fmaf chains and sums, so the
// same bits, without the combined row in memory. grid = T, 256 threads.
template <class SF>
__device__ __forceinline__ void astral_q4_moe_combine_inject_inv_2048_s(typename SF::Elem* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w,
                                                                        unsigned k, const float* __restrict__ sy, const float* __restrict__ sg,
                                                                        unsigned sg_stride, const float* __restrict__ inj, float* __restrict__ inv,
                                                                        unsigned S, float eps) {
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
        typename SF::Elem* xr = x + ((u64)t * S + g) * 2048u;
        const float sj = inj[(u64)t * S + g];
        float v[8];
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            const typename SF::Elem b = SF::st(fmaf(o[j], sj, SF::ld(xr[threadIdx.x + 256u * j])));
            xr[threadIdx.x + 256u * j] = b;
            v[j] = SF::ld(b);
        }
        float ss = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) ss = fmaf(v[j], v[j], ss);
        const float r = rsqrtf(block_sum(ss) / 2048.0f + eps);
        if (threadIdx.x == 0) inv[(u64)t * S + g] = r;
    }
}
STREAM_ENTRIES_LB(astral_q4_moe_combine_inject_inv_2048,
                  (float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w, unsigned k, const float* __restrict__ sy, const float* __restrict__ sg, unsigned sg_stride, const float* __restrict__ inj, float* __restrict__ inv, unsigned S, float eps),
                  (u16* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w, unsigned k, const float* __restrict__ sy, const float* __restrict__ sg, unsigned sg_stride, const float* __restrict__ inj, float* __restrict__ inv, unsigned S, float eps),
                  (x, y, w, k, sy, sg, sg_stride, inj, inv, S, eps))

// ---------------------------------------------------------------------------------------------
// KV-3 (ASTRAL_Q4_LAZY): the recurrent state of a verify. The state on the device is that before the rows the last commit kept; a verify
// makes their updates first (from the record of the verify they came from), stores the state, then runs its own rows without storing
// what they change: a step needs no snapshot, and a commit no restore and no second pass. The operations on each value and their
// order are those of astral_qw_conv_silu / _conv_state / _gdn_recur and astral_q4_ple_conv / _state: the same bits.

// The state after the kept rows. grid = (ceil(channels / 128), conversations).
extern "C" __global__ void astral_q4_conv_state_l(const float* __restrict__ prev, unsigned stride, const void* __restrict__ tab, u64 state_off,
                                                  unsigned channels) { PDL_WAIT();
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const SegT& g = seg_at(tab, blockIdx.y);
    if (c >= channels || g.k == 0u) return;
    float* state = reinterpret_cast<float*>(g.base + state_off) + c * 3u;
    float x[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = (int)g.k - 3 + j;
        x[j] = i >= 0 ? prev[(u64)(g.k0 + (unsigned)i) * stride + c] : state[3 + i];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) state[j] = x[j];
}
// ASTRAL_Q4_GDN_FUSE=1: causal 4-tap conv + SiLU and astral_qw_gdn_prep of its output in one launch, the same bits. Block b of row r convolves
// channels 128 b .. (one head of 128: kh of q, kh of k, vh of v) and normalises a q or k head in place of storing it first; the first
// block of the v heads writes beta and g. grid = (2 kh + vh, T), 128 threads, vh <= 128.
extern "C" __global__ void __launch_bounds__(128) astral_q4_gdn_conv_prep_l(const float* __restrict__ src, const float* __restrict__ prev, unsigned stride,
                                                                            float* __restrict__ qkv, const void* __restrict__ tab, u64 state_off,
                                                                            const float* __restrict__ w, const float* __restrict__ b,
                                                                            const float* __restrict__ a, unsigned ab_stride, const float* __restrict__ neg_a,
                                                                            const float* __restrict__ dt_bias, float* __restrict__ beta,
                                                                            float* __restrict__ g, unsigned kh, unsigned vh) { PDL_WAIT();
    const unsigned hb = blockIdx.x, r = blockIdx.y, i = threadIdx.x, c = hb * 128u + i;
    const SegT& sg = seg_at(tab, reinterpret_cast<const RowT*>(tab)[r].seg);
    const float* state = reinterpret_cast<const float*>(sg.base + state_off);
    const int t = (int)(r - sg.r0), k = (int)sg.k;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = t - 3 + j;
        x[j] = n >= 0 ? src[(u64)(sg.r0 + (unsigned)n) * stride + c] : k + n >= 0 ? prev[(u64)(sg.k0 + (unsigned)(k + n)) * stride + c] : state[c * 3u + (unsigned)(3 + k + n)];
    }
    const float* wc = w + (u64)c * 4;
    float o = x[0] * wc[0];
    o = fmaf(x[1], wc[1], o);
    o = fmaf(x[2], wc[2], o);
    o = fmaf(x[3], wc[3], o);
    o = silu(o);
    if (hb < 2u * kh) {
        const float s = block_sum(o * o);
        // blockDim.x (128), not a constant: a folded rsqrtf is rounded differently from astral_qw_gdn_prep's.
        o = hb < kh ? o * rsqrtf(s + 1e-6f) * rsqrtf((float)blockDim.x) : o * rsqrtf(s + 1e-6f);
    } else if (hb == 2u * kh && i < vh) {
        beta[(u64)r * vh + i] = 1.0f / (1.0f + expf(-b[(u64)r * ab_stride + i]));
        const float y = a[(u64)r * ab_stride + i] + dt_bias[i];
        const float sp = y > 20.0f ? y : log1pf(expf(y));
        g[(u64)r * vh + i] = neg_a[i] * sp;
    }
    qkv[(u64)r * (2u * kh + vh) * 128u + c] = o;
}
// astral_qw_gdn_recur over the kept rows (prepared rows qkv_p, beta_p, g_p of the record), the state stored after them, then over the
// new rows (qkv, beta, gg), whose outputs go to out. At most 8 + 8 rows. grid = (vh, 128 / 32, conversations), 128 threads.
// CS (ASTRAL_Q4_GDN_FUSE=1): also astral_q4_conv_state_l (raw: the kept rows' projections), its channels spread over the grid's threads.
template <bool CS>
__device__ __forceinline__ void gdn_recur_l(const float* __restrict__ qkv, const float* __restrict__ beta, const float* __restrict__ gg,
                                            const float* __restrict__ qkv_p, const float* __restrict__ beta_p, const float* __restrict__ g_p,
                                            unsigned stride, const void* __restrict__ tab, u64 state_off, float* __restrict__ out, unsigned kh,
                                            unsigned vh, const float* __restrict__ raw, unsigned raw_stride, u64 conv_off) {
    const unsigned D = 128u, Q = 32u;
    const SegT& sg = seg_at(tab, blockIdx.z);
    const unsigned k = sg.k, m = k + sg.n;
    if (CS && k != 0u) {
        const unsigned channels = (2u * kh + vh) * D, step = gridDim.x * gridDim.y * blockDim.x;
        for (unsigned c = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x; c < channels; c += step) {
            float* cs = reinterpret_cast<float*>(sg.base + conv_off) + c * 3u;
            float x[3];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int i = (int)k - 3 + j;
                x[j] = i >= 0 ? raw[(u64)(sg.k0 + (unsigned)i) * raw_stride + c] : cs[3 + i];
            }
#pragma unroll
            for (int j = 0; j < 3; ++j) cs[j] = x[j];
        }
    }
    if (m == 0u || m > 16u) return;
    const unsigned h = blockIdx.x, lane = threadIdx.x & 31u, q = lane & 3u;
    const unsigned jl = (threadIdx.x >> 5) * 8u + (lane >> 2);
    const unsigned j = blockIdx.y * 32u + jl, hk = h / (vh / kh);
    __shared__ float qs[16][128], ks[16][128], vs[16][32], gs[16], bs[16];
    float s[32];
    float* st = reinterpret_cast<float*>(sg.base + state_off) + (u64)h * D * D + (u64)(q * Q) * D + j;
#pragma unroll
    for (unsigned i = 0; i < 32u; ++i) s[i] = st[(u64)i * D];
    for (unsigned x = threadIdx.x; x < m * D; x += blockDim.x) {
        const unsigned tt = x / D, i = x % D;
        const float* row = tt < k ? qkv_p + (u64)(sg.k0 + tt) * stride : qkv + (u64)(sg.r0 + tt - k) * stride;
        qs[tt][i] = row[(u64)hk * D + i];
        ks[tt][i] = row[(u64)kh * D + (u64)hk * D + i];
    }
    for (unsigned x = threadIdx.x; x < m * 32u; x += blockDim.x) {
        const unsigned tt = x / 32u, c = x % 32u;
        const float* row = tt < k ? qkv_p + (u64)(sg.k0 + tt) * stride : qkv + (u64)(sg.r0 + tt - k) * stride;
        vs[tt][c] = row[2u * (u64)kh * D + (u64)h * D + blockIdx.y * 32u + c];
    }
    if (threadIdx.x < m) {
        const unsigned tt = threadIdx.x;
        const bool old = tt < k;
        const u64 at = (u64)(old ? sg.k0 + tt : sg.r0 + tt - k) * vh + h;
        gs[tt] = expf((old ? g_p : gg)[at]);
        bs[tt] = (old ? beta_p : beta)[at];
    }
    __syncthreads();
    for (unsigned tt = 0; tt < m; ++tt) {
        const float decay = gs[tt], bt = bs[tt];
        const float* kq = ks[tt] + q * Q;
        const float* qq = qs[tt] + q * Q;
        float kd = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 32u; ++i) {
            s[i] *= decay;
            kd = fmaf(s[i], kq[i], kd);
        }
        kd += __shfl_xor_sync(0xffffffffu, kd, 1);
        kd += __shfl_xor_sync(0xffffffffu, kd, 2);
        const float delta = (vs[tt][jl] - kd) * bt;
        float o = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 32u; ++i) {
            s[i] = fmaf(kq[i], delta, s[i]);
            o = fmaf(s[i], qq[i], o);
        }
        if (tt >= k) {
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            if (q == 0) out[(u64)(sg.r0 + tt - k) * vh * D + (u64)h * D + j] = o;
        } else if (tt + 1u == k) {
#pragma unroll
            for (unsigned i = 0; i < 32u; ++i) st[(u64)i * D] = s[i];
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) astral_q4_gdn_recur_l(const float* __restrict__ qkv, const float* __restrict__ beta,
                                                                        const float* __restrict__ gg, const float* __restrict__ qkv_p,
                                                                        const float* __restrict__ beta_p, const float* __restrict__ g_p,
                                                                        unsigned stride, const void* __restrict__ tab, u64 state_off,
                                                                        float* __restrict__ out, unsigned kh, unsigned vh) { PDL_WAIT();
    gdn_recur_l<false>(qkv, beta, gg, qkv_p, beta_p, g_p, stride, tab, state_off, out, kh, vh, nullptr, 0u, 0ull);
}
extern "C" __global__ void __launch_bounds__(128) astral_q4_gdn_recur_cs_l(const float* __restrict__ qkv, const float* __restrict__ beta,
                                                                           const float* __restrict__ gg, const float* __restrict__ qkv_p,
                                                                           const float* __restrict__ beta_p, const float* __restrict__ g_p,
                                                                           unsigned stride, const void* __restrict__ tab, u64 state_off,
                                                                           float* __restrict__ out, unsigned kh, unsigned vh,
                                                                           const float* __restrict__ raw, unsigned raw_stride, u64 conv_off) { PDL_WAIT();
    gdn_recur_l<true>(qkv, beta, gg, qkv_p, beta_p, g_p, stride, tab, state_off, out, kh, vh, raw, raw_stride, conv_off);
}
// astral_q4_ple_conv with the inputs before row 0 from the kept rows of prev, before those from the state. grid = (ceil(C / 256), T).
extern "C" __global__ void astral_q4_ple_conv_l(float* __restrict__ out, const float* __restrict__ line, const float* __restrict__ prev,
                                                const void* __restrict__ tab, u64 state_off, const float* __restrict__ w, unsigned C,
                                                unsigned K, unsigned dil, unsigned hist) { PDL_WAIT();
    const unsigned r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const SegT& g = seg_at(tab, reinterpret_cast<const RowT*>(tab)[r].seg);
    const float* state = reinterpret_cast<const float*>(g.base + state_off);
    const int t = (int)(r - g.r0), k = (int)g.k;
    float acc = 0.0f;
    for (unsigned j = 0; j < K; ++j) {
        const int i = t - (int)((K - 1 - j) * dil);
        const float v = i >= 0 ? line[(u64)(g.r0 + (unsigned)i) * C + c] : k + i >= 0 ? prev[(u64)(g.k0 + (unsigned)(k + i)) * C + c] : state[(u64)((int)hist + k + i) * C + c];
        acc = fmaf(w[(u64)c * K + j], v, acc);
    }
    out[(u64)r * C + c] += silu(acc);
}
// The state after the kept rows. grid = (ceil(C / 256), conversations).
extern "C" __global__ void astral_q4_ple_conv_state_l(const float* __restrict__ prev, const void* __restrict__ tab, u64 state_off, unsigned C,
                                                      unsigned hist) { PDL_WAIT();
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    const SegT& g = seg_at(tab, blockIdx.y);
    if (c >= C || g.k == 0u) return;
    float* state = reinterpret_cast<float*>(g.base + state_off);
    for (unsigned r = 0; r < hist; ++r) {
        const unsigned j = g.k + r;
        state[(u64)r * C + c] = j < hist ? state[(u64)j * C + c] : prev[(u64)(g.k0 + j - hist) * C + c];
    }
}
