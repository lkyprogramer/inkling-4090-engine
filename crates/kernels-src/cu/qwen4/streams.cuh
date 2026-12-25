// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of qwen4.cu, which includes it in order.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;\n griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT() do {} while (0)
#endif

typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// Sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the total.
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
__device__ __forceinline__ float bf16f(u16 b) { return __uint_as_float((unsigned)b << 16); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// KV-3 (ASTRAL_Q4_LAZY): the rows table of a verify whose rows may belong to several conversations: RowT[8], then SegT[4] (one per
// conversation, unused ones all 0). Every conversation's state has the same layout, so a kernel gets a state buffer as its offset from
// the state's base and the base from the row. New rows: r0 .. r0 + n at positions pos ..; the rows kept of the verify before, whose
// updates of the recurrent state are still to be made: k0 .. k0 + k of that verify's record.
struct RowT { u64 base; unsigned pos, seg; };
struct SegT { u64 base; unsigned pos, r0, n, k0, k, pad; };
#define KV3_ROWS 8
__device__ __forceinline__ const SegT& seg_at(const void* tab, unsigned s) {
    return reinterpret_cast<const SegT*>(reinterpret_cast<const RowT*>(tab) + KV3_ROWS)[s];
}
// The position of row t and a state buffer of its conversation: TB, from the table (in the place of the position word), else pos_p[0] + t.
template <bool TB> __device__ __forceinline__ unsigned row_pos(const int* pos_p, unsigned t) {
    return TB ? reinterpret_cast<const RowT*>(pos_p)[t].pos : (unsigned)pos_p[0] + t;
}
template <bool TB, class T> __device__ __forceinline__ T* row_ptr(T* p, const int* pos_p, unsigned t) {
    return TB ? reinterpret_cast<T*>(reinterpret_cast<const RowT*>(pos_p)[t].base + reinterpret_cast<u64>(p)) : p;
}
// E4M3FN (bias 7, 3 mantissa bits, no infinities, 0x7F / 0xFF NaN).
__device__ __forceinline__ float e4m3fn(u8 b) {
    const unsigned e = (b >> 3) & 15u, m = b & 7u;
    float v;
    if (e == 15u && m == 7u) v = __int_as_float(0x7fc00000);
    else if (e == 0u) v = (float)m * 0.001953125f;   // m / 8 * 2^-6
    else v = ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
    return (b & 0x80u) ? -v : v;
}

// x += y over n values.
extern "C" __global__ void astral_q4_add(float* __restrict__ x, const float* __restrict__ y, u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) x[i] += y[i];
}

// L4 (ASTRAL_Q4_SNAP_BATCH=1): copies a list of chunks, one per block; desc holds [chunk][dst, src, 16-byte units]. The speculative
// snapshot / restore of the GDN and PLE state in one launch instead of one cuMemcpyDtoDAsync per buffer (the same bytes).
extern "C" __global__ void __launch_bounds__(256) astral_q4_copy_chunks(const u64* __restrict__ desc) { PDL_WAIT();
    const u64 b = blockIdx.x;
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(desc[3 * b]);
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(desc[3 * b + 1]);
    const unsigned n = (unsigned)desc[3 * b + 2];
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

// x *= sigmoid(g) over n values (the QSA output gate).
extern "C" __global__ void astral_q4_mul_sigmoid(float* __restrict__ x, const float* __restrict__ g, u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) x[i] *= sigm(g[i]);
}

// Q4-21 (opt-in ASTRAL_Q4_PREQ=1): x sigmoid(g) quantised as astral_quantize_x_q8 would quantise it (one warp per 32 values) into the
// int8 activations of the next dense int8 GEMM; x is not updated. The same values, so the same bits. groups = n / 32.
extern "C" __global__ void __launch_bounds__(256) astral_q4_mul_sigmoid_q8(const float* __restrict__ x, const float* __restrict__ g,
                                                                           signed char* __restrict__ xq, float* __restrict__ xd,
                                                                           unsigned groups) { PDL_WAIT();
    const unsigned b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31u;
    if (b >= groups) return;
    const u64 i = (u64)b * 32u + lane;
    float v = x[i];
    v *= sigm(g[i]);
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a * (1.0f / 127.0f);
    xq[i] = (signed char)(a == 0.0f ? 0 : __float2int_rn(v / d));
    if (lane == 0u) xd[b] = d;
}

// Embedding rows (BF16, gathered on the host) repeated into every stream: x[t][s][i] = e[t][i].
// grid = (ceil(hidden / 256), T).
extern "C" __global__ void astral_q4_embed_streams(const u16* __restrict__ e, float* __restrict__ x, unsigned hidden, unsigned streams) { PDL_WAIT();
    const unsigned t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const float v = bf16f(e[(u64)t * hidden + i]);
    for (unsigned s = 0; s < streams; ++s) x[((u64)t * streams + s) * hidden + i] = v;
}

// RMSNorm of each group of `group` values: y[t][g group + i] = x * rsqrt(mean(x^2) + eps) * w[(g group + i) % w_period].
// grid = (groups per row, T), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_q4_rms_groups(const float* __restrict__ x, unsigned x_stride, const float* __restrict__ w,
                                                                       unsigned w_period, float* __restrict__ y, unsigned y_stride,
                                                                       unsigned group, float eps) { PDL_WAIT();
    const unsigned g = blockIdx.x, t = blockIdx.y;
    const float* xr = x + (u64)t * x_stride + (u64)g * group;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) ss = fmaf(xr[i], xr[i], ss);
    const float inv = rsqrtf(block_sum(ss) / (float)group + eps);
    float* yr = y + (u64)t * y_stride + (u64)g * group;
    for (unsigned i = threadIdx.x; i < group; i += blockDim.x) yr[i] = xr[i] * inv * w[((u64)g * group + i) % w_period];
}

// ---------------------------------------------------------------------------------------------
// Gated residual (Q4-05). n: normalised streams [t][S H]; dz: [t][R (down) | S (inject)] rows
// dz_stride apart, the GEMV of [input_mix_weight_down; block_inject_weight] with n. up: BF16
// [S H][R]. Sub-layer input: in[t][i] = sum_k sigmoid(up[k H + i] . silu(dz[0..R] / S)) n[k][i] / S;
// inject scales inj[t][k] = 2 sigmoid(dz[R + k] / S) (skipped when inj is null: the final mixer).
// grid = (H / 8, T), 256 threads: warp w owns column i = 8 blockIdx.x + w, lanes split R.
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_mix(const float* __restrict__ n, const float* __restrict__ dz, unsigned dz_stride,
                                                                   const u16* __restrict__ up, unsigned R, float* __restrict__ in,
                                                                   float* __restrict__ inj, unsigned S, unsigned H) { PDL_WAIT();
    extern __shared__ float a[];   // [R]
    const unsigned t = blockIdx.y, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const float* d = dz + (u64)t * dz_stride;
    const float inv_s = 1.0f / (float)S;
    for (unsigned r = threadIdx.x; r < R; r += blockDim.x) a[r] = silu(d[r] * inv_s);
    if (inj && blockIdx.x == 0 && threadIdx.x < S) inj[(u64)t * S + threadIdx.x] = 2.0f * sigm(d[R + threadIdx.x] * inv_s);
    __syncthreads();
    const unsigned i = blockIdx.x * 8u + warp;
    if (i >= H) return;
    float acc = 0.0f;
    for (unsigned k = 0; k < S; ++k) {
        const u16* row = up + ((u64)k * H + i) * R;
        float dot = 0.0f;
        for (unsigned r = lane; r < R; r += 32u) dot = fmaf(bf16f(row[r]), a[r], dot);
        dot = warp_sum(dot);
        acc = fmaf(sigm(dot), n[((u64)t * S + k) * H + i], acc);
    }
    if (lane == 0) in[(u64)t * H + i] = acc * inv_s;
}

// Q4-14e: astral_q4_hc_mix over HC_TT tokens per block, for prefill launches; each warp owns two columns. A block
// loads its tokens' SiLU inputs into shared memory once; a warp reads its columns' up rows once per group of HC_TG
// tokens instead of once per token (the per-token grid re-read 4 MiB of up per token from L2), forms the lanes' partial
// dot products (each activation read from shared memory serves both columns) and reduces the group's HC_TG sums
// together: at lane distances 16, 8, ... each lane keeps the half of its values whose bit matches its own and adds the
// partner's (the steps that remain add as warp_sum does), so with groups of 16 lanes 2 m and 2 m + 1 end with token
// m's sum after 16 shuffles instead of 80. Each sum is the same tree as warp_sum's xor butterfly (pairs at distance 16, then 8, 4, 2,
// 1; float addition commutes), and every output is computed as astral_q4_hc_mix computes it (lane partial sums over
// r = lane + 32 j in order, then the streams k in order), so the results are the same bit for bit. The group loop
// stays rolled: fully unrolled 32-token bodies ran several times slower than their instruction and memory counts
// (instruction fetch); groups of 16 measured fastest (8 and 4 slower). R <= 32 HC_RJ, H a multiple of 16. grid = (H / 16, ceil(T / HC_TT)), 256
// threads, shared HC_TT R floats.
#define HC_TT 32u
#define HC_TG 16u
#define HC_RJ 8u
// One halving step at lane distance D over values (m, m + HS), m < HS: keep the one whose bit D matches the lane's.
template <unsigned D, unsigned HS>
__device__ __forceinline__ void hc_half_step(float (&v)[HC_TG], unsigned lane) {
    const bool hi = (lane & D) != 0u;
#pragma unroll
    for (unsigned m = 0; m < HS; ++m) {
        const float keep = hi ? v[m + HS] : v[m];
        const float send = hi ? v[m] : v[m + HS];
        v[m] = keep + __shfl_xor_sync(0xffffffffu, send, D);
    }
}
// v[m] for m < HC_TG on every lane -> v[0] on the lanes l with (l >> HC_TGS) % HC_TG = m: the xor-butterfly sum of value m.
#if HC_TG == 16
#define HC_TGS 1u
__device__ __forceinline__ void hc_group_sum(float (&v)[HC_TG], unsigned lane) {
    hc_half_step<16, 8>(v, lane);
    hc_half_step<8, 4>(v, lane);
    hc_half_step<4, 2>(v, lane);
    hc_half_step<2, 1>(v, lane);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
}
#elif HC_TG == 8
#define HC_TGS 2u
__device__ __forceinline__ void hc_group_sum(float (&v)[HC_TG], unsigned lane) {
    hc_half_step<16, 4>(v, lane);
    hc_half_step<8, 2>(v, lane);
    hc_half_step<4, 1>(v, lane);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
}
#elif HC_TG == 4
#define HC_TGS 3u
__device__ __forceinline__ void hc_group_sum(float (&v)[HC_TG], unsigned lane) {
    hc_half_step<16, 2>(v, lane);
    hc_half_step<8, 1>(v, lane);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 4);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
}
#endif
extern "C" __global__ void __launch_bounds__(256) astral_q4_hc_mix_tiled(const float* __restrict__ n, const float* __restrict__ dz, unsigned dz_stride,
                                                                         const u16* __restrict__ up, unsigned R, float* __restrict__ in,
                                                                         float* __restrict__ inj, unsigned S, unsigned H, unsigned T) { PDL_WAIT();
    extern __shared__ float a[];   // [HC_TT][R]; rows past the launch's last token are not written and their sums not used
    const unsigned t0 = blockIdx.y * HC_TT, nt = min(HC_TT, T - t0), lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const float inv_s = 1.0f / (float)S;
    for (unsigned r = threadIdx.x; r < R; r += blockDim.x) {   // all of this thread's loads first, then the SiLUs
        float x[HC_TT];
#pragma unroll
        for (unsigned tt = 0; tt < HC_TT; ++tt) x[tt] = tt < nt ? dz[(u64)(t0 + tt) * dz_stride + r] : 0.0f;
#pragma unroll
        for (unsigned tt = 0; tt < HC_TT; ++tt)
            if (tt < nt) a[tt * R + r] = silu(x[tt] * inv_s);
    }
    if (inj && blockIdx.x == 0 && threadIdx.x < S)
        for (unsigned tt = 0; tt < nt; ++tt) inj[(u64)(t0 + tt) * S + threadIdx.x] = 2.0f * sigm(dz[(u64)(t0 + tt) * dz_stride + R + threadIdx.x] * inv_s);
    __syncthreads();
    const unsigned i0 = blockIdx.x * 16u + 2u * warp, i1 = i0 + 1u;
    if (i0 >= H) return;
    const unsigned nj = lane < R ? (R - lane + 31u) / 32u : 0u;   // this lane's terms r = lane + 32 j < R
    const unsigned m = (lane >> HC_TGS) & (HC_TG - 1u);            // the group token whose sum this lane ends with
#pragma unroll 1
    for (unsigned g = 0; g < HC_TT && g < nt; g += HC_TG) {
        const unsigned tt = g + m;
        const bool own = tt < nt;
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (unsigned k = 0; k < S; ++k) {
            const u16* row0 = up + ((u64)k * H + i0) * R;
            float w0[HC_RJ], w1[HC_RJ], v0[HC_TG], v1[HC_TG];
#pragma unroll
            for (unsigned j = 0; j < HC_RJ; ++j) {
                w0[j] = j < nj ? bf16f(row0[lane + 32u * j]) : 0.0f;
                w1[j] = j < nj ? bf16f(row0[R + lane + 32u * j]) : 0.0f;
            }
            const float n0 = own ? n[((u64)(t0 + tt) * S + k) * H + i0] : 0.0f;
            const float n1 = own ? n[((u64)(t0 + tt) * S + k) * H + i1] : 0.0f;
#pragma unroll
            for (unsigned q = 0; q < HC_TG; ++q) {
                const float* at = a + (g + q) * R;
                float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                for (unsigned j = 0; j < HC_RJ; ++j)
                    if (j < nj) {
                        const float x = at[lane + 32u * j];
                        d0 = fmaf(w0[j], x, d0);
                        d1 = fmaf(w1[j], x, d1);
                    }
                v0[q] = d0;
                v1[q] = d1;
            }
            hc_group_sum(v0, lane);
            hc_group_sum(v1, lane);
            acc0 = fmaf(sigm(v0[0]), n0, acc0);
            acc1 = fmaf(sigm(v1[0]), n1, acc1);
        }
        if (own && (lane & ((1u << HC_TGS) - 1u)) == 0u) {
            in[(u64)(t0 + tt) * H + i0] = acc0 * inv_s;
            in[(u64)(t0 + tt) * H + i1] = acc1 * inv_s;
        }
    }
}

// x[t][k][i] += y[t][i] * inj[t][k]. grid = (ceil(S H / 256), T).
extern "C" __global__ void astral_q4_hc_inject(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, unsigned S, unsigned H) { PDL_WAIT();
    const unsigned t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= S * H) return;
    x[(u64)t * S * H + c] = fmaf(y[(u64)t * H + c % H], inj[(u64)t * S + c / H], x[(u64)t * S * H + c]);
}

// ---------------------------------------------------------------------------------------------
// PLE (Q4-05). FP8 E4M3 table rows (gathered on the host) to f32: out[i] = e4m3(rows[i]) * scale.
extern "C" __global__ void astral_q4_fp8_rows(const u8* __restrict__ rows, float* __restrict__ out, float scale, u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) out[i] = e4m3fn(rows[i]) * scale;
}

// Per token and stream k: key = rms(key[t][k]) nk, query = rms(x[t][k]) nq, dot = key . query / sqrt(H),
// g = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6))); gated[t][k][i] = g value[t][i] (the PLE output
// before the conv term) and line[t][k][i] = rms(gated[t][k]) nc (the conv input).
// grid = (S, T), 256 threads.
extern "C" __global__ void __launch_bounds__(256) astral_q4_ple_gate(const float* __restrict__ key, const float* __restrict__ x,
                                                                     const float* __restrict__ value, const float* __restrict__ nk,
                                                                     const float* __restrict__ nq, const float* __restrict__ nc,
                                                                     float* __restrict__ gated, float* __restrict__ line,
                                                                     unsigned S, unsigned H, float eps) { PDL_WAIT();
    const unsigned k = blockIdx.x, t = blockIdx.y;
    const u64 base = ((u64)t * S + k) * H;
    const float* kr = key + base;
    const float* xr = x + base;
    const float* vr = value + (u64)t * H;
    float sk = 0.0f, sq = 0.0f, sv = 0.0f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) {
        sk = fmaf(kr[i], kr[i], sk);
        sq = fmaf(xr[i], xr[i], sq);
        sv = fmaf(vr[i], vr[i], sv);
    }
    const float ik = rsqrtf(block_sum(sk) / (float)H + eps), iq = rsqrtf(block_sum(sq) / (float)H + eps);
    const float mv = block_sum(sv) / (float)H;
    float dot = 0.0f;
    for (unsigned i = threadIdx.x; i < H; i += blockDim.x) dot = fmaf(kr[i] * ik * nk[(u64)k * H + i], xr[i] * iq * nq[(u64)k * H + i], dot);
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

// Dilated causal depthwise conv over the conv inputs (state rows [hist][C], oldest first, then
// line [t][C]) plus SiLU, added to out: out[t][c] += silu(sum_j w[c][j] L(t + hist - (K - 1 - j) dil)).
// grid = (ceil(C / 256), T).
extern "C" __global__ void astral_q4_ple_conv(float* __restrict__ out, const float* __restrict__ line, const float* __restrict__ state,
                                              const float* __restrict__ w, unsigned C, unsigned K, unsigned dil, unsigned hist) { PDL_WAIT();
    const unsigned t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float acc = 0.0f;
    for (unsigned j = 0; j < K; ++j) {
        const int r = (int)(t + hist) - (int)((K - 1 - j) * dil);
        const float v = r < (int)hist ? state[(u64)r * C + c] : line[(u64)(r - (int)hist) * C + c];
        acc = fmaf(w[(u64)c * K + j], v, acc);
    }
    out[(u64)t * C + c] += silu(acc);
}

// state = the last hist rows of [state; line[0..ntok)]. One thread per channel, rows in order
// (a row is read before it is overwritten). grid = ceil(C / 256).
extern "C" __global__ void astral_q4_ple_conv_state(const float* __restrict__ line, float* __restrict__ state, unsigned C, unsigned hist, unsigned ntok) { PDL_WAIT();
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (unsigned r = 0; r < hist; ++r) {
        const unsigned j = ntok + r;
        state[(u64)r * C + c] = j < hist ? state[(u64)j * C + c] : line[(u64)(j - hist) * C + c];
    }
}

// ---------------------------------------------------------------------------------------------
// GDN output norm (Q4-06): y = rms(x_h) * w * gate(z_h) per value head, gate = sigmoid (kind 1,
// Qwen4) or silu (kind 0). x, y: [t][vh][dv]; z rows z_stride apart. grid = (vh, T), dv threads.
extern "C" __global__ void astral_q4_gated_norm(const float* __restrict__ x, const float* __restrict__ z, unsigned z_stride,
                                                const float* __restrict__ w, float* __restrict__ y, unsigned vh, unsigned dv,
                                                float eps, unsigned kind) { PDL_WAIT();
    const unsigned h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const u64 base = ((u64)t * vh + h) * dv;
    const float v = i < dv ? x[base + i] : 0.0f;
    const float inv = rsqrtf(block_sum(v * v) / (float)dv + eps);
    if (i >= dv) return;
    const float zv = z[(u64)t * z_stride + (u64)h * dv + i];
    y[base + i] = v * inv * w[i] * (kind == 1u ? sigm(zv) : silu(zv));
}

// Q4-21 (opt-in ASTRAL_Q4_PREQ=1): astral_q4_gated_norm quantised as astral_quantize_x_q8 would quantise its output (one warp per
// 32 values: d = amax / 127, q = rn(y / d)), into the int8 activations of the next dense int8 GEMM; y itself is not stored. The
// same values, so the same bits as the two launches. dv threads (dv % 32 == 0); xq [t][vh dv], xd [t][vh dv / 32].
extern "C" __global__ void astral_q4_gated_norm_q8(const float* __restrict__ x, const float* __restrict__ z, unsigned z_stride,
                                                   const float* __restrict__ w, signed char* __restrict__ xq, float* __restrict__ xd,
                                                   unsigned vh, unsigned dv, float eps, unsigned kind) { PDL_WAIT();
    const unsigned h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const u64 base = ((u64)t * vh + h) * dv;
    const float v = x[base + i];
    const float inv = rsqrtf(block_sum(v * v) / (float)dv + eps);
    const float zv = z[(u64)t * z_stride + (u64)h * dv + i];
    const float yv = v * inv * w[i] * (kind == 1u ? sigm(zv) : silu(zv));
    float a = fabsf(yv);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a * (1.0f / 127.0f);
    xq[base + i] = (signed char)(a == 0.0f ? 0 : __float2int_rn(yv / d));
    if ((i & 31u) == 0u) xd[(base + i) >> 5] = d;
}

// ---------------------------------------------------------------------------------------------
// QSA indexer (Q4-07). rope_half: rotate-half on the first rot dims at position pos, inverse
// frequencies as in qwen.cu (theta^(-2i/rot), f32), the half partner read from shared memory.
__device__ __forceinline__ float rope_at(const float* xs, unsigned i, unsigned rot, unsigned pos, float theta) {
    if (i >= rot) return xs[i];
    const unsigned half = rot / 2u, f = i % half;
    const float inv_freq = powf(theta, -2.0f * (float)f / (float)rot);
    float sn, cs;
    sincosf((float)pos * inv_freq, &sn, &cs);
    return i < half ? xs[i] * cs - xs[i + half] * sn : xs[i] * cs + xs[i - half] * sn;
}
