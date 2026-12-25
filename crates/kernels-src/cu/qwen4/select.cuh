// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of qwen4.cu, which includes it in order.

// Q4-14 greedy choice on the device: out[r] = the first index of the largest of row r's n logits (rows
// stride apart), as the host's argmax (a NaN never wins; a row with nothing above -inf gives 0). One block
// per row, blockDim.x a multiple of 32 (<= 1024): each thread keeps the first largest of its stride, then
// (value, lower index) wins through the warps and the block.
__device__ __forceinline__ void argmax_merge(float& bv, unsigned& bi, float ov, unsigned oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}
extern "C" __global__ void astral_q4_argmax_rows(const float* __restrict__ x, unsigned n, unsigned stride, int* __restrict__ out) { PDL_WAIT();
    __shared__ float sv[32];
    __shared__ unsigned si[32];
    const float* l = x + (u64)blockIdx.x * stride;
    float bv = -INFINITY;
    unsigned bi = 0u;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = l[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
    const unsigned w = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    if (lane == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w != 0) return;
    const unsigned nw = blockDim.x >> 5;
    bv = lane < nw ? sv[lane] : -INFINITY;
    bi = lane < nw ? si[lane] : 0u;
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
    if (lane == 0) out[blockIdx.x] = (int)bi;
}

// Q4-21 (opt-in ASTRAL_Q4_ARGMAX_MB=1): astral_q4_argmax_rows over many blocks, the same choice. astral_q4_argmax_part:
// block (p, r) keeps the first largest of chunk p of row r (P chunks of ceil(n / P)) as part[r][p] = {value bits, index},
// {-inf, ~0} when nothing in the chunk is above -inf; astral_q4_argmax_fin merges a row's P partials (value, then the lower
// index) and gives 0 when nothing is above -inf. A row's first largest is its chunk's first largest, so the merge finds it.
__device__ __forceinline__ void argmax_block(float& bv, unsigned& bi, float* sv, unsigned* si) {
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
    const unsigned w = threadIdx.x >> 5, lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    if (lane == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    bv = lane < nw ? sv[lane] : -INFINITY;
    bi = lane < nw ? si[lane] : 0xffffffffu;
    for (int o = 16; o > 0; o >>= 1) argmax_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_argmax_part(const float* __restrict__ x, unsigned n, unsigned stride, unsigned* __restrict__ part) { PDL_WAIT();
    __shared__ float sv[32];
    __shared__ unsigned si[32];
    const unsigned p = blockIdx.x, P = gridDim.x, r = blockIdx.y;
    const unsigned chunk = (n + P - 1u) / P, lo = min(p * chunk, n), hi = min(lo + chunk, n);
    const float* l = x + (u64)r * stride;
    float bv = -INFINITY;
    unsigned bi = 0xffffffffu;
    for (unsigned i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const float v = l[i];
        if (v > bv) { bv = v; bi = i; }
    }
    argmax_block(bv, bi, sv, si);
    if (threadIdx.x == 0) {
        part[((u64)r * P + p) * 2u] = __float_as_uint(bv);
        part[((u64)r * P + p) * 2u + 1u] = bi;
    }
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_argmax_fin(const unsigned* __restrict__ part, unsigned P, int* __restrict__ out) { PDL_WAIT();
    __shared__ float sv[32];
    __shared__ unsigned si[32];
    const unsigned r = blockIdx.x;
    float bv = -INFINITY;
    unsigned bi = 0xffffffffu;
    for (unsigned p = threadIdx.x; p < P; p += blockDim.x)
        argmax_merge(bv, bi, __uint_as_float(part[((u64)r * P + p) * 2u]), part[((u64)r * P + p) * 2u + 1u]);
    argmax_block(bv, bi, sv, si);
    if (threadIdx.x == 0) out[r] = bv == -INFINITY ? 0 : (int)bi;
}

// Q4-21 (ASTRAL_Q4_GPU_SAMPLE): a sampled row's candidates, so that the host reads a few hundred values, not the vocabulary.
// One block per row r (rows stride apart, R = gridDim.x rows; a row with spans[r] < 0 is skipped): out[2r] = the bits of the
// row's largest finite logit m (-inf when none), out[2r + 1] = how many finite logits lie in [m - spans[r], m] (it can pass C);
// the first min(count, C) of them as {index, logit bits} pairs at out + 2R + 2Cr, in no fixed order (the host orders them).
// The host computes lo = m - span in f32 as here, so a row read whole gives the same set.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_sample_cand(const float* __restrict__ x, unsigned n, unsigned stride, const float* __restrict__ spans,
                                                                       unsigned C, unsigned* __restrict__ out) { PDL_WAIT();
    __shared__ float sv[32];
    __shared__ unsigned cnt;
    const unsigned r = blockIdx.x, R = gridDim.x;
    const float span = spans[r];
    if (!(span >= 0.0f)) return;
    const float* l = x + (u64)r * stride;
    unsigned* body = out + 2u * R + 2u * (u64)C * r;
    float m = -INFINITY;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = l[i];
        if (isfinite(v)) m = fmaxf(m, v);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const unsigned w = threadIdx.x >> 5, lane = threadIdx.x & 31u, nw = blockDim.x >> 5;
    if (lane == 0) sv[w] = m;
    if (threadIdx.x == 0) cnt = 0u;
    __syncthreads();
    m = lane < nw ? sv[lane] : -INFINITY;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (m != -INFINITY) {
        const float lo = m - span;
        for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
            const float v = l[i];
            if (isfinite(v) && v >= lo) {
                const unsigned k = atomicAdd(&cnt, 1u);
                if (k < C) { body[2u * k] = i; body[2u * k + 1u] = __float_as_uint(v); }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) { out[2u * r] = __float_as_uint(m); out[2u * r + 1u] = cnt; }
}

// S4-a (opt-in ASTRAL_Q4_SAMPLE_SEL=1): what astral_q4_sample_cand and the host's top_k bisection in Session::cand_rows give,
// in one host round trip. Grid (B, R), 256 threads: block b of row r reads chunk b (of ceil(n / B)) of row r. One span and one
// k for every row. Scratch sel (u32): pmax[R][B] (partial maxima), pcnt[R][B] (finite logits >= lo = m - span), pcnt2[R][B]
// (finite logits >= the row's threshold), hist[R][4][256] (radix histograms of the ordered keys of the finite logits >= lo,
// a byte per pass from the top) and st[R][4][4] (st[r][j - 1] = {key prefix of j bytes, rank left} after selection j;
// st[r][3] = {m bits, threshold bits, more than C}). A row with more than C logits in its span and 0 < k <= C keeps every
// finite logit >= its k-th largest (they lie in the span); other rows keep the span (lo, as astral_q4_sample_cand). The host
// orders candidates by (logit, index) and keeps top_k, so this gives the bisection's distribution: both sets hold every
// logit at or above the k-th largest. out: R heads {m bits (-inf when none), count (~0 when more than C: the host reads the
// row whole), offset}, then the rows' {index, logit bits} pairs in row order from out + 3R, unordered within a row.
__device__ __forceinline__ unsigned sel_key(float v) {
    const unsigned u = __float_as_uint(v);
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}
__device__ __forceinline__ float sel_unkey(unsigned k) { return __uint_as_float(k ^ ((k >> 31) ? 0x80000000u : 0xffffffffu)); }
struct SelRow {
    const float* l;
    unsigned lo, hi;
    unsigned *pmax, *pcnt, *pcnt2, *hist, *st;
};
__device__ __forceinline__ SelRow sel_row(const float* x, unsigned n, unsigned stride, unsigned* sel, unsigned r) {
    const unsigned b = blockIdx.x, B = gridDim.x, R = gridDim.y;
    const unsigned chunk = (n + B - 1u) / B;
    SelRow s;
    s.l = x + (u64)r * stride;
    s.lo = min(b * chunk, n);
    s.hi = min(s.lo + chunk, n);
    s.pmax = sel + (u64)r * B;
    s.pcnt = sel + (u64)R * B + (u64)r * B;
    s.pcnt2 = sel + 2ull * R * B + (u64)r * B;
    s.hist = sel + 3ull * R * B + 1024ull * r;
    s.st = sel + 3ull * R * B + 1024ull * R + 16ull * r;
    return s;
}
// Block reductions (blockDim.x = 256); every thread gets the result.
__device__ float sel_max_all(float m, float* sv) {
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    if ((threadIdx.x & 31u) == 0) sv[threadIdx.x >> 5] = m;
    __syncthreads();
    m = sv[0];
    for (unsigned w = 1; w < (blockDim.x >> 5); w++) m = fmaxf(m, sv[w]);
    return m;
}
__device__ unsigned sel_sum_all(unsigned s, unsigned* su) {
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0) su[threadIdx.x >> 5] = s;
    __syncthreads();
    s = 0;
    for (unsigned w = 0; w < (blockDim.x >> 5); w++) s += su[w];
    return s;
}
// The row's largest finite logit from its B partials, and the sum of the first nb of B unsigned partials.
__device__ float sel_rowmax(const unsigned* pmax, unsigned B, float* sv) {
    float m = -INFINITY;
    for (unsigned i = threadIdx.x; i < B; i += blockDim.x) m = fmaxf(m, __uint_as_float(pmax[i]));
    return sel_max_all(m, sv);
}
__device__ unsigned sel_psum(const unsigned* p, unsigned nb, unsigned* su) {
    unsigned s = 0;
    for (unsigned i = threadIdx.x; i < nb; i += blockDim.x) s += p[i];
    return sel_sum_all(s, su);
}
// One radix step over a 256-bin histogram (blockDim.x = 256): the bin d holding the krem-th largest key (counting from the top
// bin) and the rank left within it. Every thread gets both.
__device__ void sel_digit(const unsigned* h, unsigned krem, unsigned* su, unsigned& d, unsigned& left) {
    __shared__ unsigned pick[2];
    const unsigned t = threadIdx.x, lane = t & 31u, w = t >> 5;
    const unsigned c = h[255u - t];
    unsigned inc = c;
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= (unsigned)o) inc += y;
    }
    __syncthreads();
    if (lane == 31u) su[w] = inc;
    __syncthreads();
    for (unsigned i = 0; i < w; i++) inc += su[i];
    const unsigned exc = inc - c;
    if (exc < krem && krem <= inc) { pick[0] = 255u - t; pick[1] = krem - exc; }
    __syncthreads();
    d = pick[0];
    left = pick[1];
}
__device__ __forceinline__ bool sel_narrow(unsigned total, unsigned C, unsigned k) { return total > C && k > 0u && k <= C; }

extern "C" __global__ void __launch_bounds__(256) astral_q4_sel_max(const float* __restrict__ x, unsigned n, unsigned stride, unsigned* __restrict__ sel) { PDL_WAIT();
    __shared__ float sv[8];
    const SelRow s = sel_row(x, n, stride, sel, blockIdx.y);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < 1024u; i += gridDim.x * blockDim.x) s.hist[i] = 0u;
    float m = -INFINITY;
    for (unsigned i = s.lo + threadIdx.x; i < s.hi; i += blockDim.x) {
        const float v = s.l[i];
        if (isfinite(v)) m = fmaxf(m, v);
    }
    m = sel_max_all(m, sv);
    if (threadIdx.x == 0) s.pmax[blockIdx.x] = __float_as_uint(m);
}

// pcnt, and the histogram of the top byte of the keys of the finite logits >= lo.
extern "C" __global__ void __launch_bounds__(256) astral_q4_sel_count(const float* __restrict__ x, unsigned n, unsigned stride, float span, unsigned* __restrict__ sel) { PDL_WAIT();
    __shared__ float sv[8];
    __shared__ unsigned su[8];
    __shared__ unsigned h[256];
    const SelRow s = sel_row(x, n, stride, sel, blockIdx.y);
    const float m = sel_rowmax(s.pmax, gridDim.x, sv);
    h[threadIdx.x] = 0u;
    __syncthreads();
    unsigned c = 0;
    if (m != -INFINITY) {
        const float lo = m - span;
        for (unsigned i = s.lo + threadIdx.x; i < s.hi; i += blockDim.x) {
            const float v = s.l[i];
            if (isfinite(v) && v >= lo) {
                c++;
                atomicAdd(&h[sel_key(v) >> 24], 1u);
            }
        }
    }
    c = sel_sum_all(c, su);
    if (threadIdx.x == 0) s.pcnt[blockIdx.x] = c;
    if (h[threadIdx.x]) atomicAdd(&s.hist[threadIdx.x], h[threadIdx.x]);
}

// Pass p (1..3) of a narrowed row: selects byte p - 1 of the k-th largest key from hist[p - 1], then counts byte p of the keys
// that share the p bytes chosen so far.
extern "C" __global__ void __launch_bounds__(256) astral_q4_sel_pass(const float* __restrict__ x, unsigned n, unsigned stride, float span, unsigned C,
                                                                   unsigned k, unsigned p, unsigned* __restrict__ sel) { PDL_WAIT();
    __shared__ float sv[8];
    __shared__ unsigned su[8];
    __shared__ unsigned h[256];
    const SelRow s = sel_row(x, n, stride, sel, blockIdx.y);
    const float m = sel_rowmax(s.pmax, gridDim.x, sv);
    if (m == -INFINITY) return;
    if (!sel_narrow(sel_psum(s.pcnt, gridDim.x, su), C, k)) return;
    unsigned prefix = p == 1u ? 0u : s.st[4u * (p - 2u)], krem = p == 1u ? k : s.st[4u * (p - 2u) + 1u], d, left;
    sel_digit(s.hist + 256u * (p - 1u), krem, su, d, left);
    prefix = (prefix << 8) | d;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        s.st[4u * (p - 1u)] = prefix;
        s.st[4u * (p - 1u) + 1u] = left;
    }
    h[threadIdx.x] = 0u;
    __syncthreads();
    const float lo = m - span;
    const unsigned sh = 24u - 8u * p;
    for (unsigned i = s.lo + threadIdx.x; i < s.hi; i += blockDim.x) {
        const float v = s.l[i];
        if (isfinite(v) && v >= lo) {
            const unsigned key = sel_key(v);
            if ((key >> (sh + 8u)) == prefix) atomicAdd(&h[(key >> sh) & 255u], 1u);
        }
    }
    __syncthreads();
    if (h[threadIdx.x]) atomicAdd(&s.hist[256u * p + threadIdx.x], h[threadIdx.x]);
}

// The row's threshold (its k-th largest logit for a narrowed row, else lo) and pcnt2; block 0 records them in st[r][3].
extern "C" __global__ void __launch_bounds__(256) astral_q4_sel_thresh(const float* __restrict__ x, unsigned n, unsigned stride, float span, unsigned C,
                                                                     unsigned k, unsigned* __restrict__ sel) { PDL_WAIT();
    __shared__ float sv[8];
    __shared__ unsigned su[8];
    const SelRow s = sel_row(x, n, stride, sel, blockIdx.y);
    const float m = sel_rowmax(s.pmax, gridDim.x, sv);
    const unsigned total = sel_psum(s.pcnt, gridDim.x, su);
    const bool narrow = m != -INFINITY && sel_narrow(total, C, k);
    const bool over = m != -INFINITY && total > C && !narrow;
    float th = m - span;
    if (narrow) {
        unsigned d, left;
        sel_digit(s.hist + 768u, s.st[9], su, d, left);
        th = sel_unkey((s.st[8] << 8) | d);
    }
    unsigned c = 0;
    if (m != -INFINITY && !over)
        for (unsigned i = s.lo + threadIdx.x; i < s.hi; i += blockDim.x) {
            const float v = s.l[i];
            if (isfinite(v) && v >= th) c++;
        }
    c = sel_sum_all(c, su);
    if (threadIdx.x == 0) s.pcnt2[blockIdx.x] = c;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        s.st[12] = __float_as_uint(m);
        s.st[13] = __float_as_uint(th);
        s.st[14] = over ? 1u : 0u;
    }
}

// The heads and the candidates: row r's pairs start after the rows before it that are not over C.
extern "C" __global__ void __launch_bounds__(256) astral_q4_sel_emit(const float* __restrict__ x, unsigned n, unsigned stride, unsigned C,
                                                                   unsigned* __restrict__ sel, unsigned* __restrict__ out) { PDL_WAIT();
    __shared__ unsigned su[8];
    __shared__ unsigned cnt;
    const unsigned r = blockIdx.y, R = gridDim.y, B = gridDim.x;
    unsigned base = 0;
    for (unsigned q = 0; q < r; q++) {
        const SelRow o = sel_row(x, n, stride, sel, q);
        const unsigned nq = sel_psum(o.pcnt2, B, su);
        if (o.st[14] == 0u && nq <= C) base += nq;
    }
    const SelRow s = sel_row(x, n, stride, sel, r);
    const unsigned nr = sel_psum(s.pcnt2, B, su);
    const bool over = s.st[14] != 0u || nr > C;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[3u * r] = s.st[12];
        out[3u * r + 1u] = over ? 0xffffffffu : nr;
        out[3u * r + 2u] = base;
    }
    if (over || nr == 0u) return;
    const unsigned off = base + sel_psum(s.pcnt2, blockIdx.x, su);
    const float th = __uint_as_float(s.st[13]);
    if (threadIdx.x == 0) cnt = 0u;
    __syncthreads();
    unsigned* body = out + 3u * R;
    for (unsigned i = s.lo + threadIdx.x; i < s.hi; i += blockDim.x) {
        const float v = s.l[i];
        if (isfinite(v) && v >= th) {
            const unsigned q = off + atomicAdd(&cnt, 1u);
            body[2u * (u64)q] = i;
            body[2u * (u64)q + 1u] = __float_as_uint(v);
        }
    }
}

// xr[t k + j] = x[t] (rows of dim): the expert GEMV reads one input row per (token, slot).
// grid = (ceil(dim / 256), T k).
extern "C" __global__ void astral_q4_rep_rows(const float* __restrict__ x, float* __restrict__ xr, unsigned dim, unsigned k) { PDL_WAIT();
    const unsigned r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    xr[(u64)r * dim + i] = x[(u64)(r / k) * dim + i];
}
