// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of qwen4.cu, which includes it in order.

// Per token at position p = pos[0] + t: indexer query heads (rms * qn, rope at p) to qi
// [t][ih][idim]; the raw indexer key (row offset off + ih idim) to raw[p % ring][idim]. raw is a
// ring of `ring` rows: it only has to hold the c - 1 positions of the block still open before
// this launch and the launch's own T (ring >= T + c - 1, or ring = capacity).
// grid = (ih + 1, T), idim threads (128).
template <bool TB>
__device__ __forceinline__ void astral_q4_idx_store_b(const float* __restrict__ qk, unsigned row_stride, unsigned off, const float* __restrict__ qn, float* __restrict__ qi, float* __restrict__ raw, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned rot, float theta, float eps, unsigned capacity, unsigned ring) {
    __shared__ float xs[256];
    const unsigned job = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const unsigned pos = min(row_pos<TB>(pos_p, t), capacity - 1u);
    const float x = qk[(u64)t * row_stride + off + (u64)job * idim + i];
    if (job == ih) {
        row_ptr<TB>(raw, pos_p, t)[(u64)(pos % ring) * idim + i] = x;
        return;
    }
    const float inv = rsqrtf(block_sum(x * x) / (float)idim + eps);
    xs[i] = x * inv * qn[i];
    __syncthreads();
    qi[((u64)t * ih + job) * idim + i] = rope_at(xs, i, rot, pos, theta);
}
extern "C" __global__ void astral_q4_idx_store(const float* __restrict__ qk, unsigned row_stride, unsigned off, const float* __restrict__ qn, float* __restrict__ qi, float* __restrict__ raw, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned rot, float theta, float eps, unsigned capacity, unsigned ring) { PDL_WAIT();
    astral_q4_idx_store_b<false>(qk, row_stride, off, qn, qi, raw, pos_p, ih, idim, rot, theta, eps, capacity, ring);
}
// KV-3: rows of a rows table.
extern "C" __global__ void astral_q4_idx_store_l(const float* __restrict__ qk, unsigned row_stride, unsigned off, const float* __restrict__ qn, float* __restrict__ qi, float* __restrict__ raw, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned rot, float theta, float eps, unsigned capacity, unsigned ring) { PDL_WAIT();
    astral_q4_idx_store_b<true>(qk, row_stride, off, qn, qi, raw, pos_p, ih, idim, rot, theta, eps, capacity, ring);
}

// Block keys of the blocks completed by this launch: block b (positions [b c, b c + c)) is
// complete once p = b c + c - 1 has been stored. key = rope(rms(mean of the c raw keys) * kn, b c).
// The raw keys are read from the ring (row = position % ring, see astral_q4_idx_store).
// grid = (T / c + 1), idim threads; block j handles b = pos[0] / c + j.
// KT: how the keys are stored, float or (ASTRAL_Q4_IDX_K16=1) __half: half the bytes to hold, move and score. astral_q4_idx_score_mma rounds
// its keys to f16 either way, so its scores keep their bits; the kernels for few rows then score the rounded key.
__device__ __forceinline__ void idx_put(float& d, float v) { d = v; }
__device__ __forceinline__ void idx_put(__half& d, float v) { d = __float2half_rn(v); }
__device__ __forceinline__ float idx_get(float v) { return v; }
__device__ __forceinline__ float idx_get(__half v) { return __half2float(v); }
template <bool TB, typename KT = float>
__device__ __forceinline__ void astral_q4_idx_blocks_b(const float* __restrict__ raw, KT* __restrict__ bkeys, const float* __restrict__ kn, const int* __restrict__ pos_p, unsigned ntok, unsigned c, unsigned idim, unsigned rot, float theta, float eps, unsigned ring) {
    __shared__ float xs[256];
    const unsigned p0 = TB ? seg_at(pos_p, blockIdx.y).pos : (unsigned)pos_p[0], i = threadIdx.x;
    if (TB) {
        const SegT& sg = seg_at(pos_p, blockIdx.y);
        ntok = sg.n;
        raw = reinterpret_cast<const float*>(sg.base + reinterpret_cast<u64>(raw));
        bkeys = reinterpret_cast<KT*>(sg.base + reinterpret_cast<u64>(bkeys));
    }
    const unsigned b = p0 / c + blockIdx.x;
    if ((u64)b * c + c > (u64)p0 + ntok) return;   // not complete yet
    float m = 0.0f;
    for (unsigned r = 0; r < c; ++r) m += raw[(u64)((b * c + r) % ring) * idim + i];
    m /= (float)c;
    const float inv = rsqrtf(block_sum(m * m) / (float)idim + eps);
    xs[i] = m * inv * kn[i];
    __syncthreads();
    idx_put(bkeys[(u64)b * idim + i], rope_at(xs, i, rot, b * c, theta));
}
extern "C" __global__ void astral_q4_idx_blocks(const float* __restrict__ raw, float* __restrict__ bkeys, const float* __restrict__ kn, const int* __restrict__ pos_p, unsigned ntok, unsigned c, unsigned idim, unsigned rot, float theta, float eps, unsigned ring) { PDL_WAIT();
    astral_q4_idx_blocks_b<false>(raw, bkeys, kn, pos_p, ntok, c, idim, rot, theta, eps, ring);
}
// KV-3: rows of a rows table.
extern "C" __global__ void astral_q4_idx_blocks_l(const float* __restrict__ raw, float* __restrict__ bkeys, const float* __restrict__ kn, const int* __restrict__ pos_p, unsigned ntok, unsigned c, unsigned idim, unsigned rot, float theta, float eps, unsigned ring) { PDL_WAIT();
    astral_q4_idx_blocks_b<true>(raw, bkeys, kn, pos_p, ntok, c, idim, rot, theta, eps, ring);
}
#define IDX_BLOCKS_H(NAME, TB)                                                                                                        \
    extern "C" __global__ void NAME(const float* __restrict__ raw, __half* __restrict__ bkeys, const float* __restrict__ kn,          \
                                    const int* __restrict__ pos_p, unsigned ntok, unsigned c, unsigned idim, unsigned rot, float theta, \
                                    float eps, unsigned ring) { PDL_WAIT();                                                           \
        astral_q4_idx_blocks_b<TB>(raw, bkeys, kn, pos_p, ntok, c, idim, rot, theta, eps, ring);                                      \
    }
IDX_BLOCKS_H(astral_q4_idx_blocks_h, false)
IDX_BLOCKS_H(astral_q4_idx_blocks_l_h, true)

// scores[t][b] = sum_h relu(qi[t0 + t][h] . bkeys[b]) / sqrt(idim) for the complete blocks b < (p + 1) / c
// of query t0 + t (p = pos[0] + t0 + t): one group of queries, scores holding the group only
// (its byte cap is the caller's; every score is computed as without groups).
// grid = (ceil(nbmax / 8), group size), 256 threads: one warp per block, lanes split idim (idim = 128).
template <typename KT>
__device__ __forceinline__ void idx_score_body(const float* __restrict__ qi, const KT* __restrict__ bkeys,
                                               float* __restrict__ scores, const int* __restrict__ pos_p,
                                               unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned first_score) {
    const unsigned t = blockIdx.y, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned b = blockIdx.x * 8u + warp;
    const unsigned pos = (unsigned)pos_p[0] + t0 + t;
    if (pos < first_score) return;
    const unsigned nb = (pos + 1u) / c;
    if (b >= nb || b >= nbmax) return;
    const KT* kb = bkeys + (u64)b * idim;
    float acc = 0.0f;
    for (unsigned h = 0; h < ih; ++h) {
        const float* q = qi + ((u64)(t0 + t) * ih + h) * idim;
        float d = 0.0f;
        for (unsigned j = lane; j < idim; j += 32u) d = fmaf(q[j], idx_get(kb[j]), d);
        acc += fmaxf(warp_sum(d), 0.0f);
    }
    if (lane == 0) scores[(u64)t * nbmax + b] = acc / sqrtf((float)idim);
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0) { PDL_WAIT();
    idx_score_body(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, 0u);
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_keep(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned first_score) { PDL_WAIT();
    idx_score_body(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, first_score);
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_h(const float* __restrict__ qi, const __half* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0) { PDL_WAIT();
    idx_score_body(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, 0u);
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_h_keep(const float* __restrict__ qi, const __half* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned first_score) { PDL_WAIT();
    idx_score_body(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, first_score);
}

// Every selector writes [0, nb) without reading scores for nb <= K. Trim just that prefix of this tile before
// loading queries and keys. p0 + r0 is the live position on graph replay, even when sg.pos - sg.r0 wrapped.
// The ordinary entry points pass a constant zero, so the compiler eliminates the check there.
__device__ __forceinline__ bool idx_score_suffix(unsigned p0, unsigned first_score, unsigned& r0, unsigned& rn) {
    const unsigned pos = p0 + r0;
    if (pos < first_score) {
        const unsigned skip = first_score - pos;
        if (skip >= rn) return false;
        r0 += skip;
        rn -= skip;
    }
    return true;
}

// M4-B: reduce-scatter of 32 per-lane sums over the warp. Each level is a level of warp_sum's xor butterfly (offsets
// 16, 8, 4, 2, 1, the lane's own value first) but sends only the half of the sums the lane does not keep, so 31
// shuffles finish 32 sums (warp_sum: 5 per sum). Every sum is added in warp_sum's tree, so it has warp_sum's bits;
// lane l ends with sum l in v[0].
template <int O>
__device__ __forceinline__ void rs_level(float (&v)[32], unsigned lane) {
    const bool hi = (lane & (unsigned)O) != 0u;
#pragma unroll
    for (int j = 0; j < O; ++j) {
        const float send = hi ? v[j] : v[j + O];
        const float keep = hi ? v[j + O] : v[j];
        v[j] = keep + __shfl_xor_sync(0xffffffffu, send, O);
    }
}

// M4-B: astral_q4_idx_score over a tile of rt query rows (queries in shared memory) and 8 block keys per warp (in
// registers; 64 per block). A pass of a warp makes 32 dot products (4 / ih rows x ih heads x 8 keys), each the lane's
// fmaf chain of astral_q4_idx_score (j = lane + 32 i, i ascending), finishes them with one reduce-scatter (rs_level),
// then adds the heads in order as there and divides by sqrt(idim): every score is bit for bit astral_q4_idx_score's.
// idim 128 (IDX_NJ x 32), ih 1, 2 or 4. grid = (ceil(nbmax / 64), ceil(rows / rt)), 256 threads, dynamic shared memory
// rt x ih x 128 floats.
#define IDX_NJ 4
#define IDX_KW 8
// SP (with TB): the grid holds a block for every tile of 64 keys the capacity has, of which a short conversation fills a few; its rows are
// split among so many blocks a tile as fit into the grid (every block then makes fewer passes; the scores do not change).
template <bool TB, bool SP = false, typename KT = float>
__device__ __forceinline__ void astral_q4_idx_score_rt_b(const float* __restrict__ qi, const KT* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows, unsigned rt, unsigned first_score = 0u) {
    extern __shared__ float qs[];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    unsigned r0 = blockIdx.y * rt, rn = min(rt, rows - r0), p0 = (unsigned)pos_p[0] + t0;
    if (TB) {   // a tile per conversation: its rows, its keys
        const SegT& sg = seg_at(pos_p, blockIdx.y);
        if (sg.n == 0u) return;
        r0 = sg.r0;
        rn = sg.n;
        p0 = sg.pos - sg.r0;
        bkeys = reinterpret_cast<const KT*>(sg.base + reinterpret_cast<u64>(bkeys));
    }
    if (!idx_score_suffix(p0, first_score, r0, rn)) return;
    // The tile's last row sees the most blocks: a block of warps past all of them has nothing to score.
    unsigned bx = blockIdx.x;
    if (SP) {
        const unsigned tiles = (min((p0 + r0 + rn) / c, nbmax) + 8u * IDX_KW - 1u) / (8u * IDX_KW);
        if (tiles == 0u) return;
        const unsigned rp = 4u / ih, np = (rn + rp - 1u) / rp, parts = min(gridDim.x / tiles, np), y = bx / tiles;
        if (y >= parts) return;
        bx -= y * tiles;
        const unsigned from = np * y / parts * rp, to = min(np * (y + 1u) / parts * rp, rn);
        r0 += from;
        rn = to - from;
    }
    if (bx * 8u * IDX_KW >= min((p0 + r0 + rn) / c, nbmax)) return;
    const unsigned w = ih * idim;
    for (unsigned i = threadIdx.x; i < rn * w; i += blockDim.x) qs[i] = qi[(u64)(t0 + r0) * w + i];
    __syncthreads();
    const unsigned b0 = (bx * 8u + warp) * IDX_KW;
    float k[IDX_KW][IDX_NJ];
#pragma unroll
    for (unsigned kk = 0; kk < IDX_KW; ++kk)
#pragma unroll
        for (unsigned i = 0; i < IDX_NJ; ++i) k[kk][i] = b0 + kk < nbmax ? idx_get(bkeys[(u64)(b0 + kk) * idim + lane + 32u * i]) : 0.0f;
    // After the reduce-scatter lane l holds dot product a = l / 8 (row a / ih of the pass, head a % ih), key b0 + l % 8.
    const unsigned rg = 4u / ih, la = lane / IDX_KW, kk = lane % IDX_KW, rr = la / ih, h = la - rr * ih, src = rr * ih * IDX_KW + kk;
    const float scale = sqrtf((float)idim);
    for (unsigned g0 = 0; g0 < rn; g0 += rg) {
        // The pass's last row sees the most blocks.
        if (b0 >= min((p0 + r0 + min(g0 + rg, rn)) / c, nbmax)) continue;
        float v[32];
#pragma unroll
        for (unsigned a = 0; a < 4u; ++a) {   // a = row of the pass x ih + head: query row g0 x ih + a of the tile
            const bool live = g0 * ih + a < rn * ih;
            float q[IDX_NJ];
#pragma unroll
            for (unsigned i = 0; i < IDX_NJ; ++i) q[i] = live ? qs[(g0 * ih + a) * idim + lane + 32u * i] : 0.0f;
#pragma unroll
            for (unsigned j = 0; j < IDX_KW; ++j) {
                float d = 0.0f;
#pragma unroll
                for (unsigned i = 0; i < IDX_NJ; ++i) d = fmaf(q[i], k[j][i], d);
                v[a * IDX_KW + j] = d;
            }
        }
        rs_level<16>(v, lane);
        rs_level<8>(v, lane);
        rs_level<4>(v, lane);
        rs_level<2>(v, lane);
        rs_level<1>(v, lane);
        const float m = fmaxf(v[0], 0.0f);
        float acc = 0.0f;
        for (unsigned hh = 0; hh < ih; ++hh) acc += __shfl_sync(0xffffffffu, m, src + hh * IDX_KW);
        const unsigned t = r0 + g0 + rr, b = b0 + kk;
        if (h == 0u && g0 + rr < rn && b < nbmax && b < (p0 + t + 1u) / c) scores[(u64)t * nbmax + b] = acc / scale;
    }
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_rt(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows, unsigned rt) { PDL_WAIT();
    astral_q4_idx_score_rt_b<false>(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, rows, rt);
}
// KV-3: rows of a rows table.
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_rt_l(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows, unsigned rt) { PDL_WAIT();
    astral_q4_idx_score_rt_b<true>(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, rows, rt);
}
// ASTRAL_Q4_IDX_FUSE=1: the same scores from the whole grid. The grid must have a block for every tile of 64 of nbmax.
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_sp_l(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows, unsigned rt) { PDL_WAIT();
    astral_q4_idx_score_rt_b<true, true>(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, rows, rt);
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_rt_keep(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows, unsigned rt, unsigned first_score) { PDL_WAIT();
    astral_q4_idx_score_rt_b<false>(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, rows, rt, first_score);
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_rt_l_keep(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows, unsigned rt, unsigned first_score) { PDL_WAIT();
    astral_q4_idx_score_rt_b<true>(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, rows, rt, first_score);
}
extern "C" __global__ void __launch_bounds__(256) astral_q4_idx_score_sp_l_keep(const float* __restrict__ qi, const float* __restrict__ bkeys, float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows, unsigned rt, unsigned first_score) { PDL_WAIT();
    astral_q4_idx_score_rt_b<true, true>(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, rows, rt, first_score);
}
#define IDX_SCORE_RT_H(NAME, TB, SP)                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) NAME(const float* __restrict__ qi, const __half* __restrict__ bkeys,            \
                                                           float* __restrict__ scores, const int* __restrict__ pos_p, unsigned ih,    \
                                                           unsigned idim, unsigned c, unsigned nbmax, unsigned t0, unsigned rows,     \
                                                           unsigned rt) { PDL_WAIT();                                                 \
        astral_q4_idx_score_rt_b<TB, SP>(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, rows, rt);                                 \
    }                                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(256) NAME##_keep(const float* __restrict__ qi, const __half* __restrict__ bkeys,     \
                                                                  float* __restrict__ scores, const int* __restrict__ pos_p,          \
                                                                  unsigned ih, unsigned idim, unsigned c, unsigned nbmax, unsigned t0, \
                                                                  unsigned rows, unsigned rt, unsigned first_score) { PDL_WAIT();     \
        astral_q4_idx_score_rt_b<TB, SP>(qi, bkeys, scores, pos_p, ih, idim, c, nbmax, t0, rows, rt, first_score);                    \
    }
IDX_SCORE_RT_H(astral_q4_idx_score_rt_h, false, false)
IDX_SCORE_RT_H(astral_q4_idx_score_rt_l_h, true, false)
IDX_SCORE_RT_H(astral_q4_idx_score_sp_l_h, true, true)

// Inclusive scan of v over the block (1024 threads); also returns the block total.
__device__ unsigned block_scan(unsigned v, unsigned* total) {
    __shared__ unsigned ws[32];
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= (unsigned)o) v += u;
    }
    __syncthreads();
    if (lane == 31u) ws[warp] = v;
    __syncthreads();
    if (warp == 0) {
        unsigned w = lane < (blockDim.x >> 5) ? ws[lane] : 0u;
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned u = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= (unsigned)o) w += u;
        }
        ws[lane] = w;
    }
    __syncthreads();
    const unsigned r = v + (warp ? ws[warp - 1] : 0u);
    *total = ws[(blockDim.x >> 5) - 1];
    __syncthreads();
    return r;
}

__device__ __forceinline__ unsigned score_key(float s) {
    const unsigned u = __float_as_uint(s);
    return u == 0x80000000u ? 0u : u;   // scores are >= 0: their bits order like the values; -0 is 0
}

// Kept blocks of each query, ascending: all b < nb when nb <= K, else the K highest scores, the
// lower block first among equal scores (radix select of the K-th largest key, then one ordered
// pass). One group of queries t0 + t (scores: the group's rows, as astral_q4_idx_score).
// kept: [t][K], nkept[t] over all queries. grid = group size, 1024 threads.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ kept,
                                                                      int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c,
                                                                      unsigned K, unsigned t0) { PDL_WAIT();
    __shared__ unsigned hist[256];
    __shared__ unsigned sel_bin, sel_above;
    const unsigned t = blockIdx.x, tid = threadIdx.x, tq = t0 + t;
    const unsigned nb = min(((unsigned)pos_p[0] + tq + 1u) / c, nbmax);
    const float* sc = scores + (u64)t * nbmax;
    int* out = kept + (u64)tq * K;
    if (nb <= K) {
        for (unsigned b = tid; b < nb; b += blockDim.x) out[b] = (int)b;
        if (tid == 0) nkept[tq] = (int)nb;
        return;
    }
    unsigned prefix = 0u, mask = 0u, remaining = K;
    for (int d = 24; d >= 0; d -= 8) {
        for (unsigned j = tid; j < 256u; j += blockDim.x) hist[j] = 0u;
        __syncthreads();
        for (unsigned b = tid; b < nb; b += blockDim.x) {
            const unsigned u = score_key(sc[b]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> d) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned above = 0u;
            int bin = 255;
            for (; bin > 0; --bin) {
                if (above + hist[bin] >= remaining) break;
                above += hist[bin];
            }
            sel_bin = (unsigned)bin;
            sel_above = above;
        }
        __syncthreads();
        prefix |= sel_bin << d;
        mask |= 255u << d;
        remaining -= sel_above;
        __syncthreads();
    }
    // prefix is the K-th largest key; remaining = how many of the keys equal to it are kept.
    unsigned eq_carry = 0u, sel_carry = 0u;
    for (unsigned base = 0; base < nb; base += blockDim.x) {
        const unsigned b = base + tid;
        const unsigned u = b < nb ? score_key(sc[b]) : 0u;
        const unsigned gt = (b < nb && u > prefix) ? 1u : 0u, eq = (b < nb && u == prefix) ? 1u : 0u;
        unsigned eq_tot, sel_tot;
        const unsigned eq_rank = block_scan(eq, &eq_tot) - eq + eq_carry;
        const unsigned take = gt | (eq & (eq_rank < remaining ? 1u : 0u));
        const unsigned at = block_scan(take, &sel_tot) - take + sel_carry;
        if (take) out[at] = (int)b;
        eq_carry += eq_tot;
        sel_carry += sel_tot;
    }
    if (tid == 0) nkept[tq] = (int)K;
}

// Q4-21 (opt-in ASTRAL_Q4_TOPK2=1): astral_q4_idx_topk with the same output (integer counts only, the same selection and
// order). The radix histograms add once per warp per distinct bin (__match_any_sync: similar scores share their top bytes,
// so per-lane shared atomics serialise on a few bins); the bin search runs on one warp (8 bins per lane, a shuffle scan)
// instead of a 256-step loop on one thread; the ordered pass ranks by warp ballots and one scan of the 32 warp counts.
// grid = group size, 1024 threads (32 warps).
__device__ __forceinline__ unsigned topk2_warp_excl(unsigned* wc, unsigned v, unsigned warp, unsigned lane, unsigned* total) {
    // wc[warp] = v (one lane per warp wrote it, synced by the caller); returns the sum over warps before `warp`.
    unsigned x = lane < 32u ? wc[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= (unsigned)o) x += u;
    }
    *total = __shfl_sync(0xffffffffu, x, 31);
    const unsigned incl = __shfl_sync(0xffffffffu, x, warp);
    return incl - v;
}
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk2(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ kept,
                                                                       int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c,
                                                                       unsigned K, unsigned t0) { PDL_WAIT();
    __shared__ unsigned hist[256];
    __shared__ unsigned wq[32], wt[32];
    __shared__ unsigned sel_bin, sel_above;
    const unsigned t = blockIdx.x, tid = threadIdx.x, tq = t0 + t, lane = tid & 31u, warp = tid >> 5;
    const unsigned nb = min(((unsigned)pos_p[0] + tq + 1u) / c, nbmax);
    const float* sc = scores + (u64)t * nbmax;
    int* out = kept + (u64)tq * K;
    if (nb <= K) {
        for (unsigned b = tid; b < nb; b += blockDim.x) out[b] = (int)b;
        if (tid == 0) nkept[tq] = (int)nb;
        return;
    }
    const unsigned lt = (1u << lane) - 1u;
    unsigned prefix = 0u, mask = 0u, remaining = K;
    for (int d = 24; d >= 0; d -= 8) {
        if (tid < 256u) hist[tid] = 0u;
        __syncthreads();
        for (unsigned base = 0; base < nb; base += blockDim.x) {
            const unsigned b = base + tid;
            const unsigned u = b < nb ? score_key(sc[b]) : 0u;
            const bool in = b < nb && (u & mask) == prefix;
            const unsigned bin = in ? (u >> d) & 255u : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (in && (peers & lt) == 0u) atomicAdd(&hist[bin], __popc(peers));
        }
        __syncthreads();
        if (warp == 0) {
            // lane l holds bins 255 - 8l down to 248 - 8l; the first bin (from the top) whose running count reaches
            // `remaining` is selected, bin 0 when none before it does (as the one-thread loop).
            unsigned hb[8], s = 0u;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) { hb[j] = hist[255u - 8u * lane - j]; s += hb[j]; }
            unsigned x = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= (unsigned)o) x += u;
            }
            const unsigned excl = x - s;
            const unsigned hit = __ballot_sync(0xffffffffu, x >= remaining);
            const unsigned owner = hit ? (unsigned)(__ffs(hit) - 1) : 31u;
            if (lane == owner) {
                unsigned above = excl;
                int bin = (int)(255u - 8u * lane - 7u);
#pragma unroll
                for (unsigned j = 0; j < 8u; ++j) {
                    const int bj = (int)(255u - 8u * lane - j);
                    if (bj == 0 || above + hb[j] >= remaining) { bin = bj; break; }
                    above += hb[j];
                }
                sel_bin = (unsigned)bin;
                sel_above = above;
            }
        }
        __syncthreads();
        prefix |= sel_bin << d;
        mask |= 255u << d;
        remaining -= sel_above;
        __syncthreads();
    }
    // prefix is the K-th largest key; remaining = how many of the keys equal to it are kept.
    unsigned eq_carry = 0u, sel_carry = 0u;
    for (unsigned base = 0; base < nb; base += blockDim.x) {
        const unsigned b = base + tid;
        const unsigned u = b < nb ? score_key(sc[b]) : 0u;
        const bool gt = b < nb && u > prefix, eq = b < nb && u == prefix;
        const unsigned eb = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wq[warp] = __popc(eb);
        __syncthreads();
        unsigned eq_tot;
        const unsigned eq_rank = eq_carry + topk2_warp_excl(wq, __popc(eb), warp, lane, &eq_tot) + __popc(eb & lt);
        const bool take = gt || (eq && eq_rank < remaining);
        const unsigned tb = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wt[warp] = __popc(tb);
        __syncthreads();
        unsigned sel_tot;
        const unsigned at = sel_carry + topk2_warp_excl(wt, __popc(tb), warp, lane, &sel_tot) + __popc(tb & lt);
        if (take) out[at] = (int)b;
        eq_carry += eq_tot;
        sel_carry += sel_tot;
        __syncthreads();   // wq / wt are rewritten by the next round
    }
    if (tid == 0) nkept[tq] = (int)K;
}

// Q4-21 (opt-in ASTRAL_Q4_TOPK3=1): astral_q4_idx_topk2 with the same output (integer counts only, the same selection and
// order) and fewer, wider passes: each thread loads 4 consecutive scores at a time (one float4 when the row is 16-byte aligned);
// the second radix pass also copies the keys of the selected top byte into shared memory when they fit (TOPK3_CAP), so the last
// two passes read those instead of the row; the ordered pass ranks with one block scan of packed (greater, equal) counts per
// 4,096 scores. ncu6: topk2 at 204,800 issued every 3 cycles, stalled on its one load per thread and on the shared atomics.
// grid = group size, 1024 threads (32 warps).
#define TOPK3_CAP 8192u
// The body of astral_q4_idx_topk3 for one row of nb scores (`sc`): the kept indexes into `out` (ascending) and their count into
// *nk. Shared by the row kernel and the segment pass of astral_q4_idx_topk_seg (1024 threads).
__device__ __forceinline__ void topk3_row(const float* __restrict__ sc, unsigned nb, unsigned K, int* __restrict__ out, int* __restrict__ nk) {
    __shared__ unsigned hist[256];
    __shared__ unsigned wsum[32];
    __shared__ unsigned sel_bin, sel_above, sel_cnt, ncand;
    __shared__ unsigned cand[TOPK3_CAP];
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if (nb <= K) {
        for (unsigned b = tid; b < nb; b += blockDim.x) out[b] = (int)b;
        if (tid == 0) *nk = (int)nb;
        return;
    }
    const unsigned lt = (1u << lane) - 1u;
    const bool v4 = (reinterpret_cast<size_t>(sc) & 15u) == 0u;
    auto load4 = [&](unsigned b0, unsigned (&u)[4]) {
        if (v4 && b0 + 3u < nb) {
            const float4 f = *reinterpret_cast<const float4*>(sc + b0);
            u[0] = score_key(f.x); u[1] = score_key(f.y); u[2] = score_key(f.z); u[3] = score_key(f.w);
        } else {
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) u[j] = b0 + j < nb ? score_key(sc[b0 + j]) : 0u;
        }
    };
    auto hadd = [&](bool in, unsigned bin) {   // all 32 lanes
        const unsigned peers = __match_any_sync(0xffffffffu, in ? bin : 256u);
        if (in && (peers & lt) == 0u) atomicAdd(&hist[bin], __popc(peers));
    };
    unsigned prefix = 0u, mask = 0u, remaining = K, cnt_sel = 0xffffffffu, nc = 0u;
    bool use_c = false;
    for (int d = 24; d >= 0; d -= 8) {
        if (tid < 256u) hist[tid] = 0u;
        if (tid == 0) ncand = 0u;
        __syncthreads();
        const bool compact = d == 16 && cnt_sel <= TOPK3_CAP;
        if (!use_c) {
            for (unsigned base = 0; base < nb; base += 4096u) {
                const unsigned b0 = base + 4u * tid;
                unsigned u[4];
                load4(b0, u);
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) {
                    const bool in = b0 + j < nb && (u[j] & mask) == prefix;
                    hadd(in, (u[j] >> d) & 255u);
                    if (compact) {
                        const unsigned bal = __ballot_sync(0xffffffffu, in);
                        if (bal) {
                            unsigned off = 0u;
                            if (lane == 0) off = atomicAdd(&ncand, (unsigned)__popc(bal));
                            off = __shfl_sync(0xffffffffu, off, 0);
                            if (in) cand[off + __popc(bal & lt)] = u[j];
                        }
                    }
                }
            }
        } else {
            for (unsigned i0 = 0; i0 < nc; i0 += 1024u) {
                const unsigned i = i0 + tid;
                const unsigned u = i < nc ? cand[i] : 0u;
                hadd(i < nc && (u & mask) == prefix, (u >> d) & 255u);
            }
        }
        __syncthreads();
        if (warp == 0) {   // as astral_q4_idx_topk2, also keeping the selected bin's count
            unsigned hb[8], s = 0u;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) { hb[j] = hist[255u - 8u * lane - j]; s += hb[j]; }
            unsigned x = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= (unsigned)o) x += u;
            }
            const unsigned excl = x - s;
            const unsigned hit = __ballot_sync(0xffffffffu, x >= remaining);
            const unsigned owner = hit ? (unsigned)(__ffs(hit) - 1) : 31u;
            if (lane == owner) {
                unsigned above = excl, cnt = hb[7];
                int bin = (int)(255u - 8u * lane - 7u);
#pragma unroll
                for (unsigned j = 0; j < 8u; ++j) {
                    const int bj = (int)(255u - 8u * lane - j);
                    if (bj == 0 || above + hb[j] >= remaining) { bin = bj; cnt = hb[j]; break; }
                    above += hb[j];
                }
                sel_bin = (unsigned)bin;
                sel_above = above;
                sel_cnt = cnt;
            }
        }
        __syncthreads();
        prefix |= sel_bin << d;
        mask |= 255u << d;
        remaining -= sel_above;
        cnt_sel = sel_cnt;
        if (compact) { use_c = true; nc = ncand; }
        __syncthreads();
    }
    // prefix is the K-th largest key; remaining = how many of the keys equal to it are kept. Element positions: the taken
    // greater keys before it plus min(equal keys before it, remaining).
    unsigned gcar = 0u, ecar = 0u;
    for (unsigned base = 0; base < nb; base += 4096u) {
        const unsigned b0 = base + 4u * tid;
        unsigned u[4], gm = 0u, em = 0u;
        load4(b0, u);
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (b0 + j < nb && u[j] > prefix) gm |= 1u << j;
            if (b0 + j < nb && u[j] == prefix) em |= 1u << j;
        }
        const unsigned cnt = (unsigned)__popc(gm) | ((unsigned)__popc(em) << 16);
        unsigned x = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned v = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= (unsigned)o) x += v;
        }
        if (lane == 31u) wsum[warp] = x;
        __syncthreads();
        const unsigned wv = wsum[lane];
        unsigned y = wv;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned v = __shfl_up_sync(0xffffffffu, y, o);
            if (lane >= (unsigned)o) y += v;
        }
        const unsigned tot = __shfl_sync(0xffffffffu, y, 31);
        const unsigned wex = __shfl_sync(0xffffffffu, y - wv, warp);
        const unsigned ex = wex + x - cnt;
        unsigned G = gcar + (ex & 0xffffu), E = ecar + (ex >> 16);
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (gm & (1u << j)) {
                out[G + min(E, remaining)] = (int)(b0 + j);
                ++G;
            } else if (em & (1u << j)) {
                if (E < remaining) out[G + E] = (int)(b0 + j);
                ++E;
            }
        }
        gcar += tot & 0xffffu;
        ecar += tot >> 16;
        __syncthreads();   // wsum is rewritten by the next round
    }
    if (tid == 0) *nk = (int)K;
}
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk3(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ kept,
                                                                       int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c,
                                                                       unsigned K, unsigned t0) { PDL_WAIT();
    const unsigned t = blockIdx.x, tq = t0 + t;
    const unsigned nb = min(((unsigned)pos_p[0] + tq + 1u) / c, nbmax);
    topk3_row(scores + (u64)t * nbmax, nb, K, kept + (u64)tq * K, nkept + tq);
}

// L4 (opt-in ASTRAL_Q4_TOPK5=1, with TOPK3): astral_q4_idx_topk3's output (the same kept blocks in the same order, the same counts)
// from fewer reads of the row. topk3's first pass bins the keys' top byte, which for scores >= 0 is the exponent's top 7 bits: at
// 204,800 nearly every score of a row falls into two or three bins, so its next passes read the whole row again before the keys
// fit its shared memory (five reads in all). topk5 bins the top 13 bits (exponent and 4 mantissa bits) in its first read, then
// copies the keys at or above the selected bin with their indexes, in index order, into shared memory (K plus that bin's keys,
// at most TOPK5_CAP), resolves the low 19 bits there (10 + 9) and writes the kept blocks from the copy: two reads of the row. A row
// whose copy would not fit resolves them and writes over the row (four reads). The K-th largest key and the ties taken among the
// keys equal to it are topk3's, and the kept blocks are written in index order: the same output. grid = group size, 1024 threads,
// TOPK5_SMEM bytes of dynamic shared memory (one block per SM, as topk3).
#define TOPK5_BINS 8192u
#define TOPK5_CAP 8192u
// Inclusive scan of v over the block (1024 threads); *total = the block's sum. Ends with a barrier (wsum may be reused).
__device__ __forceinline__ unsigned topk5_scan(unsigned v, unsigned* wsum, unsigned lane, unsigned warp, unsigned* total) {
    unsigned x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= (unsigned)o) x += u;
    }
    if (lane == 31u) wsum[warp] = x;
    __syncthreads();
    const unsigned wv = wsum[lane];
    unsigned y = wv;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, y, o);
        if (lane >= (unsigned)o) y += u;
    }
    *total = __shfl_sync(0xffffffffu, y, 31);
    const unsigned wex = __shfl_sync(0xffffffffu, y - wv, warp);
    __syncthreads();
    return wex + x;
}
// The bin of the remaining-th largest key counted in hist[0, nbins), as topk3 picks it (bins descending, the first where the keys
// above it plus its own reach `remaining`, else bin 0): sel = {bin, keys in higher bins, keys in the bin}. All 1024 threads; ends
// with a barrier.
__device__ __forceinline__ void topk5_select(const unsigned* hist, unsigned nbins, unsigned remaining, unsigned* wsum, unsigned* sel,
                                             unsigned tid, unsigned lane, unsigned warp) {
    const unsigned w = (nbins + 1023u) / 1024u;
    unsigned s = 0u;
    for (unsigned j = 0; j < w; ++j) {
        const unsigned r = w * tid + j;
        if (r < nbins) s += hist[nbins - 1u - r];
    }
    unsigned tot;
    const unsigned incl = topk5_scan(s, wsum, lane, warp, &tot);
    unsigned above = incl - s;
    const bool owner = (above < remaining && remaining <= incl) || (tot < remaining && w * tid < nbins && w * (tid + 1u) >= nbins);
    if (owner) {
        for (unsigned j = 0; j < w; ++j) {
            const unsigned r = w * tid + j;
            if (r >= nbins) break;
            const unsigned b = nbins - 1u - r, h = hist[b];
            if (b == 0u || above + h >= remaining) {
                sel[0] = b;
                sel[1] = above;
                sel[2] = h;
                break;
            }
            above += h;
        }
    }
    __syncthreads();
}
__device__ __forceinline__ void topk5_body(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ kept, int* __restrict__ nkept,
                                           const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0) {
    extern __shared__ __align__(16) unsigned topk5_sm[];
    unsigned* hist = topk5_sm;                 // TOPK5_BINS
    unsigned* ckey = hist + TOPK5_BINS;        // TOPK5_CAP
    unsigned* cidx = ckey + TOPK5_CAP;         // TOPK5_CAP
    __shared__ unsigned wsum[32];
    __shared__ unsigned sel[3];
    const unsigned t = blockIdx.x, tq = t0 + t;
    const unsigned nb = min(((unsigned)pos_p[0] + tq + 1u) / c, nbmax);
    const float* __restrict__ sc = scores + (u64)t * nbmax;
    int* __restrict__ out = kept + (u64)tq * K;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if (nb <= K) {
        for (unsigned b = tid; b < nb; b += blockDim.x) out[b] = (int)b;
        if (tid == 0) nkept[tq] = (int)nb;
        return;
    }
    const unsigned lt = (1u << lane) - 1u;
    const bool v4 = (reinterpret_cast<size_t>(sc) & 15u) == 0u;
    auto load4 = [&](unsigned b0, unsigned* u) {
        if (v4 && b0 + 3u < nb) {
            const float4 f = *reinterpret_cast<const float4*>(sc + b0);
            u[0] = score_key(f.x); u[1] = score_key(f.y); u[2] = score_key(f.z); u[3] = score_key(f.w);
        } else {
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) u[j] = b0 + j < nb ? score_key(sc[b0 + j]) : 0u;
        }
    };
    auto hadd = [&](bool in, unsigned bin) {   // all 32 lanes
        const unsigned peers = __match_any_sync(0xffffffffu, in ? bin : 0xffffffffu);
        if (in && (peers & lt) == 0u) atomicAdd(&hist[bin], __popc(peers));
    };
    // The keys at or above bin lo (top 13 bits) and their indexes, in index order, into the copy (the first TOPK5_CAP of them):
    // returns how many there are.
    auto copy_from = [&](unsigned lo) {
        unsigned n = 0u;
        for (unsigned base = 0; base < nb; base += 4096u) {
            const unsigned b0 = base + 4u * tid;
            unsigned u[4], m = 0u;
            load4(b0, u);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
                if (b0 + j < nb && (u[j] >> 19) >= lo) m |= 1u << j;
            unsigned tot;
            unsigned at = n + topk5_scan((unsigned)__popc(m), wsum, lane, warp, &tot) - (unsigned)__popc(m);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j)
                if (m & (1u << j)) {
                    if (at < TOPK5_CAP) {
                        ckey[at] = u[j];
                        cidx[at] = b0 + j;
                    }
                    ++at;
                }
            n += tot;
        }
        return n;
    };
    unsigned prefix = 0u, mask = 0u, remaining = K, nc = 0u;
    bool fit = false;
    {
        // topk5: a lower bound from a sample (the first 8 keys of every 64): the bin of the sample's (K / 4)-th largest key. When
        // the keys at or above it number at least K and fit the copy, the K-th largest key is among them: one read of the row
        // (the copy) instead of the histogram and the copy; else the steps below.
        for (unsigned i = tid; i < TOPK5_BINS; i += 1024u) hist[i] = 0u;
        __syncthreads();
        for (unsigned s0 = 0; s0 < nb; s0 += 65536u) {
            const unsigned b0 = s0 + 64u * tid;
            unsigned u[8];
            load4(b0, u);
            load4(b0 + 4u, u + 4);
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) hadd(b0 + j < nb, u[j] >> 19);
        }
        __syncthreads();
        const unsigned ns = (nb / 64u) * 8u + min(8u, nb % 64u), rs = max(1u, K / 4u);
        if (ns >= rs) {
            topk5_select(hist, TOPK5_BINS, rs, wsum, sel, tid, lane, warp);
            nc = copy_from(sel[0]);
            fit = nc >= K && nc <= TOPK5_CAP;
            if (fit) {   // the top 13 bits over the copy
                for (unsigned i = tid; i < TOPK5_BINS; i += 1024u) hist[i] = 0u;
                __syncthreads();
                for (unsigned i0 = 0; i0 < nc; i0 += 1024u) {
                    const unsigned i = i0 + tid;
                    hadd(i < nc, i < nc ? ckey[i] >> 19 : 0u);
                }
                __syncthreads();
                topk5_select(hist, TOPK5_BINS, K, wsum, sel, tid, lane, warp);
                prefix = sel[0] << 19;
                mask = 0xfff80000u;
                remaining = K - sel[1];
            } else {
                nc = 0u;
            }
        }
    }
    if (!fit) {
        // First read: the top 13 bits.
        for (unsigned i = tid; i < TOPK5_BINS; i += 1024u) hist[i] = 0u;
        __syncthreads();
        for (unsigned base = 0; base < nb; base += 8192u) {
            unsigned u[8];
            load4(base + 4u * tid, u);
            load4(base + 4096u + 4u * tid, u + 4);
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) hadd(base + (j >> 2) * 4096u + 4u * tid + (j & 3u) < nb, u[j] >> 19);
        }
        __syncthreads();
        topk5_select(hist, TOPK5_BINS, K, wsum, sel, tid, lane, warp);
        const unsigned b1 = sel[0];
        prefix = b1 << 19;
        mask = 0xfff80000u;
        remaining = K - sel[1];
        fit = sel[1] + sel[2] <= TOPK5_CAP;
        if (fit) nc = copy_from(b1);   // second read
    }
    // The low 19 bits: 10, then 9.
#pragma unroll
    for (unsigned lvl = 0; lvl < 2u; ++lvl) {
        const unsigned d = lvl == 0u ? 9u : 0u, nbin = lvl == 0u ? 1024u : 512u, bm = nbin - 1u;
        for (unsigned i = tid; i < nbin; i += 1024u) hist[i] = 0u;
        __syncthreads();
        if (fit) {
            for (unsigned i0 = 0; i0 < nc; i0 += 1024u) {
                const unsigned i = i0 + tid;
                const unsigned u = i < nc ? ckey[i] : 0u;
                hadd(i < nc && (u & mask) == prefix, (u >> d) & bm);
            }
        } else {
            for (unsigned base = 0; base < nb; base += 4096u) {
                const unsigned b0 = base + 4u * tid;
                unsigned u[4];
                load4(b0, u);
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) hadd(b0 + j < nb && (u[j] & mask) == prefix, (u[j] >> d) & bm);
            }
        }
        __syncthreads();
        topk5_select(hist, nbin, remaining, wsum, sel, tid, lane, warp);
        prefix |= sel[0] << d;
        mask |= bm << d;
        remaining -= sel[1];
    }
    // prefix is the K-th largest key; remaining = how many of the keys equal to it are kept. Element positions as topk3: the taken
    // greater keys before it plus min(equal keys before it, remaining), over the copy (index order) or the row.
    const unsigned n_src = fit ? nc : nb;
    unsigned gcar = 0u, ecar = 0u;
    for (unsigned base = 0; base < n_src; base += 4096u) {
        const unsigned i0 = base + 4u * tid;
        unsigned u[4], ix[4], gm = 0u, em = 0u;
        if (fit) {
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                u[j] = i0 + j < nc ? ckey[i0 + j] : 0u;
                ix[j] = i0 + j < nc ? cidx[i0 + j] : 0u;
            }
        } else {
            load4(i0, u);
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) ix[j] = i0 + j;
        }
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (i0 + j < n_src && u[j] > prefix) gm |= 1u << j;
            if (i0 + j < n_src && u[j] == prefix) em |= 1u << j;
        }
        const unsigned cnt = (unsigned)__popc(gm) | ((unsigned)__popc(em) << 16);
        unsigned tot;
        const unsigned ex = topk5_scan(cnt, wsum, lane, warp, &tot) - cnt;
        unsigned G = gcar + (ex & 0xffffu), E = ecar + (ex >> 16);
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            if (gm & (1u << j)) {
                out[G + min(E, remaining)] = (int)ix[j];
                ++G;
            } else if (em & (1u << j)) {
                if (E < remaining) out[G + E] = (int)ix[j];
                ++E;
            }
        }
        gcar += tot & 0xffffu;
        ecar += tot >> 16;
    }
    if (tid == 0) nkept[tq] = (int)K;
}

// It first bounds the K-th largest key from a sample of the row (ncu11: the first read waits on __match_any_sync for every key).
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk5(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ kept,
                                                                       int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c,
                                                                       unsigned K, unsigned t0) { PDL_WAIT();
    topk5_body(scores, nbmax, kept, nkept, pos_p, c, K, t0);
}

// Q4-21 (opt-in ASTRAL_Q4_TOPK_SEG=1, with TOPK3; small groups: decode and verify): the kept blocks of a row in two launches
// instead of one block over the whole row. astral_q4_idx_topk_seg: block (p, t) keeps the top K of segment p (S scores) of row t
// by topk3_row into ws_i[t][p][..] (segment-local indexes, ascending) and its count into ws_n[t][p]. astral_q4_idx_topk_merge:
// one block per row compacts the candidates (segment order: ascending block index) with their keys into shared memory and
// selects K of them as topk3 does (the K-th largest key; of the keys equal to it, the first in index order), writing them in
// ascending order. The row's top K (key descending, then index ascending) are each in its segment's top K, and the K-th largest
// key and the ties among the candidates are those of the row: the same kept blocks and counts as astral_q4_idx_topk3.
template <bool TB>
__device__ __forceinline__ void astral_q4_idx_topk_seg_b(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ ws_i, int* __restrict__ ws_n, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) {
    const unsigned p = blockIdx.x, t = blockIdx.y, tq = t0 + t;
    const unsigned nb = min((row_pos<TB>(pos_p, tq) + 1u) / c, nbmax), s0 = p * S;
    const unsigned len = nb > s0 ? min(S, nb - s0) : 0u;
    topk3_row(scores + (u64)t * nbmax + s0, len, K, ws_i + ((u64)t * P + p) * K, ws_n + (u64)t * P + p);
}
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk_seg(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ ws_i, int* __restrict__ ws_n, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) { PDL_WAIT();
    astral_q4_idx_topk_seg_b<false>(scores, nbmax, ws_i, ws_n, pos_p, c, K, t0, S, P);
}
// KV-3: rows of a rows table.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk_seg_l(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ ws_i, int* __restrict__ ws_n, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) { PDL_WAIT();
    astral_q4_idx_topk_seg_b<true>(scores, nbmax, ws_i, ws_n, pos_p, c, K, t0, S, P);
}
// The merge of one row (`sc`: its scores, wi / wn: its P segments' candidates and counts, more than K in all). CG: the candidates are
// read through L2: other blocks of this launch wrote them.
template <bool CG>
__device__ __forceinline__ void topk_merge_row(const float* __restrict__ sc, const int* __restrict__ wi, const int* __restrict__ wn, unsigned K, unsigned S, unsigned P, int* __restrict__ out, int* __restrict__ nk) {
    extern __shared__ unsigned tm_smem[];   // keys [P K], then block indexes [P K]
    __shared__ unsigned hist[256], soff[33], wq[32], wt[32];
    __shared__ unsigned sel_bin, sel_above;
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    unsigned* keys = tm_smem;
    unsigned* sidx = tm_smem + P * K;
    if (tid == 0) {
        unsigned o = 0u;
        for (unsigned p = 0; p < P; ++p) { soff[p] = o; o += (unsigned)(CG ? __ldcg(wn + p) : wn[p]); }
        soff[P] = o;
    }
    __syncthreads();
    for (unsigned i = tid; i < P * K; i += blockDim.x) {
        const unsigned p = i / K, j = i - p * K;
        if (j < soff[p + 1u] - soff[p]) {
            const int* w = wi + (u64)p * K + j;
            const unsigned b = p * S + (unsigned)(CG ? __ldcg(w) : *w);
            sidx[soff[p] + j] = b;
            keys[soff[p] + j] = score_key(sc[b]);
        }
    }
    __syncthreads();
    const unsigned n = soff[P], lt = (1u << lane) - 1u;
    unsigned prefix = 0u, mask = 0u, remaining = K;
    for (int d = 24; d >= 0; d -= 8) {   // as astral_q4_idx_topk2, over the candidates
        if (tid < 256u) hist[tid] = 0u;
        __syncthreads();
        for (unsigned i0 = 0; i0 < n; i0 += blockDim.x) {
            const unsigned i = i0 + tid;
            const unsigned u = i < n ? keys[i] : 0u;
            const bool in = i < n && (u & mask) == prefix;
            const unsigned bin = in ? (u >> d) & 255u : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (in && (peers & lt) == 0u) atomicAdd(&hist[bin], __popc(peers));
        }
        __syncthreads();
        if (warp == 0) {
            unsigned hb[8], s = 0u;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) { hb[j] = hist[255u - 8u * lane - j]; s += hb[j]; }
            unsigned x = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= (unsigned)o) x += u;
            }
            const unsigned excl = x - s;
            const unsigned hit = __ballot_sync(0xffffffffu, x >= remaining);
            const unsigned owner = hit ? (unsigned)(__ffs(hit) - 1) : 31u;
            if (lane == owner) {
                unsigned above = excl;
                int bin = (int)(255u - 8u * lane - 7u);
#pragma unroll
                for (unsigned j = 0; j < 8u; ++j) {
                    const int bj = (int)(255u - 8u * lane - j);
                    if (bj == 0 || above + hb[j] >= remaining) { bin = bj; break; }
                    above += hb[j];
                }
                sel_bin = (unsigned)bin;
                sel_above = above;
            }
        }
        __syncthreads();
        prefix |= sel_bin << d;
        mask |= 255u << d;
        remaining -= sel_above;
        __syncthreads();
    }
    unsigned eq_carry = 0u, sel_carry = 0u;
    for (unsigned i0 = 0; i0 < n; i0 += blockDim.x) {
        const unsigned i = i0 + tid;
        const unsigned u = i < n ? keys[i] : 0u;
        const bool gt = i < n && u > prefix, eq = i < n && u == prefix;
        const unsigned eb = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wq[warp] = __popc(eb);
        __syncthreads();
        unsigned eq_tot;
        const unsigned eq_rank = eq_carry + topk2_warp_excl(wq, __popc(eb), warp, lane, &eq_tot) + __popc(eb & lt);
        const bool take = gt || (eq && eq_rank < remaining);
        const unsigned tb = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wt[warp] = __popc(tb);
        __syncthreads();
        unsigned sel_tot;
        const unsigned at = sel_carry + topk2_warp_excl(wt, __popc(tb), warp, lane, &sel_tot) + __popc(tb & lt);
        if (take) out[at] = (int)sidx[i];
        eq_carry += eq_tot;
        sel_carry += sel_tot;
        __syncthreads();
    }
    if (tid == 0) *nk = (int)K;
}
template <bool TB>
__device__ __forceinline__ void astral_q4_idx_topk_merge_b(const float* __restrict__ scores, unsigned nbmax, const int* __restrict__ ws_i, const int* __restrict__ ws_n, int* __restrict__ kept, int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) {
    const unsigned t = blockIdx.x, tid = threadIdx.x, tq = t0 + t;
    const unsigned nb = min((row_pos<TB>(pos_p, tq) + 1u) / c, nbmax);
    int* out = kept + (u64)tq * K;
    if (nb <= K) {
        for (unsigned b = tid; b < nb; b += blockDim.x) out[b] = (int)b;
        if (tid == 0) nkept[tq] = (int)nb;
        return;
    }
    topk_merge_row<false>(scores + (u64)t * nbmax, ws_i + (u64)t * P * K, ws_n + (u64)t * P, K, S, P, out, nkept + tq);
}
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk_merge(const float* __restrict__ scores, unsigned nbmax, const int* __restrict__ ws_i, const int* __restrict__ ws_n, int* __restrict__ kept, int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) { PDL_WAIT();
    astral_q4_idx_topk_merge_b<false>(scores, nbmax, ws_i, ws_n, kept, nkept, pos_p, c, K, t0, S, P);
}
// KV-3: rows of a rows table.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk_merge_l(const float* __restrict__ scores, unsigned nbmax, const int* __restrict__ ws_i, const int* __restrict__ ws_n, int* __restrict__ kept, int* __restrict__ nkept, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned t0, unsigned S, unsigned P) { PDL_WAIT();
    astral_q4_idx_topk_merge_b<true>(scores, nbmax, ws_i, ws_n, kept, nkept, pos_p, c, K, t0, S, P);
}
// ASTRAL_Q4_IDX_FUSE=1: astral_q4_idx_topk_seg_l and _merge_l in one launch, the same kept blocks and counts. A row of at most `solo`
// scores is one segment (block 0 writes its result; nothing to merge). Of a longer one the block that ends last (cnt[t], back at 0
// afterwards) merges the segments that hold scores. grid = (P, rows), 1024 threads, dynamic shared memory P x K x 8 bytes, solo >= K.
extern "C" __global__ void __launch_bounds__(1024) astral_q4_idx_topk_fused_l(const float* __restrict__ scores, unsigned nbmax, int* __restrict__ ws_i, int* __restrict__ ws_n, int* __restrict__ kept, int* __restrict__ nkept, unsigned* __restrict__ cnt, const int* __restrict__ pos_p, unsigned c, unsigned K, unsigned S, unsigned P, unsigned solo) { PDL_WAIT();
    __shared__ unsigned last;
    const unsigned p = blockIdx.x, t = blockIdx.y;
    const unsigned nb = min((row_pos<true>(pos_p, t) + 1u) / c, nbmax);
    const bool one = nb <= solo;
    const unsigned live = one ? 1u : (nb + S - 1u) / S;
    if (p >= live) return;
    const float* sc = scores + (u64)t * nbmax;
    int* wi = ws_i + (u64)t * P * K;
    int* wn = ws_n + (u64)t * P;
    int* out = kept + (u64)t * K;
    topk3_row(sc + p * S, one ? nb : min(S, nb - p * S), K, one ? out : wi + (u64)p * K, one ? nkept + t : wn + p);
    if (one) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt + t, 1u) == live - 1u ? 1u : 0u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    topk_merge_row<true>(sc, wi, wn, K, S, live, out, nkept + t);
    if (threadIdx.x == 0) cnt[t] = 0u;
}
