// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

// Q4-21 (opt-in ASTRAL_Q4_IQ_S8=1): the routed IQ experts with one scale per 32 (IQ3_S, IQ3_XXS, IQ2_XXS) of a prefill on int8
// tensor cores, the work items of gemm_iq_mma (64 rows x up to 64 tokens per block, split K as there). The weights are decoded to
// their signed grid integers (|v| <= 62: exact in int8) with one f32 scale per 32 (the expression of iq_unit); the activations are
// the int8 values of astral_quantize_x_q8 (per-32 scale). Each 32-wide group is one m16n8k32 step whose integer sum, times
// (weight scale x activation scale), is added to the f32 sum in k order. Lossy against gemm_iq_mma by the activations' int8
// rounding (as ASTRAL_Q4_DENSE_S8 for the dense layers). Two stages in flight: the next stage's activations by cp.async and its
// raw weight fields in registers while the current stage runs; the grid and sign tables in shared memory.
// grid = (N / 64, items, splits), 128 threads; N % 64 == 0, K % 256 == 0.
#define IS8_LD 80   // int8 smem row: 64 + 16 pad (conflict-free 32-bit fragment loads)
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p);   // below
// Q4-21 (ASTRAL_Q4_IQ_RAW=1, RAW = true): the raw blocks reach shared memory whole, by coalesced 4-byte cp.async of each row's
// 256-value block (one copy per four 64-wide stages), and every thread decodes its row / group from there; without RAW each
// thread reads its fields straight from global memory (16 rows per warp request, 68% excess sectors in ncu1). The decoded values
// are the same, so the outputs are bit for bit those of RAW = false. The planes are padded by GemvMatrix::upload (16 bytes) so
// the last row's rounded-up copy stays in the allocation; IQ block bytes and every matrix offset are even (2-byte loads).
template <int F> struct IqRawLd { static constexpr unsigned W = ((IqBlock<F>::B + 6u) / 4u) | 1u; };   // odd: conflict-free rows
// NW (Q4-21 ASTRAL_Q4_IQ_W8=1, RAW only): 8 warps instead of 4, warps w and w + 4 sharing rows 16 (w % 4) .. + 15 and taking the
// first / second half of the token tiles: twice the warps per SM on the same shared memory (ncu2: 2 warps per scheduler, issue
// every 2.6 cycles). Every output is the same sequence of steps: the same bits. The decode stays with the first 128 threads.
// SWQ (Q4-21 ASTRAL_Q4_IQ_SWQ=1, RAW and 8 warps, no split K): a gate_up matrix ([gate I | up I] rows, N = 2 I); block x takes
// gate rows 32 x .. + 31 as its tile rows 0 - 31 and the matching up rows as 32 - 63, and instead of storing y it stores
// silu(gate) up quantised per 32 (int8, scale, f16 copy: astral_qw_swiglu_q8's values) into oq / od / oh, rows yidx: the same bits as
// the GEMM, then SwiGLU + quantise, without the f32 gate_up rows.
__device__ __forceinline__ float iq_silu(float x) { return x / (1.0f + expf(-x)); }   // qwen.cu's silu (same flags: the same bits)
__device__ __forceinline__ void iq_ystore(float* p, float v, bool split) {
    if (split) atomicAdd(p, v);
    else *p = v;
}
template <int F, unsigned TOK, bool RAW = false, unsigned NW = 4u, bool SWQ = false>
__device__ __forceinline__ void gemm_iq_s8(const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd,
                                           float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, const unsigned* __restrict__ items,
                                           const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
                                           unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats,
                                           unsigned kt_per_split, unsigned partial, signed char* __restrict__ oq = nullptr,
                                           float* __restrict__ od = nullptr, __half* __restrict__ oh = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) signed char sa[2][G2_ROWS][IS8_LD];
    __shared__ __align__(16) signed char sb[2][TOK][IS8_LD];
    // H16 (Q4-21 ASTRAL_Q4_IQ_LB=1: IQ1_M, IQ2_XS, IQ2_S, raw blocks only): a scale per 16 weights, so each 32-group's product is two
    // k16 int8 mma (bytes 0 - 15 / 16 - 31 of the same ldmatrix fragments), each with its own scale.
    constexpr bool H16 = F == 4 || F == 6 || F == 7;
    // OFF: Q4_K, whose 32-groups have a scale and an offset (ssc: scale, offset of each); the offset goes with the group's sum of the
    // token's activations (sxs: their sum x their scale), which the threads take from global memory while the stage before runs.
    constexpr bool OFF = F == 11;
    static_assert((!H16 && F < 10) || RAW, "IQ1_M / IQ2_XS / IQ2_S / IQ4_XS / Q4_K int8: raw blocks only");
    __shared__ __align__(16) float ssc[2][G2_ROWS][H16 || OFF ? 4 : 2];
    __shared__ __align__(16) float sxs[2][2][OFF ? TOK : 2];
    __shared__ __align__(16) float sxd[2][2][TOK];   // [stage][32-group][token]
    __shared__ __align__(8) unsigned sgrid[F < 10 ? 512 : 2];   // IQ3_S: 512 entries; IQ3_XXS: 256; IQ2_XXS: 256 x 8 bytes
    __shared__ unsigned char ssig[128];
    __shared__ unsigned smask[16];   // 0xff in byte j where bit j of the index is set
    __shared__ unsigned xrow[TOK];
    constexpr unsigned RW = RAW ? IqRawLd<F>::W : 1u;
    __shared__ __align__(16) unsigned sraw[RAW ? G2_ROWS * RW : 1u];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G2_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    const unsigned KT_ALL = K / 64u;
    const unsigned kt0 = blockIdx.z * kt_per_split;
    if (kt0 >= KT_ALL) return;
    const unsigned KT = min(kt_per_split, KT_ALL - kt0);
    for (unsigned i = tid; i < TOK; i += blockDim.x) xrow[i] = min(xidx[start + min(i, count - 1u)], x_rows - 1u);
    if constexpr (!H16 && F < 10)   // IQ4_XS takes its 16 values from two byte permutes (iq4nl4), Q4_K has them as they are
    for (unsigned i = tid; i < 512u; i += blockDim.x) {
        if constexpr (F == 9) sgrid[i] = iq3s_grid[i];
        else if constexpr (F == 8) { if (i < 256u) sgrid[i] = iq3xxs_grid[i]; }
        else sgrid[i] = (unsigned)(iq2xxs_grid[i >> 1] >> (32u * (i & 1u)));
    }
    if (tid < 128u) ssig[tid] = ksigns_iq2xs[tid];
    if (tid < 16u) smask[tid] = ((tid * 0x00204081u) & 0x01010101u) * 0xffu;
    __syncthreads();
    const unsigned ntiles = (count + 7u) / 8u, ntok = ntiles * 8u;
    const unsigned kb = K >> 5;
    const bool split = gridDim.z > 1 && !partial;
    if (partial) y += (u64)blockIdx.z * y_rows * N;
    // Decode task of this thread: row r of the tile, 32-group gg of the 64-wide stage.
    constexpr unsigned NP = 8u;   // uint (4-weight) outputs per thread
    const unsigned dr = tid / 2u, dg = tid & 1u;
    // Tile row r's matrix row (SWQ: gate rows, then the matching up rows).
    const unsigned units = N >> 1;
    auto prow = [&](unsigned r) -> unsigned {
        if constexpr (SWQ) return r < 32u ? blockIdx.x * 32u + r : units + blockIdx.x * 32u + (r - 32u);
        else return row0 + r;
    };
    (void)units;
    const u8* drow = qs + e * mat_qs + (u64)prow(min(dr, G2_ROWS - 1u)) * (K >> 8) * IqBlock<F>::B;
    struct Raw { unsigned w0, w1, w2, w3, w4; };
    auto fetch = [&](unsigned kt) {
        const unsigned G = (kt0 + kt) * 2u + dg, gi = G & 7u;
        const u8* b = drow + (u64)(G >> 3) * IqBlock<F>::B;
        Raw w;
        if constexpr (RAW) {
            // This row's block in shared memory: the copy starts at the 4-byte word holding the block's first byte.
            const u8* s = reinterpret_cast<const u8*>(&sraw[dr * RW]) + ((unsigned)(size_t)b & 3u);
            auto s16 = [&](unsigned i) { return (unsigned)*reinterpret_cast<const unsigned short*>(s + i); };
            auto s32 = [&](unsigned i) { return s16(i) | (s16(i + 2u) << 16); };
            if constexpr (F == 10) {   // d and the 6-bit scale, then the group's 16 value bytes
                w.w0 = s16(0) | (((((unsigned)s[4u + (gi >> 1)] >> (4u * (gi & 1u))) & 0xfu) | (((s16(2) >> (2u * gi)) & 3u) << 4)) << 16);
                const unsigned* q = reinterpret_cast<const unsigned*>(s + 8u + 16u * gi);   // blocks of 136 bytes: whole words
                w.w1 = q[0];
                w.w2 = q[1];
                w.w3 = q[2];
                w.w4 = q[3];
                return w;
            }
            w.w0 = s16(0);
            w.w1 = s32(2u + 8u * gi);
            w.w2 = s32(6u + 8u * gi);
            if constexpr (F == 9) {
                w.w0 |= ((s[106u + (gi >> 1)] >> (4u * (gi & 1u))) & 0xfu) << 16;
                w.w3 = s[66u + gi];
                w.w4 = s32(74u + 4u * gi);
            } else if constexpr (F == 8) {
                w.w3 = s32(66u + 4u * gi);
                w.w4 = 0u;
            } else {
                w.w3 = w.w4 = 0u;
            }
            return w;
        }
        w.w0 = iq_u16(b, 0);
        w.w1 = iq_u32(b, 2u + 8u * gi);
        w.w2 = iq_u32(b, 6u + 8u * gi);
        if constexpr (F == 9) {
            w.w0 |= ((__ldg(b + 106u + (gi >> 1)) >> (4u * (gi & 1u))) & 0xfu) << 16;
            w.w3 = __ldg(b + 66u + gi);
            w.w4 = iq_u32(b, 74u + 4u * gi);
        } else if constexpr (F == 8) {
            w.w3 = iq_u32(b, 66u + 4u * gi);
            w.w4 = 0u;
        } else {
            w.w3 = w.w4 = 0u;
        }
        return w;
    };
    // RAW: the 64 rows' block of stage kt (whole 4-byte words from the one holding its first byte), coalesced along each row.
    const u8* wmat = qs + e * mat_qs;
    auto issue_raw = [&](unsigned kt) {
        const unsigned blk = (kt0 + kt) >> 2;
        for (unsigned c = tid; c < G2_ROWS * RW; c += blockDim.x) {
            const unsigned r = c / RW, wd = c - r * RW;
            const u8* src = wmat + ((u64)prow(r) * (K >> 8) + blk) * IqBlock<F>::B;
            cp_async4(&sraw[c], reinterpret_cast<const u8*>((size_t)src & ~(size_t)3) + 4u * wd);
        }
    };
    // Bytes of v negated where the nibble's bits are set: (v ^ 0xff) + 1 per byte, no carry since every grid byte is >= 1.
    auto sgn = [&](unsigned v, unsigned nib) {
        const unsigned m = smask[nib & 0xfu];
        return (v ^ m) + (m & 0x01010101u);
    };
    auto decode = [&](unsigned buf, const Raw& w) {
        unsigned o[NP];
        float sc;
        if constexpr (F == 10) {   // IQ4_XS: values 0-15 in the low nibbles, 16-31 in the high ones
            const unsigned v[4] = {w.w1, w.w2, w.w3, w.w4};
#pragma unroll
            for (unsigned p = 0; p < NP; ++p) o[p] = iq4nl4(v[p & 3u], p >> 2);
            sc = iq_f16(w.w0 & 0xffffu) * (float)((int)(w.w0 >> 16) - 32);
        } else if constexpr (F == 9) {   // IQ3_S: 8 quads, 9-bit grid index (high bit from qh), sign nibbles
#pragma unroll
            for (unsigned p = 0; p < NP; ++p) {
                const unsigned idx = (((p < 4u ? w.w1 : w.w2) >> (8u * (p & 3u))) & 0xffu) | (((w.w3 >> p) & 1u) << 8);
                o[p] = sgn(sgrid[idx], w.w4 >> (4u * p));
            }
            sc = iq_f16(w.w0 & 0xffffu) * (float)(1u + 2u * (w.w0 >> 16));
        } else if constexpr (F == 8) {   // IQ3_XXS: 8 quads, 8-bit grid index, signs by 7-bit ksigns index per 8
#pragma unroll
            for (unsigned p = 0; p < NP; ++p) {
                const unsigned idx = ((p < 4u ? w.w1 : w.w2) >> (8u * (p & 3u))) & 0xffu;
                const unsigned sg = ssig[(w.w3 >> (7u * (p >> 1))) & 127u];
                o[p] = sgn(sgrid[idx], sg >> (4u * (p & 1u)));
            }
            sc = iq_f16(w.w0) * (0.5f + (float)(w.w3 >> 28)) * 0.5f;
        } else {   // IQ2_XXS: 4 octets, 8-bit index into 8-byte entries, signs by 7-bit ksigns index per 8
#pragma unroll
            for (unsigned l = 0; l < NP / 2u; ++l) {
                const unsigned idx = (w.w1 >> (8u * l)) & 0xffu;
                const unsigned sg = ssig[(w.w2 >> (7u * l)) & 127u];
                o[2u * l] = sgn(sgrid[2u * idx], sg);
                o[2u * l + 1u] = sgn(sgrid[2u * idx + 1u], sg >> 4);
            }
            sc = iq_f16(w.w0) * (0.5f + (float)(w.w2 >> 28)) * 0.25f;
        }
        *reinterpret_cast<uint4*>(&sa[buf][dr][dg * 32u]) = make_uint4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<uint4*>(&sa[buf][dr][dg * 32u + 16u]) = make_uint4(o[NP / 2u], o[NP / 2u + 1u], o[NP / 2u + 2u], o[NP / 2u + 3u]);
        ssc[buf][dr][dg] = sc;
    };
    auto issue = [&](unsigned buf, unsigned kt) {
        const unsigned k0 = (kt0 + kt) * 64u;
        for (unsigned c = tid; c < ntok * 4u; c += blockDim.x) {
            const unsigned j = c >> 2, part = c & 3u;
            cp_async16(&sb[buf][j][part * 16u], xq + (u64)xrow[j] * K + k0 + part * 16u);
        }
        for (unsigned c = tid; c < 2u * ntok; c += blockDim.x) cp_async4(&sxd[buf][c & 1u][c >> 1], xd + (u64)xrow[c >> 1] * kb + (k0 >> 5) + (c & 1u));
        cp_async_commit();
    };
    // H16 decode of stage kt from this row's raw block in shared memory: 32 int8 weights and the two scales of 32-group G. IQ2_XS /
    // IQ2_S: grid bytes (8, 25, 43) signed by the sign bits, scale d (0.5 + s) / 4 per 16; IQ1_M: 8 g + (delta < 0 ? -1 : 1) for grid
    // values g in {-1, 0, 1} (8 times IQ1_M's g + delta, exactly), scale d (2 s + 1) / 8 per 16. Grid entries through __ldg.
    auto decode_lb = [&](unsigned buf, unsigned kt) {
        const unsigned G = (kt0 + kt) * 2u + dg, g8 = G & 7u;
        const u8* b = drow + (u64)(G >> 3) * IqBlock<F>::B;
        const u8* s = reinterpret_cast<const u8*>(&sraw[dr * (RAW ? IqRawLd<F>::W : 1u)]) + ((unsigned)(size_t)b & 3u);
        auto s16 = [&](unsigned i) { return (unsigned)*reinterpret_cast<const unsigned short*>(s + i); };
        unsigned o[NP];
        float sc0, sc1;
        if constexpr (F == 6 || F == 7) {
            const unsigned sb = s[(F == 6 ? 66u : 74u) + g8];
            const float d = iq_f16(s16(0));
            sc0 = d * (0.5f + (float)(sb & 0xfu)) * 0.25f;
            sc1 = d * (0.5f + (float)(sb >> 4)) * 0.25f;
#pragma unroll
            for (unsigned l = 0; l < NP / 2u; ++l) {
                u64 gr;
                unsigned sg;
                if constexpr (F == 6) {
                    const unsigned q = s16(2u + 2u * (4u * g8 + l));
                    gr = __ldg(iq2xs_grid + (q & 511u));
                    sg = ssig[q >> 9];
                } else {
                    const unsigned qh = s[66u + g8];
                    gr = __ldg(iq2s_grid + ((unsigned)s[2u + 4u * g8 + l] | ((qh << (8u - 2u * l)) & 0x300u)));
                    sg = s[34u + 4u * g8 + l];
                }
                o[2u * l] = sgn((unsigned)gr, sg);
                o[2u * l + 1u] = sgn((unsigned)(gr >> 32), sg >> 4);
            }
        } else {   // IQ1_M
            const unsigned sw[4] = {s16(48), s16(50), s16(52), s16(54)};
            const float d = iq_f16((sw[0] >> 12) | ((sw[1] >> 8) & 0x00f0u) | ((sw[2] >> 4) & 0x0f00u) | (sw[3] & 0xf000u));
            const unsigned sv = sw[g8 >> 1] >> (6u * (g8 & 1u));
            sc0 = d * (float)(2u * (sv & 7u) + 1u) * 0.125f;
            sc1 = d * (float)(2u * ((sv >> 3) & 7u) + 1u) * 0.125f;
#pragma unroll
            for (unsigned h = 0; h < NP / 4u; ++h) {
                const unsigned qh = s[32u + 2u * g8 + h], q2 = s16(4u * g8 + 2u * h);
#pragma unroll
                for (unsigned l = 0; l < 2u; ++l) {
                    const u64 gr = __ldg(iq1s_grid + (((q2 >> (8u * l)) & 0xffu) | ((qh << (l ? 4u : 8u)) & 0x700u)));
                    const int ds = (qh & (l ? 0x80u : 0x08u)) ? -1 : 1;
#pragma unroll
                    for (unsigned w = 0; w < 2u; ++w) {
                        const unsigned v = (unsigned)(gr >> (32u * w));
                        unsigned r = 0u;
#pragma unroll
                        for (unsigned j = 0; j < 4u; ++j) r |= (unsigned)(u8)(8 * (int)(signed char)(v >> (8u * j)) + ds) << (8u * j);
                        o[4u * h + 2u * l + w] = r;
                    }
                }
            }
        }
        *reinterpret_cast<uint4*>(&sa[buf][dr][dg * 32u]) = make_uint4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<uint4*>(&sa[buf][dr][dg * 32u + 16u]) = make_uint4(o[NP / 2u], o[NP / 2u + 1u], o[NP / 2u + 2u], o[NP / 2u + 3u]);
        ssc[buf][dr][2u * dg] = sc0;
        ssc[buf][dr][2u * dg + 1u] = sc1;
    };
    // Q4_K decode of stage kt from this row's raw block in shared memory (blocks of 144 bytes: whole words).
    auto decode_q4k = [&](unsigned buf, unsigned kt) {
        const unsigned G = (kt0 + kt) * 2u + dg, g8 = G & 7u;
        const unsigned* s = &sraw[RAW ? dr * RW : 0u];
        const Q4kScale q = q4k_scale(s[0], s[1], s[2], s[3], g8);
        const unsigned* v = s + 4u + 8u * (g8 >> 1);
        *reinterpret_cast<uint4*>(&sa[buf][dr][dg * 32u]) = make_uint4(q4k_vals(v[0], g8), q4k_vals(v[1], g8), q4k_vals(v[2], g8), q4k_vals(v[3], g8));
        *reinterpret_cast<uint4*>(&sa[buf][dr][dg * 32u + 16u]) = make_uint4(q4k_vals(v[4], g8), q4k_vals(v[5], g8), q4k_vals(v[6], g8), q4k_vals(v[7], g8));
        ssc[buf][dr][2u * dg] = q.sc;
        ssc[buf][dr][2u * dg + 1u] = q.off;
    };
    // Q4_K: the (32-group, token) activation rows of this thread, loaded with a stage's copies and summed after the mma of the one before.
    constexpr unsigned NS = OFF ? (2u * TOK + 32u * NW - 1u) / (32u * NW) : 1u;
    struct Xs { int4 a, b; float d; };
    Xs px[NS];
    auto xs_load = [&](unsigned kt) {
        const unsigned k0 = (kt0 + kt) * 64u;
#pragma unroll
        for (unsigned i = 0; i < NS; ++i) {
            const unsigned c = tid + i * 32u * NW;
            if (c >= 2u * ntok) continue;
            const signed char* p = xq + (u64)xrow[c >> 1] * K + k0 + (c & 1u) * 32u;
            px[i].a = __ldg(reinterpret_cast<const int4*>(p));
            px[i].b = __ldg(reinterpret_cast<const int4*>(p) + 1);
            px[i].d = __ldg(xd + (u64)xrow[c >> 1] * kb + (k0 >> 5) + (c & 1u));
        }
    };
    auto xs_store = [&](unsigned buf) {
#pragma unroll
        for (unsigned i = 0; i < NS; ++i) {
            const unsigned c = tid + i * 32u * NW;
            if (c >= 2u * ntok) continue;
            const int4 a = px[i].a, b = px[i].b;
            int s = __dp4a(0x01010101, a.x, 0);
            s = __dp4a(0x01010101, a.y, s); s = __dp4a(0x01010101, a.z, s); s = __dp4a(0x01010101, a.w, s);
            s = __dp4a(0x01010101, b.x, s); s = __dp4a(0x01010101, b.y, s); s = __dp4a(0x01010101, b.z, s); s = __dp4a(0x01010101, b.w, s);
            sxs[buf][c & 1u][c >> 1] = px[i].d * (float)s;
        }
    };
    static_assert(NW == 4u || (NW == 8u && RAW), "8 warps: RAW only");
    static_assert(!SWQ || (RAW && NW == 8u && TOK == 128u), "SWQ: RAW, 8 warps x 128 tokens");
    constexpr unsigned NT = TOK / 8u, NTW = NT * 4u / NW;   // token tiles in all / per warp
    const unsigned wr = warp & 3u, nt0 = (warp >> 2) * NTW;
    const bool decoder = NW == 4u || tid < 128u;
    (void)decoder;
    float acc[NTW][4];
#pragma unroll
    for (unsigned nt = 0; nt < NTW; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    const unsigned rl = wr * 16u + g, rh = rl + 8u;
    Raw nw{};
    if constexpr (RAW) {
        issue_raw(0u);
        issue(0u, 0u);
        if constexpr (OFF) {
            xs_load(0u);
            xs_store(0u);
        }
        cp_async_wait<0>();
        __syncthreads();
        if (decoder) {
            if constexpr (H16) decode_lb(0u, 0u);
            else if constexpr (OFF) decode_q4k(0u, 0u);
            else decode(0u, fetch(0u));
        }
    } else {
        issue(0u, 0u);
        decode(0u, fetch(0u));
        // Raw weight fields two stages ahead: nw (stage kt + 1, fetched one iteration earlier) is decoded after stage kt's mma
        // while the loads of stage kt + 2 are in flight.
        nw = fetch(KT > 1u ? 1u : 0u);
    }
    cp_async_wait<0>();
    __syncthreads();
    for (unsigned kt = 0; kt < KT; ++kt) {
        const unsigned buf = kt & 1u;
        const bool more = kt + 1u < KT;
        // RAW: stage kt + 1 starts a new block (the copy of the current one was decoded before the last barrier).
        const bool need_raw = RAW && more && ((kt0 + kt + 1u) & 3u) == 0u;
        Raw nw2 = nw;
        if (more) {
            if (need_raw) issue_raw(kt + 1u);
            issue(buf ^ 1u, kt + 1u);
            if constexpr (OFF) xs_load(kt + 1u);
        }
        if (!RAW && kt + 2u < KT) nw2 = fetch(kt + 2u);
#pragma unroll
        for (unsigned kk = 0; kk < 2u; ++kk) {
            // ldmatrix.x4 roles (int8 pairs as b16): A matrices (rows 0-7 / 8-15) x (bytes 0-15 / 16-31) = a0, a1, a2, a3;
            // B matrices (token tile 2p / 2p + 1) x (bytes 0-15 / 16-31) = b0, b1 of each tile.
            unsigned a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &sa[buf][wr * 16u + (lane & 15u)][kk * 32u + (lane >> 4) * 16u]);
            const float sl = ssc[buf][rl][H16 || OFF ? 2u * kk : kk], sh = ssc[buf][rh][H16 || OFF ? 2u * kk : kk];
#pragma unroll
            for (unsigned np = 0; np < NTW / 2u; ++np) {
                if (nt0 + 2u * np < ntiles) {
                    unsigned bb[2][2];
                    ldsm_x4(bb[0][0], bb[0][1], bb[1][0], bb[1][1], &sb[buf][(nt0 + 2u * np) * 8u + ((lane >> 4) << 3) + (lane & 7u)][kk * 32u + ((lane >> 3) & 1u) * 16u]);
#pragma unroll
                    for (unsigned hh = 0; hh < 2u; ++hh) {
                        const unsigned nl = 2u * np + hh, nt = nt0 + nl;
                        if (nt < ntiles) {
                            const float2 xx = *reinterpret_cast<const float2*>(&sxd[buf][kk][nt * 8u + 2u * t]);
                            if constexpr (H16) {
                                const float sl1 = ssc[buf][rl][2u * kk + 1u], sh1 = ssc[buf][rh][2u * kk + 1u];
                                int c[4], c1[4];
                                mma_k16m(c, a0, a1, bb[hh][0]);
                                mma_k16m(c1, a2, a3, bb[hh][1]);
                                acc[nl][0] = fmaf(m2f(c1[0]), sl1 * xx.x, fmaf(m2f(c[0]), sl * xx.x, acc[nl][0]));
                                acc[nl][1] = fmaf(m2f(c1[1]), sl1 * xx.y, fmaf(m2f(c[1]), sl * xx.y, acc[nl][1]));
                                acc[nl][2] = fmaf(m2f(c1[2]), sh1 * xx.x, fmaf(m2f(c[2]), sh * xx.x, acc[nl][2]));
                                acc[nl][3] = fmaf(m2f(c1[3]), sh1 * xx.y, fmaf(m2f(c[3]), sh * xx.y, acc[nl][3]));
                            } else {
                            int c[4];
                            mma_k32m(c, a0, a1, a2, a3, bb[hh][0], bb[hh][1]);
                            acc[nl][0] = fmaf(m2f(c[0]), sl * xx.x, acc[nl][0]);
                            acc[nl][1] = fmaf(m2f(c[1]), sl * xx.y, acc[nl][1]);
                            acc[nl][2] = fmaf(m2f(c[2]), sh * xx.x, acc[nl][2]);
                            acc[nl][3] = fmaf(m2f(c[3]), sh * xx.y, acc[nl][3]);
                            if constexpr (OFF) {
                                const float ol = ssc[buf][rl][2u * kk + 1u], oh1 = ssc[buf][rh][2u * kk + 1u];
                                const float2 xs = *reinterpret_cast<const float2*>(&sxs[buf][kk][nt * 8u + 2u * t]);
                                acc[nl][0] = fmaf(ol, xs.x, acc[nl][0]);
                                acc[nl][1] = fmaf(ol, xs.y, acc[nl][1]);
                                acc[nl][2] = fmaf(oh1, xs.x, acc[nl][2]);
                                acc[nl][3] = fmaf(oh1, xs.y, acc[nl][3]);
                            }
                            }
                        }
                    }
                }
            }
        }
        if constexpr (OFF) {
            if (more) xs_store(buf ^ 1u);
        }
        if constexpr (RAW) {
            if (need_raw) {
                cp_async_wait<0>();
                __syncthreads();
            }
            if (more && decoder) {
                if constexpr (H16) decode_lb(buf ^ 1u, kt + 1u);
                else if constexpr (OFF) decode_q4k(buf ^ 1u, kt + 1u);
                else decode(buf ^ 1u, fetch(kt + 1u));
            }
        } else {
            if (more) decode(buf ^ 1u, nw);
            nw = nw2;
        }
        cp_async_wait<0>();
        __syncthreads();
    }
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
    if constexpr (SWQ) {
        // The loop ended on a barrier: sa and sb are free. ub[unit][token]: the up values; am[gate warp][token]: partial maxima.
        float* ub = reinterpret_cast<float*>(&sb[0][0][0]);   // 32 x TOK floats (16 / 32 KB of sb's 20 / 40)
        float* am = reinterpret_cast<float*>(&sa[0][0][0]);   // 2 x TOK floats
        const bool upw = wr >= 2u;
        const unsigned ul = (wr & 1u) * 16u + g, uh = ul + 8u;
        if (upw) {
#pragma unroll
            for (unsigned nl = 0; nl < NTW; ++nl) {
                const unsigned nt = nt0 + nl, j0 = nt * 8u + 2u * t;
                if (nt < ntiles) {
                    ub[ul * TOK + j0] = acc[nl][0] * ms;
                    ub[ul * TOK + j0 + 1u] = acc[nl][1] * ms;
                    ub[uh * TOK + j0] = acc[nl][2] * ms;
                    ub[uh * TOK + j0 + 1u] = acc[nl][3] * ms;
                }
            }
        }
        __syncthreads();
        float hv[NTW][4];
        if (!upw) {
#pragma unroll
            for (unsigned nl = 0; nl < NTW; ++nl) {
                const unsigned nt = nt0 + nl, j0 = nt * 8u + 2u * t;
                hv[nl][0] = hv[nl][1] = hv[nl][2] = hv[nl][3] = 0.0f;
                if (nt < ntiles) {
                    hv[nl][0] = iq_silu(acc[nl][0] * ms) * ub[ul * TOK + j0];
                    hv[nl][1] = iq_silu(acc[nl][1] * ms) * ub[ul * TOK + j0 + 1u];
                    hv[nl][2] = iq_silu(acc[nl][2] * ms) * ub[uh * TOK + j0];
                    hv[nl][3] = iq_silu(acc[nl][3] * ms) * ub[uh * TOK + j0 + 1u];
                }
                // This warp's 16 units of tokens j0 and j0 + 1 (lanes of one t differ in g).
                float a0 = fmaxf(fabsf(hv[nl][0]), fabsf(hv[nl][2])), a1 = fmaxf(fabsf(hv[nl][1]), fabsf(hv[nl][3]));
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
                    a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
                }
                if (g == 0u) {
                    am[(wr & 1u) * TOK + j0] = a0;
                    am[(wr & 1u) * TOK + j0 + 1u] = a1;
                }
            }
        }
        __syncthreads();
        if (!upw) {
#pragma unroll
            for (unsigned nl = 0; nl < NTW; ++nl) {
                const unsigned nt = nt0 + nl;
                if (nt >= ntiles) continue;
#pragma unroll
                for (unsigned c = 0; c < 2u; ++c) {
                    const unsigned j = nt * 8u + 2u * t + c;
                    if (j >= count) continue;
                    const float a = fmaxf(am[j], am[TOK + j]);   // the 32 units' |max|, as astral_qw_swiglu_q8's warp
                    const float d = a * (1.0f / 127.0f);
                    const u64 o = (u64)min(yidx[start + j], y_rows - 1u) * units + blockIdx.x * 32u;
                    const float vl = hv[nl][c], vh = hv[nl][2u + c];
                    oq[o + ul] = (signed char)(a == 0.0f ? 0 : __float2int_rn(vl / d));
                    oq[o + uh] = (signed char)(a == 0.0f ? 0 : __float2int_rn(vh / d));
                    if (oh) {
                        oh[o + ul] = __float2half_rn(vl);
                        oh[o + uh] = __float2half_rn(vh);
                    }
                    if (wr == 0u && g == 0u) od[o >> 5] = d;
                }
            }
        }
        return;
    }
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nl = 0; nl < NTW; ++nl) {
        const unsigned nt = nt0 + nl;
        if (nt < ntiles) {
            const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
            if (j0 < count) {
                float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
                iq_ystore(yr + r_lo, acc[nl][0] * ms, split);
                iq_ystore(yr + r_hi, acc[nl][2] * ms, split);
            }
            if (j1 < count) {
                float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
                iq_ystore(yr + r_lo, acc[nl][1] * ms, split);
                iq_ystore(yr + r_hi, acc[nl][3] * ms, split);
            }
        }
    }
#endif
}

#define GEMM_IQ_S8_ENTRY(NAME, F, TOK) GEMM_IQ_S8_ENTRY_R(NAME, F, TOK, false)
#define GEMM_IQ_S8_ENTRY_R(NAME, F, TOK, RAW)                                                                                    \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                          \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y, \
        unsigned N, unsigned K, u64 mat_qs, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,     \
        const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,                         \
        const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split, unsigned partial) { PDL_WAIT();   \
        gemm_iq_s8<F, TOK, RAW>(qs, xq, xd, y, N, K, mat_qs, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats,      \
                      kt_per_split, partial);                                                                          \
    }
GEMM_IQ_S8_ENTRY(astral_gemm_iq2_xxs_s8, 5, 64u)
GEMM_IQ_S8_ENTRY(astral_gemm_iq3_xxs_s8, 8, 64u)
GEMM_IQ_S8_ENTRY(astral_gemm_iq3_s_s8, 9, 64u)
// Q4-21 (ASTRAL_Q4_IQ_T128=1): the same with work items of up to 128 tokens (each block decodes its rows once per 128 tokens).
GEMM_IQ_S8_ENTRY(astral_gemm_iq2_xxs_s8_t128, 5, 128u)
GEMM_IQ_S8_ENTRY(astral_gemm_iq3_xxs_s8_t128, 8, 128u)
GEMM_IQ_S8_ENTRY(astral_gemm_iq3_s_s8_t128, 9, 128u)
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq2_xxs_s8_t128r, 5, 128u, true)
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq3_xxs_s8_t128r, 8, 128u, true)
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq3_s_s8_t128r, 9, 128u, true)
// Q4-21 (ASTRAL_Q4_IQ_LB=1, raw blocks): IQ2_XS, IQ2_S and IQ1_M on the int8 kernels (a scale per 16: two k16 mma per 32-group; P1).
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq2_xs_s8_t128r, 6, 128u, true)
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq2_s_s8_t128r, 7, 128u, true)
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq1_m_s8_t128r, 4, 128u, true)
// IQ4_XS: a scale per 32 as IQ3_S, raw blocks only.
GEMM_IQ_S8_ENTRY_R(astral_gemm_iq4_xs_s8_t128r, 10, 128u, true)
// Q4_K: a scale and an offset per 32, raw blocks only.
GEMM_IQ_S8_ENTRY_R(astral_gemm_q4_k_s8_t128r, 11, 128u, true)
// Q4-21 (ASTRAL_Q4_IQ_W8=1, with IQ_RAW): the t128r kernels on 8 warps (see gemm_iq_s8's NW); 256 threads.
#define GEMM_IQ_S8_ENTRY_W(NAME, F, TOK)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                                    \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y,      \
        unsigned N, unsigned K, u64 mat_qs, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,          \
        const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,                              \
        const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split, unsigned partial) { PDL_WAIT();        \
        gemm_iq_s8<F, TOK, true, 8u>(qs, xq, xd, y, N, K, mat_qs, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale,      \
                                     n_mats, kt_per_split, partial);                                                         \
    }
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq2_xxs_s8_t128w, 5, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq3_xxs_s8_t128w, 8, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq3_s_s8_t128w, 9, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq2_xs_s8_t128w, 6, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq2_s_s8_t128w, 7, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq1_m_s8_t128w, 4, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_iq4_xs_s8_t128w, 10, 128u)
GEMM_IQ_S8_ENTRY_W(astral_gemm_q4_k_s8_t128w, 11, 128u)
// Q4-21 (ASTRAL_Q4_IQ_SWQ=1, with IQ_W8): the t128w kernels on a gate_up matrix with SwiGLU + per-32 quantisation in the epilogue
// (see gemm_iq_s8's SWQ): oq / od / oh are the down GEMM's activations (rows y_rows of N / 2); no split K.
#define GEMM_IQ_S8_ENTRY_S(NAME, F)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                                    \
        const u8* __restrict__ qs, const signed char* __restrict__ xq, const float* __restrict__ xd, unsigned N, unsigned K,    \
        u64 mat_qs, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,     \
        unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats,              \
        signed char* __restrict__ oq, float* __restrict__ od, __half* __restrict__ oh) { PDL_WAIT();                          \
        gemm_iq_s8<F, 128u, true, 8u, true>(qs, xq, xd, (float*)nullptr, N, K, mat_qs, items, xidx, yidx, idx_len, x_rows, y_rows,      \
                                            mat_scale, n_mats, K / 64u, 0u, oq, od, oh);                                      \
    }
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq2_xxs_s8_t128s, 5)
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq3_xxs_s8_t128s, 8)
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq3_s_s8_t128s, 9)
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq2_xs_s8_t128s, 6)
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq2_s_s8_t128s, 7)
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq1_m_s8_t128s, 4)
GEMM_IQ_S8_ENTRY_S(astral_gemm_iq4_xs_s8_t128s, 10)
GEMM_IQ_S8_ENTRY_S(astral_gemm_q4_k_s8_t128s, 11)

#define GEMM_IQ_MMA_ENTRY(NAME, F)                                                                                  \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh,                       \
        float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, \
        const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows,     \
        unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split, unsigned partial) { PDL_WAIT(); \
        (void)aux; (void)mat_aux;                                                                                   \
        gemm_iq_mma<F>(qs, xh, y, N, K, mat_qs, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats,      \
                       kt_per_split, partial);                                                                      \
    }
GEMM_IQ_MMA_ENTRY(astral_gemm_iq1_m_mma, 4)
GEMM_IQ_MMA_ENTRY(astral_gemm_iq2_xxs_mma, 5)
GEMM_IQ_MMA_ENTRY(astral_gemm_iq2_xs_mma, 6)
GEMM_IQ_MMA_ENTRY(astral_gemm_iq2_s_mma, 7)
GEMM_IQ_MMA_ENTRY(astral_gemm_iq3_xxs_mma, 8)
GEMM_IQ_MMA_ENTRY(astral_gemm_iq3_s_mma, 9)
GEMM_IQ_MMA_ENTRY(astral_gemm_iq4_xs_mma, 10)
