// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

// =============================================================================================
// NVFP4 decode GEMV v2: the block's int8 activations (K bytes + K/32 scales) are staged in
// shared memory once; weights stream with ld.global.nc.L1::no_allocate (no L1 pollution).
// R rows per warp (G = 32 / R lanes per row), U 16-byte weight loads in flight per lane.
// Same parameters as GEMV_Q_ENTRY; dynamic shared memory = K + K/8 bytes.
__device__ __forceinline__ uint4 ld_stream16(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ unsigned ld_stream_u16(const void* p) {
    unsigned short r;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=h"(r) : "l"(p));
    return r;
}

template <unsigned R, unsigned U>
__device__ __forceinline__ void gemv_fp4_smem(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                              const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                              u64 mat_aux, unsigned xq_shared, const int* __restrict__ ids,
                                              const float* __restrict__ mat_scale, unsigned n_mats) {
    extern __shared__ uint4 smem4[];
    constexpr unsigned G = 32u / R;
    const unsigned s = blockIdx.y;
    const unsigned sx = xq_shared ? 0u : s;
    // Stage this slot's activations: K int8 then K/32 float scales.
    uint4* sq = smem4;
    float* sd = reinterpret_cast<float*>(reinterpret_cast<signed char*>(smem4) + K);
    {
        const uint4* gq = reinterpret_cast<const uint4*>(xq + (u64)sx * K);
        for (unsigned i = threadIdx.x; i < (K >> 4); i += blockDim.x) sq[i] = __ldg(gq + i);
        const float* gd = xd + (u64)sx * (K >> 5);
        for (unsigned i = threadIdx.x; i < (K >> 5); i += blockDim.x) sd[i] = __ldg(gd + i);
    }
    __syncthreads();
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = (blockIdx.x * (blockDim.x >> 5) + warp) * R + lane / G;
    if (n >= N) return;
    const unsigned sub = lane % G, mask = (G == 32u ? 0xffffffffu : ((1u << G) - 1u) << (lane & ~(G - 1u)));
    const unsigned e = ids ? min((unsigned)ids[s], n_mats - 1u) : s;
    const u8* w = qs + e * mat_qs + (u64)n * (K >> 1);
    const u8* wd = aux + e * mat_aux + (u64)n * (K >> 4);
    const unsigned units = K >> 5;
    float acc = 0.0f;
    for (unsigned base = 0; base < units; base += G * U) {
        uint4 wv[U];
        unsigned sc[U];
#pragma unroll
        for (unsigned i = 0; i < U; ++i) {
            const unsigned u = base + sub + G * i;
            if (u < units) {
                wv[i] = ld_stream16(w + (u64)u * 16u);
                sc[i] = ld_stream_u16(wd + (u64)u * 2u);
            }
        }
#pragma unroll
        for (unsigned i = 0; i < U; ++i) {
            const unsigned u = base + sub + G * i;
            if (u < units) {
                const uint4 x0 = sq[2u * u], x1 = sq[2u * u + 1u];
                const int2 a0 = table16((int)wv[i].x, k_e2m1x2), a1 = table16((int)wv[i].y, k_e2m1x2);
                const int2 b0 = table16((int)wv[i].z, k_e2m1x2), b1 = table16((int)wv[i].w, k_e2m1x2);
                int s0 = __dp4a(a0.x, (int)x0.x, 0);
                s0 = __dp4a(a1.x, (int)x0.y, s0);
                s0 = __dp4a(a0.y, (int)x0.z, s0);
                s0 = __dp4a(a1.y, (int)x0.w, s0);
                int s1 = __dp4a(b0.x, (int)x1.x, 0);
                s1 = __dp4a(b1.x, (int)x1.y, s1);
                s1 = __dp4a(b0.y, (int)x1.z, s1);
                s1 = __dp4a(b1.y, (int)x1.w, s1);
                const float2 d2 = __half22float2(__halves2half2(__ushort_as_half((unsigned short)((sc[i] & 0xffu) << 7)),
                                                                __ushort_as_half((unsigned short)((sc[i] >> 8) << 7))));
                acc = fmaf(fmaf((float)s0, d2.x, (float)s1 * d2.y), sd[u], acc);
            }
        }
    }
    acc *= 128.0f;
#pragma unroll
    for (unsigned o = G / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(mask, acc, o);
    if (sub == 0) y[(u64)s * N + n] = mat_scale ? acc * mat_scale[e] : acc;
}

#define GEMV_FP4_SMEM_ENTRY(NAME, R, U)                                                                            \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                        \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,                 \
        const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,      \
        unsigned xq_shared, const int* __restrict__ ids, const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();   \
        gemv_fp4_smem<R, U>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, xq_shared, ids, mat_scale, n_mats);         \
    }
GEMV_FP4_SMEM_ENTRY(astral_gemv_nvfp4_s1, 1, 6)
GEMV_FP4_SMEM_ENTRY(astral_gemv_nvfp4_s2, 2, 6)
GEMV_FP4_SMEM_ENTRY(astral_gemv_nvfp4_s4, 4, 6)

// =============================================================================================
// Tensor-core GEMM v4 (prefill, dense layers): same dequant and maths as v3, bigger tiles.
// Block = 8 warps = 128 weight rows x 128 tokens; each warp owns 16 rows x all 128 tokens, so a
// dequantised A fragment feeds 16 MMAs, and B fragments come from ldmatrix.x4 (2 n-tiles per
// instruction) on an XOR-swizzled activation tile (16-byte chunk c of token row r stored at
// c ^ (r & 7): conflict-free without padding). 2-stage cp.async pipeline, 64 values of K per
// stage. Work items as v3 but up to 128 tokens each. N % 128 == 0, K % 64 == 0.
// grid = (N / 128, n_items), 256 threads.
#define G4_ROWS 128
#define G4_TOK 128
#define G4_STAGES 2

template <int WT>
struct G4Stage {
    static constexpr unsigned AROW = WT == 2 ? 64u : 32u;   // packed A bytes per row per stage
    unsigned char a[G4_ROWS * AROW];
    unsigned char da[G4_ROWS * 4];
    __half b[G4_TOK * 64];                                    // swizzled, 128 bytes per token row
};

__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

// K22-N2: f16 accumulation (ASTRAL_F16ACC=1; off by default, lossy, judged by G2). Within each 64-wide K stage
// every n-tile's four m16n8k16 accumulate in f16 from zero -- GeForce Ada runs f16-accumulating MMAs at twice
// the f32-accumulating rate -- and the f16 sum is added to the f32 accumulator once per stage (Q8_0: once per
// 32 k, to fit 128 registers), so the f16 rounding never sees more than 64 products. NVFP4 weights enter as w * 2^-10 (|w| <= 6 * 448, so <= 2.625;
// exact except where w * 2^-10 falls below 2^-14) to keep a 64-term f16 sum far from 65504; the 2^10 goes
// into the f32 matrix scale. Q8_0 weights (q * d) are used as they are.
#define G4H_FP4_SHIFT 1024.0f
__device__ __forceinline__ void mma_f16h(unsigned (&d)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void h_flush(float (&acc)[4], const unsigned (&h)[2]) {   // f16 C fragment -> f32 one
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h[0]));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&h[1]));
    acc[0] += lo.x;
    acc[1] += lo.y;
    acc[2] += hi.x;
    acc[3] += hi.y;
}
// The MMAs of NK k-steps (ks0 ..) of a stage of the v4 tile with f16 accumulation: a holds their A fragments,
// b the stage's swizzled token rows (as G4Stage::b), same ldmatrix roles as gemm_mma4. NVFP4 runs the whole stage
// (NK = 4); Q8_0 runs it as two halves (NK = 2, flushed every 32 k) to stay within 128 registers.
template <unsigned NK>
__device__ __forceinline__ void g4h_stage(float (&acc)[16][4], const unsigned (&a)[NK][4], const __half* b, unsigned lm_q, unsigned lm_r,
                                          unsigned npairs, unsigned ks0) {
#pragma unroll
    for (unsigned np = 0; np < 8; ++np) {
        if (np < npairs) {
            unsigned h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
#pragma unroll
            for (unsigned kk = 0; kk < NK; ++kk) {
                const unsigned tok = (np * 2u + (lm_q >> 1)) * 8u + lm_r;
                const unsigned chunk = (ks0 + kk) * 2u + (lm_q & 1u);
                unsigned b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, b + tok * 64u + ((chunk ^ (tok & 7u)) * 8u));
                mma_f16h(h0, a[kk], b0, b1);
                mma_f16h(h1, a[kk], b2, b3);
            }
            h_flush(acc[2 * np], h0);
            h_flush(acc[2 * np + 1], h1);
        }
    }
}
// K22-N2c: an NVFP4 stage as two 32-k halves, each flushed to f32 (half the f16 accumulation length of g4h_stage<4>).
__device__ __forceinline__ void g4h_stage_halves(float (&acc)[16][4], const unsigned (&fh)[4][4], const __half* b, unsigned lm_q,
                                                 unsigned lm_r, unsigned npairs) {
    g4h_stage<2>(acc, *reinterpret_cast<const unsigned (*)[2][4]>(&fh[0]), b, lm_q, lm_r, npairs, 0u);
    g4h_stage<2>(acc, *reinterpret_cast<const unsigned (*)[2][4]>(&fh[2]), b, lm_q, lm_r, npairs, 2u);
}
// NVFP4 A fragments of k-steps 0..3 for tile rows rl / rh of a G4Stage<3>: gemm_mma4's dequantisation with
// 2^4 in place of 2^14, i.e. w * 2^-10.
template <unsigned AROW>
__device__ __forceinline__ void g4h_frag_fp4(unsigned (&a)[4][4], const unsigned char* sa, const unsigned char* sda, unsigned rl, unsigned rh,
                                             unsigned t) {
    const __half2 k4 = __float2half2_rn(16.0f), k8 = __float2half2_rn(256.0f);
#pragma unroll
    for (unsigned ks = 0; ks < 4; ++ks) {
        const unsigned wl = *reinterpret_cast<const unsigned*>(sa + rl * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
        const unsigned wh = *reinterpret_cast<const unsigned*>(sa + rh * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
        const unsigned short sl = (unsigned short)((unsigned)sda[rl * 4u + ks] << 7), sh = (unsigned short)((unsigned)sda[rh * 4u + ks] << 7);
        const __half2 dl = __hmul2(__half2half2(__ushort_as_half(sl)), k8), dh = __hmul2(__half2half2(__ushort_as_half(sh)), k8);
        a[ks][0] = hmul2u(hmul2u(nib2_to_h2(wl & 0x0f0fu), k4), dl);
        a[ks][1] = hmul2u(hmul2u(nib2_to_h2(wh & 0x0f0fu), k4), dh);
        a[ks][2] = hmul2u(hmul2u(nib2_to_h2((wl >> 4) & 0x0f0fu), k4), dl);
        a[ks][3] = hmul2u(hmul2u(nib2_to_h2((wh >> 4) & 0x0f0fu), k4), dh);
    }
}

// H: 0 f32 accumulation, 1 f16 per 64-k stage (K22-N2), 2 f16 per 32-k half stage (K22-N2c).
template <int WT, int H = 0>
__device__ __forceinline__ void gemm_mma4(const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh,
                                          float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,
                                          const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
                                          const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,
                                          const float* __restrict__ mat_scale, unsigned n_mats) {
    __shared__ __align__(128) G4Stage<WT> sm[G4_STAGES];
    __shared__ unsigned xrow[G4_TOK];
    constexpr unsigned AROW = G4Stage<WT>::AROW;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G4_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G4_TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    if (tid < G4_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned npairs = (count + 15u) / 16u;   // pairs of n-tiles with real tokens
    const unsigned kb32 = K >> 5;
    const u8* wbase = qs + e * mat_qs;
    const u8* abase = aux + e * mat_aux;
    const unsigned KT = K / 64u;

    auto load = [&](unsigned stage, unsigned kt) {
        G4Stage<WT>& S = sm[stage];
        const unsigned k0 = kt * 64u;
        constexpr unsigned CPR = AROW / 16u;   // 16-byte chunks per A row
        for (unsigned c = tid; c < G4_ROWS * CPR; c += blockDim.x) {
            const unsigned r = c / CPR, part = c % CPR;
            const u8* src = WT == 2 ? wbase + (u64)(row0 + r) * K + k0 + part * 16u : wbase + (u64)(row0 + r) * (K >> 1) + (k0 >> 1) + part * 16u;
            cp_async16(S.a + r * AROW + part * 16u, src);
        }
        if (tid < G4_ROWS) {
            const u8* src = WT == 2 ? abase + ((u64)(row0 + tid) * kb32 + (k0 >> 5)) * 2u : abase + (u64)(row0 + tid) * (K >> 4) + (k0 >> 4);
            cp_async4(S.da + tid * 4u, src);
        }
        for (unsigned c = tid; c < G4_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };

    float acc[16][4];
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    load(0, 0);
    cp_async_commit();
    const unsigned rl = warp * 16u + g, rh = rl + 8u;
    const __half2 k14 = __float2half2_rn(16384.0f), k8 = __float2half2_rn(256.0f);
    // ldmatrix.x4 lane roles: matrix q = lane / 8 -> (n-tile offset q / 2, k half q % 2), row lane % 8.
    const unsigned lm_q = lane >> 3, lm_r = lane & 7u;
    for (unsigned kt = 0; kt < KT; ++kt) {
        if (kt + 1 < KT) load((kt + 1) % G4_STAGES, kt + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const G4Stage<WT>& S = sm[kt % G4_STAGES];
        if constexpr (H) {
            static_assert(WT == 3, "K22-N2 f16 accumulation is wired for NVFP4 only");
            unsigned fh[4][4];
            g4h_frag_fp4<AROW>(fh, S.a, S.da, rl, rh, t);
            if constexpr (H == 2) g4h_stage_halves(acc, fh, S.b, lm_q, lm_r, npairs);
            else g4h_stage<4>(acc, fh, S.b, lm_q, lm_r, npairs, 0u);
        } else {
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            unsigned a[4];
            if constexpr (WT == 2) {
                const unsigned kb = ks >> 1;
                const __half2 dl = __half2half2(reinterpret_cast<const __half*>(S.da)[rl * 2u + kb]);
                const __half2 dh = __half2half2(reinterpret_cast<const __half*>(S.da)[rh * 2u + kb]);
                const unsigned char* al = S.a + rl * AROW + ks * 16u + 2u * t;
                const unsigned char* ah = S.a + rh * AROW + ks * 16u + 2u * t;
                a[0] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al)), dl);
                a[1] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah)), dh);
                a[2] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al + 8)), dl);
                a[3] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah + 8)), dh);
            } else {
                const unsigned wl = *reinterpret_cast<const unsigned*>(S.a + rl * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
                const unsigned wh = *reinterpret_cast<const unsigned*>(S.a + rh * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
                const unsigned short sl = (unsigned short)((unsigned)S.da[rl * 4u + ks] << 7), sh = (unsigned short)((unsigned)S.da[rh * 4u + ks] << 7);
                const __half2 dl = __hmul2(__half2half2(__ushort_as_half(sl)), k8), dh = __hmul2(__half2half2(__ushort_as_half(sh)), k8);
                a[0] = hmul2u(hmul2u(nib2_to_h2(wl & 0x0f0fu), k14), dl);
                a[1] = hmul2u(hmul2u(nib2_to_h2(wh & 0x0f0fu), k14), dh);
                a[2] = hmul2u(hmul2u(nib2_to_h2((wl >> 4) & 0x0f0fu), k14), dl);
                a[3] = hmul2u(hmul2u(nib2_to_h2((wh >> 4) & 0x0f0fu), k14), dh);
            }
#pragma unroll
            for (unsigned np = 0; np < 8; ++np) {
                if (np < npairs) {
                    const unsigned tok = (np * 2u + (lm_q >> 1)) * 8u + lm_r;
                    const unsigned chunk = ks * 2u + (lm_q & 1u);
                    unsigned b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, S.b + tok * 64u + ((chunk ^ (tok & 7u)) * 8u));
                    mma_f16(acc[2 * np], a, b0, b1);
                    mma_f16(acc[2 * np + 1], a, b2, b3);
                }
            }
        }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * (H ? G4H_FP4_SHIFT : 1.0f);
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) {
        const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
        if (j0 < count) {
            float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
            yr[r_lo] = acc[nt][0] * ms;
            yr[r_hi] = acc[nt][2] * ms;
        }
        if (j1 < count) {
            float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
            yr[r_lo] = acc[nt][1] * ms;
            yr[r_hi] = acc[nt][3] * ms;
        }
    }
}

// =============================================================================================
// K22-E: dense Q8_0 prefill on the v4 tile. gemm_mma4<2> would need 49 KB of static shared memory
// (padded weight rows, staged block scales and token rows); this kernel keeps two stages of 128 x 64
// weight bytes and 128 x 64 f16 activations (48 KB, so two blocks fit an sm_89 SM) and holds the
// rest in registers: chunk c (16 bytes) of weight row r is stored at c ^ ((r >> 1) & 3), which makes
// the fragment reads conflict-free without padding; each lane reads the two f16 block scales of its
// rows from global memory one stage ahead; the token row of every activation chunk a thread copies
// stays in a register. Dequantisation, MMAs, K order and matrix scale per output are those of
// gemm_mma3<2>, so the outputs are bit-identical to v3 wherever v3 does not split K.
// grid = (N / 128, n_items), 256 threads; N % 128 == 0, K % 64 == 0, items of <= 128 tokens.
struct G4QStage {
    unsigned char a[G4_ROWS * 64];
    __half b[G4_TOK * 64];   // swizzled as in G4Stage
};

template <bool H>
__device__ __forceinline__ void q8_mma4_body(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
    const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale,
    unsigned n_mats) {
    __shared__ __align__(128) G4QStage sm[G4_STAGES];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G4_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G4_TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    // Activation chunk c = tid + 256 i holds token row c / 8 = tid / 8 + 32 i (rows past count repeat the last).
    unsigned xr[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) xr[i] = min(xidx[start + min((tid >> 3) + 32u * i, count - 1u)], x_rows - 1u);
    const unsigned npairs = (count + 15u) / 16u;   // pairs of n-tiles with real tokens
    const unsigned kb32 = K >> 5;
    const u8* wbase = qs + e * mat_qs;
    const u8* abase = aux + e * mat_aux;
    const unsigned KT = K / 64u;
    const unsigned rl = warp * 16u + g, rh = rl + 8u;
    const unsigned sw = (g >> 1) & 3u;   // chunk swizzle of rows rl and rh
    // The two f16 scales (32-value blocks) of a row for stage kt: word kt of the row's scales (K % 64 == 0).
    const unsigned* dlp = reinterpret_cast<const unsigned*>(abase + (u64)(row0 + rl) * kb32 * 2u);
    const unsigned* dhp = reinterpret_cast<const unsigned*>(abase + (u64)(row0 + rh) * kb32 * 2u);

    auto load = [&](unsigned stage, unsigned kt) {
        G4QStage& S = sm[stage];
        const unsigned k0 = kt * 64u;
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned c = tid + 256u * i, r = c >> 2, part = c & 3u;
            cp_async16(S.a + r * 64u + ((part ^ ((r >> 1) & 3u)) * 16u), wbase + (u64)(row0 + r) * K + k0 + part * 16u);
        }
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned j = (tid >> 3) + 32u * i, part = tid & 7u;
            // K22-N2: the f16acc form re-reads its token rows each stage instead of holding xr (4 registers less:
            // without that, ptxas spills at the 128-register cap of two blocks per SM).
            const unsigned row = H ? min(__ldg(xidx + start + min(j, count - 1u)), x_rows - 1u) : xr[i];
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)row * K + k0 + part * 8u);
        }
    };

    float acc[16][4];
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    unsigned dcl = __ldg(dlp), dch = __ldg(dhp);
    load(0, 0);
    cp_async_commit();
    // ldmatrix.x4 lane roles: matrix q = lane / 8 -> (n-tile offset q / 2, k half q % 2), row lane % 8.
    const unsigned lm_q = lane >> 3, lm_r = lane & 7u;
    for (unsigned kt = 0; kt < KT; ++kt) {
        unsigned ncl = 0, nch = 0;
        // K22-N2: the f16acc form reads this stage's scales here instead of carrying them over (2 registers less).
        const unsigned hcl = H ? __ldg(dlp + kt) : 0u, hch = H ? __ldg(dhp + kt) : 0u;
        if (kt + 1 < KT) {
            load((kt + 1) % G4_STAGES, kt + 1);
            if constexpr (!H) {
                ncl = __ldg(dlp + kt + 1);
                nch = __ldg(dhp + kt + 1);
            }
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const G4QStage& S = sm[kt % G4_STAGES];
        if constexpr (H) {
#pragma unroll
            for (unsigned kb = 0; kb < 2; ++kb) {   // one 32-value scale block per half
                const __half2 dl = __half2half2(__ushort_as_half((unsigned short)(kb ? hcl >> 16 : hcl & 0xffffu)));
                const __half2 dh = __half2half2(__ushort_as_half((unsigned short)(kb ? hch >> 16 : hch & 0xffffu)));
                unsigned fh[2][4];
#pragma unroll
                for (unsigned u = 0; u < 2; ++u) {
                    const unsigned ks = kb * 2u + u;
                    const unsigned char* pl = S.a + rl * 64u + ((ks ^ sw) * 16u) + 2u * t;
                    const unsigned char* ph = S.a + rh * 64u + ((ks ^ sw) * 16u) + 2u * t;
                    fh[u][0] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(pl)), dl);
                    fh[u][1] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ph)), dh);
                    fh[u][2] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(pl + 8)), dl);
                    fh[u][3] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ph + 8)), dh);
                }
                g4h_stage<2>(acc, fh, S.b, lm_q, lm_r, npairs, kb * 2u);
            }
        } else {
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            const unsigned kb = ks >> 1;
            const __half2 dl = __half2half2(__ushort_as_half((unsigned short)(kb ? dcl >> 16 : dcl & 0xffffu)));
            const __half2 dh = __half2half2(__ushort_as_half((unsigned short)(kb ? dch >> 16 : dch & 0xffffu)));
            const unsigned char* al = S.a + rl * 64u + ((ks ^ sw) * 16u) + 2u * t;
            const unsigned char* ah = S.a + rh * 64u + ((ks ^ sw) * 16u) + 2u * t;
            unsigned a[4];
            a[0] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al)), dl);
            a[1] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah)), dh);
            a[2] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al + 8)), dl);
            a[3] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah + 8)), dh);
#pragma unroll
            for (unsigned np = 0; np < 8; ++np) {
                if (np < npairs) {
                    const unsigned tok = (np * 2u + (lm_q >> 1)) * 8u + lm_r;
                    const unsigned chunk = ks * 2u + (lm_q & 1u);
                    unsigned b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, S.b + tok * 64u + ((chunk ^ (tok & 7u)) * 8u));
                    mma_f16(acc[2 * np], a, b0, b1);
                    mma_f16(acc[2 * np + 1], a, b2, b3);
                }
            }
        }
        }
        __syncthreads();
        dcl = ncl;
        dch = nch;
    }
    cp_async_wait<0>();
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) {
        const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
        if (j0 < count) {
            float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
            yr[r_lo] = acc[nt][0] * ms;
            yr[r_hi] = acc[nt][2] * ms;
        }
        if (j1 < count) {
            float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
            yr[r_lo] = acc[nt][1] * ms;
            yr[r_hi] = acc[nt][3] * ms;
        }
    }
}
// K22-N2: the f32-accumulating (default) and f16-accumulating (ASTRAL_F16ACC=1) entries.
extern "C" __global__ void __launch_bounds__(256, 2) astral_gemm_q8_0_mma4(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
    const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale,
    unsigned n_mats) { PDL_WAIT();
    q8_mma4_body<false>(qs, aux, xh, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats);
}
extern "C" __global__ void __launch_bounds__(256, 2) astral_gemm_q8_0_mma4h(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
    const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale,
    unsigned n_mats) { PDL_WAIT();
    q8_mma4_body<true>(qs, aux, xh, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats);
}

#define GEMM_MMA4_ENTRY(NAME, WT, H)                                                                                \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh,                       \
        float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, \
        const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows,     \
        unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();                                    \
        gemm_mma4<WT, H>(qs, aux, xh, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, \
                      n_mats);                                                                                      \
    }
// (Q8_0 would need 49 KB of static shared memory: dense Q8_0 prefill stays on v3.)
GEMM_MMA4_ENTRY(astral_gemm_nvfp4_mma4, 3, 0)
GEMM_MMA4_ENTRY(astral_gemm_nvfp4_mma4h, 3, 1)   // K22-N2 (ASTRAL_F16ACC=1)
GEMM_MMA4_ENTRY(astral_gemm_nvfp4_mma4h32, 3, 2)   // K22-N2c (ASTRAL_F16ACC=fp4h32)

// =============================================================================================
// K22-C: gate_up GEMM of the NVFP4 experts with SiTU and the int8 / f16 quantisation of its output in
// the epilogue (replaces gemm_nvfp4_mma4 on gate_up + astral_ink_situ_q8: no f32 gate_up round trip).
// Block = 8 warps = 64 features x 128 tokens. Tile rows 0..63 hold gate rows f0..f0+63 and rows
// 64..127 the up rows n_ff+f0.., so warp w's MMA rows g / g+8 are gate / up of feature f0 + 8w + g.
// Each gate / up output is computed exactly as in gemm_mma4 (same f16 dequantisation, m16n8k16 sequence
// over K from a zero accumulator, final matrix scale), then SiTU and q8_store exactly as in inkling.cu.
// grid = (n_ff / 64, n_items), 256 threads; n_ff % 64 == 0, K % 64 == 0.
__device__ __forceinline__ void q8_store_g(float v, signed char* __restrict__ xq, float* __restrict__ xd, unsigned blk, unsigned lane,
                                           __half* __restrict__ xh) {   // = q8_store in inkling.cu
    if (xh) xh[blk * 32u + lane] = __float2half_rn(v);
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float d = a * (1.0f / 127.0f);
    xq[blk * 32u + lane] = (signed char)(a == 0.0f ? 0 : __float2int_rn(v / d));
    if (lane == 0) xd[blk] = d;
}
__device__ __forceinline__ float situ_g(float g, float u, float beta, float lb) {   // = astral_ink_situ_q8
    const float a = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    return a * (lb > 0.0f ? lb * tanhf(u / lb) : u);
}
#define G4S_LD 65u   // SiTU tile row stride in floats (128 tokens x 64 features, padded)
template <int H>   // as gemm_mma4
__device__ __forceinline__ void situ_mma4_body(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, signed char* __restrict__ oq,
    float* __restrict__ od, __half* __restrict__ oh, unsigned n_ff, unsigned K, u64 mat_qs, u64 mat_aux,
    const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
    unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, float beta, float lb) {
    __shared__ __align__(128) G4Stage<3> sm[G4_STAGES];
    __shared__ unsigned xrow[G4_TOK];
    static_assert(sizeof(G4Stage<3>) * G4_STAGES >= G4_TOK * G4S_LD * sizeof(float), "SiTU tile must fit the stage buffers");
    constexpr unsigned AROW = G4Stage<3>::AROW;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned f0 = blockIdx.x * 64u;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G4_TOK), idx_len - start);
    if (count == 0 || f0 >= n_ff) return;
    if (tid < G4_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned npairs = (count + 15u) / 16u;
    const u8* wbase = qs + e * mat_qs;
    const u8* abase = aux + e * mat_aux;
    const unsigned KT = K / 64u;
    auto wrow = [&](unsigned r) { return r < 64u ? f0 + r : n_ff + f0 + (r - 64u); };   // tile row -> weight row
    auto load = [&](unsigned stage, unsigned kt) {
        G4Stage<3>& S = sm[stage];
        const unsigned k0 = kt * 64u;
        constexpr unsigned CPR = AROW / 16u;
        for (unsigned c = tid; c < G4_ROWS * CPR; c += blockDim.x) {
            const unsigned r = c / CPR, part = c % CPR;
            cp_async16(S.a + r * AROW + part * 16u, wbase + (u64)wrow(r) * (K >> 1) + (k0 >> 1) + part * 16u);
        }
        if (tid < G4_ROWS) cp_async4(S.da + tid * 4u, abase + (u64)wrow(tid) * (K >> 4) + (k0 >> 4));
        for (unsigned c = tid; c < G4_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };

    float acc[16][4];
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    load(0, 0);
    cp_async_commit();
    const unsigned rl = warp * 8u + g, rh = 64u + warp * 8u + g;   // gate / up tile rows of feature f0 + rl
    const __half2 k14 = __float2half2_rn(16384.0f), k8 = __float2half2_rn(256.0f);
    const unsigned lm_q = lane >> 3, lm_r = lane & 7u;
    for (unsigned kt = 0; kt < KT; ++kt) {
        if (kt + 1 < KT) load((kt + 1) % G4_STAGES, kt + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const G4Stage<3>& S = sm[kt % G4_STAGES];
        if constexpr (H) {
            unsigned fh[4][4];
            g4h_frag_fp4<AROW>(fh, S.a, S.da, rl, rh, t);
            if constexpr (H == 2) g4h_stage_halves(acc, fh, S.b, lm_q, lm_r, npairs);
            else g4h_stage<4>(acc, fh, S.b, lm_q, lm_r, npairs, 0u);
        } else {
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            unsigned a[4];
            const unsigned wl = *reinterpret_cast<const unsigned*>(S.a + rl * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
            const unsigned wh = *reinterpret_cast<const unsigned*>(S.a + rh * AROW + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
            const unsigned short sl = (unsigned short)((unsigned)S.da[rl * 4u + ks] << 7), sh = (unsigned short)((unsigned)S.da[rh * 4u + ks] << 7);
            const __half2 dl = __hmul2(__half2half2(__ushort_as_half(sl)), k8), dh = __hmul2(__half2half2(__ushort_as_half(sh)), k8);
            a[0] = hmul2u(hmul2u(nib2_to_h2(wl & 0x0f0fu), k14), dl);
            a[1] = hmul2u(hmul2u(nib2_to_h2(wh & 0x0f0fu), k14), dh);
            a[2] = hmul2u(hmul2u(nib2_to_h2((wl >> 4) & 0x0f0fu), k14), dl);
            a[3] = hmul2u(hmul2u(nib2_to_h2((wh >> 4) & 0x0f0fu), k14), dh);
#pragma unroll
            for (unsigned np = 0; np < 8; ++np) {
                if (np < npairs) {
                    const unsigned tok = (np * 2u + (lm_q >> 1)) * 8u + lm_r;
                    const unsigned chunk = ks * 2u + (lm_q & 1u);
                    unsigned b0, b1, b2, b3;
                    ldsm_x4(b0, b1, b2, b3, S.b + tok * 64u + ((chunk ^ (tok & 7u)) * 8u));
                    mma_f16(acc[2 * np], a, b0, b1);
                    mma_f16(acc[2 * np + 1], a, b2, b3);
                }
            }
        }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    __syncthreads();   // the stage buffers now hold the SiTU tile
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * (H ? G4H_FP4_SHIFT : 1.0f);
    float* sv = reinterpret_cast<float*>(&sm[0]);
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) {
        const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
        if (j0 < count) sv[j0 * G4S_LD + rl] = situ_g(acc[nt][0] * ms, acc[nt][2] * ms, beta, lb);
        if (j1 < count) sv[j1 * G4S_LD + rl] = situ_g(acc[nt][1] * ms, acc[nt][3] * ms, beta, lb);
    }
    __syncthreads();
    // One warp per (token, 32-feature block), as astral_ink_situ_q8 quantises.
    for (unsigned task = warp; task < count * 2u; task += 8u) {
        const unsigned j = task >> 1, b = task & 1u;
        const u64 p = min(yidx[start + j], y_rows - 1u);
        q8_store_g(sv[j * G4S_LD + b * 32u + lane], oq + p * n_ff, od + p * (n_ff >> 5), (f0 >> 5) + b, lane, oh ? oh + p * n_ff : nullptr);
    }
}
// K22-N2: the f32-accumulating (default) and f16-accumulating (ASTRAL_F16ACC=1) entries.
extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_mma4_situ(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, signed char* __restrict__ oq,
    float* __restrict__ od, __half* __restrict__ oh, unsigned n_ff, unsigned K, u64 mat_qs, u64 mat_aux,
    const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
    unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, float beta, float lb) { PDL_WAIT();
    situ_mma4_body<0>(qs, aux, xh, oq, od, oh, n_ff, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats, beta, lb);
}
extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_mma4h_situ(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, signed char* __restrict__ oq,
    float* __restrict__ od, __half* __restrict__ oh, unsigned n_ff, unsigned K, u64 mat_qs, u64 mat_aux,
    const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
    unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, float beta, float lb) { PDL_WAIT();
    situ_mma4_body<1>(qs, aux, xh, oq, od, oh, n_ff, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats, beta, lb);
}
extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_mma4h32_situ(   // K22-N2c (ASTRAL_F16ACC=fp4h32)
    const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh, signed char* __restrict__ oq,
    float* __restrict__ od, __half* __restrict__ oh, unsigned n_ff, unsigned K, u64 mat_qs, u64 mat_aux,
    const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
    unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, float beta, float lb) { PDL_WAIT();
    situ_mma4_body<2>(qs, aux, xh, oq, od, oh, n_ff, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, n_mats, beta, lb);
}

// =============================================================================================
// Tensor-core GEMM v5 (prefill, NVFP4 in the fragment layout of astral_quant::nvfp4_frag_layout).
// Block = 8 warps = 128 rows x 128 tokens; warp w owns row tile w (16 rows) x all 128 tokens.
// Per 64-column stage a lane reads one 16-byte word quad (its A fragments for 4 k-steps) and 8
// scale bytes; each k-step decodes 4 f16 pairs with 2-3 bit ops each and ONE hmul2 by the
// UE4M3 scale -- e2m1 * 2^-14 * scale is exact in f16 (an integer multiple of 2^-24, far below
// the f16 maximum) -- and the 2^14 is applied once to the f32 result. B as in v4.
// grid = (N / 128, n_items), 256 threads; N % 128 == 0, K % 64 == 0, items of <= 128 tokens.
#define G5_ROWS 128
#define G5_TOK 128

struct G5Stage {
    uint4 a[G5_ROWS / 16 * 32];   // 8 row tiles x 32 lanes x 16 bytes
    uint2 sc[G5_ROWS / 16 * 8];   // 8 row tiles x 8 groups x 8 bytes
    __half b[G5_TOK * 64];        // swizzled, 128 bytes per token row
};

__device__ __forceinline__ unsigned fp4pair(unsigned w) {   // codes at bits 12-15 and 28-31 -> f16 pair * 2^-14
    return (w & 0x80008000u) | ((w >> 3) & 0x0e000e00u);
}

extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_mma5(
    const u8* __restrict__ frag, const u8* __restrict__ fscale, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,
    unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, unsigned kc_per_split) { PDL_WAIT();
    // blockIdx.z selects K stages [z * kc_per_split, ..); with more than one split the partial sums
    // are atomically added into y, which the caller has zeroed.
    __shared__ __align__(128) G5Stage sm[2];
    __shared__ unsigned xrow[G5_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t = lane & 3u, g = lane >> 2;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G5_TOK), idx_len - start);
    const unsigned row0 = blockIdx.x * G5_ROWS;
    if (count == 0 || row0 >= N) return;
    if (tid < G5_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned KC = K / 64u, NT = N / 16u;
    const unsigned kc0 = blockIdx.z * kc_per_split;
    if (kc0 >= KC) return;
    const unsigned KCS = min(kc_per_split, KC - kc0);
    const bool split = gridDim.z > 1;
    const uint4* fa = reinterpret_cast<const uint4*>(frag) + ((u64)e * NT + blockIdx.x * 8u) * KC * 32u;
    const uint2* fs = reinterpret_cast<const uint2*>(fscale) + ((u64)e * NT + blockIdx.x * 8u) * KC * 8u;

    auto load = [&](unsigned stage, unsigned kcl) {
        G5Stage& S = sm[stage];
        const unsigned kc = kc0 + kcl;
        // A: thread tid -> row tile tid / 32, lane tid % 32 (one 16-byte copy each).
        cp_async16(&S.a[tid], fa + ((u64)(tid >> 5) * KC + kc) * 32u + (tid & 31u));
        if (tid < 32) cp_async16(reinterpret_cast<uint4*>(S.sc) + tid, reinterpret_cast<const uint4*>(fs + ((u64)(tid >> 2) * KC + kc) * 8u) + (tid & 3u));
        const unsigned k0 = kc * 64u;
        for (unsigned c = tid; c < G5_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };

    float acc[16][4];
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    load(0, 0);
    cp_async_commit();
    // ldmatrix.x4 lane roles: matrix q = lane / 8 -> (n-tile offset q / 2, k half q % 2), row lane % 8.
    const unsigned lm_q = lane >> 3, lm_r = lane & 7u;
    const unsigned boff = ((lm_q >> 1) * 8u + lm_r) * 64u;   // halves: token row of this lane, pair 0
    unsigned bx[4];
#pragma unroll
    for (unsigned ks = 0; ks < 4; ++ks) bx[ks] = (((ks * 2u + (lm_q & 1u)) ^ lm_r) * 8u);
    const __half2 k8 = __float2half2_rn(256.0f);
    for (unsigned kc = 0; kc < KCS; ++kc) {
        if (kc + 1 < KCS) load((kc + 1) & 1u, kc + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const G5Stage& S = sm[kc & 1u];
        const uint4 wq = S.a[warp * 32u + lane];
        const uint2 sb = S.sc[warp * 8u + g];
        const unsigned w4[4] = {wq.x, wq.y, wq.z, wq.w};
        const unsigned s4[2] = {sb.x, sb.y};
        const __half* bbase = S.b + boff;
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            // Scales of (row g, ks) and (row g + 8, ks) as an exact f16 pair.
            const unsigned sbytes = (s4[ks >> 1] >> ((ks & 1u) * 16u)) & 0xffffu;
            const unsigned sbits = ((sbytes & 0xffu) << 7) | ((sbytes >> 8) << 23);
            const __half2 s2 = __hmul2(*reinterpret_cast<const __half2*>(&sbits), k8);
            const __half2 dl = __low2half2(s2), dh = __high2half2(s2);
            const unsigned w = w4[ks];
            unsigned a[4];
            a[0] = hmul2u(fp4pair(w), dl);
            a[1] = hmul2u(fp4pair(w << 4), dh);
            a[2] = hmul2u(fp4pair(w << 8), dl);
            a[3] = hmul2u(fp4pair(w << 12), dh);
#pragma unroll
            for (unsigned np = 0; np < 8; ++np) {
                unsigned b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, bbase + np * 16u * 64u + bx[ks]);
                mma_f16(acc[2 * np], a, b0, b1);
                mma_f16(acc[2 * np + 1], a, b2, b3);
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * 16384.0f;
    const unsigned r_lo = row0 + warp * 16u + g, r_hi = r_lo + 8u;
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) {
        const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
        if (j0 < count) {
            float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
            if (split) { atomicAdd(yr + r_lo, acc[nt][0] * ms); atomicAdd(yr + r_hi, acc[nt][2] * ms); }
            else { yr[r_lo] = acc[nt][0] * ms; yr[r_hi] = acc[nt][2] * ms; }
        }
        if (j1 < count) {
            float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
            if (split) { atomicAdd(yr + r_lo, acc[nt][1] * ms); atomicAdd(yr + r_hi, acc[nt][3] * ms); }
            else { yr[r_lo] = acc[nt][1] * ms; yr[r_hi] = acc[nt][3] * ms; }
        }
    }
}

// v6: v5 with a 32-row x 64-token warp tile (4 x 2 warps per 128 x 128 block). Each B fragment
// (ldmatrix.x4 = 2 n-tiles) feeds 4 MMAs (2 row tiles), halving shared-memory traffic per MMA;
// A fragments are decoded for 2 row tiles. Same parameters, layout and limits as v5.
extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_mma6(
    const u8* __restrict__ frag, const u8* __restrict__ fscale, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,
    unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();
    __shared__ __align__(128) G5Stage sm[2];
    __shared__ unsigned xrow[G5_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t = lane & 3u, g = lane >> 2;
    const unsigned wm = warp & 3u, wn = warp >> 2;   // row tiles 2wm, 2wm+1; tokens 64wn..64wn+63
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)G5_TOK), idx_len - start);
    const unsigned row0 = blockIdx.x * G5_ROWS;
    if (count == 0 || row0 >= N) return;
    if (tid < G5_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned KC = K / 64u, NT = N / 16u;
    const uint4* fa = reinterpret_cast<const uint4*>(frag) + ((u64)e * NT + blockIdx.x * 8u) * KC * 32u;
    const uint2* fs = reinterpret_cast<const uint2*>(fscale) + ((u64)e * NT + blockIdx.x * 8u) * KC * 8u;
    auto load = [&](unsigned stage, unsigned kc) {
        G5Stage& S = sm[stage];
        cp_async16(&S.a[tid], fa + ((u64)(tid >> 5) * KC + kc) * 32u + (tid & 31u));
        if (tid < 32) cp_async16(reinterpret_cast<uint4*>(S.sc) + tid, reinterpret_cast<const uint4*>(fs + ((u64)(tid >> 2) * KC + kc) * 8u) + (tid & 3u));
        const unsigned k0 = kc * 64u;
        for (unsigned c = tid; c < G5_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };
    float acc[2][8][4];
#pragma unroll
    for (unsigned m = 0; m < 2; ++m)
#pragma unroll
        for (unsigned nt = 0; nt < 8; ++nt) acc[m][nt][0] = acc[m][nt][1] = acc[m][nt][2] = acc[m][nt][3] = 0.0f;
    load(0, 0);
    cp_async_commit();
    const unsigned lm_q = lane >> 3, lm_r = lane & 7u;
    const unsigned boff = (wn * 64u + (lm_q >> 1) * 8u + lm_r) * 64u;
    unsigned bx[4];
#pragma unroll
    for (unsigned ks = 0; ks < 4; ++ks) bx[ks] = (((ks * 2u + (lm_q & 1u)) ^ lm_r) * 8u);
    const __half2 k8 = __float2half2_rn(256.0f);
    for (unsigned kc = 0; kc < KC; ++kc) {
        if (kc + 1 < KC) load((kc + 1) & 1u, kc + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const G5Stage& S = sm[kc & 1u];
        uint4 wq[2];
        uint2 sb[2];
#pragma unroll
        for (unsigned m = 0; m < 2; ++m) {
            wq[m] = S.a[(2u * wm + m) * 32u + lane];
            sb[m] = S.sc[(2u * wm + m) * 8u + g];
        }
        const __half* bbase = S.b + boff;
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            unsigned a[2][4];
#pragma unroll
            for (unsigned m = 0; m < 2; ++m) {
                const unsigned s2w = (ks < 2 ? sb[m].x : sb[m].y);
                const unsigned sbytes = (s2w >> ((ks & 1u) * 16u)) & 0xffffu;
                const unsigned sbits = ((sbytes & 0xffu) << 7) | ((sbytes >> 8) << 23);
                const __half2 s2 = __hmul2(*reinterpret_cast<const __half2*>(&sbits), k8);
                const __half2 dl = __low2half2(s2), dh = __high2half2(s2);
                const unsigned w = ks == 0 ? wq[m].x : ks == 1 ? wq[m].y : ks == 2 ? wq[m].z : wq[m].w;
                a[m][0] = hmul2u(fp4pair(w), dl);
                a[m][1] = hmul2u(fp4pair(w << 4), dh);
                a[m][2] = hmul2u(fp4pair(w << 8), dl);
                a[m][3] = hmul2u(fp4pair(w << 12), dh);
            }
#pragma unroll
            for (unsigned np = 0; np < 4; ++np) {
                unsigned b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, bbase + np * 16u * 64u + bx[ks]);
#pragma unroll
                for (unsigned m = 0; m < 2; ++m) {
                    mma_f16(acc[m][2 * np], a[m], b0, b1);
                    mma_f16(acc[m][2 * np + 1], a[m], b2, b3);
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * 16384.0f;
#pragma unroll
    for (unsigned m = 0; m < 2; ++m) {
        const unsigned r_lo = row0 + (2u * wm + m) * 16u + g, r_hi = r_lo + 8u;
#pragma unroll
        for (unsigned nt = 0; nt < 8; ++nt) {
            const unsigned j0 = wn * 64u + nt * 8u + 2u * t, j1 = j0 + 1u;
            if (j0 < count) {
                float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
                yr[r_lo] = acc[m][nt][0] * ms;
                yr[r_hi] = acc[m][nt][2] * ms;
            }
            if (j1 < count) {
                float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
                yr[r_lo] = acc[m][nt][1] * ms;
                yr[r_hi] = acc[m][nt][3] * ms;
            }
        }
    }
}
