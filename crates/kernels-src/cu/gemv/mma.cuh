// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

// =============================================================================================
// Tensor-core int8 GEMM for prefill (mma.sync, sm_80+). Same maths as gemm_items: per 32-value
// activation block, an integer dot of weights and int8 activations, scaled by both scales.
//   Q8_0:  mma m16n8k32 s8 per 32-wide weight block (one weight scale per block)
//   NVFP4: mma m16n8k16 s8 per 16-wide sub-block (E2M1 nibbles decoded to int8 in registers)
// A warp computes 16 weight rows x up to 64 tokens (8 n-tiles), so each weight fragment is
// loaded once per 64 tokens; 8 warps per block cover 128 rows. Work item i (3 words: matrix e,
// start, count <= 64) takes activation rows xidx[start..+count] to output rows yidx[..].
// N % 16 == 0, K % 32 == 0 (K % 64 for NVFP4). All indices are clamped on the device.
// grid = (ceil(N / 128), n_items), 256 threads. Mirrored by Gemv::launch_mma in ops.rs.
#define MMA_TOK 64

__device__ __forceinline__ void mma_k32(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}
__device__ __forceinline__ void mma_k16(int (&c)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}
// The int8 products with the accumulator starting at the bits of 1.5 * 2^23 (0x4B400000) instead of 0: the integer sum is the same,
// so m2f(c) is the sum as a float, exactly for |sum| < 2^22, without a conversion and without the four integer adds per mma
// of an accumulator starting at 0 (the int8 GEMMs' epilogues are issue-bound: ncu7 t128s 2.3 IPC).
#define I2F_MAGIC 0x4B400000
__device__ __forceinline__ float m2f(int c) { return __int_as_float(c) - 12582912.0f; }
__device__ __forceinline__ void mma_k32m(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(I2F_MAGIC), "r"(I2F_MAGIC), "r"(I2F_MAGIC), "r"(I2F_MAGIC));
}
__device__ __forceinline__ void mma_k16m(int (&c)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(I2F_MAGIC), "r"(I2F_MAGIC), "r"(I2F_MAGIC), "r"(I2F_MAGIC));
}

template <int WT>
__device__ __forceinline__ void gemm_mma(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                         const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                         u64 mat_aux, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
                                         const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,
                                         const float* __restrict__ mat_scale, unsigned n_mats) {
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned row0 = blockIdx.x * 128u + warp * 16u;
    if (row0 >= N) return;
    const unsigned g = lane >> 2, t = lane & 3u;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)MMA_TOK), idx_len - start);
    if (count == 0) return;
    const unsigned ntiles = (count + 7u) / 8u;
    // B-fragment token (column g of each n-tile) and C-fragment tokens (columns 2t, 2t+1).
    unsigned xb[8], xc0[8], xc1[8];
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        const unsigned jb = min(nt * 8u + g, count - 1u), j0 = min(nt * 8u + 2u * t, count - 1u), j1 = min(nt * 8u + 2u * t + 1u, count - 1u);
        xb[nt] = min(xidx[start + jb], x_rows - 1u);
        xc0[nt] = min(xidx[start + j0], x_rows - 1u);
        xc1[nt] = min(xidx[start + j1], x_rows - 1u);
    }
    float acc[8][4];
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    const unsigned kb32 = K >> 5;
    const unsigned r_lo = row0 + g, r_hi = row0 + g + 8u;
    if constexpr (WT == 2) {
        const u8* w = qs + e * mat_qs;
        const u16* wd = reinterpret_cast<const u16*>(aux + e * mat_aux);
        for (unsigned kb = 0; kb < kb32; ++kb) {
            const u8* wl = w + (u64)r_lo * K + kb * 32u + 4u * t;
            const u8* wh = w + (u64)r_hi * K + kb * 32u + 4u * t;
            const unsigned a0 = __ldg(reinterpret_cast<const unsigned*>(wl)), a2 = __ldg(reinterpret_cast<const unsigned*>(wl + 16));
            const unsigned a1 = __ldg(reinterpret_cast<const unsigned*>(wh)), a3 = __ldg(reinterpret_cast<const unsigned*>(wh + 16));
            const float d_lo = __half2float(__ushort_as_half(__ldg(wd + (u64)r_lo * kb32 + kb)));
            const float d_hi = __half2float(__ushort_as_half(__ldg(wd + (u64)r_hi * kb32 + kb)));
#pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                if (nt < ntiles) {
                    const signed char* xr = xq + (u64)xb[nt] * K + kb * 32u + 4u * t;
                    const unsigned b0 = __ldg(reinterpret_cast<const unsigned*>(xr)), b1 = __ldg(reinterpret_cast<const unsigned*>(xr + 16));
                    int c[4];
                    mma_k32(c, a0, a1, a2, a3, b0, b1);
                    const float x0 = __ldg(xd + (u64)xc0[nt] * kb32 + kb), x1 = __ldg(xd + (u64)xc1[nt] * kb32 + kb);
                    acc[nt][0] = fmaf((float)c[0], d_lo * x0, acc[nt][0]);
                    acc[nt][1] = fmaf((float)c[1], d_lo * x1, acc[nt][1]);
                    acc[nt][2] = fmaf((float)c[2], d_hi * x0, acc[nt][2]);
                    acc[nt][3] = fmaf((float)c[3], d_hi * x1, acc[nt][3]);
                }
            }
        }
    } else {
        // NVFP4 rows: K/2 bytes, sub-block sb (16 values) = 8 bytes: low nibble = value j,
        // high nibble = value j + 8. A-fragment columns 4t..4t+3 of a sub-block are the low
        // (t < 2) or high (t >= 2) nibbles of the sub-block's word (t & 1).
        const u8* w = qs + e * mat_qs;
        const u8* wd = aux + e * mat_aux;
        const unsigned ksb = K >> 4;
        for (unsigned sb = 0; sb < ksb; ++sb) {
            const unsigned wl = __ldg(reinterpret_cast<const unsigned*>(w + (u64)r_lo * (K >> 1) + sb * 8u) + (t & 1u));
            const unsigned wh = __ldg(reinterpret_cast<const unsigned*>(w + (u64)r_hi * (K >> 1) + sb * 8u) + (t & 1u));
            const int2 tl = table16((int)wl, k_e2m1x2), th = table16((int)wh, k_e2m1x2);
            const unsigned a0 = (unsigned)(t < 2u ? tl.x : tl.y), a1 = (unsigned)(t < 2u ? th.x : th.y);
            // Canonical UE4M3 as f16 bits x << 7 (= value * 2^-8); the 2^8 * 0.5 comes at the end.
            const float d_lo = __half2float(__ushort_as_half((unsigned short)((unsigned)__ldg(wd + (u64)r_lo * ksb + sb) << 7)));
            const float d_hi = __half2float(__ushort_as_half((unsigned short)((unsigned)__ldg(wd + (u64)r_hi * ksb + sb) << 7)));
            const unsigned kb = sb >> 1;
#pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                if (nt < ntiles) {
                    const unsigned b0 = __ldg(reinterpret_cast<const unsigned*>(xq + (u64)xb[nt] * K + sb * 16u + 4u * t));
                    int c[4];
                    mma_k16(c, a0, a1, b0);
                    const float x0 = __ldg(xd + (u64)xc0[nt] * kb32 + kb), x1 = __ldg(xd + (u64)xc1[nt] * kb32 + kb);
                    acc[nt][0] = fmaf((float)c[0], d_lo * x0, acc[nt][0]);
                    acc[nt][1] = fmaf((float)c[1], d_lo * x1, acc[nt][1]);
                    acc[nt][2] = fmaf((float)c[2], d_hi * x0, acc[nt][2]);
                    acc[nt][3] = fmaf((float)c[3], d_hi * x1, acc[nt][3]);
                }
            }
        }
#pragma unroll
        for (unsigned nt = 0; nt < 8; ++nt) { acc[nt][0] *= 128.0f; acc[nt][1] *= 128.0f; acc[nt][2] *= 128.0f; acc[nt][3] *= 128.0f; }
    }
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        if (nt < ntiles) {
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
}

#define GEMM_MMA_ENTRY(NAME, WT)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,                  \
        const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,       \
        const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,   \
        unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT(); \
        gemm_mma<WT>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows,       \
                     mat_scale, n_mats);                                                                            \
    }
GEMM_MMA_ENTRY(astral_gemm_q8_0_mma, 2)
GEMM_MMA_ENTRY(astral_gemm_nvfp4_mma, 3)

// =============================================================================================
// Tensor-core int8 GEMM v2 (prefill): same maths and work items as gemm_mma, but staged through
// shared memory with a 4-stage cp.async pipeline (16-byte coalesced copies, activation rows
// gathered by xidx), so the next stages' loads are always in flight while the MMAs run.
// Block = 4 warps = 64 weight rows x 64 tokens; each stage covers 64 values of K.
// Requires N % 64 == 0 and K % 64 == 0. grid = (N / 64, n_items), 128 threads.
#define G2_STAGES 4
#define G2_ROWS 64
#define G2_ROWB 80   // padded smem row: 64 data bytes + 16 (conflict-free fragment reads)
#define G2_AROWB_FP4 48   // NVFP4 A row: 32 packed bytes + 16

__device__ __forceinline__ void cp_async16(void* smem, const void* g) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(g));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* g) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(g));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* g) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(g));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

template <int WT>
struct G2Stage {
    static constexpr unsigned A_BYTES = G2_ROWS * (WT == 2 ? G2_ROWB : G2_AROWB_FP4);
    static constexpr unsigned DA_BYTES = G2_ROWS * 4;   // Q8_0: 2 f16 / row; NVFP4: 4 UE4M3 / row
    unsigned char a[A_BYTES];
    unsigned char da[DA_BYTES];
    signed char b[MMA_TOK * G2_ROWB];
    float db[MMA_TOK * 2];
};

template <int WT>
__device__ __forceinline__ void gemm_mma2(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                          const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                          u64 mat_aux, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
                                          const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,
                                          const float* __restrict__ mat_scale, unsigned n_mats) {
    __shared__ __align__(16) G2Stage<WT> sm[G2_STAGES];
    __shared__ unsigned xrow[MMA_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G2_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)MMA_TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    if (tid < MMA_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned ntiles = (count + 7u) / 8u;
    const unsigned kb32 = K >> 5;
    const u8* wbase = qs + e * mat_qs;
    const u8* abase = aux + e * mat_aux;
    const unsigned KT = K / 64u;

    auto load = [&](unsigned stage, unsigned kt) {
        G2Stage<WT>& S = sm[stage];
        const unsigned k0 = kt * 64u;
        if constexpr (WT == 2) {
            for (unsigned c = tid; c < G2_ROWS * 4u; c += blockDim.x) {
                const unsigned r = c >> 2, part = c & 3u;
                cp_async16(S.a + r * G2_ROWB + part * 16u, wbase + (u64)(row0 + r) * K + k0 + part * 16u);
            }
            if (tid < G2_ROWS) cp_async4(S.da + tid * 4u, abase + ((u64)(row0 + tid) * kb32 + (k0 >> 5)) * 2u);
        } else {
            for (unsigned c = tid; c < G2_ROWS * 2u; c += blockDim.x) {
                const unsigned r = c >> 1, part = c & 1u;
                cp_async16(S.a + r * G2_AROWB_FP4 + part * 16u, wbase + (u64)(row0 + r) * (K >> 1) + (k0 >> 1) + part * 16u);
            }
            if (tid < G2_ROWS) cp_async4(S.da + tid * 4u, abase + (u64)(row0 + tid) * (K >> 4) + (k0 >> 4));
        }
        for (unsigned c = tid; c < MMA_TOK * 4u; c += blockDim.x) {
            const unsigned j = c >> 2, part = c & 3u;
            cp_async16(S.b + j * G2_ROWB + part * 16u, xq + (u64)xrow[j] * K + k0 + part * 16u);
        }
        if (tid >= 64u && tid < 64u + MMA_TOK) {
            const unsigned j = tid - 64u;
            cp_async8(S.db + j * 2u, xd + (u64)xrow[j] * kb32 + (k0 >> 5));
        }
    };

    float acc[8][4];
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

#pragma unroll
    for (unsigned s = 0; s < G2_STAGES - 1; ++s) {
        if (s < KT) load(s, s);
        cp_async_commit();
    }
    const unsigned rl = warp * 16u + g, rh = rl + 8u;   // this lane's rows within the tile
    for (unsigned kt = 0; kt < KT; ++kt) {
        cp_async_wait<G2_STAGES - 2>();
        __syncthreads();
        if (kt + G2_STAGES - 1 < KT) load((kt + G2_STAGES - 1) % G2_STAGES, kt + G2_STAGES - 1);
        cp_async_commit();
        const G2Stage<WT>& S = sm[kt % G2_STAGES];
        if constexpr (WT == 2) {
#pragma unroll
            for (unsigned kb = 0; kb < 2; ++kb) {
                const unsigned char* al = S.a + rl * G2_ROWB + kb * 32u + 4u * t;
                const unsigned char* ah = S.a + rh * G2_ROWB + kb * 32u + 4u * t;
                const unsigned a0 = *reinterpret_cast<const unsigned*>(al), a2 = *reinterpret_cast<const unsigned*>(al + 16);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(ah), a3 = *reinterpret_cast<const unsigned*>(ah + 16);
                const float d_lo = __half2float(reinterpret_cast<const __half*>(S.da)[rl * 2u + kb]);
                const float d_hi = __half2float(reinterpret_cast<const __half*>(S.da)[rh * 2u + kb]);
#pragma unroll
                for (unsigned nt = 0; nt < 8; ++nt) {
                    if (nt < ntiles) {
                        const signed char* br = S.b + (nt * 8u + g) * G2_ROWB + kb * 32u + 4u * t;
                        int c[4];
                        mma_k32(c, a0, a1, a2, a3, *reinterpret_cast<const unsigned*>(br), *reinterpret_cast<const unsigned*>(br + 16));
                        const float x0 = S.db[(nt * 8u + 2u * t) * 2u + kb], x1 = S.db[(nt * 8u + 2u * t + 1u) * 2u + kb];
                        acc[nt][0] = fmaf((float)c[0], d_lo * x0, acc[nt][0]);
                        acc[nt][1] = fmaf((float)c[1], d_lo * x1, acc[nt][1]);
                        acc[nt][2] = fmaf((float)c[2], d_hi * x0, acc[nt][2]);
                        acc[nt][3] = fmaf((float)c[3], d_hi * x1, acc[nt][3]);
                    }
                }
            }
        } else {
#pragma unroll
            for (unsigned sb = 0; sb < 4; ++sb) {
                const unsigned wl = *reinterpret_cast<const unsigned*>(S.a + rl * G2_AROWB_FP4 + sb * 8u + (t & 1u) * 4u);
                const unsigned wh = *reinterpret_cast<const unsigned*>(S.a + rh * G2_AROWB_FP4 + sb * 8u + (t & 1u) * 4u);
                const int2 tl = table16((int)wl, k_e2m1x2), th = table16((int)wh, k_e2m1x2);
                const unsigned a0 = (unsigned)(t < 2u ? tl.x : tl.y), a1 = (unsigned)(t < 2u ? th.x : th.y);
                const float d_lo = __half2float(__ushort_as_half((unsigned short)((unsigned)S.da[rl * 4u + sb] << 7)));
                const float d_hi = __half2float(__ushort_as_half((unsigned short)((unsigned)S.da[rh * 4u + sb] << 7)));
                const unsigned kb = sb >> 1;
#pragma unroll
                for (unsigned nt = 0; nt < 8; ++nt) {
                    if (nt < ntiles) {
                        const unsigned b0 = *reinterpret_cast<const unsigned*>(S.b + (nt * 8u + g) * G2_ROWB + sb * 16u + 4u * t);
                        int c[4];
                        mma_k16(c, a0, a1, b0);
                        const float x0 = S.db[(nt * 8u + 2u * t) * 2u + kb], x1 = S.db[(nt * 8u + 2u * t + 1u) * 2u + kb];
                        acc[nt][0] = fmaf((float)c[0], d_lo * x0, acc[nt][0]);
                        acc[nt][1] = fmaf((float)c[1], d_lo * x1, acc[nt][1]);
                        acc[nt][2] = fmaf((float)c[2], d_hi * x0, acc[nt][2]);
                        acc[nt][3] = fmaf((float)c[3], d_hi * x1, acc[nt][3]);
                    }
                }
            }
        }
    }
    cp_async_wait<0>();
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * (WT == 2 ? 1.0f : 128.0f);
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        if (nt < ntiles) {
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
}

#define GEMM_MMA2_ENTRY(NAME, WT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,                  \
        const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,       \
        const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,   \
        unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT(); \
        gemm_mma2<WT>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows,      \
                      mat_scale, n_mats);                                                                           \
    }
GEMM_MMA2_ENTRY(astral_gemm_q8_0_mma2, 2)
GEMM_MMA2_ENTRY(astral_gemm_nvfp4_mma2, 3)

// =============================================================================================
// Tensor-core GEMM v3 (prefill): weights dequantised to f16 in registers, f16 activations, f16
// mma m16n8k16 accumulating in f32 straight through K (no per-block rescaling). Same tiles,
// pipeline and work items as v2 (3 stages: the f16 activation tile is twice the int8 one).
//   NVFP4: an E2M1 nibble n as f16 bits ((n & 8) << 12) | ((n & 7) << 9) is its value * 2^-14
//          (normal and subnormal alike), and a canonical UE4M3 byte x as f16 bits x << 7 is its
//          value * 2^-8, so w = (nib * 2^14) * (scale * 2^8) is exact in f16.
//   Q8_0:  int8 b as f16 = (1024 + (b + 128)) - 1152 exactly, times the f16 block scale (one
//          f16 rounding, ~2^-11 relative: far below the int8-activation error it replaces).
__device__ __forceinline__ void mma_f16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#define G3_STAGES 3
#define G3_BROWH 72   // f16 activation smem row: 64 + 8 pad (conflict-free fragment reads)

template <int WT>
struct G3Stage {
    static constexpr unsigned A_BYTES = G2_ROWS * (WT == 2 ? G2_ROWB : G2_AROWB_FP4);
    unsigned char a[A_BYTES];
    unsigned char da[G2_ROWS * 4];
    __half b[MMA_TOK * G3_BROWH];
};

__device__ __forceinline__ unsigned nib2_to_h2(unsigned x) {   // x: nibbles at bits 0..3 and 8..11
    const unsigned y = (x & 0xfu) | ((x & 0xf00u) << 8);
    return ((y & 0x00080008u) << 12) | ((y & 0x00070007u) << 9);
}
__device__ __forceinline__ unsigned i8x2_to_h2(unsigned v) {   // v: two int8 in bits 0..15
    const unsigned x = v ^ 0x8080u;
    const unsigned b = ((x & 0xffu) | ((x & 0xff00u) << 8)) | 0x64006400u;
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&b), __float2half2_rn(1152.0f));
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ unsigned hmul2u(unsigned a, __half2 s) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), s);
    return *reinterpret_cast<const unsigned*>(&r);
}

template <int WT>
__device__ __forceinline__ void gemm_mma3(const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh,
                                          float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,
                                          const unsigned* __restrict__ items, const unsigned* __restrict__ xidx,
                                          const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows, unsigned y_rows,
                                          const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split,
                                          unsigned partial) {
    // blockIdx.z selects K stages [z * kt_per_split, ..): with more than one split the partial
    // sums are atomically added into y, which the caller has zeroed -- or, with `partial`, each
    // split stores into its own zeroed slice y + z * y_rows * N and astral_sum_splits_f32 adds the
    // slices in split order afterwards (bit-reproducible).
    __shared__ __align__(16) G3Stage<WT> sm[G3_STAGES];
    __shared__ unsigned xrow[MMA_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G2_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)MMA_TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    if (tid < MMA_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned ntiles = (count + 7u) / 8u;
    const unsigned kb32 = K >> 5;
    const u8* wbase = qs + e * mat_qs;
    const u8* abase = aux + e * mat_aux;
    const unsigned KT_ALL = K / 64u;
    const unsigned kt0 = blockIdx.z * kt_per_split;
    if (kt0 >= KT_ALL) return;
    const unsigned KT = min(kt_per_split, KT_ALL - kt0);
    const bool split = gridDim.z > 1 && !partial;
    if (partial) y += (u64)blockIdx.z * y_rows * N;

    auto load = [&](unsigned stage, unsigned ktl) {
        G3Stage<WT>& S = sm[stage];
        const unsigned kt = kt0 + ktl;
        const unsigned k0 = kt * 64u;
        if constexpr (WT == 2) {
            for (unsigned c = tid; c < G2_ROWS * 4u; c += blockDim.x) {
                const unsigned r = c >> 2, part = c & 3u;
                cp_async16(S.a + r * G2_ROWB + part * 16u, wbase + (u64)(row0 + r) * K + k0 + part * 16u);
            }
            if (tid < G2_ROWS) cp_async4(S.da + tid * 4u, abase + ((u64)(row0 + tid) * kb32 + (k0 >> 5)) * 2u);
        } else {
            for (unsigned c = tid; c < G2_ROWS * 2u; c += blockDim.x) {
                const unsigned r = c >> 1, part = c & 1u;
                cp_async16(S.a + r * G2_AROWB_FP4 + part * 16u, wbase + (u64)(row0 + r) * (K >> 1) + (k0 >> 1) + part * 16u);
            }
            if (tid < G2_ROWS) cp_async4(S.da + tid * 4u, abase + (u64)(row0 + tid) * (K >> 4) + (k0 >> 4));
        }
        // Only the tiles that are multiplied (count rounded up to 8 rows).
        for (unsigned c = tid; c < ntiles * 64u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * G3_BROWH + part * 8u, xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };

    float acc[8][4];
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
    for (unsigned s = 0; s < G3_STAGES - 1; ++s) {
        if (s < KT) load(s, s);
        cp_async_commit();
    }
    const unsigned rl = warp * 16u + g, rh = rl + 8u;
    const __half2 k14 = __float2half2_rn(16384.0f), k8 = __float2half2_rn(256.0f);
    for (unsigned kt = 0; kt < KT; ++kt) {
        cp_async_wait<G3_STAGES - 2>();
        __syncthreads();
        if (kt + G3_STAGES - 1 < KT) load((kt + G3_STAGES - 1) % G3_STAGES, kt + G3_STAGES - 1);
        cp_async_commit();
        const G3Stage<WT>& S = sm[kt % G3_STAGES];
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            unsigned a[4];
            if constexpr (WT == 2) {
                const unsigned kb = ks >> 1;
                const __half2 dl = __half2half2(reinterpret_cast<const __half*>(S.da)[rl * 2u + kb]);
                const __half2 dh = __half2half2(reinterpret_cast<const __half*>(S.da)[rh * 2u + kb]);
                const unsigned char* al = S.a + rl * G2_ROWB + ks * 16u + 2u * t;
                const unsigned char* ah = S.a + rh * G2_ROWB + ks * 16u + 2u * t;
                a[0] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al)), dl);
                a[1] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah)), dh);
                a[2] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(al + 8)), dl);
                a[3] = hmul2u(i8x2_to_h2(*reinterpret_cast<const unsigned short*>(ah + 8)), dh);
            } else {
                // Sub-block ks: bytes 2t, 2t+1 give columns 2t, 2t+1 (low nibbles) and 2t+8, 2t+9 (high).
                const unsigned wl = *reinterpret_cast<const unsigned*>(S.a + rl * G2_AROWB_FP4 + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
                const unsigned wh = *reinterpret_cast<const unsigned*>(S.a + rh * G2_AROWB_FP4 + ks * 8u + (t >> 1) * 4u) >> ((t & 1u) * 16u);
                const unsigned short sl = (unsigned short)((unsigned)S.da[rl * 4u + ks] << 7), sh = (unsigned short)((unsigned)S.da[rh * 4u + ks] << 7);
                const __half2 dl = __hmul2(__half2half2(__ushort_as_half(sl)), k8), dh = __hmul2(__half2half2(__ushort_as_half(sh)), k8);
                a[0] = hmul2u(hmul2u(nib2_to_h2(wl & 0x0f0fu), k14), dl);
                a[1] = hmul2u(hmul2u(nib2_to_h2(wh & 0x0f0fu), k14), dh);
                a[2] = hmul2u(hmul2u(nib2_to_h2((wl >> 4) & 0x0f0fu), k14), dl);
                a[3] = hmul2u(hmul2u(nib2_to_h2((wh >> 4) & 0x0f0fu), k14), dh);
            }
#pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                if (nt < ntiles) {
                    const __half* br = S.b + (nt * 8u + g) * G3_BROWH + ks * 16u + 2u * t;
                    mma_f16(acc[nt], a, *reinterpret_cast<const unsigned*>(br), *reinterpret_cast<const unsigned*>(br + 8));
                }
            }
        }
    }
    cp_async_wait<0>();
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        if (nt < ntiles) {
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
}

extern "C" __global__ void astral_zero_f32(float* __restrict__ y, u64 n) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) y[i] = 0.0f;
}

// y[i] = ws[0][i] + ws[1][i] + ... + ws[splits - 1][i], always in that order (slices n apart): the
// second half of a deterministic split-K GEMM.
extern "C" __global__ void astral_sum_splits_f32(const float* __restrict__ ws, float* __restrict__ y, u64 n, unsigned splits) { PDL_WAIT();
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x) {
        float s = 0.0f;
        for (unsigned z = 0; z < splits; ++z) s += ws[(u64)z * n + i];
        y[i] = s;
    }
}

#define GEMM_MMA3_ENTRY(NAME, WT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const __half* __restrict__ xh,                       \
        float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux, const unsigned* __restrict__ items, \
        const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len, unsigned x_rows,     \
        unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, unsigned kt_per_split, unsigned partial) { PDL_WAIT(); \
        gemm_mma3<WT>(qs, aux, xh, y, N, K, mat_qs, mat_aux, items, xidx, yidx, idx_len, x_rows, y_rows, mat_scale, \
                      n_mats, kt_per_split, partial);                                                                        \
    }
GEMM_MMA3_ENTRY(astral_gemm_q8_0_mma3, 2)
GEMM_MMA3_ENTRY(astral_gemm_nvfp4_mma3, 3)

// Q4-17Q H2b step 2: the routed IQ experts of a prefill on tensor cores (P1 work items, f16 activations as
// gemm_mma3). Each 64-wide K stage is decoded into shared memory as f16 code values (the signed grid integers, IQ1_M's
// shifted by 1/8: all exact in f16) with one f32 scale per (row, 16-element unit). A k16 mma covers exactly one unit,
// so every unit's partial sum starts from zero and is added to the f32 accumulator times its scale:
// y = sum_u scale_u * (sum_{j in u} code_j * f16(x_j)), the GEMV's arithmetic with f16 activations and the tensor
// cores' summation order inside a unit. Lossy against astral_gemv_iq* (C1), like P1 against P0.
template <int F>
__device__ __forceinline__ void gemm_iq_mma(const u8* __restrict__ qs, const __half* __restrict__ xh, float* __restrict__ y,
                                            unsigned N, unsigned K, u64 mat_qs, const unsigned* __restrict__ items,
                                            const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx, unsigned idx_len,
                                            unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats,
                                            unsigned kt_per_split, unsigned partial) {
    __shared__ __align__(16) __half sa[G2_ROWS * G3_BROWH];
    __shared__ float ssc[G2_ROWS * 4];
    __shared__ __align__(16) __half sb[MMA_TOK * G3_BROWH];
    __shared__ unsigned xrow[MMA_TOK];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const unsigned row0 = blockIdx.x * G2_ROWS;
    const unsigned* it = items + 3u * blockIdx.y;
    const unsigned e = min(it[0], n_mats - 1u);
    const unsigned start = min(it[1], idx_len);
    const unsigned count = min(min(it[2], (unsigned)MMA_TOK), idx_len - start);
    if (count == 0 || row0 >= N) return;
    if (tid < MMA_TOK) xrow[tid] = min(xidx[start + min(tid, count - 1u)], x_rows - 1u);
    __syncthreads();
    const unsigned ntiles = (count + 7u) / 8u;
    const unsigned bpr = K >> 8;
    const u8* wbase = qs + e * mat_qs;
    const unsigned KT_ALL = K / 64u;
    const unsigned kt0 = blockIdx.z * kt_per_split;
    if (kt0 >= KT_ALL) return;
    const unsigned KT = min(kt_per_split, KT_ALL - kt0);
    const bool split = gridDim.z > 1 && !partial;
    if (partial) y += (u64)blockIdx.z * y_rows * N;
    float acc[8][4];
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    const unsigned rl = warp * 16u + g, rh = rl + 8u;
    for (unsigned ktl = 0; ktl < KT; ++ktl) {
        const unsigned k0 = (kt0 + ktl) * 64u;
        for (unsigned c = tid; c < ntiles * 64u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(sb + j * G3_BROWH + part * 8u, xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
        cp_async_commit();
        for (unsigned c = tid; c < G2_ROWS * 4u; c += blockDim.x) {
            const unsigned r = c >> 2, uu = c & 3u, u = (k0 >> 4) + uu;
            float w[16];
            const u8* rowp = wbase + (u64)(row0 + r) * bpr * IqBlock<F>::B;
            ssc[r * 4u + uu] = iq_unit<F>(rowp + (u >> 4) * IqBlock<F>::B, (u >> 1) & 7u, u & 1u, w);
            __half2* dst = reinterpret_cast<__half2*>(sa + r * G3_BROWH + uu * 16u);
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) dst[j] = __floats2half2_rn(w[2u * j], w[2u * j + 1u]);
        }
        cp_async_wait<0>();
        __syncthreads();
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            unsigned a[4];
            a[0] = *reinterpret_cast<const unsigned*>(sa + rl * G3_BROWH + ks * 16u + 2u * t);
            a[1] = *reinterpret_cast<const unsigned*>(sa + rh * G3_BROWH + ks * 16u + 2u * t);
            a[2] = *reinterpret_cast<const unsigned*>(sa + rl * G3_BROWH + ks * 16u + 2u * t + 8u);
            a[3] = *reinterpret_cast<const unsigned*>(sa + rh * G3_BROWH + ks * 16u + 2u * t + 8u);
            const float sl = ssc[rl * 4u + ks], sh = ssc[rh * 4u + ks];
#pragma unroll
            for (unsigned nt = 0; nt < 8; ++nt) {
                if (nt < ntiles) {
                    const __half* br = sb + (nt * 8u + g) * G3_BROWH + ks * 16u + 2u * t;
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_f16(d, a, *reinterpret_cast<const unsigned*>(br), *reinterpret_cast<const unsigned*>(br + 8));
                    acc[nt][0] = fmaf(sl, d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(sl, d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(sh, d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(sh, d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
    const unsigned r_lo = row0 + rl, r_hi = row0 + rh;
#pragma unroll
    for (unsigned nt = 0; nt < 8; ++nt) {
        if (nt < ntiles) {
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
}
