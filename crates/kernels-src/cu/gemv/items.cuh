// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

// =============================================================================================
// Several Q8_0 GEMVs with the same K in one launch (int8 activations): an attention layer's
// Q, gate, R, K and V projections. Each launch costs a few microseconds of ramp-up and tail;
// one launch over ~20 MB of weights instead of five keeps the memory system busy throughout.
// Blocks [start_i, start_{i+1}) compute matrix i, 8 rows per block.
#define MULTI_MAX 8
struct MultiQ8 {
    const u8* qs[MULTI_MAX];
    const u8* aux[MULTI_MAX];
    const signed char* xq[MULTI_MAX];
    const float* xd[MULTI_MAX];
    float* y[MULTI_MAX];
    unsigned n[MULTI_MAX];
    unsigned start[MULTI_MAX + 1];
    unsigned count;
};

extern "C" __global__ void __launch_bounds__(256) astral_gemv_q8_0_multi(MultiQ8 m, unsigned K) { PDL_WAIT();
    constexpr unsigned R = QShape<2>::R, G = QShape<2>::G;
    const unsigned bx = blockIdx.x;
    unsigned i = 0;
    while (i + 1 < m.count && bx >= m.start[i + 1]) ++i;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = ((bx - m.start[i]) * (blockDim.x >> 5) + warp) * R + lane / G;
    if (n >= m.n[i]) return;
    const unsigned sub = lane % G, mask = (G == 32u ? 0xffffffffu : ((1u << G) - 1u) << (lane & ~(G - 1u)));
    const float acc = q_dot<2, G, QShape<2>::U>(m.qs[i] + (u64)n * K, m.aux[i] + (u64)n * (K >> 5) * 2u,
                                           reinterpret_cast<const uint4*>(m.xq[i]), m.xd[i], K, sub, mask);
    if (sub == 0) m.y[i][n] = acc;
}

// The same for T tokens at once (speculative verification, draft blocks): every weight row is
// read once and multiplied with the T int8 activation rows of its matrix (row t at
// xq + t * K); matrix i writes y[i] + t * n[i] + row. T is a template parameter so the T
// accumulators stay in registers.
template <unsigned T>
__device__ __forceinline__ void q8_multi_t(const MultiQ8& m, unsigned K) {
    constexpr unsigned G = 32u, U = QShape<2>::U;
    const unsigned bx = blockIdx.x;
    unsigned i = 0;
    while (i + 1 < m.count && bx >= m.start[i + 1]) ++i;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x;
    const unsigned n = (bx - m.start[i]) * (blockDim.x >> 5) + warp;
    if (n >= m.n[i]) return;
    const unsigned sub = lane & 31u, units = K >> 4;
    const uint4* w = reinterpret_cast<const uint4*>(m.qs[i] + (u64)n * K);
    const u16* wd = reinterpret_cast<const u16*>(m.aux[i] + (u64)n * (K >> 5) * 2u);
    const uint4* xv = reinterpret_cast<const uint4*>(m.xq[i]);
    const float* xd = m.xd[i];
    float acc[T];
#pragma unroll
    for (unsigned t = 0; t < T; ++t) acc[t] = 0.0f;
    for (unsigned base = 0; base < units; base += G * U) {
        uint4 wv[U];
#pragma unroll
        for (unsigned j = 0; j < U; ++j) {
            const unsigned u = base + sub + G * j;
            if (u < units) wv[j] = __ldg(w + u);
        }
#pragma unroll
        for (unsigned j = 0; j < U; ++j) {
            const unsigned u = base + sub + G * j;
            if (u < units) {
                const float dw = __half2float(__ushort_as_half(__ldg(wd + (u >> 1))));
#pragma unroll
                for (unsigned t = 0; t < T; ++t) {
                    const uint4 a = __ldg(xv + (u64)t * units + u);
                    int sum = __dp4a((int)wv[j].x, (int)a.x, 0);
                    sum = __dp4a((int)wv[j].y, (int)a.y, sum);
                    sum = __dp4a((int)wv[j].z, (int)a.z, sum);
                    sum = __dp4a((int)wv[j].w, (int)a.w, sum);
                    acc[t] = fmaf((float)sum, dw * __ldg(xd + (u64)t * (K >> 5) + (u >> 1)), acc[t]);
                }
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < T; ++t) {
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (sub == t) m.y[i][(u64)t * m.n[i] + n] = a;   // lane t stores token t
    }
}

// Tensor-core version for 1..8 tokens: int8 mma.sync m16n8k32 with the weights as A (16 rows x
// 32) and the T activation rows as B (32 x 8; columns >= T are zero). One Q8_0 scale block is
// exactly one k-step, so each step's int32 result is scaled by (weight scale x activation scale)
// into f32 accumulators. A block is 4 warps on the same 16 rows, each taking a quarter of K;
// the partial sums are added in shared memory. Same MultiQ8 as above (blocks per matrix =
// ceil(n / 16)); y_i[t * n_i + row].
__device__ __forceinline__ void mma_s8_16832(int (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}

extern "C" __global__ void __launch_bounds__(128) astral_gemv_q8_0_multi_mma(MultiQ8 m, unsigned K, unsigned T) { PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned bx = blockIdx.x;
    unsigned i = 0;
    while (i + 1 < m.count && bx >= m.start[i + 1]) ++i;
    const unsigned N = m.n[i], row0 = (bx - m.start[i]) * 16u;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, tg = lane & 3u;
    const unsigned KB = K >> 5;
    const unsigned r0 = min(row0 + g, N - 1u), r1 = min(row0 + g + 8u, N - 1u);
    const unsigned char* w0 = m.qs[i] + (u64)r0 * K + tg * 4u;
    const unsigned char* w1 = m.qs[i] + (u64)r1 * K + tg * 4u;
    const u16* s0 = reinterpret_cast<const u16*>(m.aux[i]) + (u64)r0 * KB;
    const u16* s1 = reinterpret_cast<const u16*>(m.aux[i]) + (u64)r1 * KB;
    const bool tok_ok = g < T;
    const signed char* xb = m.xq[i] + (u64)min(g, T - 1u) * K + tg * 4u;
    const unsigned t0 = tg * 2u, t1 = tg * 2u + 1u;
    const float* xd0 = m.xd[i] + (u64)min(t0, T - 1u) * KB;
    const float* xd1 = m.xd[i] + (u64)min(t1, T - 1u) * KB;
    const bool ok0 = t0 < T, ok1 = t1 < T;
    const unsigned kb0 = warp * KB / 4u, kb1 = (warp + 1u) * KB / 4u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr unsigned U = 4;
    for (unsigned kb = kb0; kb < kb1; kb += U) {
        unsigned a[U][4], b[U][2];
        float ws0[U], ws1[U], xs0[U], xs1[U];
#pragma unroll
        for (unsigned u = 0; u < U; ++u) {
            const unsigned k = min(kb + u, kb1 - 1u);
            const unsigned off = k * 32u;
            a[u][0] = __ldg(reinterpret_cast<const unsigned*>(w0 + off));
            a[u][1] = __ldg(reinterpret_cast<const unsigned*>(w1 + off));
            a[u][2] = __ldg(reinterpret_cast<const unsigned*>(w0 + off + 16u));
            a[u][3] = __ldg(reinterpret_cast<const unsigned*>(w1 + off + 16u));
            b[u][0] = tok_ok ? __ldg(reinterpret_cast<const unsigned*>(xb + off)) : 0u;
            b[u][1] = tok_ok ? __ldg(reinterpret_cast<const unsigned*>(xb + off + 16u)) : 0u;
            ws0[u] = __half2float(__ushort_as_half(__ldg(s0 + k)));
            ws1[u] = __half2float(__ushort_as_half(__ldg(s1 + k)));
            xs0[u] = ok0 ? __ldg(xd0 + k) : 0.0f;
            xs1[u] = ok1 ? __ldg(xd1 + k) : 0.0f;
        }
#pragma unroll
        for (unsigned u = 0; u < U; ++u) {
            if (kb + u < kb1) {
                int c[4];
                mma_s8_16832(c, a[u], b[u][0], b[u][1]);
                acc[0] = fmaf((float)c[0], ws0[u] * xs0[u], acc[0]);
                acc[1] = fmaf((float)c[1], ws0[u] * xs1[u], acc[1]);
                acc[2] = fmaf((float)c[2], ws1[u] * xs0[u], acc[2]);
                acc[3] = fmaf((float)c[3], ws1[u] * xs1[u], acc[3]);
            }
        }
    }
    __shared__ float red[4][32][4];
#pragma unroll
    for (int e = 0; e < 4; ++e) red[warp][lane][e] = acc[e];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] = red[0][lane][e] + red[1][lane][e] + red[2][lane][e] + red[3][lane][e];
        const unsigned ra = row0 + g, rb = row0 + g + 8u;
        float* y = m.y[i];
        if (ra < N && ok0) y[(u64)t0 * N + ra] = acc[0];
        if (ra < N && ok1) y[(u64)t1 * N + ra] = acc[1];
        if (rb < N && ok0) y[(u64)t0 * N + rb] = acc[2];
        if (rb < N && ok1) y[(u64)t1 * N + rb] = acc[3];
    }
#endif
}

#define Q8_MULTI_T_ENTRY(T) \
    extern "C" __global__ void __launch_bounds__(256) astral_gemv_q8_0_multi_t##T(MultiQ8 m, unsigned K) { PDL_WAIT(); q8_multi_t<T>(m, K); }
Q8_MULTI_T_ENTRY(1)
Q8_MULTI_T_ENTRY(2)
Q8_MULTI_T_ENTRY(3)
Q8_MULTI_T_ENTRY(4)
Q8_MULTI_T_ENTRY(5)
Q8_MULTI_T_ENTRY(6)
Q8_MULTI_T_ENTRY(7)
Q8_MULTI_T_ENTRY(8)

// =============================================================================================
// Grouped int8-activation GEMM for prefill: work item i = (matrix e, up to NB activation rows
// xi[], output rows yi[]); every weight row is loaded once and multiplied with all of the
// item's activations. Dense layers use items of consecutive tokens; MoE layers group the
// (token, expert) pairs by expert. Indices are clamped to x_rows / y_rows on the device.
// grid = (row tiles, n_items), 256 threads. Mirrored by Gemv::launch_items in ops.rs.
#define NB 8
struct QItem {
    unsigned e, n, xi[NB], yi[NB];
};

__device__ __forceinline__ uint4 ld_stream16(const void* p);   // below: L1::no_allocate

template <int WT, unsigned NBT = NB>
__device__ __forceinline__ void gemm_items(const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
                                           const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                           u64 mat_aux, const QItem* __restrict__ items, unsigned x_rows, unsigned y_rows,
                                           const float* __restrict__ mat_scale, unsigned n_mats) {
    constexpr unsigned R = QShape<WT>::R, G = QShape<WT>::G, U = 4;
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned n = (blockIdx.x * (blockDim.x >> 5) + warp) * R + lane / G;
    if (n >= N) return;
    const unsigned sub = lane % G, mask = (G == 32u ? 0xffffffffu : ((1u << G) - 1u) << (lane & ~(G - 1u)));
    const QItem& it = items[blockIdx.y];
    const unsigned e = min(it.e, n_mats - 1u), cnt = min(it.n, NBT);
    if (cnt == 0) return;   // unused work item (device-built lists end with empty ones)
    unsigned xr[NBT];
#pragma unroll
    for (unsigned b = 0; b < NBT; ++b) xr[b] = min(it.xi[b], x_rows - 1u);
    float acc[NBT];
#pragma unroll
    for (unsigned b = 0; b < NBT; ++b) acc[b] = 0.0f;
    if constexpr (WT == 2) {    // Q8_0: unit = 16 weights
        const unsigned units = K >> 4;
        const uint4* w = reinterpret_cast<const uint4*>(qs + e * mat_qs + (u64)n * K);
        const u16* wd = reinterpret_cast<const u16*>(aux + e * mat_aux) + (u64)n * (K >> 5);
        for (unsigned base = 0; base < units; base += G * U) {
            uint4 wv[U];
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + sub + G * i;
                if (u < units) wv[i] = __ldg(w + u);
            }
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + sub + G * i;
                if (u < units) {
                    const float dw = __half2float(__ushort_as_half(__ldg(wd + (u >> 1))));
#pragma unroll
                    for (unsigned b = 0; b < NBT; ++b) {
                        if (b < cnt) {
                            const uint4 a = __ldg(reinterpret_cast<const uint4*>(xq + (u64)xr[b] * K) + u);
                            int sum = __dp4a((int)wv[i].x, (int)a.x, 0);
                            sum = __dp4a((int)wv[i].y, (int)a.y, sum);
                            sum = __dp4a((int)wv[i].z, (int)a.z, sum);
                            sum = __dp4a((int)wv[i].w, (int)a.w, sum);
                            acc[b] = fmaf((float)sum, dw * __ldg(xd + (u64)xr[b] * (K >> 5) + (u >> 1)), acc[b]);
                        }
                    }
                }
            }
        }
    } else {                    // NVFP4: unit = 32 weights
        const unsigned units = K >> 5;
        const uint4* w = reinterpret_cast<const uint4*>(qs + e * mat_qs + (u64)n * (K >> 1));
        const u16* wd = reinterpret_cast<const u16*>(aux + e * mat_aux + (u64)n * (K >> 4));
        for (unsigned base = 0; base < units; base += G * U) {
            uint4 wv[U];
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + sub + G * i;
                if (u < units) wv[i] = ld_stream16(w + u);
            }
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + sub + G * i;
                if (u < units) {
                    const int2 a0 = table16((int)wv[i].x, k_e2m1x2), a1 = table16((int)wv[i].y, k_e2m1x2);
                    const int2 b0 = table16((int)wv[i].z, k_e2m1x2), b1 = table16((int)wv[i].w, k_e2m1x2);
                    const unsigned sc = __ldg(wd + u);
                    const float2 d2 = __half22float2(__halves2half2(__ushort_as_half((unsigned short)((sc & 0xffu) << 7)),
                                                                    __ushort_as_half((unsigned short)((sc >> 8) << 7))));
#pragma unroll
                    for (unsigned b = 0; b < NBT; ++b) {
                        if (b < cnt) {
                            const uint4* xv = reinterpret_cast<const uint4*>(xq + (u64)xr[b] * K);
                            const uint4 x0 = __ldg(xv + 2u * u), x1 = __ldg(xv + 2u * u + 1u);
                            int s0 = __dp4a(a0.x, (int)x0.x, 0);
                            s0 = __dp4a(a1.x, (int)x0.y, s0);
                            s0 = __dp4a(a0.y, (int)x0.z, s0);
                            s0 = __dp4a(a1.y, (int)x0.w, s0);
                            int s1 = __dp4a(b0.x, (int)x1.x, 0);
                            s1 = __dp4a(b1.x, (int)x1.y, s1);
                            s1 = __dp4a(b0.y, (int)x1.z, s1);
                            s1 = __dp4a(b1.y, (int)x1.w, s1);
                            acc[b] = fmaf(fmaf((float)s0, d2.x, (float)s1 * d2.y), __ldg(xd + (u64)xr[b] * (K >> 5) + u), acc[b]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (unsigned b = 0; b < NBT; ++b) acc[b] *= 128.0f;
    }
    const float ms = mat_scale ? mat_scale[e] : 1.0f;
#pragma unroll
    for (unsigned b = 0; b < NBT; ++b) {
        float a = acc[b];
#pragma unroll
        for (unsigned o = G / 2; o > 0; o >>= 1) a += __shfl_xor_sync(mask, a, o);
        if (sub == 0 && b < cnt) y[(u64)min(it.yi[b], y_rows - 1u) * N + n] = a * ms;
    }
}

#define GEMM_ITEMS_ENTRY(NAME, WT)                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,                  \
        const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,       \
        const QItem* __restrict__ items, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale,     \
        unsigned n_mats) { PDL_WAIT();                                                                                          \
        gemm_items<WT>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, items, x_rows, y_rows, mat_scale, n_mats);        \
    }
GEMM_ITEMS_ENTRY(astral_gemm_q8_0_items, 2)
GEMM_ITEMS_ENTRY(astral_gemm_nvfp4_items, 3)

// K25: the decode form of astral_gemm_nvfp4_items. With one token every work item holds one row,
// so one accumulator does: the per-row arithmetic (8 lanes a row, lane sub takes units sub + 8 j
// in order, the same shuffle reduction) is that of gemm_items<3>, bit for bit. Fewer registers
// and 6 warps a block let a 2304-row matrix run as 96 x 8 = 768 blocks, one wave of 6 per SM on
// a 128-SM GPU (the 8-row form needs 80 registers: 3 blocks of 8 warps per SM, 1.5 waves).
// Mirrored by Gemv::launch_items1 in ops.rs.
extern "C" __global__ void __launch_bounds__(192, 6) astral_gemm_nvfp4_items1(
    const u8* __restrict__ qs, const u8* __restrict__ aux, const signed char* __restrict__ xq,
    const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_aux,
    const QItem* __restrict__ items, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale,
    unsigned n_mats) { PDL_WAIT();
    gemm_items<3, 1>(qs, aux, xq, xd, y, N, K, mat_qs, mat_aux, items, x_rows, y_rows, mat_scale, n_mats);
}
