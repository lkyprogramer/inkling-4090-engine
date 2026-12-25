// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

// =============================================================================================
// Q4-14d (P1 prefill, opt-in, ASTRAL_P1_PREFILL): routed-expert work items for launch_mma (GEMM v3, f16 activations)
// from astral_moe_sort_slots' output. Expert e's sorted slots become items [e, start, count] of up to MMA_TOK slots in
// expert order; the list is padded with empty items up to max_items (launch_mma's grid; empty items return at once).
// idx receives the sorted slots, clamped to the launch, as launch_mma's xidx and yidx. One block.
extern "C" __global__ void __launch_bounds__(1024) astral_moe_mma_items(const int* __restrict__ order, const int* __restrict__ start,
                                                                     unsigned slots, unsigned n_mats, unsigned max_items,
                                                                     unsigned* __restrict__ items, unsigned* __restrict__ idx, unsigned tok) { PDL_WAIT();
    __shared__ unsigned first[1025];
    if (threadIdx.x == 0) {
        unsigned a = 0u;
        for (unsigned e = 0; e < n_mats; ++e) {
            first[e] = a;
            const unsigned b = min((unsigned)start[e], slots), c = max(min((unsigned)start[e + 1], slots), b);
            a += (c - b + tok - 1u) / tok;
        }
        first[n_mats] = min(a, max_items);
    }
    __syncthreads();
    for (unsigned e = threadIdx.x; e < n_mats; e += blockDim.x) {
        const unsigned b = min((unsigned)start[e], slots), c = max(min((unsigned)start[e + 1], slots), b);
        for (unsigned j = first[e], s = b; s < c && j < max_items; ++j, s += tok) {
            items[3u * j] = e;
            items[3u * j + 1u] = s;
            items[3u * j + 2u] = min(tok, c - s);
        }
    }
    for (unsigned j = first[n_mats] + threadIdx.x; j < max_items; j += blockDim.x) {
        items[3u * j] = 0u;
        items[3u * j + 1u] = 0u;
        items[3u * j + 2u] = 0u;
    }
    for (unsigned s = threadIdx.x; s < slots; s += blockDim.x) idx[s] = min((unsigned)order[s], slots - 1u);
}

// Q4-14d (P1 prefill, opt-in): a BF16 matrix times T rows of f32 activations on tensor cores, mma m16n8k8 TF32
// accumulating in f32: y[t * N + n] = sum_k x[t * x_stride + k] W[n, k] (times mat_scale[0] when given) for t < T.
// A BF16 weight is exact in TF32 (its bits << 16); an activation is rounded to TF32 (cvt.rna, 10-bit mantissa). Every
// output sums K in stages of 32, each as four k8 mma steps in order, whatever T, the tile shape or the tile it falls in,
// so a row's outputs do not depend on the launch it shares or on which entry ran; they differ from the GEMV's (P0).
// A block is 4 warps (2 x 2) of MI m16 tiles by NJ n8 tiles each, so BM = 32 MI rows of x by BN = 16 NJ rows of W; K is
// double-buffered with cp.async, rows past T or N zero-filled. Entries: astral_gemm_bf16_tf32 (64 x 64) and
// astral_gemm_bf16_tf32_s (32 x 32, for launches whose 64 x 64 grid would not fill the GPU). Needs K % 32 == 0,
// x_stride % 4 == 0 and 16-byte aligned x (Gemv::launch_tf32 checks). grid = (ceil(N / BN), ceil(T / BM)).
#define TF_BK 32
#define TF_XP 36   // f32 activation smem row: 32 + 4 pad (conflict-free fragment reads)
#define TF_WP 40   // bf16 weight smem row: 32 + 8 pad
__device__ __forceinline__ void tf_cp16(void* smem, const void* g, bool ok) {
    const unsigned sp = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sp), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ unsigned tf32_rna(float v) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(v));
    return r;
}
__device__ __forceinline__ void mma_tf32(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <unsigned MI, unsigned NJ>
__device__ __forceinline__ void gemm_bf16_tf32(const u8* __restrict__ qs, const float* __restrict__ x, float* __restrict__ y, unsigned N,
                                               unsigned K, unsigned x_stride, unsigned T, const float* __restrict__ mat_scale) {
    constexpr unsigned BM = 32u * MI, BN = 16u * NJ;
    __shared__ __align__(16) float xs[2][BM][TF_XP];
    __shared__ __align__(16) u16 ws[2][BN][TF_WP];
    const u16* w = reinterpret_cast<const u16*>(qs);
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const unsigned wm = (warp >> 1) * 16u * MI, wn = (warp & 1u) * 8u * NJ;
    auto stage = [&](unsigned buf, unsigned k0) {
        for (unsigned c = tid; c < BM * 8u; c += blockDim.x) {   // BM rows x 8 chunks of 4 floats
            const unsigned r = c >> 3, col = (c & 7u) * 4u;
            const bool ok = m0 + r < T;
            tf_cp16(&xs[buf][r][col], x + (u64)(ok ? m0 + r : 0u) * x_stride + k0 + col, ok);
        }
        for (unsigned c = tid; c < BN * 4u; c += blockDim.x) {   // BN rows x 4 chunks of 8 bf16
            const unsigned r = c >> 2, col = (c & 3u) * 8u;
            const bool ok = n0 + r < N;
            tf_cp16(&ws[buf][r][col], w + (u64)(ok ? n0 + r : 0u) * K + k0 + col, ok);
        }
        cp_async_commit();
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (unsigned i = 0; i < MI; ++i)
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    const unsigned nk = K / TF_BK;
    stage(0u, 0u);
    for (unsigned kt = 0; kt < nk; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < nk) {
            stage(buf ^ 1u, (kt + 1u) * TF_BK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (unsigned kk = 0; kk < TF_BK; kk += 8u) {
            unsigned a[MI][4], b[NJ][2];
#pragma unroll
            for (unsigned i = 0; i < MI; ++i) {
                const unsigned r = wm + i * 16u + g;
                a[i][0] = tf32_rna(xs[buf][r][kk + t4]);
                a[i][1] = tf32_rna(xs[buf][r + 8u][kk + t4]);
                a[i][2] = tf32_rna(xs[buf][r][kk + t4 + 4u]);
                a[i][3] = tf32_rna(xs[buf][r + 8u][kk + t4 + 4u]);
            }
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) {
                const unsigned c = wn + j * 8u + g;
                b[j][0] = (unsigned)ws[buf][c][kk + t4] << 16;
                b[j][1] = (unsigned)ws[buf][c][kk + t4 + 4u] << 16;
            }
#pragma unroll
            for (unsigned i = 0; i < MI; ++i)
#pragma unroll
                for (unsigned j = 0; j < NJ; ++j) mma_tf32(acc[i][j], a[i], b[j][0], b[j][1]);
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < MI; ++i) {
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                const float v0 = acc[i][j][2u * h], v1 = acc[i][j][2u * h + 1u];
                if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
                if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
            }
        }
    }
}
#define GEMM_TF32_ENTRY(NAME, MI, NJ)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(const u8* __restrict__ qs, const float* __restrict__ x,     \
                                                           float* __restrict__ y, unsigned N, unsigned K,              \
                                                           unsigned x_stride, unsigned T, const float* __restrict__ mat_scale) { \
        PDL_WAIT();                                                                                                    \
        gemm_bf16_tf32<MI, NJ>(qs, x, y, N, K, x_stride, T, mat_scale);                                                \
    }
GEMM_TF32_ENTRY(astral_gemm_bf16_tf32, 2, 4)
GEMM_TF32_ENTRY(astral_gemm_bf16_tf32_s, 1, 2)

// Q4-17a (dense Q8_0, opt-in ASTRAL_Q4_DENSE=q8): gemm_bf16_tf32 for a Q8_0 matrix (value plane: K int8 per row; scale
// plane: K / 32 f16 per row, astral_quant::repack_q8_0). TF_BK is the Q8_0 block, so a stage of 32 k is one block per
// weight row: its four k8 mma steps run on the int8 values (exact in TF32) into a zeroed partial, which is then
// multiplied by the row's block scale and added to the f32 sum (one fmaf per output and block, in k order). Activations
// are rounded to TF32 as in gemm_bf16_tf32, so a row's outputs do not depend on T, the tile or the entry; they differ
// from the Q8_0 GEMV's (P0) by the activations' TF32 rounding and the order of the sums. Grid and limits as there.
#define TF_QP 48   // int8 weight smem row: 32 + 16 pad (16-byte aligned rows; a quad's bytes share one word)
template <unsigned MI, unsigned NJ>
__device__ __forceinline__ void gemm_q8_tf32(const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x,
                                             float* __restrict__ y, unsigned N, unsigned K, unsigned x_stride, unsigned T,
                                             const float* __restrict__ mat_scale) {
    constexpr unsigned BM = 32u * MI, BN = 16u * NJ;
    __shared__ __align__(16) float xs[2][BM][TF_XP];
    __shared__ __align__(16) signed char wq[2][BN][TF_QP];
    __shared__ float wd[2][BN];
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K / TF_BK;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const unsigned wm = (warp >> 1) * 16u * MI, wn = (warp & 1u) * 8u * NJ;
    auto stage = [&](unsigned buf, unsigned k0) {
        for (unsigned c = tid; c < BM * 8u; c += blockDim.x) {   // BM rows x 8 chunks of 4 floats
            const unsigned r = c >> 3, col = (c & 7u) * 4u;
            const bool ok = m0 + r < T;
            tf_cp16(&xs[buf][r][col], x + (u64)(ok ? m0 + r : 0u) * x_stride + k0 + col, ok);
        }
        for (unsigned c = tid; c < BN * 2u; c += blockDim.x) {   // BN rows x 2 chunks of 16 int8
            const unsigned r = c >> 1, col = (c & 1u) * 16u;
            const bool ok = n0 + r < N;
            tf_cp16(&wq[buf][r][col], qs + (u64)(ok ? n0 + r : 0u) * K + k0 + col, ok);
        }
        // The previous reader of wd[buf] finished before the loop's trailing __syncthreads.
        for (unsigned r = tid; r < BN; r += blockDim.x)
            wd[buf][r] = n0 + r < N ? __half2float(__ushort_as_half(__ldg(sc + (u64)(n0 + r) * kb + k0 / TF_BK))) : 0.0f;
        cp_async_commit();
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (unsigned i = 0; i < MI; ++i)
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    stage(0u, 0u);
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < kb) {
            stage(buf ^ 1u, (kt + 1u) * TF_BK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        float part[MI][NJ][4];
#pragma unroll
        for (unsigned i = 0; i < MI; ++i)
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) part[i][j][0] = part[i][j][1] = part[i][j][2] = part[i][j][3] = 0.0f;
#pragma unroll
        for (unsigned kk = 0; kk < TF_BK; kk += 8u) {
            unsigned a[MI][4], b[NJ][2];
#pragma unroll
            for (unsigned i = 0; i < MI; ++i) {
                const unsigned r = wm + i * 16u + g;
                a[i][0] = tf32_rna(xs[buf][r][kk + t4]);
                a[i][1] = tf32_rna(xs[buf][r + 8u][kk + t4]);
                a[i][2] = tf32_rna(xs[buf][r][kk + t4 + 4u]);
                a[i][3] = tf32_rna(xs[buf][r + 8u][kk + t4 + 4u]);
            }
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) {
                const unsigned c = wn + j * 8u + g;
                b[j][0] = __float_as_uint((float)wq[buf][c][kk + t4]);
                b[j][1] = __float_as_uint((float)wq[buf][c][kk + t4 + 4u]);
            }
#pragma unroll
            for (unsigned i = 0; i < MI; ++i)
#pragma unroll
                for (unsigned j = 0; j < NJ; ++j) mma_tf32(part[i][j], a[i], b[j][0], b[j][1]);
        }
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) {
            const unsigned c = wn + j * 8u + 2u * t4;   // C fragment: elements 0 / 2 in column c, 1 / 3 in c + 1
            const float d0 = wd[buf][c], d1 = wd[buf][c + 1u];
#pragma unroll
            for (unsigned i = 0; i < MI; ++i) {
                acc[i][j][0] = __fmaf_rn(part[i][j][0], d0, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(part[i][j][1], d1, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(part[i][j][2], d0, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(part[i][j][3], d1, acc[i][j][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < MI; ++i) {
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                const float v0 = acc[i][j][2u * h], v1 = acc[i][j][2u * h + 1u];
                if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
                if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
            }
        }
    }
}
#define GEMM_Q8_TF32_ENTRY(NAME, MI, NJ)                                                                               \
    extern "C" __global__ void __launch_bounds__(128) NAME(const u8* __restrict__ qs, const u8* __restrict__ aux,      \
                                                           const float* __restrict__ x, float* __restrict__ y,         \
                                                           unsigned N, unsigned K, unsigned x_stride, unsigned T,      \
                                                           const float* __restrict__ mat_scale) {                      \
        PDL_WAIT();                                                                                                    \
        gemm_q8_tf32<MI, NJ>(qs, aux, x, y, N, K, x_stride, T, mat_scale);                                             \
    }
GEMM_Q8_TF32_ENTRY(astral_gemm_q8_0_tf32, 2, 4)
GEMM_Q8_TF32_ENTRY(astral_gemm_q8_0_tf32_s, 1, 2)

// M4-C (opt-in ASTRAL_Q4_DENSE_MMA=f16): gemm_q8_tf32 on mma m16n8k16 with F16 operands and f32 sums. A Q8_0 value is
// exact in f16; an activation is rounded to f16 (cvt.rn: the 10-bit mantissa of TF32, but a 5-bit exponent, so |x|
// above 65,504 overflows and |x| below 2^-14 loses bits). A stage of 32 k (one Q8_0 block) is two k16 mma steps into a
// zeroed partial, then one fmaf by the row's block scale per output, in k order, so a row's outputs do not depend on T,
// the tile or the entry; they differ from gemm_q8_tf32's by the activations' rounding and the mma's internal sums. On
// SM89 the f16 mma with f32 sums has twice the TF32 rate. Grid, staging and limits as gemm_q8_tf32.
#define TF_XP16 40   // f32 activation smem row of the f16 entries: 32 + 8 pad (conflict-free 8-byte fragment reads)
// (mma_f16, the m16n8k16 f16 mma with f32 sums, is defined above for the NVFP4 / Q8_0 f16 GEMMs.)
// Two f32 to f16 (round to nearest even), lo in the low half.
__device__ __forceinline__ unsigned f16x2_rn(float2 v) {
    const __half2 h = __floats2half2_rn(v.x, v.y);
    return *reinterpret_cast<const unsigned*>(&h);
}
// The two int8 in bytes 0 and 1 of v to f16, exactly: 0x64XX with XX = b ^ 0x80 is 1024 + (b + 128) in f16; minus 1152.
__device__ __forceinline__ unsigned i8x2_f16x2(unsigned v) {
    const unsigned x = __byte_perm(v ^ 0x8080u, 0x6464u, 0x5140u);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&x), __float2half2_rn(1152.0f));
    return *reinterpret_cast<const unsigned*>(&h);
}
template <unsigned MI, unsigned NJ, bool Q6 = false>
__device__ __forceinline__ void gemm_q8_f16(const u8* __restrict__ qs, const u8* __restrict__ aux, const float* __restrict__ x,
                                            float* __restrict__ y, unsigned N, unsigned K, unsigned x_stride, unsigned T,
                                            const float* __restrict__ mat_scale) {
    constexpr unsigned BM = 32u * MI, BN = 16u * NJ;
    __shared__ __align__(16) float xs[2][BM][TF_XP16];
    __shared__ __align__(16) signed char wq[2][BN][TF_QP];
    __shared__ float wd[2][BN];
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K / TF_BK;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const unsigned wm = (warp >> 1) * 16u * MI, wn = (warp & 1u) * 8u * NJ;
    auto stage = [&](unsigned buf, unsigned k0) {
        for (unsigned c = tid; c < BM * 8u; c += blockDim.x) {   // BM rows x 8 chunks of 4 floats
            const unsigned r = c >> 3, col = (c & 7u) * 4u;
            const bool ok = m0 + r < T;
            tf_cp16(&xs[buf][r][col], x + (u64)(ok ? m0 + r : 0u) * x_stride + k0 + col, ok);
        }
        for (unsigned c = tid; c < BN * 2u; c += blockDim.x) {   // BN rows x 2 chunks of 16 int8
            const unsigned r = c >> 1, col = (c & 1u) * 16u;
            const bool ok = n0 + r < N;
            if constexpr (Q6) {
                // L4: two six-bit groups (8 bytes of nibbles, 4 of bit pairs) unpacked to the 16 int8 a Q8_0 row holds there,
                // stored directly (zeros past N, as tf_cp16 fills); wq[buf] is free, as for the cp.async form.
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (ok) {
                    const u8* row = qs + (u64)(n0 + r) * (3u * (K >> 2));
                    const unsigned i2 = (k0 + col) >> 4;   // pair of groups
                    const uint2 lo = __ldg(reinterpret_cast<const uint2*>(row) + i2);
                    const unsigned hi = __ldg(reinterpret_cast<const unsigned*>(row + (K >> 1)) + i2);
                    const uint2 a = q6_unpack8(lo.x, hi & 0xffffu), b = q6_unpack8(lo.y, hi >> 16);
                    v = make_uint4(a.x, a.y, b.x, b.y);
                }
                *reinterpret_cast<uint4*>(&wq[buf][r][col]) = v;
            } else {
                tf_cp16(&wq[buf][r][col], qs + (u64)(ok ? n0 + r : 0u) * K + k0 + col, ok);
            }
        }
        // The previous reader of wd[buf] finished before the loop's trailing __syncthreads.
        for (unsigned r = tid; r < BN; r += blockDim.x)
            wd[buf][r] = n0 + r < N ? __half2float(__ushort_as_half(__ldg(sc + (u64)(n0 + r) * kb + k0 / TF_BK))) : 0.0f;
        cp_async_commit();
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (unsigned i = 0; i < MI; ++i)
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    stage(0u, 0u);
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < kb) {
            stage(buf ^ 1u, (kt + 1u) * TF_BK);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        float part[MI][NJ][4];
#pragma unroll
        for (unsigned i = 0; i < MI; ++i)
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) part[i][j][0] = part[i][j][1] = part[i][j][2] = part[i][j][3] = 0.0f;
#pragma unroll
        for (unsigned kk = 0; kk < TF_BK; kk += 16u) {
            unsigned a[MI][4], b[NJ][2];
#pragma unroll
            for (unsigned i = 0; i < MI; ++i) {
                const unsigned r = wm + i * 16u + g, c = kk + 2u * t4;
                a[i][0] = f16x2_rn(*reinterpret_cast<const float2*>(&xs[buf][r][c]));
                a[i][1] = f16x2_rn(*reinterpret_cast<const float2*>(&xs[buf][r + 8u][c]));
                a[i][2] = f16x2_rn(*reinterpret_cast<const float2*>(&xs[buf][r][c + 8u]));
                a[i][3] = f16x2_rn(*reinterpret_cast<const float2*>(&xs[buf][r + 8u][c + 8u]));
            }
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) {
                const unsigned c = wn + j * 8u + g, k = kk + 2u * t4;
                b[j][0] = i8x2_f16x2(*reinterpret_cast<const unsigned short*>(&wq[buf][c][k]));
                b[j][1] = i8x2_f16x2(*reinterpret_cast<const unsigned short*>(&wq[buf][c][k + 8u]));
            }
#pragma unroll
            for (unsigned i = 0; i < MI; ++i)
#pragma unroll
                for (unsigned j = 0; j < NJ; ++j) mma_f16(part[i][j], a[i], b[j][0], b[j][1]);
        }
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) {
            const unsigned c = wn + j * 8u + 2u * t4;   // C fragment: elements 0 / 2 in column c, 1 / 3 in c + 1
            const float d0 = wd[buf][c], d1 = wd[buf][c + 1u];
#pragma unroll
            for (unsigned i = 0; i < MI; ++i) {
                acc[i][j][0] = __fmaf_rn(part[i][j][0], d0, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(part[i][j][1], d1, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(part[i][j][2], d0, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(part[i][j][3], d1, acc[i][j][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < MI; ++i) {
#pragma unroll
        for (unsigned j = 0; j < NJ; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                const float v0 = acc[i][j][2u * h], v1 = acc[i][j][2u * h + 1u];
                if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
                if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
            }
        }
    }
}
#define GEMM_Q8_F16_ENTRY(NAME, MI, NJ)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(const u8* __restrict__ qs, const u8* __restrict__ aux,      \
                                                           const float* __restrict__ x, float* __restrict__ y,         \
                                                           unsigned N, unsigned K, unsigned x_stride, unsigned T,      \
                                                           const float* __restrict__ mat_scale) {                      \
        PDL_WAIT();                                                                                                    \
        gemm_q8_f16<MI, NJ>(qs, aux, x, y, N, K, x_stride, T, mat_scale);                                              \
    }
GEMM_Q8_F16_ENTRY(astral_gemm_q8_0_f16, 2, 4)
GEMM_Q8_F16_ENTRY(astral_gemm_q8_0_f16_s, 1, 2)
// L4 (v3.0.435): the same on six-bit dense rows (unpacked into the weight tile; the same sums).
#define GEMM_Q6_F16_ENTRY(NAME, MI, NJ)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(const u8* __restrict__ qs, const u8* __restrict__ aux,      \
                                                           const float* __restrict__ x, float* __restrict__ y,         \
                                                           unsigned N, unsigned K, unsigned x_stride, unsigned T,      \
                                                           const float* __restrict__ mat_scale) {                      \
        PDL_WAIT();                                                                                                    \
        gemm_q8_f16<MI, NJ, true>(qs, aux, x, y, N, K, x_stride, T, mat_scale);                                        \
    }
GEMM_Q6_F16_ENTRY(astral_gemm_q6_f16, 2, 4)
GEMM_Q6_F16_ENTRY(astral_gemm_q6_f16_s, 1, 2)

// L4 (v3.0.442, B class, ASTRAL_Q4_DENSE_TC_MIN): y[t] = W x[t] for t < T <= 8 of a six-bit dense matrix (upload_q6) on tensor
// cores: m16n8k16 with the 16 rows of a block as A (unpacked from the packed row straight into the fragment), the tokens as the
// 8 columns of B (f16 activations, as the prefill's f16 GEMM), f32 sums. Eight warps split K by Q8_0 block (warp w: blocks w,
// w + 8, ...); each block's two mma are scaled by the rows' block scales, then the warps' sums add in warp order through shared
// memory, so a row's outputs depend on neither T nor the other rows. grid (ceil(N / 16)), 32 W threads; K % 32 == 0, x_stride
// even and x 8-byte aligned.
// The f16 pair of values 2 t4, 2 t4 + 1 of an eight-value group (lo: its nibble word, hi: its 16 bits of high pairs): u6 ^ 32 in
// the low bits of 0x6400 (1024 + u in f16, exact), minus 1056, is (u6 ^ 32) - 32, the signed six-bit value.
__device__ __forceinline__ unsigned q6_pair_f16(unsigned lo, unsigned hi, unsigned t4) {
    const unsigned nb = (lo >> (8u * t4)) & 0xffu, h = (hi >> (4u * t4)) & 0xfu;
    const unsigned ua = (nb & 0xfu) | (((h & 3u) ^ 2u) << 4), ub = (nb >> 4) | ((((h >> 2) & 3u) ^ 2u) << 4);
    const unsigned v = (0x6400u | ua) | ((0x6400u | ub) << 16);
    const __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&v), __float2half2_rn(1056.0f));
    return *reinterpret_cast<const unsigned*>(&r);
}
// 8 warps per block: warp w takes blocks w, w + 8, ...; the loop is unrolled by two so each warp has two blocks' loads in flight (the same sums in the same order).
extern "C" __global__ void __launch_bounds__(256) astral_gemv_q6_mma(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                     const float* __restrict__ x, float* __restrict__ y,
                                                                     unsigned N, unsigned K, unsigned x_stride, unsigned T,
                                                                     const float* __restrict__ mat_scale) { PDL_WAIT();
    __shared__ float red[8][16][8];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned n0 = blockIdx.x * 16u, kb = K >> 5;
    const unsigned ra = min(n0 + g, N - 1u), rb = min(n0 + g + 8u, N - 1u);   // rows past N repeat the last (not written)
    const u8* pa = qs + (u64)ra * (3u * (K >> 2));
    const u8* pb = qs + (u64)rb * (3u * (K >> 2));
    const unsigned short* sc = reinterpret_cast<const unsigned short*>(aux);
    const bool tok = g < T;
    const float* xr = x + (u64)(tok ? g : 0u) * x_stride;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 2
    for (unsigned b = warp; b < kb; b += 8u) {
        const uint2 la0 = __ldg(reinterpret_cast<const uint2*>(pa) + 2u * b), la1 = __ldg(reinterpret_cast<const uint2*>(pa) + 2u * b + 1u);
        const uint2 lb0 = __ldg(reinterpret_cast<const uint2*>(pb) + 2u * b), lb1 = __ldg(reinterpret_cast<const uint2*>(pb) + 2u * b + 1u);
        const uint2 ha = __ldg(reinterpret_cast<const uint2*>(pa + (K >> 1)) + b), hb = __ldg(reinterpret_cast<const uint2*>(pb + (K >> 1)) + b);
        const float da = __half2float(__ushort_as_half(__ldg(sc + (u64)ra * kb + b)));
        const float db = __half2float(__ushort_as_half(__ldg(sc + (u64)rb * kb + b)));
        const float* xk = xr + 32u * b + 2u * t4;
        unsigned x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
        if (tok) {
            x0 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk)));
            x1 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk + 8)));
            x2 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk + 16)));
            x3 = f16x2_rn(__ldg(reinterpret_cast<const float2*>(xk + 24)));
        }
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned a0[4] = {q6_pair_f16(la0.x, ha.x & 0xffffu, t4), q6_pair_f16(lb0.x, hb.x & 0xffffu, t4),
                                q6_pair_f16(la0.y, ha.x >> 16, t4), q6_pair_f16(lb0.y, hb.x >> 16, t4)};
        mma_f16(part, a0, x0, x1);
        const unsigned a1[4] = {q6_pair_f16(la1.x, ha.y & 0xffffu, t4), q6_pair_f16(lb1.x, hb.y & 0xffffu, t4),
                                q6_pair_f16(la1.y, ha.y >> 16, t4), q6_pair_f16(lb1.y, hb.y >> 16, t4)};
        mma_f16(part, a1, x2, x3);
        acc[0] = __fmaf_rn(part[0], da, acc[0]);
        acc[1] = __fmaf_rn(part[1], da, acc[1]);
        acc[2] = __fmaf_rn(part[2], db, acc[2]);
        acc[3] = __fmaf_rn(part[3], db, acc[3]);
    }
    // C fragment: rows g (0, 1) and g + 8 (2, 3), tokens 2 t4 (0, 2) and 2 t4 + 1 (1, 3).
    red[warp][g][2u * t4] = acc[0];
    red[warp][g][2u * t4 + 1u] = acc[1];
    red[warp][g + 8u][2u * t4] = acc[2];
    red[warp][g + 8u][2u * t4 + 1u] = acc[3];
    __syncthreads();
    if (threadIdx.x < 128u) {
        const unsigned r = threadIdx.x >> 3, t = threadIdx.x & 7u;
        float s = red[0][r][t];
#pragma unroll
        for (unsigned w = 1; w < 8u; ++w) s += red[w][r][t];
        if (n0 + r < N && t < T) y[(u64)t * N + n0 + r] = mat_scale ? s * mat_scale[0] : s;
    }
}

// L4 (v3.0.478, A class, ASTRAL_Q4_Q6MMA_PIPE=1): astral_gemv_q6_mma for matrices of fewer than 256 row blocks, where one block an
// SM with two Q8_0 blocks' loads in flight a warp leaves DRAM idle (window v1w1: 2048 rows of 4096 at 8 tokens 17.0 us against 8.2
// us to stream them). The block's 16 rows and the tokens' x, 256 values a chunk, are staged by cp.async Q6P_STAGES chunks deep (one
// 16-byte copy per piece); warp w still takes blocks w, w + 8, ... in order with the same fragments, mma and sums, so the outputs
// are astral_gemv_q6_mma's bits. A staged row takes 208 bytes (192 and 16 of pad); a token's x chunk 256 floats and 8 of pad
// (1056 bytes: the fragment reads of a half warp fall in distinct banks). Dynamic shared memory Q6P_STAGES (3328 + 1056 T) + 4096
// bytes. K % 256 == 0, x 16-byte aligned, x_stride % 4 == 0.
#define Q6P_STAGES 4u
extern "C" __global__ void __launch_bounds__(256) astral_gemv_q6_mma_p(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                       const float* __restrict__ x, float* __restrict__ y, unsigned N,
                                                                       unsigned K, unsigned x_stride, unsigned T,
                                                                       const float* __restrict__ mat_scale) {
    PDL_WAIT();
    extern __shared__ __align__(16) u8 q6p_smem[];
    const unsigned SB = 16u * 208u + T * 1056u;   // one stage: the rows, then the tokens' x
    float* red = reinterpret_cast<float*>(q6p_smem + Q6P_STAGES * SB);   // [8 warps][16 rows][8 tokens]
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned n0 = blockIdx.x * 16u, kb = K >> 5, nch = K >> 8, rowb = 3u * (K >> 2);
    const bool tok = g < T;
    // copy c: c < 208 row c / 13 (rows past N repeat the last; not written), piece c % 13 (0-7 nibbles, 8-11 high pairs, 12
    // scales); then token (c - 208) / 64, x piece (c - 208) % 64
    const unsigned ncp = 208u + 64u * T;
    auto stage = [&](unsigned buf, unsigned ch) {
        u8* sb = q6p_smem + buf * SB;
        for (unsigned c = threadIdx.x; c < ncp; c += 256u) {
            const u8* src;
            u8* dst;
            if (c < 208u) {
                const unsigned r = c / 13u, p = c - 13u * r, grow = min(n0 + r, N - 1u);
                src = p < 8u ? qs + (u64)grow * rowb + 128u * ch + 16u * p
                    : p < 12u ? qs + (u64)grow * rowb + (K >> 1) + 64u * ch + 16u * (p - 8u)
                              : aux + (u64)grow * kb * 2u + 16u * ch;
                dst = sb + r * 208u + 16u * p;
            } else {
                const unsigned t = (c - 208u) >> 6, p = (c - 208u) & 63u;
                src = reinterpret_cast<const u8*>(x + (u64)t * x_stride + 256u * ch + 4u * p);
                dst = sb + 16u * 208u + t * 1056u + 16u * p;
            }
            tf_cp16(dst, src, true);
        }
        cp_async_commit();
    };
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (unsigned s = 0; s + 1u < Q6P_STAGES; ++s) {
        if (s < nch) stage(s, s);
        else cp_async_commit();   // empty groups keep the wait count below uniform
    }
    for (unsigned ch = 0; ch < nch; ++ch) {
        cp_async_wait<Q6P_STAGES - 2>();
        __syncthreads();   // chunk ch landed for every thread; chunk ch - 1's buffer is free again
        if (ch + Q6P_STAGES - 1u < nch) stage((ch + Q6P_STAGES - 1u) % Q6P_STAGES, ch + Q6P_STAGES - 1u);
        else cp_async_commit();
        const u8* sb = q6p_smem + (ch % Q6P_STAGES) * SB;
        unsigned x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
        if (tok) {
            const float* xs = reinterpret_cast<const float*>(sb + 16u * 208u + g * 1056u) + 32u * warp + 2u * t4;
            x0 = f16x2_rn(*reinterpret_cast<const float2*>(xs));
            x1 = f16x2_rn(*reinterpret_cast<const float2*>(xs + 8));
            x2 = f16x2_rn(*reinterpret_cast<const float2*>(xs + 16));
            x3 = f16x2_rn(*reinterpret_cast<const float2*>(xs + 24));
        }
        const u8* sa = sb + g * 208u;
        const u8* sr = sa + 8u * 208u;
        const uint2 la0 = *reinterpret_cast<const uint2*>(sa + 16u * warp), la1 = *reinterpret_cast<const uint2*>(sa + 16u * warp + 8u);
        const uint2 lb0 = *reinterpret_cast<const uint2*>(sr + 16u * warp), lb1 = *reinterpret_cast<const uint2*>(sr + 16u * warp + 8u);
        const uint2 ha = *reinterpret_cast<const uint2*>(sa + 128u + 8u * warp), hb = *reinterpret_cast<const uint2*>(sr + 128u + 8u * warp);
        const float da = __half2float(*reinterpret_cast<const __half*>(sa + 192u + 2u * warp));
        const float db = __half2float(*reinterpret_cast<const __half*>(sr + 192u + 2u * warp));
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const unsigned a0[4] = {q6_pair_f16(la0.x, ha.x & 0xffffu, t4), q6_pair_f16(lb0.x, hb.x & 0xffffu, t4),
                                q6_pair_f16(la0.y, ha.x >> 16, t4), q6_pair_f16(lb0.y, hb.x >> 16, t4)};
        mma_f16(part, a0, x0, x1);
        const unsigned a1[4] = {q6_pair_f16(la1.x, ha.y & 0xffffu, t4), q6_pair_f16(lb1.x, hb.y & 0xffffu, t4),
                                q6_pair_f16(la1.y, ha.y >> 16, t4), q6_pair_f16(lb1.y, hb.y >> 16, t4)};
        mma_f16(part, a1, x2, x3);
        acc[0] = __fmaf_rn(part[0], da, acc[0]);
        acc[1] = __fmaf_rn(part[1], da, acc[1]);
        acc[2] = __fmaf_rn(part[2], db, acc[2]);
        acc[3] = __fmaf_rn(part[3], db, acc[3]);
    }
    red[(warp * 16u + g) * 8u + 2u * t4] = acc[0];
    red[(warp * 16u + g) * 8u + 2u * t4 + 1u] = acc[1];
    red[(warp * 16u + g + 8u) * 8u + 2u * t4] = acc[2];
    red[(warp * 16u + g + 8u) * 8u + 2u * t4 + 1u] = acc[3];
    __syncthreads();
    if (threadIdx.x < 128u) {
        const unsigned r = threadIdx.x >> 3, t = threadIdx.x & 7u;
        float s = red[r * 8u + t];
#pragma unroll
        for (unsigned w = 1; w < 8u; ++w) s += red[(w * 16u + r) * 8u + t];
        if (n0 + r < N && t < T) y[(u64)t * N + n0 + r] = mat_scale ? s * mat_scale[0] : s;
    }
}

// L4 (v3.0.445, B class, ASTRAL_Q4_BF16_TC_MIN): y[t] = W x[t] for t < T <= 8 of a bf16 matrix (N rows of K) on tensor cores
// (the HC dz projection: 260 rows of 8192). A block takes 16 rows with 32 warps; warp w the 16-column chunks w, w + 32, ... of K.
// Lane t4 reads the 4 adjacent columns 4 t4 .. 4 t4 + 3 of a chunk (one 8-byte weight read a row, one 16-byte x read) and feeds
// them to the mma's k pairs 2 t4 and 2 t4 + 8, the same for A and B, so the products are the chunk's own. bf16 weights are exact
// in f16, activations rounded to f16, f32 sums; the warps add in order through shared memory, so a row's outputs depend on
// neither T nor the other rows. grid (ceil(N / 16)), 1024 threads; K % 512 == 0, x_stride % 4 == 0, x 16-byte aligned.
__device__ __forceinline__ unsigned bf16x2_f16x2(unsigned v) {
    const __half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
    return *reinterpret_cast<const unsigned*>(&h);
}
extern "C" __global__ void __launch_bounds__(1024) astral_gemv_bf16_mma(const u8* __restrict__ qs, const float* __restrict__ x,
                                                                        float* __restrict__ y, unsigned N, unsigned K, unsigned x_stride,
                                                                        unsigned T, const float* __restrict__ mat_scale) {
    PDL_WAIT();
    __shared__ float red[32][16][8];
    const unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, g = lane >> 2, t4 = lane & 3u;
    const unsigned n0 = blockIdx.x * 16u;
    const unsigned ra = min(n0 + g, N - 1u), rb = min(n0 + g + 8u, N - 1u);   // rows past N repeat the last (not written)
    const unsigned short* pa = reinterpret_cast<const unsigned short*>(qs) + (u64)ra * K + 4u * t4;
    const unsigned short* pb = reinterpret_cast<const unsigned short*>(qs) + (u64)rb * K + 4u * t4;
    const bool tok = g < T;
    const float* xr = x + (u64)(tok ? g : 0u) * x_stride + 4u * t4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const unsigned nc = K >> 4;
#pragma unroll 4
    for (unsigned c = warp; c < nc; c += 32u) {
        const uint2 wa = __ldg(reinterpret_cast<const uint2*>(pa + 16u * c)), wb = __ldg(reinterpret_cast<const uint2*>(pb + 16u * c));
        unsigned b0 = 0u, b1 = 0u;
        if (tok) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + 16u * c));
            b0 = f16x2_rn(make_float2(xv.x, xv.y));
            b1 = f16x2_rn(make_float2(xv.z, xv.w));
        }
        const unsigned a[4] = {bf16x2_f16x2(wa.x), bf16x2_f16x2(wb.x), bf16x2_f16x2(wa.y), bf16x2_f16x2(wb.y)};
        mma_f16(acc, a, b0, b1);
    }
    red[warp][g][2u * t4] = acc[0];
    red[warp][g][2u * t4 + 1u] = acc[1];
    red[warp][g + 8u][2u * t4] = acc[2];
    red[warp][g + 8u][2u * t4 + 1u] = acc[3];
    __syncthreads();
    if (threadIdx.x < 128u) {
        const unsigned r = threadIdx.x >> 3, t = threadIdx.x & 7u;
        float s = red[0][r][t];
#pragma unroll
        for (unsigned w = 1; w < 32u; ++w) s += red[w][r][t];
        if (n0 + r < N && t < T) y[(u64)t * N + n0 + r] = mat_scale ? s * mat_scale[0] : s;
    }
}

// Q4-21 (opt-in ASTRAL_Q4_GEMM_L=1, launches of at least 256 rows): gemm_q8_f16 in 128 x 128 tiles of 8 warps (64 x 32
// each). A stage's activations are rounded to f16 and its int8 weights widened to f16 once, when they are stored to shared
// memory (from registers loaded during the previous stage's mma), and the fragments come by ldmatrix. Every output is the
// same sequence as in gemm_q8_f16 (per Q8_0 block a zeroed partial of two k16 mma steps on the same f16 operands, then one
// fmaf by the block scale, in k order), so the outputs are bit for bit gemm_q8_f16's. grid = (ceil(N / 128), ceil(T / 128)).
#define GL_BM 128
#define GL_BN 128
#define GL_LD 40   // f16 smem row: 32 + 8 pad (16-byte aligned rows; conflict-free ldmatrix)
extern "C" __global__ void __launch_bounds__(256) astral_gemm_q8_0_f16_l(const u8* __restrict__ qs, const u8* __restrict__ aux,
                                                                         const float* __restrict__ x, float* __restrict__ y,
                                                                         unsigned N, unsigned K, unsigned x_stride, unsigned T,
                                                                         const float* __restrict__ mat_scale) { PDL_WAIT();
    __shared__ __align__(16) __half as[2][GL_BM][GL_LD];
    __shared__ __align__(16) __half bs[2][GL_BN][GL_LD];
    __shared__ float wd[2][GL_BN];
    const u16* sc = reinterpret_cast<const u16*>(aux);
    const unsigned kb = K / TF_BK;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, t4 = lane & 3u, g = lane >> 2;
    const unsigned m0 = blockIdx.y * GL_BM, n0 = blockIdx.x * GL_BN;
    const unsigned wm = (warp >> 2) * 64u, wn = (warp & 3u) * 32u;
    float4 ra[4];
    uint4 rb;
    float rd;
    auto load = [&](unsigned k0) {
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 3, c = (idx & 7u) * 4u;
            ra[i] = m0 + r < T ? *reinterpret_cast<const float4*>(x + (u64)(m0 + r) * x_stride + k0 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        const unsigned r = tid >> 1, c = (tid & 1u) * 16u;
        rb = n0 + r < N ? *reinterpret_cast<const uint4*>(qs + (u64)(n0 + r) * K + k0 + c) : make_uint4(0u, 0u, 0u, 0u);
        rd = tid < GL_BN && n0 + tid < N ? __half2float(__ushort_as_half(__ldg(sc + (u64)(n0 + tid) * kb + k0 / TF_BK))) : 0.0f;
    };
    auto store = [&](unsigned buf) {
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            const unsigned idx = tid + 256u * i, r = idx >> 3, c = (idx & 7u) * 4u;
            *reinterpret_cast<uint2*>(&as[buf][r][c]) = make_uint2(f16x2_rn(make_float2(ra[i].x, ra[i].y)), f16x2_rn(make_float2(ra[i].z, ra[i].w)));
        }
        const unsigned r = tid >> 1, c = (tid & 1u) * 16u;
        *reinterpret_cast<uint4*>(&bs[buf][r][c]) = make_uint4(i8x2_f16x2(rb.x), i8x2_f16x2(rb.x >> 16), i8x2_f16x2(rb.y), i8x2_f16x2(rb.y >> 16));
        *reinterpret_cast<uint4*>(&bs[buf][r][c + 8u]) = make_uint4(i8x2_f16x2(rb.z), i8x2_f16x2(rb.z >> 16), i8x2_f16x2(rb.w), i8x2_f16x2(rb.w >> 16));
        if (tid < GL_BN) wd[buf][tid] = rd;
    };
    float acc[4][4][4];
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    load(0u);
    store(0u);
    __syncthreads();
    for (unsigned kt = 0; kt < kb; ++kt) {
        const unsigned buf = kt & 1u;
        if (kt + 1u < kb) load((kt + 1u) * TF_BK);
        float part[4][4][4];
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) part[i][j][0] = part[i][j][1] = part[i][j][2] = part[i][j][3] = 0.0f;
#pragma unroll
        for (unsigned kk = 0; kk < TF_BK; kk += 16u) {
            unsigned a[4][4], b[4][2];
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) ldsm_x4(a[i][0], a[i][1], a[i][2], a[i][3], &as[buf][wm + i * 16u + (lane & 15u)][kk + (lane >> 4) * 8u]);
#pragma unroll
            for (unsigned jj = 0; jj < 2u; ++jj)
                ldsm_x4(b[2u * jj][0], b[2u * jj][1], b[2u * jj + 1u][0], b[2u * jj + 1u][1], &bs[buf][wn + jj * 16u + ((lane >> 4) << 3) + (lane & 7u)][kk + ((lane >> 3) & 1u) * 8u]);
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i)
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) mma_f16(part[i][j], a[i], b[j][0], b[j][1]);
        }
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned c = wn + j * 8u + 2u * t4;   // C fragment: elements 0 / 2 in column c, 1 / 3 in c + 1
            const float d0 = wd[buf][c], d1 = wd[buf][c + 1u];
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) {
                acc[i][j][0] = __fmaf_rn(part[i][j][0], d0, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(part[i][j][1], d1, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(part[i][j][2], d0, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(part[i][j][3], d1, acc[i][j][3]);
            }
        }
        if (kt + 1u < kb) store(buf ^ 1u);
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const unsigned n = n0 + wn + j * 8u + 2u * t4;
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                const unsigned r = m0 + wm + i * 16u + g + 8u * h;
                if (r >= T) continue;
                float* yr = y + (u64)r * N;
                const float v0 = acc[i][j][2u * h], v1 = acc[i][j][2u * h + 1u];
                if (n < N) yr[n] = mat_scale ? v0 * mat_scale[0] : v0;
                if (n + 1u < N) yr[n + 1u] = mat_scale ? v1 * mat_scale[0] : v1;
            }
        }
    }
}
