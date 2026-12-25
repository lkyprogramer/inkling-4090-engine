// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
// Part of gemv.cu, which includes it in order.

// =============================================================================================
// Native MXFP4 decode GEMV: values in the NVFP4 nibble layout (`qs`, K/2 bytes per row), one
// E8M0 scale byte per 32 values (`es`, K/32 bytes per row: the checkpoint's own scales). Same
// structure as gemv_fp4_smem (activations staged in shared memory, weights streamed): one scale
// per 16-byte unit, 2^(e - 128) from the exponent bits (the extra 2^-1 undoes the doubled
// E2M1 table). Same parameters as GEMV_Q_ENTRY (aux = es, mat_aux = n * K / 32); mat_scale
// is ignored (the scales are absolute).
__device__ __forceinline__ float warp_sum_f(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ unsigned ld_stream_u8(const void* p) {
    unsigned short r;
    asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];\n" : "=h"(r) : "l"(p));
    return r;
}

template <unsigned U>
__device__ __forceinline__ void gemv_mx4_smem(const u8* __restrict__ qs, const u8* __restrict__ es, const signed char* __restrict__ xq,
                                              const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                              u64 mat_es, unsigned xq_shared, const int* __restrict__ ids, unsigned n_mats) {
    extern __shared__ uint4 smem4[];
    const unsigned s = blockIdx.y;
    const unsigned sx = xq_shared ? 0u : s;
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
    const unsigned n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= N) return;
    const unsigned e = ids ? min((unsigned)ids[s], n_mats - 1u) : s;
    const u8* w = qs + e * mat_qs + (u64)n * (K >> 1);
    const u8* we = es + e * mat_es + (u64)n * (K >> 5);
    const unsigned units = K >> 5;
    float acc = 0.0f;
    for (unsigned base = 0; base < units; base += 32u * U) {
        uint4 wv[U];
        unsigned sc[U];
#pragma unroll
        for (unsigned i = 0; i < U; ++i) {
            const unsigned u = base + lane + 32u * i;
            if (u < units) {
                wv[i] = ld_stream16(w + (u64)u * 16u);
                sc[i] = ld_stream_u8(we + u);
            }
        }
#pragma unroll
        for (unsigned i = 0; i < U; ++i) {
            const unsigned u = base + lane + 32u * i;
            if (u < units) {
                const uint4 x0 = sq[2u * u], x1 = sq[2u * u + 1u];
                const int2 a0 = table16((int)wv[i].x, k_e2m1x2), a1 = table16((int)wv[i].y, k_e2m1x2);
                const int2 b0 = table16((int)wv[i].z, k_e2m1x2), b1 = table16((int)wv[i].w, k_e2m1x2);
                int t = __dp4a(a0.x, (int)x0.x, 0);
                t = __dp4a(a1.x, (int)x0.y, t);
                t = __dp4a(a0.y, (int)x0.z, t);
                t = __dp4a(a1.y, (int)x0.w, t);
                t = __dp4a(b0.x, (int)x1.x, t);
                t = __dp4a(b1.x, (int)x1.y, t);
                t = __dp4a(b0.y, (int)x1.z, t);
                t = __dp4a(b1.y, (int)x1.w, t);
                const float f = sc[i] >= 2u ? __int_as_float((int)((sc[i] - 1u) << 23)) : 0.0f;   // 2^(e - 128)
                acc = fmaf((float)t, f * sd[u], acc);
            }
        }
    }
    acc = warp_sum_f(acc);
    if (lane == 0) y[(u64)s * N + n] = acc;
}

extern "C" __global__ void __launch_bounds__(256) astral_gemv_mx4_s1(
    const u8* __restrict__ qs, const u8* __restrict__ es, const signed char* __restrict__ xq, const float* __restrict__ xd,
    float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_es, unsigned xq_shared, const int* __restrict__ ids,
    const float* __restrict__ mat_scale, unsigned n_mats) { PDL_WAIT();
    (void)mat_scale;
    gemv_mx4_smem<6>(qs, es, xq, xd, y, N, K, mat_qs, mat_es, xq_shared, ids, n_mats);
}

// =============================================================================================
// Tensor-core GEMM v7 (prefill, NVFP4 fragment layout): Hopper warpgroup MMA (wgmma, sm_90a).
// Block = 2 warpgroups = 128 rows x 128 tokens. A (weights) is dequantised exactly as in v5 into
// the per-warp m16n8k16 A-fragment registers, which is also wgmma's register-A layout; B (f16
// activations) is read by the tensor cores straight from shared memory through a descriptor
// (K-major, 128-byte swizzle: the v5 tile layout, 1024-byte aligned). One
// wgmma.m64n128k16 per warpgroup per 16-column step: no ldmatrix, no per-warp MMA issue.
// Same parameters, layout and limits as v5. sm_90a only (traps elsewhere).
struct __align__(1024) G7Stage {
    __half b[G5_TOK * 64];        // swizzled, 128 bytes per token row (1024-byte aligned)
    uint4 a[G5_ROWS / 16 * 32];
    uint2 sc[G5_ROWS / 16 * 8];
};

__device__ __forceinline__ unsigned long long wgmma_desc(const void* smem) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem);
    unsigned long long d = (unsigned long long)((addr & 0x3ffffu) >> 4);
    d |= 1ull << 16;                    // leading byte offset (unused for swizzled K-major)
    d |= (unsigned long long)(1024 >> 4) << 32;   // stride byte offset: 8 rows x 128 B
    d |= 1ull << 62;                    // 128-byte swizzle
    return d;
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void wgmma_m64n128k16(float (&d)[64], const unsigned (&a)[4], unsigned long long db) {
    asm volatile("{\n"
                 "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
                 "}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
#endif

extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_wgmma(
    const u8* __restrict__ frag, const u8* __restrict__ fscale, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,
    unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, unsigned kc_per_split) { PDL_WAIT();
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    __shared__ G7Stage sm[2];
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
        G7Stage& S = sm[stage];
        const unsigned kc = kc0 + kcl;
        cp_async16(&S.a[tid], fa + ((u64)(tid >> 5) * KC + kc) * 32u + (tid & 31u));
        if (tid < 32) cp_async16(reinterpret_cast<uint4*>(S.sc) + tid, reinterpret_cast<const uint4*>(fs + ((u64)(tid >> 2) * KC + kc) * 8u) + (tid & 3u));
        const unsigned k0 = kc * 64u;
        for (unsigned c = tid; c < G5_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };
    float d[64];
#pragma unroll
    for (unsigned i = 0; i < 64; ++i) d[i] = 0.0f;
    load(0, 0);
    cp_async_commit();
    const __half2 k8 = __float2half2_rn(256.0f);
    for (unsigned kc = 0; kc < KCS; ++kc) {
        if (kc + 1 < KCS) load((kc + 1) & 1u, kc + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // cp.async data -> async proxy (wgmma)
        const G7Stage& S = sm[kc & 1u];
        const uint4 wq = S.a[warp * 32u + lane];
        const uint2 sb = S.sc[warp * 8u + g];
        const unsigned w4[4] = {wq.x, wq.y, wq.z, wq.w};
        const unsigned s4[2] = {sb.x, sb.y};
        unsigned a[4][4];
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) {
            const unsigned sbytes = (s4[ks >> 1] >> ((ks & 1u) * 16u)) & 0xffffu;
            const unsigned sbits = ((sbytes & 0xffu) << 7) | ((sbytes >> 8) << 23);
            const __half2 s2 = __hmul2(*reinterpret_cast<const __half2*>(&sbits), k8);
            const __half2 dl = __low2half2(s2), dh = __high2half2(s2);
            const unsigned w = w4[ks];
            a[ks][0] = hmul2u(fp4pair(w), dl);
            a[ks][1] = hmul2u(fp4pair(w << 4), dh);
            a[ks][2] = hmul2u(fp4pair(w << 8), dl);
            a[ks][3] = hmul2u(fp4pair(w << 12), dh);
        }
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const unsigned long long db = wgmma_desc(S.b);
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) wgmma_m64n128k16(d, a[ks], db + (unsigned long long)(ks * 2u));   // +32 bytes per k16
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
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
            if (split) { atomicAdd(yr + r_lo, d[4 * nt] * ms); atomicAdd(yr + r_hi, d[4 * nt + 2] * ms); }
            else { yr[r_lo] = d[4 * nt] * ms; yr[r_hi] = d[4 * nt + 2] * ms; }
        }
        if (j1 < count) {
            float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
            if (split) { atomicAdd(yr + r_lo, d[4 * nt + 1] * ms); atomicAdd(yr + r_hi, d[4 * nt + 3] * ms); }
            else { yr[r_lo] = d[4 * nt + 1] * ms; yr[r_hi] = d[4 * nt + 3] * ms; }
        }
    }
#else
    __trap();
#endif
}

// v8: v7 with one wgmma group in flight: 3 shared-memory stages (dynamic, 3 x 21 KB), A
// registers double-buffered (the K loop unrolled by 2), and wgmma.wait_group 1 before a stage
// is reused, so the next stage's dequant overlaps the tensor cores. Same parameters as v7.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void g8_dequant(const G7Stage& S, unsigned warp, unsigned lane, unsigned g, unsigned (&a)[4][4]) {
    const __half2 k8 = __float2half2_rn(256.0f);
    const uint4 wq = S.a[warp * 32u + lane];
    const uint2 sb = S.sc[warp * 8u + g];
    const unsigned w4[4] = {wq.x, wq.y, wq.z, wq.w};
    const unsigned s4[2] = {sb.x, sb.y};
#pragma unroll
    for (unsigned ks = 0; ks < 4; ++ks) {
        const unsigned sbytes = (s4[ks >> 1] >> ((ks & 1u) * 16u)) & 0xffffu;
        const unsigned sbits = ((sbytes & 0xffu) << 7) | ((sbytes >> 8) << 23);
        const __half2 s2 = __hmul2(*reinterpret_cast<const __half2*>(&sbits), k8);
        const __half2 dl = __low2half2(s2), dh = __high2half2(s2);
        const unsigned w = w4[ks];
        a[ks][0] = hmul2u(fp4pair(w), dl);
        a[ks][1] = hmul2u(fp4pair(w << 4), dh);
        a[ks][2] = hmul2u(fp4pair(w << 8), dl);
        a[ks][3] = hmul2u(fp4pair(w << 12), dh);
    }
}
#endif

extern "C" __global__ void __launch_bounds__(256) astral_gemm_nvfp4_wgmma2(
    const u8* __restrict__ frag, const u8* __restrict__ fscale, const __half* __restrict__ xh, float* __restrict__ y, unsigned N,
    unsigned K, const unsigned* __restrict__ items, const unsigned* __restrict__ xidx, const unsigned* __restrict__ yidx,
    unsigned idx_len, unsigned x_rows, unsigned y_rows, const float* __restrict__ mat_scale, unsigned n_mats, unsigned kc_per_split) { PDL_WAIT();
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    extern __shared__ __align__(1024) unsigned char g8smem[];
    G7Stage* sm = reinterpret_cast<G7Stage*>(g8smem);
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
        G7Stage& S = sm[stage];
        const unsigned kc = kc0 + kcl;
        cp_async16(&S.a[tid], fa + ((u64)(tid >> 5) * KC + kc) * 32u + (tid & 31u));
        if (tid < 32) cp_async16(reinterpret_cast<uint4*>(S.sc) + tid, reinterpret_cast<const uint4*>(fs + ((u64)(tid >> 2) * KC + kc) * 8u) + (tid & 3u));
        const unsigned k0 = kc * 64u;
        for (unsigned c = tid; c < G5_TOK * 8u; c += blockDim.x) {
            const unsigned j = c >> 3, part = c & 7u;
            cp_async16(S.b + j * 64u + ((part ^ (j & 7u)) * 8u), xh + (u64)xrow[j] * K + k0 + part * 8u);
        }
    };
    float d[64];
#pragma unroll
    for (unsigned i = 0; i < 64; ++i) d[i] = 0.0f;
    load(0, 0);
    cp_async_commit();
    if (KCS > 1) load(1, 1);
    cp_async_commit();
    unsigned a0[4][4], a1[4][4];
    // One K step: wait for its stage, dequant into A, issue its 4 wgmmas, keep 1 group in flight,
    // then refill the stage two steps ahead (the one the previous group just released).
    auto step = [&](unsigned kc, unsigned (&a)[4][4]) {
        cp_async_wait<1>();
        __syncthreads();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        const G7Stage& S = sm[kc % 3u];
        g8_dequant(S, warp, lane, g, a);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const unsigned long long db = wgmma_desc(S.b);
#pragma unroll
        for (unsigned ks = 0; ks < 4; ++ks) wgmma_m64n128k16(d, a[ks], db + (unsigned long long)(ks * 2u));
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        __syncthreads();   // both warpgroups released stage kc - 1
        if (kc + 2 < KCS) load((kc + 2) % 3u, kc + 2);
        cp_async_commit();
    };
    unsigned kc = 0;
    for (; kc + 1 < KCS; kc += 2) {
        step(kc, a0);
        step(kc + 1, a1);
    }
    if (kc < KCS) step(kc, a0);
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    cp_async_wait<0>();
    const float ms = (mat_scale ? mat_scale[e] : 1.0f) * 16384.0f;
    const unsigned r_lo = row0 + warp * 16u + g, r_hi = r_lo + 8u;
#pragma unroll
    for (unsigned nt = 0; nt < 16; ++nt) {
        const unsigned j0 = nt * 8u + 2u * t, j1 = j0 + 1u;
        if (j0 < count) {
            float* yr = y + (u64)min(yidx[start + j0], y_rows - 1u) * N;
            if (split) { atomicAdd(yr + r_lo, d[4 * nt] * ms); atomicAdd(yr + r_hi, d[4 * nt + 2] * ms); }
            else { yr[r_lo] = d[4 * nt] * ms; yr[r_hi] = d[4 * nt + 2] * ms; }
        }
        if (j1 < count) {
            float* yr = y + (u64)min(yidx[start + j1], y_rows - 1u) * N;
            if (split) { atomicAdd(yr + r_lo, d[4 * nt + 1] * ms); atomicAdd(yr + r_hi, d[4 * nt + 3] * ms); }
            else { yr[r_lo] = d[4 * nt + 1] * ms; yr[r_hi] = d[4 * nt + 3] * ms; }
        }
    }
#else
    __trap();
#endif
}

// Native MXFP4 decode GEMV with each row's K split over WR warps (8 / WR rows per block),
// partial sums reduced in shared memory: more blocks and fewer dependent load rounds for short,
// wide matrices (N <= 8192, e.g. 5120 x 17408). Same parameters as astral_gemv_mx4_s1.
template <unsigned U, unsigned WR>
__device__ __forceinline__ void gemv_mx4_split(const u8* __restrict__ qs, const u8* __restrict__ es, const signed char* __restrict__ xq,
                                               const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs,
                                               u64 mat_es, unsigned xq_shared, const int* __restrict__ ids, unsigned n_mats) {
    extern __shared__ uint4 smem4[];
    __shared__ float part[8];
    const unsigned s = blockIdx.y;
    const unsigned sx = xq_shared ? 0u : s;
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
    const unsigned rpb = (blockDim.x >> 5) / WR;               // rows per block
    const unsigned r = warp / WR, piece = warp % WR;
    const unsigned n = blockIdx.x * rpb + r;
    const unsigned units = K >> 5;
    const unsigned u0 = piece * units / WR, u1 = (piece + 1) * units / WR;
    float acc = 0.0f;
    if (n < N) {
        const unsigned e = ids ? min((unsigned)ids[s], n_mats - 1u) : s;
        const u8* w = qs + e * mat_qs + (u64)n * (K >> 1);
        const u8* we = es + e * mat_es + (u64)n * (K >> 5);
        for (unsigned base = u0; base < u1; base += 32u * U) {
            uint4 wv[U];
            unsigned sc[U];
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + lane + 32u * i;
                if (u < u1) {
                    wv[i] = ld_stream16(w + (u64)u * 16u);
                    sc[i] = ld_stream_u8(we + u);
                }
            }
#pragma unroll
            for (unsigned i = 0; i < U; ++i) {
                const unsigned u = base + lane + 32u * i;
                if (u < u1) {
                    const uint4 x0 = sq[2u * u], x1 = sq[2u * u + 1u];
                    const int2 a0 = table16((int)wv[i].x, k_e2m1x2), a1 = table16((int)wv[i].y, k_e2m1x2);
                    const int2 b0 = table16((int)wv[i].z, k_e2m1x2), b1 = table16((int)wv[i].w, k_e2m1x2);
                    int t = __dp4a(a0.x, (int)x0.x, 0);
                    t = __dp4a(a1.x, (int)x0.y, t);
                    t = __dp4a(a0.y, (int)x0.z, t);
                    t = __dp4a(a1.y, (int)x0.w, t);
                    t = __dp4a(b0.x, (int)x1.x, t);
                    t = __dp4a(b1.x, (int)x1.y, t);
                    t = __dp4a(b0.y, (int)x1.z, t);
                    t = __dp4a(b1.y, (int)x1.w, t);
                    const float f = sc[i] >= 2u ? __int_as_float((int)((sc[i] - 1u) << 23)) : 0.0f;
                    acc = fmaf((float)t, f * sd[u], acc);
                }
            }
        }
    }
    acc = warp_sum_f(acc);
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (piece == 0 && lane == 0 && n < N) {
        float tot = 0.0f;
#pragma unroll
        for (unsigned q = 0; q < WR; ++q) tot += part[r * WR + q];
        y[(u64)s * N + n] = tot;
    }
}

#define GEMV_MX4_SPLIT_ENTRY(NAME, WR)                                                                              \
    extern "C" __global__ void __launch_bounds__(256) NAME(                                                         \
        const u8* __restrict__ qs, const u8* __restrict__ es, const signed char* __restrict__ xq,                  \
        const float* __restrict__ xd, float* __restrict__ y, unsigned N, unsigned K, u64 mat_qs, u64 mat_es,        \
        unsigned xq_shared, const int* __restrict__ ids, const float* __restrict__ mat_scale, unsigned n_mats) {    \
        PDL_WAIT();                                                                                                 \
        (void)mat_scale;                                                                                            \
        gemv_mx4_split<6, WR>(qs, es, xq, xd, y, N, K, mat_qs, mat_es, xq_shared, ids, n_mats);                     \
    }
GEMV_MX4_SPLIT_ENTRY(astral_gemv_mx4_w2, 2)
GEMV_MX4_SPLIT_ENTRY(astral_gemv_mx4_w4, 4)
