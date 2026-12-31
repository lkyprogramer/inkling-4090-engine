// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//
// General decode GEMV over the weight types of the Inkling 2 Mini GGUF (P1, correctness first):
//
//   y[s, n] = mat_scale[e] * sum_k W_e[n, k] * x[s, k],    e = ids ? min(ids[s], n_mats-1) : s
//
// One warp per output row; blockIdx.y selects the matrix "slot" s (an expert for MoE, or 0).
// Weight types (Astral repacked layouts, see astral_quant):
//   0 F32    row = K floats                       (router, loop controllers)
//   1 BF16   row = K bf16                         (sink and conv-tap projections)
//   2 Q8_0   qs: K bytes/row, aux: K/32 f16/row   (attention, embedding, lm head)
//   3 NVFP4  qs: K/2 bytes/row, aux: K/16 UE4M3   (experts; mat_scale = per-expert f32 scale)
// Decoding matches ggml bit for bit (dequantize_row_q8_0 / _nvfp4); astral_quant is the oracle.
// Parameter list mirrored by Gemv in crates/kernels/src/ops.rs.

#include "primitives.cuh"

// One module, in parts that build on the ones before them.
#include "gemv/gemv.cuh"
#include "gemv/iq_gemv.cuh"
#include "gemv/int8_gemv.cuh"
#include "gemv/items.cuh"
#include "gemv/mma.cuh"
#include "gemv/iq_gemm.cuh"
#include "gemv/nvfp4.cuh"
#include "gemv/mxfp4.cuh"
#include "gemv/dense_f16.cuh"
#include "gemv/dense_s8.cuh"
#include "gemv/bf16.cuh"
#include "gemv/hc_mix.cuh"
