// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//
// Qwen4-35B-A3B (`qwen4_moe` text model) operations that the Qwen3.5 kernels (qwen.cu) do not cover:
// the four-stream gated residual (Q4-05), the PLE layer (Q4-05), the sigmoid-gated GDN norm
// (Q4-06), the QSA indexer and the attention over its kept positions (Q4-07), and the MoE
// router, expert plumbing and combine (Q4-08). Maths follows crates/model/src/qwen4/*_ref.rs,
// which transcribe transformers 4906c77. Every activation is f32 and every reduction
// accumulates in f32 (profile Q4-W4A16-REF: weights are dequantised exactly by the GEMV, the
// activations are not rounded). Buffers are token-major ([t][...]); T tokens per launch. RMSNorm
// weights arrive with the model's 1 + w already applied. Parameter lists are mirrored by
// crates/kernels/src/qwen4.rs.

#include <cuda_fp16.h>
#include <cuda_fp8.h>

// One module, in parts that build on the ones before them.
#include "qwen4/streams.cuh"
#include "qwen4/index.cuh"
#include "qwen4/attn.cuh"
#include "qwen4/attn_mma.cuh"
#include "qwen4/attn_rows.cuh"
#include "qwen4/hc.cuh"
#include "qwen4/hc_pack.cuh"
#include "qwen4/select.cuh"
#include "qwen4/experts.cuh"
#include "qwen4/draft.cuh"
#include "qwen4/rows.cuh"
