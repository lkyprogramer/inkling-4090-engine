#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on one RTX 4090 with the configuration measured in
# docs/benchmarks/qwen4_35b_a3b_rtx4090.md (the production configuration of the lab ledger).
#
#   MODELS=/path/to/models ./examples/qwen4_rtx4090_serve.sh [--host H] [--port P] [--name S]
#
# Layout under $MODELS (revisions in the benchmark page):
#   qwen4-nvfp4/    RadixArk/Qwen4-35B-A3B-NVFP4: configuration, tokenizer, embeddings, PLE, dense weights
#   qwen4-dflash2/  RadixArk/Qwen4-35B-A3B-Dflash2: the draft
#   qwen4-gsq-rco/  ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF: the IQ3_S shards (routed experts)
#   swift-attn/     the 130 BF16 attention projections of ukisai/Swift-Qwen4-35B-A3B as a safetensors
#                   set (ASTRAL_Q4_OVERLAY replaces the checkpoint's tensors of the same names)
# Optional: DRAFT_VOCAB=<file> (token ids the draft's LM head scores; the measured configuration used
# 64K ids), CODEX_CATALOG=<file> (served at GET /v1/codex/models).
set -euo pipefail
: "${MODELS:?set MODELS to the model directory}"
ASTRAL=${ASTRAL:-./target/release/astral}
M="$MODELS/qwen4-nvfp4"
D="$MODELS/qwen4-dflash2"
IQ="$MODELS/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
OV="$MODELS/swift-attn"

# Start from a clean ASTRAL_* environment so that nothing else changes the measured configuration.
for v in $(env | sed -n 's/^\(ASTRAL_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
export CUDA_MODULE_LOADING=EAGER

# Weights and numerics: dense Q8_0 (six bits for the groups in DENSE_LOW), IQ3_S experts, FP8 K/V, Swift attention.
export ASTRAL_Q4_DENSE=q8 ASTRAL_Q4_KV=fp8 ASTRAL_Q4_EXPERTS_GGUF="$IQ" ASTRAL_Q4_OVERLAY="$OV" \
  ASTRAL_Q4_DENSE_LOW=gdn,qsa,shared,ple ASTRAL_Q4_DENSE_Q6=1 ASTRAL_Q4_PF_F16S=1 ASTRAL_Q4_HEAD=hybrid
# Kernel selection (prefill, decode and verify).
export ASTRAL_P1_PREFILL=all ASTRAL_Q4_DENSE_MMA=f16 ASTRAL_Q8_WARP_ROWS=4 ASTRAL_Q4_AHEAD=16 ASTRAL_Q4_AHEAD_V=16 \
  ASTRAL_Q4_AHEAD_VMAX=3 ASTRAL_Q4_FAST_SMALL=1 ASTRAL_Q4_AHEAD_UP=1 ASTRAL_Q4_GRAPH=2
export ASTRAL_Q4_ATTN_MMA=1 ASTRAL_Q4_HC_MMA=1 ASTRAL_Q4_P1_ROUTER=1 ASTRAL_Q4_IDX_MMA=1 ASTRAL_GDN_R8=1 ASTRAL_Q4_GEMM_L=1 \
  ASTRAL_Q4_MOE_NOREP=1 ASTRAL_Q4_HC_FUSE=1 ASTRAL_Q4_BF16_L=1 ASTRAL_Q4_HC_IRMS=1 ASTRAL_Q4_PF_OVERLAP=1
export ASTRAL_Q4_DENSE_S8=1 ASTRAL_Q4_IQ_S8=1 ASTRAL_Q4_TOPK2=1 ASTRAL_Q4_IQ_T128=1 ASTRAL_Q4_BF16_M=1 ASTRAL_Q4_ATTN_NS=4 \
  ASTRAL_Q4_SWQ8=1 ASTRAL_Q4_SCRATCH_ALIAS=1 ASTRAL_Q4_TMAX=4096
export ASTRAL_Q4_IQ_RAW=1 ASTRAL_Q4_S8_SC=1 ASTRAL_GDN_R8V=1 ASTRAL_Q4_ATTN_KV1=1 ASTRAL_Q4_HC_MIX2=1 ASTRAL_Q4_HC_LAZY=1 \
  ASTRAL_Q4_IQ_W8=1 ASTRAL_Q4_PREQ=1 ASTRAL_Q4_IQ_SWQ=1 ASTRAL_Q4_COMB_INJ=1 ASTRAL_Q4_QX_SHARE=1 ASTRAL_Q4_MIX_Q=1 \
  ASTRAL_Q4_S8_LW=1 ASTRAL_Q4_IDX_G=1 ASTRAL_Q4_TOPK3=1 ASTRAL_Q4_IQ_LB=1 ASTRAL_Q4_ATTN_VT=3 ASTRAL_Q4_BF16_MW=1
export ASTRAL_GDN_R8U=5 ASTRAL_Q4_HC_MIX64=1 ASTRAL_Q4_IQ_MRX=1 ASTRAL_Q4_TOPK_SEG=1 ASTRAL_Q4_PAR=1 ASTRAL_Q4_IQ_DQ=1 \
  ASTRAL_Q4_ROUTER_FUSE=2 ASTRAL_Q4_TOPK5=1 ASTRAL_Q4_IQ_DQ3=1 ASTRAL_Q4_SNAP_BATCH=1 ASTRAL_Q4_REC_DIRECT=1 \
  ASTRAL_Q4_DENSE_TC_MIN=2 ASTRAL_Q4_HC_MIX_TC=2 ASTRAL_Q4_BF16_TC_MIN=2 ASTRAL_Q4_Q6MMA_PIPE=1
# Draft: Q8_0 weights, drafts cut at probability 0.35, prompt lookup for repeated text.
export ASTRAL_Q4_ARENA=1 ASTRAL_Q4_DRAFT=q8 ASTRAL_Q4_DRAFT_FLOOR=0.35 ASTRAL_Q4_DRAFT_ATTN2=1 ASTRAL_Q4_LOOKUP=8
if [ -n "${DRAFT_VOCAB:-}" ]; then export ASTRAL_Q4_DRAFT_VOCAB="$DRAFT_VOCAB"; fi
# Sessions: prefix reuse, tokenizer cache, sampling on the GPU, VRAM and host parking, shared prefix pool.
export ASTRAL_Q4_REUSE=1 ASTRAL_Q4_REUSE_CK=8192 ASTRAL_Q4_REUSE_TAIL=2 ASTRAL_Q4_REUSE_END=256 ASTRAL_Q4_REUSE_END_IN=1 \
  ASTRAL_Q4_REUSE_END_IN_MIN=65536 ASTRAL_Q4_DFEED_TAIL=1 ASTRAL_Q4_DFEED_LAST=1 ASTRAL_Q4_PF_NL0=1 \
  ASTRAL_Q4_TOK_CACHE=1 ASTRAL_Q4_TOK_PAR=1 ASTRAL_Q4_TOK_PAR_MIN=16384 ASTRAL_Q4_TOK_PREFIX=1 \
  ASTRAL_Q4_GPU_SAMPLE=1 ASTRAL_Q4_SPEC_SAMPLE=1 ASTRAL_Q4_SAMPLE_SEL=1 ASTRAL_Q4_PLE_WARM=1
export ASTRAL_Q4_PARK=3400 ASTRAL_Q4_HOST_PARK=30720 ASTRAL_Q4_DROP_LOAD_CACHE=1 ASTRAL_Q4_PREFIX_POOL=12
# API: scheduling, the release's sampling defaults, a thinking budget, max_tokens clamped to the context, Responses.
export ASTRAL_SCHED=1 ASTRAL_Q4_DEFAULT_SAMPLING=1 ASTRAL_Q4_THINKING_BUDGET=16384 ASTRAL_CLAMP_MAX_TOKENS=1 ASTRAL_RESPONSES=1
if [ -n "${CODEX_CATALOG:-}" ]; then export ASTRAL_CODEX_CATALOG="$CODEX_CATALOG"; fi

exec "$ASTRAL" serve-qwen4 "$M" --draft "$D" --ctx 206848 --tmax 4096 "$@"
