#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on one RTX 4090 with the configuration measured in
# docs/benchmarks/qwen4_35b_a3b_rtx4090.md (the production configuration of the lab ledger).
#
#   MODELS=/path/to/models ./examples/qwen4_rtx4090_serve.sh [--clean-env] [--host H] [--port P] [--name S]
#
# Layout under $MODELS (revisions in the benchmark page):
#   qwen4-nvfp4/    RadixArk/Qwen4-35B-A3B-NVFP4: configuration, tokenizer, embeddings, PLE, dense weights
#   qwen4-dflash2/  RadixArk/Qwen4-35B-A3B-Dflash2: the draft
#   qwen4-gsq-rco/  ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF: the IQ3_S shards (routed experts)
#   swift-attn/     the 130 BF16 attention projections of ukisai/Swift-Qwen4-35B-A3B as a safetensors
#                   set (ASTRAL_Q4_OVERLAY replaces the checkpoint's tensors of the same names)
# Optional: DRAFT_VOCAB=<file> (token ids the draft's LM head scores; the measured configuration used
# 64K ids), CODEX_CATALOG=<file> (served at GET /v1/codex/models).
# Caller ASTRAL_* overrides are preserved by default; pass --clean-env to unset them for lab isolation.
set -euo pipefail
: "${MODELS:?set MODELS to the model directory}"
ASTRAL=${ASTRAL:-./target/release/astral}
M="$MODELS/qwen4-nvfp4"
D="$MODELS/qwen4-dflash2"
IQ="$MODELS/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
OV="$MODELS/swift-attn"

CLEAN_ENV=0
ARGS=()
for arg in "$@"; do
  if [ "$arg" = "--clean-env" ]; then
    CLEAN_ENV=1
  else
    ARGS+=("$arg")
  fi
done
if [ "$CLEAN_ENV" -eq 1 ]; then
  # Opt-in clean ASTRAL_* environment for strict lab benchmark isolation.
  for v in $(env | sed -n 's/^\(ASTRAL_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
fi

export CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-EAGER}"
export ASTRAL_Q4_EXPERTS_GGUF="${ASTRAL_Q4_EXPERTS_GGUF:-$IQ}"
export ASTRAL_Q4_OVERLAY="${ASTRAL_Q4_OVERLAY:-$OV}"
if [ -n "${DRAFT_VOCAB:-}" ]; then export ASTRAL_Q4_DRAFT_VOCAB="${ASTRAL_Q4_DRAFT_VOCAB:-$DRAFT_VOCAB}"; fi
if [ -n "${CODEX_CATALOG:-}" ]; then export ASTRAL_CODEX_CATALOG="${ASTRAL_CODEX_CATALOG:-$CODEX_CATALOG}"; fi

exec "$ASTRAL" serve-qwen4 "$M" --draft "$D" --profile rtx4090-qwen4 ${ARGS[@]+"${ARGS[@]}"}
