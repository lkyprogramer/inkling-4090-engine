#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on one RTX 4090 with the configuration measured in
# docs/benchmarks/qwen4_35b_a3b_rtx4090.md (the production configuration of the lab ledger).
#
#   MODELS=/path/to/models DRAFT_VOCAB=/path/to/ids.txt ./examples/qwen4_rtx4090_serve.sh [--host H] [--port P] [--name S]
#
# Layout under $MODELS (revisions in the benchmark page):
#   qwen4-nvfp4/    RadixArk/Qwen4-35B-A3B-NVFP4: configuration, tokenizer, embeddings, PLE, dense weights
#   qwen4-dflash2/  RadixArk/Qwen4-35B-A3B-Dflash2: the draft
#   qwen4-gsq-rco/  ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF: the IQ3_S shards (routed experts)
#   swift-attn/     the 130 BF16 attention projections of ukisai/Swift-Qwen4-35B-A3B as a safetensors
#                   set (ASTRAL_Q4_OVERLAY replaces the checkpoint's tensors of the same names)
# Required: DRAFT_VOCAB=<file> (token ids the draft's LM head scores; the measured configuration used
# 64K ids). Optional: CODEX_CATALOG=<file> (served at GET /v1/codex/models).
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

# The preset holds the measured values (`$ASTRAL settings qwen4-rtx4090` prints them); the paths are this machine's. A variable set
# here goes before the preset's, an empty one takes it away.
export ASTRAL_Q4_EXPERTS_GGUF="$IQ" ASTRAL_Q4_OVERLAY="$OV"
if [[ ! -f ${DRAFT_VOCAB:-} || ! -r ${DRAFT_VOCAB:-} ]]; then
    echo "Set DRAFT_VOCAB to a readable token ID file for the hybrid head" >&2
    exit 1
fi
export ASTRAL_Q4_DRAFT_VOCAB="$DRAFT_VOCAB"
if [ -n "${CODEX_CATALOG:-}" ]; then export ASTRAL_CODEX_CATALOG="$CODEX_CATALOG"; fi

exec "$ASTRAL" serve-qwen4 "$M" --draft "$D" --preset qwen4-rtx4090 "$@"
