#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on one RTX 4090 with the latest production preset
# (qwen4-rtx4090 -> qwen4-rtx4090@3: 120 settings, 5,840 MiB KV pool, rounded f16 index keys).
# Set PRESET=qwen4-rtx4090@1 to reproduce the historical benchmark baseline in
# docs/benchmarks/qwen4_35b_a3b_rtx4090.md, or PRESET=qwen4-rtx4090@2 for bit-identical @2.
#
#   MODELS=/path/to/models [PRESET=qwen4-rtx4090] [DRAFT_VOCAB=/path/to/ids.txt] ./examples/qwen4_rtx4090_serve.sh [--host H] [--port P] [--name S]
#
# Layout under $MODELS (revisions in the benchmark page):
#   qwen4-nvfp4/    RadixArk/Qwen4-35B-A3B-NVFP4: configuration, tokenizer, embeddings, PLE, dense weights
#   qwen4-dflash2/  RadixArk/Qwen4-35B-A3B-Dflash2: the draft
#   qwen4-gsq-rco/  ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF: the IQ3_S shards (routed experts)
#   swift-attn/     the 130 BF16 attention projections of ukisai/Swift-Qwen4-35B-A3B as a safetensors
#                   set (ASTRAL_Q4_OVERLAY replaces the checkpoint's tensors of the same names)
# Optional: PRESET=<name[@version]> (defaults to qwen4-rtx4090, resolving to qwen4-rtx4090@3).
# DRAFT_VOCAB=<file> (token ids the draft's LM head scores for the measured hybrid head;
# when unset, falls back to ASTRAL_Q4_HEAD=nvfp4). CODEX_CATALOG=<file> (served at GET /v1/codex/models).
set -euo pipefail
: "${MODELS:?set MODELS to the model directory}"
ASTRAL=${ASTRAL:-./target/release/astral}
PRESET=${PRESET:-qwen4-rtx4090}
M="$MODELS/qwen4-nvfp4"
D="$MODELS/qwen4-dflash2"
IQ="$MODELS/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
OV="$MODELS/swift-attn"

# Start from a clean ASTRAL_* environment so that nothing else changes the locked preset configuration.
for v in $(env | sed -n 's/^\(ASTRAL_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
export CUDA_MODULE_LOADING=EAGER

# The preset holds the locked values (`$ASTRAL settings "$PRESET"` prints them); the paths are this machine's. A variable set
# here goes before the preset's, an empty one takes it away.
export ASTRAL_Q4_EXPERTS_GGUF="$IQ" ASTRAL_Q4_OVERLAY="$OV"
if [[ -z "${DRAFT_VOCAB:-}" ]]; then
    export ASTRAL_Q4_HEAD=nvfp4
    echo "DRAFT_VOCAB is unset; falling back to ASTRAL_Q4_HEAD=nvfp4. For hybrid mode, run: $ASTRAL build-draft-vocab \"$M\" --input <corpus.txt> --out ids.txt" >&2
elif [[ ! -f "$DRAFT_VOCAB" || ! -r "$DRAFT_VOCAB" ]]; then
    echo "DRAFT_VOCAB is not a readable file: $DRAFT_VOCAB" >&2
    exit 1
else
    export ASTRAL_Q4_DRAFT_VOCAB="$DRAFT_VOCAB"
fi
if [ -n "${CODEX_CATALOG:-}" ]; then export ASTRAL_CODEX_CATALOG="$CODEX_CATALOG"; fi

exec "$ASTRAL" serve-qwen4 "$M" --draft "$D" --preset "$PRESET" "$@"
