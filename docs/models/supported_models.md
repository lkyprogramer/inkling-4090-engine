# Supported Models

Each architecture in Astral is implemented natively, kernel by kernel, and verified against a reference implementation.

| Model | Architecture | Weights | Server | Speculative decoding | Notes |
|---|---|---|---|---|---|
| Inkling 2 Mini | `inkling2_loop` (looped MoE, attention residuals, short convolutions) | Native safetensors checkpoint, or GGUF | ✅ | ✅ DSpark draft (`mtp.safetensors`) | Verified layer by layer against llama.cpp |
| Qwen3.8-27B | Hybrid gated delta-net + attention | Native safetensors checkpoint | CLI only | — | Greedy output matches vLLM |
| Qwen4-35B-A3B | `qwen4_moe`: 30 Gated DeltaNet and 10 indexed sparse-attention layers, 256 experts (8 active), per-layer n-gram embeddings, 4 hyper-connection streams | Native safetensors checkpoint; experts optionally from an IQ GGUF, attention optionally from an overlay | ✅ `serve-qwen4` (RTX 4090) | ✅ DFlash2 draft | Checked against an f64 CPU reference transcribed from transformers; see the [RTX 4090 benchmarks](../benchmarks/qwen4_35b_a3b_rtx4090.md) |

Support for more models is coming soon.

## Inputs

- Text only. Image input to Inkling 2 Mini and Qwen4-35B-A3B is not supported yet.
- The checkpoint's own tokenizer and chat template are used. Astral's chat template port produces the same token ids as the reference implementation.
