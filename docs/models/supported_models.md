# Supported Models

> **Language / 语言:** **English** · [简体中文](supported_models.zh-CN.md)

Each architecture in Astral is implemented natively, kernel by kernel, and verified against a reference implementation.

| Model | Architecture | Weights | Server | Speculative decoding | Notes |
|---|---|---|---|---|---|
| Inkling 2 Mini | `inkling2_loop` (looped MoE, 48 layer visits over 8 passes, attention residuals, short convolutions) | Native safetensors checkpoint, or GGUF | ✅ `serve` (up to `205,824` ctx on RTX 4090) | ✅ DSpark (`mtp.safetensors`) or DFlash2 (`--draft <dir>`) | Verified layer by layer against llama.cpp; see [Inkling RTX 4090 benchmarks](../benchmarks/inkling2_mini_rtx4090.md) |
| Qwen3.8-27B | Hybrid gated delta-net + attention | MXFP4 safetensors main projections (packed byte pairs, one E8M0 byte per 32 weights), BF16 embeddings, LM head and linear attention A/B | CLI only | — | Greedy output matches vLLM |
| Qwen4-35B-A3B | `qwen4_moe`: 30 Gated DeltaNet and 10 indexed sparse-attention layers, 256 experts (8 active), per-layer n-gram embeddings, 4 hyper-connection streams | Native safetensors checkpoint; routed experts from a GGUF (`ASTRAL_Q4_EXPERTS_GGUF`: `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, or `Q4_K`, with `Q4_K` requiring `ASTRAL_Q4_IQ_S8=1`, `ASTRAL_Q4_IQ_T128=1`, and `ASTRAL_Q4_IQ_RAW=1`; tensors listed in `astral.qwen4.base_experts` fall back to 64-aligned NVFP4 checkpoint experts), attention optionally from an overlay (`ASTRAL_Q4_OVERLAY`) | ✅ `serve-qwen4 --preset qwen4-rtx4090@1` (`206,848` ctx, `4`-session VMM pool) | ✅ 6-bit DFlash2 + `Lazy` merged verify + prompt lookup | Checked against an f64 CPU reference transcribed from transformers; see [Qwen4 benchmarks](../benchmarks/qwen4_35b_a3b_rtx4090.md) and [architecture report](../design/rtx4090-architecture-and-systems-report.md) |

Support for more models is coming soon.

## Inputs

- Text only. Image input to Inkling 2 Mini and Qwen4-35B-A3B is not supported yet.
- The checkpoint's own tokenizer and chat template are used. Astral's chat template port produces the same token ids as the reference implementation.
