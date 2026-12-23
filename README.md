<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/synthetic-minds-logo-dark.png">
    <img alt="Synthetic Minds" src="docs/assets/logos/synthetic-minds-logo-light.png" width=50%>
  </picture>
</p>

<h1 align="center">Astral Inference Server</h1>

<h3 align="center">
Fast, lean LLM inference and serving in Rust and CUDA
</h3>

<p align="center">
| <a href="https://www.syntheticmindslab.com/astral"><b>Website</b></a> | <a href="docs/README.md"><b>Documentation</b></a> | <a href="docs/getting_started/quickstart.md"><b>Quickstart</b></a> | <a href="docs/benchmarks/inkling2_mini.md"><b>Benchmarks</b></a> | <a href="docs/models/supported_models.md"><b>Supported Models</b></a> | <a href="CONTRIBUTING.md"><b>Contributing</b></a> |
</p>

> [!IMPORTANT]
> **About this fork.** `inkling-4090-engine` is an unofficial fork of [Astral Inference Server](https://github.com/syntheticminds-lab/Astral-Inference-Server) by Synthetic Minds LTD, ported to a single **GeForce RTX 4090 (sm_89)**, where it serves **Qwen4-35B-A3B** and was first used for Inkling 2 Mini research. It is not affiliated with or endorsed by Synthetic Minds LTD; "Astral" is their trademark and is used here only to name the origin of the code. Crate and binary names are unchanged. The original upstream README is preserved in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).

## This fork

Based on upstream `49a0a2b`, on one RTX 4090 (24 GiB, PCIe Gen3 x16):

- **Qwen4-35B-A3B serving (current work).** `astral serve-qwen4` runs Qwen4-35B-A3B with the DFlash2 draft and a 206,848-token context for coding agents such as pi and Codex. It offers OpenAI-compatible Chat Completions and Responses, and keeps sessions between turns. Up to `ASTRAL_Q4_SESSIONS` requests decode in turns on one pool of K/V blocks (`ASTRAL_Q4_KVPOOL`); without these variables requests run one at a time.
- **Inkling 2 Mini port (earlier work).** The sm_89 port, a stream-ordering fix for all GPUs and llama.cpp comparison tools; see [below](#inkling-2-mini).

### Qwen4-35B-A3B

Build with `ASTRAL_CUDA_ARCHS=89 cargo build --release` and start the measured configuration with [examples/qwen4_rtx4090_serve.sh](examples/qwen4_rtx4090_serve.sh): dense layers in Q8_0 and six bits, routed experts in IQ3_S, FP8 K/V, DFlash2 draft. Single stream, measured 2026-12-13 to 12-17 ([method and sources](docs/benchmarks/qwen4_35b_a3b_rtx4090.md)):

| Measurement | Result |
|---|---|
| Decode with DFlash2, questions on a 32K / 200K-token document (greedy) | 297 / 274 tok/s |
| Decode with DFlash2, a real pi coding session (median) | 299 tok/s |
| Decode without a draft, 8K / 200K context | 228–233 / 206 tok/s (68–70% / 67% of the bandwidth floor) |
| Cold prefill to the first token over HTTP, 32K / 200K tokens | 2.50 s / 16.2 s (13.1K / 12.6K tok/s) |
| First token of the main session after subagent turns (p50 / p95) | 86 / 99 ms |
| First token of a session restored from host memory (p50) | 135 ms, against 1.6 s recomputed |

Since 2026-12-19 the six-bit dense GEMVs of small matrices are pipelined in verify rounds (`ASTRAL_Q4_Q6MMA_PIPE`, the same output bits): a speculative round costs 2.6% less on a 549-request set, about 1% less on document questions like those above ([record](https://github.com/lkyprogramer/CodexGame/blob/2d55e9c6c3677e2e322a44a44aed0a7d180f475e/ledger/tools/q4/results/q4_v1_20261218/README.md)).

Since 2026-12-21 sampled requests find their candidate tokens and the top_k cut on the GPU in one host round trip (`ASTRAL_Q4_SAMPLE_SEL`, the same output bits): a sampled speculative round costs 2.1% less on replayed pi sessions, 7.99 -> 7.82 ms ([record](https://github.com/lkyprogramer/CodexGame/blob/2d43fa06eee381d4bf549c724b695796d5c66d81/ledger/tools/q4/results/q4_s4a_20261221/README.md)).

Serving features, each behind an environment variable (see the [server docs](docs/serving/openai_compatible_server.md#qwen4-35b-a3b)):

- `/v1/chat/completions` with tools, `reasoning_effort` and a thinking budget (`thinking_token_budget`, server default `ASTRAL_Q4_THINKING_BUDGET`); `/v1/responses` and a Codex model catalog (`ASTRAL_RESPONSES`, `ASTRAL_CODEX_CATALOG`); the release's sampling defaults for chat requests that send none (`ASTRAL_Q4_DEFAULT_SAMPLING`).
- Sessions: prefix reuse across a session's turns (`ASTRAL_Q4_REUSE`), parking in VRAM (`ASTRAL_Q4_PARK`) and pinned host memory (`ASTRAL_Q4_HOST_PARK`), and a shared pool for tool definitions and system prompts (`ASTRAL_Q4_PREFIX_POOL`).
- Scheduling (`ASTRAL_SCHED`): interactive requests ahead of background ones, set by `x-astral-priority` or Codex's `x-openai-subagent`; a long background prefill gives way at a launch boundary.

### Inkling 2 Mini

- **RTX 4090 support:** `ArchProfile::Sm89` (F80 kernel family); build with `ASTRAL_CUDA_ARCHS=89`. See [RTX 4090](docs/hardware/rtx4090.md).
- **Bug fix (all GPUs):** synchronous uploads and fills now finish on the legacy stream before work starts on Astral's non-blocking streams. Before the fix, kernels could read half-copied inputs; on a PCIe Gen3 host the self-test failed 3–4 MXFP4 cases.
- **Comparison tools:** `astral dump-logits` writes Astral's log-probs in llama.cpp's `--kl-divergence-base` format; `astral cmp-prefill` reports where batched and token-by-token logits differ; [bench/llamacpp_compare](bench/llamacpp_compare/README.md) holds the analysis and serving-benchmark scripts.

On one RTX 4090 with the unsloth UD-Q4_K_XL GGUF, compared with llama.cpp b12751 on the same file ([details](docs/benchmarks/inkling2_mini_rtx4090.md)):

| | Astral (this fork) | llama.cpp | Speedup |
|---|---|---|---|
| Decode, no draft | 142.0 tok/s | 74.7 tok/s | 1.90× |
| Decode, DSpark draft | 206.3 tok/s | 90.5 tok/s (k = 3) | 2.28× |
| KL divergence vs llama.cpp, decode path | mean 0.0018, p99 0.023 | llama.cpp's own `-ub 512` vs `-ub 1`: 0.0020 / 0.028 | |

Open items: DSpark beyond 114K tokens of context (runs with the KV8 cache: 117.9 tok/s at 130,944 and 138.3 at 204,800, see [benchmarks](docs/benchmarks/inkling2_mini_rtx4090.md)), and tuning the prefill (`mma3`) and MoE paths for sm_89.

Issues and pull requests for this fork go to [this repository](https://github.com/lkyprogramer/inkling-4090-engine/issues); upstream issues belong upstream.

## Supported Models

- **Qwen4-35B-A3B** — `astral serve-qwen4` on RTX 4090, with DFlash2 speculative decoding and up to 206,848-token context
- **Inkling 2 Mini** — `astral serve`, native safetensors checkpoint or GGUF, with or without its DSpark draft
- **Qwen3.8-27B** — from the command line

See [Supported Models](docs/models/supported_models.md) for architecture details and input requirements.

## Getting Started

Build Astral from source for RTX 4090 (`sm_89`) (Linux, an NVIDIA driver with CUDA 12, `nvcc` 12.8+ and a recent stable Rust toolchain):

```bash
ASTRAL_CUDA_ARCHS=89 cargo build --release
./target/release/astral selftest      # kernel self-tests on your GPU
```

Serve Qwen4-35B-A3B on RTX 4090 with the configuration measured above:

```bash
MODELS=/path/to/models ./examples/qwen4_rtx4090_serve.sh
```

Or serve Inkling 2 Mini with its DSpark draft straight from the checkpoint directory:

```bash
./target/release/astral serve Inkling-2-Mini/
```

Visit the [documentation](docs/README.md) to learn more:

- [Installation](docs/getting_started/installation.md)
- [Quickstart](docs/getting_started/quickstart.md)
- [OpenAI-Compatible Server](docs/serving/openai_compatible_server.md)
- [Supported Models](docs/models/supported_models.md)
- [Upstream README](docs/UPSTREAM_README.md) (original Synthetic Minds README: H100 benchmarks, editions, citation, and upstream contact)

## License

Copyright (c) 2026 Synthetic Minds LTD. Astral Inference Server is licensed under the Apache License 2.0 (`Apache-2.0`); see [LICENSE](LICENSE) and [NOTICE](NOTICE). "Astral" and "Astral Inference Server" are trademarks of Synthetic Minds LTD.
