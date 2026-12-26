# Astral Inference Server (`inkling-4090-engine`) Documentation

> **Language / 语言:** **English** · [简体中文](README.zh-CN.md)

`inkling-4090-engine` is a single-card **RTX 4090 (`sm_89`)** fork of Astral Inference Server written in Rust (`15` workspace crates) with hand-written CUDA C++ kernels, serving **Qwen4-35B-A3B** (`206,848`-token context) and **Inkling 2 Mini** (`205,824`-token context) with zero Python runtime dependency.

## Architecture & Technical Reports

- **[Single-Card 200K-Context MoE Inference on RTX 4090: Architecture, Kernels, and Systems Report](design/rtx4090-architecture-and-systems-report.md)** ([简体中文版](design/rtx4090-architecture-and-systems-report.zh-CN.md)): comprehensive technical report covering the dual-pool `24 GiB` VRAM + `62.46 GiB` no-swap host memory budget, CUDA VMM `2 MiB` `BlockPool`, width-specialized `sm_89` prefill/decode/verify kernels, zero-snapshot `Lazy` speculative decoding, `4`-conversation merged verify graphs, multi-anchor GDN prefix checkpoints, symbolic fault simulation, and closed `sm_89` paths
- [Static SVG architecture diagrams](assets/diagrams/make_diagrams.py): reproducible standard-library generator for [`qwen4_dual_pool_vmm.svg`](assets/diagrams/qwen4_dual_pool_vmm.svg) ([中文](assets/diagrams/qwen4_dual_pool_vmm.zh-CN.svg)), [`qwen4_prefill_and_verify.svg`](assets/diagrams/qwen4_prefill_and_verify.svg) ([中文](assets/diagrams/qwen4_prefill_and_verify.zh-CN.svg)), [`qwen4_lazy_merged_verify.svg`](assets/diagrams/qwen4_lazy_merged_verify.svg) ([中文](assets/diagrams/qwen4_lazy_merged_verify.zh-CN.svg)), and [`qwen4_agent_latency_ladder.svg`](assets/diagrams/qwen4_agent_latency_ladder.svg) ([中文](assets/diagrams/qwen4_agent_latency_ladder.zh-CN.svg))
- [Qwen4 code review and micro-benchmark audit](design/qwen4-code-review-20261221.md) (Chinese, 2026-12-22): line-by-line review and P0/P1 kernel and host measurements
- [Loop forward probes (`astral trace`)](trace.md): zero-perturbation inspection of looped-MoE cross-pass messages, gates, and routing

## Getting Started

- [Installation](getting_started/installation.md): requirements, building for `sm_89` without touching the host driver, running `astral selftest`
- [Quickstart](getting_started/quickstart.md) ([简体中文](getting_started/quickstart.zh-CN.md)): serving Qwen4-35B-A3B (`--preset qwen4-rtx4090`) or Inkling 2 Mini and sending requests

## Serving & Features

- [OpenAI-compatible server](serving/openai_compatible_server.md): `/v1/chat/completions`, `/v1/completions`, Codex `/v1/responses`, request limits, DNS-rebinding `Host` guard, `cache_salt` isolation, request diagnostics, and [Qwen4-35B-A3B serving](serving/openai_compatible_server.md#qwen4-35b-a3b)
- [Speculative decoding](features/speculative_decoding.md) ([简体中文](features/speculative_decoding.zh-CN.md)): Qwen4 6-bit tensor-core `DFlash2` + `Lazy` zero-snapshot recurrent commit + merged multi-session verify + prompt lookup, and Inkling `DSpark` / `DFlash2`
- [Environment variables and presets](configuration/environment_variables.md) ([简体中文](configuration/environment_variables.zh-CN.md)): `--preset qwen4-rtx4090@1`, startup dependency validation, and runtime switches

## Benchmarks & Hardware

- [Benchmarks: Qwen4-35B-A3B on RTX 4090](benchmarks/qwen4_35b_a3b_rtx4090.md) ([简体中文](benchmarks/qwen4_35b_a3b_rtx4090.zh-CN.md)): cold prefill (`16.19 s` at `204.8K`), plain decode (`67–70%` of byte floor), `DFlash2` speculative decode, multi-anchor agent TTFT (`53–135 ms`), VMM `BlockPool` switching (`0.6–0.9 ms`), multi-session merged verify, and same-card `NInfer` / `Seppia` references
- [Benchmarks: Inkling 2 Mini on RTX 4090](benchmarks/inkling2_mini_rtx4090.md) and [on H100 (upstream)](benchmarks/inkling2_mini.md)
- [RTX 4090 (`sm_89`) hardware guide](hardware/rtx4090.md): Ada vs Hopper kernel differences, `205,824`-token `FP8` global KV, `4`-row verify attention, `llama.cpp` numerical parity, and variable loop-pass experiments
- [Supported models](models/supported_models.md) ([简体中文](models/supported_models.zh-CN.md)) and [supported hardware](hardware/supported_hardware.md)
- [`llama.cpp` comparison tools](../bench/llamacpp_compare/README.md)

## Upstream Design Baseline

- [Master design specification](design/spec.md), per-area specs in [design/spec/](design/spec/), [ADRs](design/adr/), [upstream engineering log](design/engineering-log.md) (A100 / H100 baselines), and [Inkling RTX 4090 initial review](design/inkling-4090-review-and-validation-20261201.md) (Chinese, 2026-12-01)
- [Upstream README](UPSTREAM_README.md): original Synthetic Minds README (H100 benchmarks, Developer vs Enterprise editions, citation)
