<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/synthetic-minds-logo-dark.png">
    <img alt="Synthetic Minds" src="docs/assets/logos/synthetic-minds-logo-light.png" width=50%>
  </picture>
</p>

<h1 align="center">Astral Inference Server (<code>inkling-4090-engine</code>)</h1>

<h3 align="center">
Single-card 200K-context MoE inference and coding-agent serving in Rust and hand-written <code>sm_89</code> CUDA
</h3>

<p align="center">
| <a href="README.zh-CN.md"><b>简体中文</b></a> | <a href="docs/design/rtx4090-architecture-and-systems-report.md"><b>Architecture Report</b></a> | <a href="docs/README.md"><b>Documentation</b></a> | <a href="docs/benchmarks/qwen4_35b_a3b_rtx4090.md"><b>Qwen4 Benchmarks</b></a> | <a href="docs/benchmarks/inkling2_mini_rtx4090.md"><b>Inkling Benchmarks</b></a> | <a href="docs/getting_started/quickstart.md"><b>Quickstart</b></a> | <a href="CONTRIBUTING.md"><b>Contributing</b></a> |
</p>

> [!IMPORTANT]
> **About this fork.** `inkling-4090-engine` is an unofficial fork of [Astral Inference Server](https://github.com/syntheticminds-lab/Astral-Inference-Server) by Synthetic Minds LTD, engineered for a single **24 GiB GeForce RTX 4090 (`sm_89`, PCIe Gen3 x16)** where it serves **Qwen4-35B-A3B** (`206,848`-token active capacity) in production for coding agents (pi, Codex) and runs **Inkling 2 Mini** (`205,824`-token capacity) for looped-MoE research. It is not affiliated with or endorsed by Synthetic Minds LTD; "Astral" is their trademark and is used here only to name the origin of the code. Crate and binary names are unchanged. The original upstream README is preserved in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).

---

## Highlights on a Single 24 GiB RTX 4090

Based on upstream `49a0a2b` (`~65K` lines of Rust across `15` crates + `~17K` lines of CUDA C++), designed around a strict `8.1 GB/s` PCIe Gen3 host link and a `62.46 GiB` no-swap host:

- **Qwen4-35B-A3B at 206,848 tokens (`astral serve-qwen4 --preset qwen4-rtx4090@3`):** serves a 40-layer hybrid linear-recurrence (`30` Gated DeltaNet) + indexed sparse-attention (`10` `QSA`) 256-expert MoE entirely from VRAM, keeping only the `20.02 GiB` Layer-2 3-gram `PLE` + embedding tables and demoted conversations in host RAM.
- **Sub-100 ms coding-agent turn continuations at 200K context:** four-anchor recurrent-state checkpoints (`PREFIX_FIRST` tool-schema anchor, `8,192`-token grid, `end − 256` with intra-tail split, and prompt-end) plus a long-message tokenizer cache cut `200K` tool-result appends to **`53 ms`**, new sessions to **`78 ms`**, trailing edits to **`89–108 ms`**, and active conversation switches inside the CUDA VMM `2 MiB` block pool to **`0.6–0.9 ms`**.
- **Zero-snapshot `Lazy` speculative decoding & multi-conversation merged verify:** defers in-place GDN and PLE recurrent updates until acceptance is known (`0` bytes snapshotted or rolled back on draft rejection) and merges up to `4` conversations (`≤ 8` total rows) into one captured verify CUDA graph via base-offset indirection, keeping an interactive main session at **`0.91 / 0.81 / 0.82×`** of solo speed alongside `1 / 2 / 3` background sessions.
- **Inkling 2 Mini looped MoE (`astral serve`):** `sm_89` port (`1.90–1.92×` `llama.cpp` plain, `2.28×` with DSpark), `205,824`-token context via `3,072`-row SWA rings + `FP8 (E4M3)` global KV (`192.5 tok/s` with DFlash2 at `200K`), `19.2 s` `131K` cold prefill, variable loop-depth execution (`ASTRAL_PASSES=1..10`), and bit-identical read-only loop dynamics probes (`astral trace`).
- **Verification & production governance:** three-tier numerical contracts (bit-identical, reference self-noise, paired `420 + 105` task gates), a GPU-free symbolic residency & fault-injection simulator (`3,000` seeds, `487,286` requests, `198,196` injected failures, zero cross-session leaks), an immutable `120`-setting preset validated before weight load, and compile-time `cuobjdump` SASS opcode verification.

Full system design, memory formulas, kernel dispatch tables, and negative results: **[RTX 4090 Architecture, Kernels, and Systems Report](docs/design/rtx4090-architecture-and-systems-report.md)** ([简体中文版](docs/design/rtx4090-architecture-and-systems-report.zh-CN.md)).

---

## Qwen4-35B-A3B (`serve-qwen4`)

![Qwen4 Dual-Pool Memory Budget and CUDA VMM BlockPool](docs/assets/diagrams/qwen4_dual_pool_vmm.svg)

### Measured Performance (Single RTX 4090, `24,564 MiB`, PCIe Gen3 x16)

Build with `ASTRAL_CUDA_ARCHS=89 cargo build --release` and start the latest locked production preset (`qwen4-rtx4090@3`, `120` settings, `5,840 MiB` KV pool) with [examples/qwen4_rtx4090_serve.sh](examples/qwen4_rtx4090_serve.sh). The historical benchmark table below was collected on `qwen4-rtx4090@1` (set `PRESET=qwen4-rtx4090@1` to reproduce); full methodology, workload definitions, and ledger receipts: **[docs/benchmarks/qwen4_35b_a3b_rtx4090.md](docs/benchmarks/qwen4_35b_a3b_rtx4090.md)**.

| Category | Workload & Measurement | Result |
|---|---|---|
| **Speculative decode (`DFlash2`)** | Questions on a `32K` / `204.8K`-token document (greedy, HTTP) | **`297` / `274 tok/s`** (`3.37` / `3.65 ms/tok`) |
| **Speculative decode (`DFlash2`)** | Real `pi` coding-agent session (sampled, median) | **`299 tok/s`** (`290–311 tok/s` across production log windows) |
| **Plain decode (no draft)** | Serving path (GPU argmax), `8K` / `204.8K` context | **`228–233` / `206 tok/s`** (`68–70%` / `67%` of `945.9 GB/s` byte floor) |
| **Cold prefill (HTTP TTFT)** | Cold prompt to first token, `32K` / `204.8K` tokens | **`2.50 s` / `16.19 s`** (`13.1K` / `12.6K tok/s`; `15.79 s` kernel time) |
| **Cold prefill rewrite series** | `204,800`-token CLI gate (`M2a` → `H-S` base → `P12`) | **`127.3 s` → `54.7 s` → `17.49 s`** (`3.13×` on identical `H-S` weights) |
| **Agent prefix & turn reuse (`200K`)** | Tool-result append / `PREFIX_FIRST` new session / trailing edit / `8K` grid edit | **`53 ms` / `78 ms` / `89–108 ms` / `1,138 ms`** TTFT |
| **Multi-tier session switching** | Active VMM `BlockPool` switch / L1 VRAM resume / L2 pinned-host restore | **`0.6–0.9 ms` / `86 ms` p50 / `135 ms` p50** (vs `1,595 ms` cold recompute) |
| **Multi-session merged verify** | Main session speed beside `1 / 2 / 3` background sessions (`MERGE=8` vs turn-by-turn) | **`0.91 / 0.81 / 0.82×`** solo (vs `0.65 / 0.64 / 0.63×` unmerged; `1.305×` 4-way total) |

Post-baseline bit-identical round reductions included in `--preset qwen4-rtx4090@1` (not multiplied into the document table above):
- **`ASTRAL_Q4_Q6MMA_PIPE=1`:** 4-stage `cp.async` pipelining of `< 256`-block 6-bit tensor-core dense GEMVs (`8.807 → 8.579 ms/round`, **`−2.6%`** across `549` requests).
- **`ASTRAL_Q4_SAMPLE_SEL=1`:** 64-block/row GPU candidate filtering and exact `top_k` threshold selection in one sync (`7.990 → 7.825 ms/round`, **`−2.07%`** across `102` sampled `pi` requests).
- **`ASTRAL_Q4_IDX_FUSE` + `GDN_FUSE` + `ATTN_FUSE`:** fused verify index, GDN conv/prep, and sparse-attention/gate launches (`7.512 → 7.366 ms/round`, **`−1.94%`** across `102` `pi` requests).
- **`ASTRAL_Q4_DRAFT=q6` + `DRAFT_ATTN_TC` + `DRAFT_FUSE` + `DRAFT_PAR`:** 6-bit tensor-core DFlash2 proposal cut **`1.05 → 0.70 ms`** with `3.648 → 3.646` tokens/round parity.

![200K Coding Agent First-Token and Session-Switch Latency Ladder](docs/assets/diagrams/qwen4_agent_latency_ladder.svg)

### Core Architectural Mechanisms

1. **Per-group mixed-precision weight budget:** routed experts in `GSQ-RCO IQ3_S` (`−4.66 GiB`, unlocking `--tmax 4096`), dense trunk groups (`gdn,qsa,shared,ple`) packed in `6 bits`, `130` Swift BF16 attention projections (`−24%` thinking tokens), hybrid `Q8_0` (`64K` frequent ids) + `NVFP4` (`182,751` tail ids) LM head, `FP8` K/V (`40 MiB / 4,096` tokens), and `6-bit` DFlash2 draft.
2. **CUDA VMM `2 MiB` `BlockPool` & `256 MiB` host extent `Arena`:** pre-allocates `2,920 × 2 MiB` (`5,840 MiB` in `qwen4-rtx4090@3`, up from `2,560 × 2 MiB` in `@1`) physical granules mapped on demand into fixed virtual `StateSlot` addresses (`~408 MiB` fixed state + dynamic K/V), keeping captured CUDA graphs valid across zero-copy slot switches and guarding the `20.02 GiB` host PLE page cache via `MemAvailable ≥ floor + host_table_bytes`.
3. **Zero-snapshot `Lazy` recurrent commit & base-offset merged verify:** `LazyRec[2]` defers in-place GDN and PLE state mutations until the next round applies the exact accepted prefix, while a device row-offset table `tab` merges up to `8` rows from `1–4` conversations into a single verify graph (`8.10 ms` solo 8-row vs `8.52 ms` 4-session 8-row).
4. **Coding-agent serving stack:** `/v1/chat/completions` and stateless Codex `/v1/responses`, `reasoning_effort` (`xhigh` / `high` / `low` / `off`), `thinking_token_budget` (`16,384` default with clean closing-tag injection), raw-argument fallback for unescaped tool-call delimiters, class-weighted virtual-time scheduling with launch-boundary prefill preemption (`3.4 s → 0.23 s` interactive TTFT), DNS-rebinding `Host` protection, and `cache_salt` prefix isolation.

---

## Inkling 2 Mini (`serve`)

- **RTX 4090 (`sm_89`) port & cross-GPU stream race fix:** `ArchProfile::Sm89` (`F80` `mma.sync` + `cp.async` family), legacy-stream synchronization before non-blocking kernel launches (`d17a519`), `205,824`-token single-card capacity (`3,072`-row sliding-window rings + `FP8` `E4M3` global KV with `8` keys/warp in-flight loads and `4`-row shared bit-identical verify attention), `56`-register `1`-wave `NVFP4_ITEMS1` expert decode, `ASTRAL_PASSES=1..10` variable-depth execution, and zero-perturbation `astral trace` probes ([details](docs/hardware/rtx4090.md)).
- **Reference comparison tools:** `astral dump-logits` (`llama.cpp` `--kl-divergence-base` format), `astral cmp-prefill`, and [bench/llamacpp_compare](bench/llamacpp_compare/README.md).

Measured on one RTX 4090 with `Inkling-2-Mini-UD-Q4_K_XL.gguf` against `llama.cpp` `b12751` on the identical file ([8K benchmark](docs/benchmarks/inkling2_mini_rtx4090.md), [200K & K22 details](docs/hardware/rtx4090.md)):

| Workload | Astral (this fork) | `llama.cpp` `b12751` | Notes / Speedup |
|---|---|---|---|
| `8K` decode, no draft | **`142.0–151.4 tok/s`** | `74.7 tok/s` | **`1.90–1.92×`** paired (`151.4 tok/s` at `1K` with `NVFP4_ITEMS1`) |
| `8K` decode, `DSpark` draft (`k ≤ 6`) | **`206.3–209.1 tok/s`** | `90.5 tok/s` (`k = 3`) | **`2.28×`** (`dp4a` on `2–8`-row verify/draft passes) |
| `204,800` decode, `FP8` global KV (`DFlash2` / `DSpark` / plain) | **`192.5` / `138.3` / `84.5 tok/s`** | — | `4` rows/block shared global KV verify; bit-identical to plain greedy |
| `130,944` cold prefill (`K22` pipeline) | **`19.2 s`** (down from `29.2 s`) | — | Graph reuse + KV8 prefetch + `mma4` MoE + F16-accumulated FP8 attention |
| Numerical parity vs `llama.cpp` | KL mean `0.0018`, p99 `0.023` | Self `-ub 512` vs `-ub 1`: `0.0020` / `0.028` | Prefill-vs-step difference is `0.36–0.87×` `llama.cpp`'s own batch noise |

---

## Supported Models

| Model | Command | Max Tested Context (`24 GiB`) | Speculative Decoding | Primary Docs |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4_moe`) | `astral serve-qwen4` | **`206,848`** (`FP8` K/V, VMM `BlockPool`) | `DFlash2` (`6-bit` TC) + `8`-gram lookup | [Benchmarks](docs/benchmarks/qwen4_35b_a3b_rtx4090.md) · [Architecture](docs/design/rtx4090-architecture-and-systems-report.md) |
| **Inkling 2 Mini** (`inkling2_loop`) | `astral serve` | **`205,824`** (`FP8` global K/V + SWA rings) | `DSpark` (`mtp.safetensors`) & `DFlash2` | [RTX 4090 Port](docs/hardware/rtx4090.md) · [Benchmarks](docs/benchmarks/inkling2_mini_rtx4090.md) |
| **Qwen3.8-27B** | CLI | `8,192+` | — | [Supported Models](docs/models/supported_models.md) |

---

## Getting Started

Build from source for RTX 4090 (`sm_89`) on Linux (NVIDIA driver supporting CUDA 12+, `nvcc` 12.8+, stable Rust toolchain):

```bash
ASTRAL_CUDA_ARCHS=89 cargo build --release
./target/release/astral hw                        # verify sm89 profile & clocks
./target/release/astral selftest                  # run GPU kernel self-tests against CPU references
./target/release/astral settings qwen4-rtx4090    # inspect the 120 locked qwen4-rtx4090@3 preset values
```

Serve **Qwen4-35B-A3B** with the production preset (`qwen4-rtx4090@3`, `--ctx 206848 --tmax 4096`, `5,840 MiB` VMM K/V pool, multi-tier parking, DFlash2, Chat + Responses APIs):

Start immediately with zero extra configuration (unset `DRAFT_VOCAB` falls back to `ASTRAL_Q4_HEAD=nvfp4`):

```bash
MODELS=/path/to/models ./examples/qwen4_rtx4090_serve.sh
```

To upgrade to the measured `hybrid` head, build a corpus-derived draft vocabulary with `astral build-draft-vocab` (see [Quickstart](docs/getting_started/quickstart.md)):

```bash
./target/release/astral build-draft-vocab /path/to/models/qwen4-nvfp4 --input corpus.txt --out ids.txt
MODELS=/path/to/models DRAFT_VOCAB="$PWD/ids.txt" ./examples/qwen4_rtx4090_serve.sh
```

Or serve **Inkling 2 Mini** from a native safetensors directory or GGUF checkpoint:

```bash
./target/release/astral serve /path/to/Inkling-2-Mini/
```

### Documentation Map

- **Languages:** **English** · [简体中文首页 (`README.zh-CN.md`)](README.zh-CN.md) · [中文文档中心 (`docs/README.zh-CN.md`)](docs/README.zh-CN.md)
- **Architecture & Deep Dive:** [RTX 4090 Architecture, Kernels, and Systems Report](docs/design/rtx4090-architecture-and-systems-report.md) ([简体中文](docs/design/rtx4090-architecture-and-systems-report.zh-CN.md)) · [Qwen4 Code Review & Micro-Benchmarks](docs/design/qwen4-code-review-20261221.md) · [Loop Trace Probes](docs/trace.md)
- **Serving & Configuration:** [OpenAI-Compatible Server](docs/serving/openai_compatible_server.md) · [Speculative Decoding](docs/features/speculative_decoding.md) ([简体中文](docs/features/speculative_decoding.zh-CN.md)) · [Environment Variables & Presets](docs/configuration/environment_variables.md) ([简体中文](docs/configuration/environment_variables.zh-CN.md))
- **Hardware & Benchmarks:** [Qwen4-35B-A3B on RTX 4090](docs/benchmarks/qwen4_35b_a3b_rtx4090.md) ([简体中文](docs/benchmarks/qwen4_35b_a3b_rtx4090.zh-CN.md)) · [Inkling 2 Mini on RTX 4090](docs/benchmarks/inkling2_mini_rtx4090.md) · [RTX 4090 (`sm_89`) Notes](docs/hardware/rtx4090.md) · [Documentation Index](docs/README.md)
- **Setup & Upstream:** [Installation](docs/getting_started/installation.md) · [Quickstart](docs/getting_started/quickstart.md) ([简体中文](docs/getting_started/quickstart.zh-CN.md)) · [Upstream README](docs/UPSTREAM_README.md)

Issues and pull requests for this fork go to [lkyprogramer/inkling-4090-engine](https://github.com/lkyprogramer/inkling-4090-engine/issues); upstream issues belong upstream.

## License

Copyright (c) 2026 Synthetic Minds LTD. Astral Inference Server is licensed under the Apache License 2.0 (`Apache-2.0`); see [LICENSE](LICENSE) and [NOTICE](NOTICE). "Astral" and "Astral Inference Server" are trademarks of Synthetic Minds LTD.
