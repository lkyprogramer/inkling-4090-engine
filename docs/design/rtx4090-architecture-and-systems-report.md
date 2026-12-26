# Single-Card 200K-Context MoE Inference on RTX 4090 (`sm_89`): Architecture, Kernels, and Systems Report

> **Language / 语言:** **English** · [简体中文](rtx4090-architecture-and-systems-report.zh-CN.md)

Technical architecture and engineering report for `inkling-4090-engine` (`main`, production preset `qwen4-rtx4090@1`). All measurements were collected on one **GeForce RTX 4090** (`24,564 MiB` GDDR6X, compute capability `8.9`, `128` SMs, `72 MB` L2) attached via **PCIe Gen3 x16** (`~8.1 GB/s` pinned host-to-device) to a 16-core Xeon Silver 4216 host with **`62.46 GiB` physical RAM and no swap**, driver `610.57.04`, CUDA toolkit `12.8`. Per-experiment receipts and historical ablations are archived in the companion [lab ledger](https://github.com/lkyprogramer/CodexGame/tree/4090-report/ledger) and [full experimental synthesis](https://github.com/lkyprogramer/CodexGame/blob/4090-report/projects/research/RTX4090-Inference-Technical-Report-20261225/README.md) (Chinese).

---

## Contents

1. [Design Goals and Physical Constraints](#1-design-goals-and-physical-constraints)
2. [Workspace Architecture and Threading Model](#2-workspace-architecture-and-threading-model)
3. [Dual-Pool Memory Architecture and CUDA VMM BlockPool](#3-dual-pool-memory-architecture-and-cuda-vmm-blockpool)
4. [Qwen4-35B-A3B Hybrid Forward Engine and `sm_89` Kernels](#4-qwen4-35b-a3b-hybrid-forward-engine-and-sm_89-kernels)
5. [Zero-Snapshot `Lazy` Speculative Decoding and Multi-Conversation Merged Verify](#5-zero-snapshot-lazy-speculative-decoding-and-multi-conversation-merged-verify)
6. [Recurrent-Aware Multi-Tier Prefix Reuse and Virtual-Time Scheduling](#6-recurrent-aware-multi-tier-prefix-reuse-and-virtual-time-scheduling)
7. [Inkling 2 Mini Looped MoE Engine on `sm_89`](#7-inkling-2-mini-looped-moe-engine-on-sm_89)
8. [Numerical Contracts, Symbolic Fault Simulation, and Production Governance](#8-numerical-contracts-symbolic-fault-simulation-and-production-governance)
9. [Closed Paths and `sm_89` Empirical Boundaries](#9-closed-paths-and-sm_89-empirical-boundaries)

---

## 1. Design Goals and Physical Constraints

Coding-agent traffic (pi, Codex) differs fundamentally from short-turn chat benchmarks:

- **Extreme prompt depth with high prefix overlap:** sessions routinely reach `50K–200K` tokens; `96.8–96.9%` of tokens actually computed on the server in steady-state agent runs are newly appended tool outputs, while the preceding history is re-sent every turn.
- **Burst interruptions:** a `150K–200K` main conversation is frequently interrupted by short background subagents. Dropping the main conversation's state turns a `< 100 ms` continuation into a `12–16 s` cold prefill.
- **Three coupled hardware ceilings on a single consumer workstation:**
  1. **PCIe Gen3 x16 (`~8.1 GB/s` pinned H2D vs `945.9 GB/s` measured GDDR6X read, `931.8 GB/s` D2D copy):** streaming routed MoE experts from host RAM caps decode to `17–28 tok/s`. Every weight read per token (`~2.67 GB` for Qwen4-35B-A3B) must reside permanently in VRAM.
  2. **24,564 MiB VRAM:** Qwen4-35B-A3B's reference trunk (`R0`: NVFP4 routed experts + BF16 dense projections) takes `22.14 GiB` (`22,671 MiB`) for weights alone and peaks at `23,894 MiB` before adding a `200K` K/V cache, prefill workspace, or speculative draft model.
  3. **62.46 GiB host RAM with no swap:** Qwen4's Layer-2 Per-Layer Embedding (`PLE`) 3-gram hash table (`128 × 1,250,028` rows, `~20.02 GiB` with token embeddings) cannot be omitted without raising per-token NLL by `2.0–5.5` nats, so it lives in the OS page cache and is gathered per token. Unbounded page-locked (`Shmem`) host buffers evict read-only model shards and PLE pages, coupling host session parking directly to decode throughput.

| Target Model | Architecture | Active Capacity | Headline Single-Card RTX 4090 Metrics |
|---|---|---|---|
| **Qwen4-35B-A3B** (`astral serve-qwen4`) | 40 layers (`30` Gated DeltaNet + `10` indexed sparse attention `QSA`), `256` routed experts (`top-8`) + `1` shared expert, 4 hyper-connection (`HC`) streams, Layer-2 `PLE` n-gram table | `206,848` tokens (`--preset qwen4-rtx4090@1`) | Cold HTTP TTFT `2.50 s` (`32K`) / `16.19 s` (`204.8K`, `12.6K tok/s`); plain decode `228–233 tok/s` (`8K`) / `206 tok/s` (`204.8K`, `67–70%` of bandwidth floor); DFlash2 greedy `297 / 274 tok/s` (`32K / 204.8K`), real pi median `299 tok/s`; tool append `53 ms`, VMM slot switch `0.6–0.9 ms`, host L2 restore `135 ms` |
| **Inkling 2 Mini** (`astral serve`) | 24 physical layers, `48` visits (layers `6–17` looped `3×` with signed `gain`/`forget` message gates, per-pass KV, 4-site short causal conv, learned relative-position bias) | `205,824` tokens (`FP8` global KV + `3,072`-row SWA rings) | `8K` plain `142.0–151.4 tok/s` (`1.90–1.92×` `llama.cpp`), DSpark `206.3–209.1 tok/s` (`2.28×` `llama.cpp`); `200K` plain `84.5 tok/s`, DFlash2 `192.5 tok/s`; `131K` cold prefill reduced `29.2 s → 19.2 s` (`K22` series) |

---

## 2. Workspace Architecture and Threading Model

The engine comprises `15` Rust crates (`~65K` lines of Rust) and precompiled CUDA C++ sources (`~17K` lines in `crates/kernels-src/cu/`) with zero Python runtime dependency.

```mermaid
flowchart TB
  subgraph EDGE["HTTP & Tokenization Edge (Tokio + Bounded Pools)"]
    HTTP["crates/api (http.rs, chat.rs, responses.rs, hosts.rs, limits.rs)<br/>OpenAI Chat Completions, Completions & Codex Responses + SSE keepalives"]
    TOK["Bounded Tokenizer Pool + Long-Message Segment Cache (qwen4chat.rs)<br/>ASTRAL_TOKENIZERS, parallel chunk encoding >= 16K tokens"]
  end

  subgraph ENGINE["Dedicated Engine OS Thread (No .await, Deterministic State Machine)"]
    SCHED["Class-Weighted Virtual-Time Scheduler & Turn Multiplexer<br/>crates/api/src/qwen4engine/{turns.rs, rounds.rs}"]
    RES["Multi-Tier Residency, Shared Prefix Pool & Paced Async Host Moves<br/>crates/api/src/qwen4engine/{residency.rs, shelf.rs, sim.rs}"]
    SESS["Model Forward, StateTxn, Lazy Deferred Commit & DFlash2/DSpark Drafts<br/>crates/model/src/{qwen4/*, inkling/*, dflash2.rs, dspark.rs}"]
  end

  subgraph LOW["Typed Memory, Launchers & Single unsafe Boundary"]
    KERN["Typed Kernel Launchers & Buffer-Bounds Checks<br/>crates/kernels/src/{qwen4.rs, qwen4_rows.rs, inkling.rs, ops.rs}"]
    CU["Hand-Written sm_89 CUDA C++ Fatbins (compile-time SASS-verified)<br/>crates/kernels-src/cu/{qwen4/*, gemv/*, inkling.cu}"]
    GPU["CUDA Driver Wrapper, Graph Capture & 2 MiB VMM BlockPool (only unsafe)<br/>crates/gpu/src/{lib.rs, graph.rs, vmm.rs} + crates/quant + crates/core/settings.rs"]
  end

  HTTP --> TOK
  TOK -- "Bounded lock-free job & cancel channels" --> SCHED
  SCHED --> RES
  SCHED --> SESS
  RES --> SESS
  SESS --> KERN
  KERN --> CU
  KERN --> GPU
```

Key structural invariants enforced across the workspace:

- **Strict `unsafe` containment:** raw CUDA driver calls live exclusively in [`crates/gpu`](../../crates/gpu/src/lib.rs) and the typed kernel launchers in [`crates/kernels`](../../crates/kernels/src/lib.rs), where every launcher validates buffer lengths and mapped VMM bounds before enqueueing GPU work.
- **`.await`-free engine thread:** Tokio handles HTTP parsing, `Host`-rebinding checks, `8 MiB` per-body / `64 MiB` global body quotas, SSE framing, and parallel prompt tokenization. A dedicated OS thread owns the CUDA context, VMM mappings, prefix cache, and round execution so GPU launches never contend with async runtime polling.
- **Legacy-stream ordering guarantee ([`crates/gpu/src/lib.rs`](../../crates/gpu/src/lib.rs)):** `DeviceBuffer::zeroed`, `DeviceBuffer::copy_from_slice`, and `VirtualRange::write` synchronize the CUDA legacy default stream before returning, eliminating a subtle cross-stream data race against `CU_STREAM_NON_BLOCKING` worker streams discovered during the initial PCIe Gen3 `sm_89` port (`d17a519`).
- **Compile-time SASS instruction gate ([`ci/check_fatbin.sh`](../../ci/check_fatbin.sh)):** CI disassembles compiled `.fatbin` ELF cubins with `cuobjdump -sass` and asserts expected hardware opcodes (`IMMA`, `IDP`, `HMMA.16816.F32`, `LDGSTS`, `F2FP.*E4M3`, `SHFL.BFLY`).

---

## 3. Dual-Pool Memory Architecture and CUDA VMM BlockPool

![Qwen4 Dual-Pool Memory Budget and CUDA VMM BlockPool](../assets/diagrams/qwen4_dual_pool_vmm.svg)

### 3.1 Per-Group Mixed-Precision Weight Budget

Fitting Qwen4-35B-A3B (`206,848`-token context + DFlash2 draft + `tmax=4,096` prefill workspace + 4-conversation turn multiplexing) into `24,564 MiB` required assigning each tensor family the lowest bit-width that cleared paired numerical and task gates:

| Tensor Group | Production Format (`qwen4-rtx4090@1`) | Memory & Speed Effect | Quality Gate Evidence |
|---|---|---|---|
| **Routed experts** (`40 × 256` experts) | **GSQ-RCO `IQ3_S`** (`ASTRAL_Q4_EXPERTS_GGUF`) | `−4.66 GiB` vs NVFP4; expands 200K + draft headroom from `528.5 MiB` to `5,300.5 MiB`, unlocking `tmax` `128 → 4,096` | E1 NLL ratio `1.00558` (`[1.00349, 1.00786]`); 30 hard tasks thinking `222/240` vs `222/240` (`p = 0.59`); `IQ3_XXS` rejected (`+0.38%` > `0.30%` bound) |
| **Dense trunk** (`gdn`, `qsa`, `shared`, `ple`) | **6-bit packed** (`ASTRAL_Q4_DENSE_Q6=1`, unpacked per launch or 6-bit MMA) | `Q8_0` saved `1,746 MiB` (`+16–21%` plain decode); `6-bit` saved another `360 MB` (`+6–9.4%` plain decode) | `Q8_0` NLL ratio `0.99968`; `6-bit` greedy `356/420` vs `356/420`, thinking `96/105` vs `94/105`; `5-bit` rejected (`345/420`, `90/105`) |
| **Attention projections** (`130` tensors) | **Swift overlay** (`ASTRAL_Q4_OVERLAY`, quantized at load) | Cuts thinking tokens by `24%` (`14%` on 36-task hard panel) at zero extra VRAM | `219/224` vs `220/224` (28-task panel); `260/288` vs `264/288` (`p = 0.30`, 36-task panel) |
| **LM head** (`248,320 × 2,048`) | **Hybrid `Q8_0` + `NVFP4`** (`ASTRAL_Q4_HEAD=hybrid`) | Frequent `65,536` draft-vocab rows stay `Q8_0`; remaining `182,751` rows run NVFP4 tensor cores (`−7.2%` spec `ms/tok` at 200K) | Pure NVFP4 head rejected because draft acceptance dropped `3.1–4.2%`; hybrid preserves acceptance (`350 vs 349`, `96 vs 97`) |
| **Hyper-connection (`HC`) mixers** | **BF16** (`4` streams) | Retained at 16-bit (`0.320 GB/step` more than Q8_0) | `HC` in `Q8_0` failed cold prefill (`+10.0–10.6%`) and showed zero acceptance gain across 549 requests (`0.994`) |
| **QSA K/V & block index** (`10` sparse layers) | **FP8 (`E4M3`) K/V** (`10,240 B/tok`), `F32` compressed block keys (`c = 4`) + `4,099`-row raw-key ring | Halves K/V footprint (`~2.0 GiB` at `206,848` tokens; `40 MiB` per `4,096` tokens in VMM pool); `30` GDN layers use fixed `~63 MiB` recurrent state | FP8 vs F16 K/V NLL ratio `1.00032`; F16 indexer block keys rejected (`32K` `ms/tok` regressed `1.018×`) |
| **DFlash2 speculative draft** | **6-bit tensor-core** (`ASTRAL_Q4_DRAFT=q6`) + `65,536`-word frequency head | Proposal latency `1.58 → 1.05 → 0.70 ms`; identical target output distribution | Held-out tokens/round `3.648 → 3.646` (vs `Q8_0`); `4-bit` draft rejected (`−1.2–1.5%` acceptance) |

### 3.2 Zero-Copy CUDA VMM `BlockPool` and `PagedRange` ([`crates/gpu/src/vmm.rs`](../../crates/gpu/src/vmm.rs))

Before `ASTRAL_Q4_KVPOOL`, parking an interrupted conversation copied its active K/V and recurrent buffers into a separate `3,400 MiB` VRAM reserve (`15–46 ms` per switch) and required fixed single-session device pointers for captured CUDA graphs.

`BlockPool` and `PagedRange` decouple virtual addresses from physical VRAM pages using the CUDA Virtual Memory Management driver API:

1. **Up-front physical granule pool:** at startup, `BlockPool::new` queries `cuMemGetAllocationGranularity` (`2 MiB` on `sm_89`) and pre-allocates `5,120 MiB / 2 MiB = 2,560` physical handles via `cuMemCreate`. No `cuMemCreate` or `cuMemRelease` calls occur during serving.
2. **Fixed virtual reservations per `StateSlot`:** each of up to `4` concurrent conversation slots reserves its full virtual address span via `cuMemAddressReserve`. Always-needed fixed buffers (`~408 MiB`: FP8 K/V scales, QSA compressed block keys, `4,099`-row raw-key ring, `30` GDN recurrent matrices and conv states, PLE conv history, and draft ring) remain mapped, while K/V rows map physical `2 MiB` granules on demand (`40 MiB` per `4,096` tokens) via `cuMemMap`, `cuMemSetAccess`, and `cuMemsetD8_v2` (`20` blocks mapped and zeroed in `0.57 ms`; unmapped in `0.33 ms`).
3. **Zero-copy switching and pre-bound CUDA graphs:** switching the active conversation swaps `StateSlot` handles without moving a single byte (`0.6–0.9 ms` switch overhead, cutting interleaved multi-session switch + map wall time from `798.9 ms` to `348.5 ms` while raising minimum free VRAM during gate stress from `857 MiB` to `1,543 MiB`). Pre-capturing decode/verify graphs across `4` slot reservations adds `232 MiB` outside the pool (`0.2 s` at startup).
4. **Main-session-last eviction:** when free `2 MiB` blocks run low, background slots and conversations idle for `> 64` requests demote to host memory first, keeping the primary interactive session resident in VRAM.

### 3.3 Host `256 MiB` Pinned `Arena` and Page-Cache Pressure Guardrail ([`crates/model/src/qwen4/hostpark.rs`](../../crates/model/src/qwen4/hostpark.rs))

Demoted conversations and shared system-prompt prefixes live in [`HostTier`](../../crates/api/src/qwen4engine/residency.rs), backed by a first-fit extent `Arena` over `256 MiB` page-locked (`PinnedBuffer`) chunks (`4,096`-byte aligned extents, large enough to hold a full-context `~106 MB` single-layer FP8 K or V plane contiguously):

- **Lazy demotion & off-path chunk growth:** chunks are allocated lazily on demotion (`ASTRAL_Q4_HOST_PARK_AHEAD` defaults to `0` because eager write-behind D2H contends with request-path memory frees). After an initial synchronous `1,035 ms` stall and `71 ms` HTTP-receive p95 spikes caused by kernel `mmap_lock` contention during background `cuMemHostAlloc`, chunk expansion (`grow_ahead`) is triggered at request boundaries and idle empty chunks release after `600 s` (`TTL` `7,200 s`).
- **The page-cache coupling guardrail:** on a `62.46 GiB` host without swap, Linux accounts pinned memory under `Shmem`. In stress test `HP-P`, growing pinned memory by `18.4 GB` reclaimed `15.7 GB` of file page cache, evicting model shards (`21.98 → 14.92 GiB` resident) and the `20.02 GiB` PLE + embedding tables; table reads jumped from `71–77 ms` to `671–706 ms` per request (`155–178 MiB` disk reads) and decode dropped `298–311 → 252–260 tok/s`. `HostTier` therefore enforces `MemAvailable ≥ floor + Session::host_table_bytes()` and optionally drops load-only shard cache after startup (`ASTRAL_Q4_DROP_LOAD_CACHE=1`).

---

## 4. Qwen4-35B-A3B Hybrid Forward Engine and `sm_89` Kernels

![Qwen4 204.8K Cold Prefill Trajectory and 200K Verify Row Scaling](../assets/diagrams/qwen4_prefill_and_verify.svg)

### 4.1 Cold Prefill: `127.3 s → 54.7 s → 17.5 s` (`204,800` Tokens)

Bringing a `204,800`-token cold prefill down to `17.49 s` CLI (`15.79 s` pure GPU kernel time, `16.19 s` end-to-end HTTP TTFT = `12.6K tok/s`; `2.50 s` = `13.1K tok/s` at `32,768` tokens) happened in two distinct phases:

1. **Capacity-unlocked chunk scaling (`127.3 s → 57.9 s`):** at `R0 + Q8_0 dense + FP8 KV` (`M2a`), only `528.5–918 MiB` remained free, forcing `--tmax 128` (`127.3–129.8 s`, re-reading expert weights `1,600` times per prompt). Switching routed experts to `IQ3_S` freed `4.66 GiB`, allowing `--tmax 1024` (`57.9 s`) and ultimately `--tmax 4096` (`1,025.9 MiB` workspace, counting the sparse-attention reader's `~545 KB/row` split buffer).
2. **Instruction-profiled `sm_89` kernel rewrites on fixed `H-S` weights (`54.7 s → 17.49 s`, `3.13×`):**
   - **GPU-side MoE slot sorting & non-replicated activations (`MOE_NOREP=1`):** routes and sorts expert token slots on device (`+15%` before tensor-core switch) and reads each token's quantized activation once rather than across `k = 8` copies.
   - **INT8 & F16 tensor-core GEMMs (`P1_PREFILL=all`, `DENSE_S8=1`, `IQ_S8=1`, `HC_MMA=1`):** dense trunk and unpacked `IQ3_S` expert blocks execute on `sm_89` INT8 `IMMA` tensor cores, while 4-stream hyper-connection mixes run as `astral_q4_hc_prep` + TF32/F16 GEMM + `astral_q4_hc_comb` (`−11.4%` at `P4`).
   - **Eliminating redundant reads & shared-memory bank bottlenecks (`P7–P8`, `−19.9%` combined):** `ncu` instruction profiling exposed three physical bottlenecks: (a) expert kernels issued `68%` redundant raw weight loads (`64`-byte coalesced staging eliminated them), (b) dense INT8 GEMMs stalled on barriers and uncoalesced loads, and (c) GDN chunk recurrence stalled on shared-memory port conflicts.
   - **Double-buffered GDN recurrence (`ASTRAL_GDN_R8U=5`):** prefetches the next recurrence tile into registers/shared memory, cutting a `4,096`-token GDN prep + recurrence launch from `1,060 µs` to `864 µs` (`−18.5%`, bit-identical).
   - **16-bit saturated residual streams (`PF_F16S=1`, `SF16` in [`qwen4.cu`](../../crates/kernels-src/cu/qwen4.cu)):** stores the `4 × 2,048` hyper-connection residual streams in round-to-nearest-even FP16 (clamped to `±65,504`, preserving `1/rms` consistency across consumers) during prefill launches `> 16` tokens (`17.05 → 16.49 s` HTTP cold `200K`; BF16 residual streams failed the thinking quality gate `97 → 92` and were rejected).
   - **PLE page-cache pre-warming & host/GPU overlap (`PLE_WARM=1`, `PF_OVERLAP=1`):** touches the `20 GiB` host PLE table into OS page cache at startup (`+9 s` boot, cutting fresh-text prefill from `108.4` to `83.1 µs/tok`) and overlaps host embedding/PLE `pread` gathering of chunk `i + 1` with GPU execution of chunk `i` (`−5.3%` at `204.8K`).

### 4.2 Width-Specialized Decode and Verify Dispatch (`sm_89` Cheat Sheet)

On `sm_89`, optimal kernel dispatch changes sharply with the number of active rows `T` (`1` in plain decode, `2..8` in speculative verify and multi-session merged verify):

| Active Rows `T` | Dominant `sm_89` Limiter | Winning Kernel Path in `qwen4-rtx4090@1` | Measured Anti-Pattern (Why Closed) |
|---|---|---|---|
| **`T = 1`** (plain decode) | GDDR6X read bandwidth (`945.9 GB/s`) + integer unpack ALU | Full-step CUDA Graph (`+8–12%`), L2 next-layer weight prefetch (`ASTRAL_Q4_AHEAD=16`, `−13.5%` short / `−12.8%` `65K`), segmented QSA top-k (`TOPK_SEG=1`), dual CUDA streams (`PAR=1`) | Programmatic Dependent Launch (`PDL`) compiles to a no-op below `sm_90`; explicit second stream recovered `+3%` |
| **`T = 2..3`** (narrow verify) | L2 bandwidth + dequantization instructions | Multi-row shared weight reads + L2 weight prefetch capped at `AHEAD_VMAX=3` (`+3.7%` `8K`, `+1.3%` `200K` spec) + identical summation order to `T = 1` | Reusing prefill's `HC` tensor-core path slowed `T = 2..3` by `4–7%` and broke greedy plain-vs-spec token equivalence |
| **`T = 4..8`** (wide & merged verify) | Integer unpack ALU + `~1,402` unique routed experts read at `T = 8` (vs `320` at `T = 1`) | L2 prefetch **disabled**; bitwise `IQ3_S` unpack (`IQ_DQ3=1`, `0.83 TB/s` on `gate_up`, `−13%` at `T = 8`); tensor-core 6-bit dense (`DENSE_TC_MIN=2`) & `HC` mix (`HC_MIX_TC=2`); 4-stage `cp.async` pipelining of `< 256`-block 6-bit matrices (`Q6MMA_PIPE=1`, `8.807 → 8.579 ms/round`, `−2.6%`) | L2 weight prefetch at `T ≥ 4` **regressed** `1–6%` due to L2 contention; `6-bit` split-K helped `T = 3` (`−0.18 ms`) but hurt `T = 8` (`+0.17–0.20 ms`); squeezing `q6_mma` registers `66 → 51` spilled and regressed `T = 8` `9.80 → 11.33 ms` |
| **`T = 9..16`** (over-wide) | Expert fan-out + register/L2 working-set cliff | **Hard-capped out** (`ROWS_MAX = 8`, `ASTRAL_Q4_MERGE=8`) | Single-verify latency jumps from `8.10–8.52 ms` (`T = 8`) to **`22.3–23.2 ms`**, degrading 4-session throughput (`0.753 vs 0.765 tok/ms`) |

### 4.3 Plain Decode Byte Census and Same-Card Reference

At `945.9 GB/s` measured DRAM read bandwidth, one plain decode step reads:

- `2.666 GB` of model weights (IQ3_S active experts, 6-bit dense trunk, BF16 HC mixers, hybrid Q8_0/NVFP4 LM head),
- `0.126 GB` of GDN recurrent state (`30` layers, read + written),
- `0.010 GB` (`8K`) to `0.262 GB` (`204.8K`) of `F32` QSA block index keys (`512` kept blocks × `4` tokens + tail), and
- `0.021 GB` of kept `FP8` K/V rows.

This yields a theoretical bandwidth floor of **`2.985 ms` (`8K`)** and **`3.251 ms` (`204.8K`)**. The serving path measures **`4.29–4.39 ms/tok` (`228–233 tok/s`, `68–70%` of floor) at `8K`** and **`4.85 ms/tok` (`206 tok/s`, `67%` of floor) at `204.8K`**. On the same RTX 4090, `NInfer` measures `3.785 ms/tok` (`264.2 tok/s`) plain decode at `8K`: header inspection showed `NInfer` reads `2.340 GB` of weights per step (`12%` less, `0.320 GB` of which comes from quantizing the `HC` mixers to `Q8_0`), accounting for roughly `40%` of the plain-decode gap while kernel efficiency accounts for the rest. Cold prefill on this engine is faster (`13.1K` vs `~10.6K tok/s` at `32–33K`).

---

## 5. Zero-Snapshot `Lazy` Speculative Decoding and Multi-Conversation Merged Verify

![Zero-Snapshot Lazy Recurrent Commit and Multi-Conversation Merged Verify](../assets/diagrams/qwen4_lazy_merged_verify.svg)

### 5.1 `Lazy` Zero-Snapshot Recurrent State Updates ([`crates/model/src/qwen4/session/lazy.rs`](../../crates/model/src/qwen4/session/lazy.rs))

In a pure-attention Transformer, rejecting drafted tokens simply rewinds the K/V write cursor. In Qwen4, **30 GDN layers and the Layer-2 PLE short convolution update their states in place**: evaluating `7` drafted tokens mutates `~104 MiB` of recurrent state before acceptance is known.

Early versions snapshotted `61` buffers (`batched into 1 D2D copy` in `SNAP_BATCH=1`, still costing `0.23–0.32 ms` every round) and re-ran or restored on partial rejection (`CommitMode::StateOnly`, saving `16.1–28.1%` over full token replay). `Lazy` (`ASTRAL_Q4_LAZY=1`) removes **both** the snapshot and the rollback copy:

1. **Two-slot deferred record ring (`LazyRec[2]`):** during verify round `n`, the `30` GDN visits and `1` PLE visit **never overwrite** `StateSlot`'s live recurrent state with round `n`'s speculative rows. Instead, they write round `n`'s prepared recurrent inputs (`qkvz`, `ab`, `qkv`, `beta`, `g`, and `ple` lines) into `LazyRec[last]`.
2. **Piggybacked commit on round `n + 1`:** once the GPU acceptance / residual-sampling kernel determines that `k` rows (`k0 .. k0 + k`) of round `n` were kept, commit simply records `Unmade { nth, k0, k }` in `O(1)` host time (`0` bytes copied on rejection). At the start of each layer visit in round `n + 1`, the fused kernel first folds the `k` accepted rows from `LazyRec[last ^ 1]` into the live recurrent state, and immediately evaluates round `n + 1`'s new rows in the same pass.
3. **Bit-exactness (`Session::settle`):** any external state reader (parking, checkpointing, plain step) calls `Session::settle()` first to flush any pending `Unmade` slice. Because floating-point operations occur in the exact order of `snapshot + verify + CommitMode::StateOnly`, outputs are **bit-identical** (`102/102` pi requests and `43/43` interleaved requests).

### 5.2 Base-Offset Indirection (`tab`) and Multi-Conversation Merged Verify (`ASTRAL_Q4_MERGE=8`)

Because `verify` up to `8` rows is sub-linear in row count (`8.10 ms` for `8` rows of `1` session vs `4.85 ms` for `1` row at `200K`), `Lazy` generalizes naturally to **cross-conversation batching** ([`Session::verify_shares`](../../crates/model/src/qwen4/session/lazy.rs)):

- Kernels in [`crates/kernels-src/cu/qwen4/rows.cuh`](../../crates/kernels-src/cu/qwen4/rows.cuh) address per-conversation K/V, indexer, GDN, and PLE buffers via a small device indirection table `tab` (`base_ptr + offset`, uploaded from `tab_pin`).
- A single captured CUDA graph keyed by `(total_rows, rec_parity, num_conversations)` therefore works across **any combination of `StateSlot`s** in the VMM `BlockPool` without recapturing pointers.
- At `8` total rows (`200K` context), `1` session (`8` rows) takes **`8.10 ms`**, `2` sessions (`4 + 4`) take **`8.34 ms` (`+3.0%`)**, and `4` sessions (`2 + 2 + 2 + 2`) take **`8.52 ms` (`+5.2%`)**.
- In end-to-end multi-session benchmarks (`1` interactive main session alongside `1 / 2 / 3` background sessions), turn-by-turn decoding (`KV-2`) gave the main session `0.650 / 0.643 / 0.634` of its solo speed; **merging verify rounds (`KV-3`, `MERGE=8`) raised main-session speed to `0.91 / 0.81 / 0.82`** while delivering `1.108×` (`2` sessions) and `1.305×` (`4` sessions) aggregate throughput (`208`-task quality check: `181/208` merged vs `183/208` unmerged, inside noise).
- Three additional bit-identical small-kernel fusions on the `Lazy` path (`IDX_FUSE=1` segment top-k + merge, `GDN_FUSE=1` conv + prep + state update, `ATTN_FUSE=1` sparse attention + merge + gate) reduced round time by another **`1.94%` (`7.512 → 7.366 ms` on `102` pi requests)**.

### 5.3 DFlash2 6-Bit Draft, GPU Candidate Selection (`SAMPLE_SEL`), and Traffic Adaptation

- **Draft cost reduction (`9.0 ms → 0.70 ms`):** multi-row BF16 GEMVs first cut DFlash2 drafting from `9.0` to `2.3 ms`; scoring only the `65,536` most frequent corpus tokens (`ASTRAL_Q4_DRAFT_VOCAB`, chosen by multilingual frequency rather than BPE rank, which covered only `64%` of Chinese tokens) cut drafting from `1.58` to `1.00 ms` (`32K` vocab lost `5` rounds and wiped out the gain); finally, `6-bit` tensor-core draft weights (`DRAFT=q6`), tensor-core draft attention (`DRAFT_ATTN_TC=1`), fused conv/norm/head-prep (`DRAFT_FUSE=1`), and a dedicated stream for context rows (`DRAFT_PAR=1`) reduced a proposal from **`1.05 ms` to `0.70 ms`** while holding acceptance steady (`3.648 → 3.646` tokens/round). Qwen4's built-in 1-layer `MTP` head was `1.364×` slower per token at its best depth (`2`) and disabled.
- **Lossless speculative sampling & GPU parallel `top_k` (`SAMPLE_SEL=1`, `DRAFT_TEMP=0.7`):** sampled requests (`temp = 1.0, top_p = 0.95, top_k = 20` by release default) draft by sampling from DFlash2's top-16 candidates at `0.7 × temp` (truncating on the greedy top-1 probability `≥ 0.35` so the acceptance distribution stays unbiased) and verify via exact residual resampling (`min(1, p/q)`). Five/seven 64-block-per-row GPU selection kernels find the exact `k`-th largest logit and pack candidates in **one synchronization and two copies** instead of host bisection (`7.990 → 7.825 ms/round`, `−2.07%`, `102/102` bit-identical tokens).
- **Prompt n-gram lookup (`ASTRAL_Q4_LOOKUP=8`):** zero-model n-gram lookup over the prompt proposes tokens before falling back to DFlash2 (`4.9 ms` one-time index build at `200K`, `0.1 µs/round` thereafter), cutting long-context agent `ms/tok` from `2.966` to `2.758` (`+3.8%` equal-output wall-clock speedup).
- **Traffic-adapted draft weights (empirical boundary):** distilling DFlash2 on the target model's own distributions cut end-to-end decode `ms/tok` by **`17.7%` (`3.106 → 2.555 ms`, `174` held-out next-day requests)**, and a second round with `6-bit` draft compression reached **`0.911×` `ms/tok` (`360` requests, `0.905×` on `170` unseen conversations)**. However, offline gains track workload similarity closely: `+29.0%` tokens/round on same-user next-day sessions (`2.741 → 3.536`), `+8.4%` on held-out public datasets (`2.679 → 2.903`), and `+6.4%` (`3.872 → 4.120`; `+5.7%` for private-only v1) on a distinct `102`-request replay set where end-to-end round gain was `−3.6%` (`95% CI [−8.3%, +1.2%]`). Public scripts therefore default to the released DFlash2 checkpoint.

---

## 6. Recurrent-Aware Multi-Tier Prefix Reuse and Virtual-Time Scheduling

![200K Coding Agent First-Token and Session-Switch Latency Ladder](../assets/diagrams/qwen4_agent_latency_ladder.svg)

Because GDN recurrent state cannot be sliced back to an arbitrary token index when a coding agent edits a message or retries a turn, [`PrefixCache`](../../crates/model/src/qwen4/session/prefix.rs) and [`Park`](../../crates/api/src/qwen4engine/residency.rs) maintain **four complementary checkpoint anchors** plus **two session-parking tiers** and a **long-text tokenizer cache**:

| Agent Request Pattern | Matched Engine Tier (`qwen4-rtx4090@1`) | Measured `200K` Latency | Baseline Without Mechanism |
|---|---|---|---|
| **Active turn switch** (main ↔ subagent, both in VRAM pool) | VMM `BlockPool` `Tier::Slot` pointer swap (`ASTRAL_Q4_KVPOOL=5120`) | **`0.6–0.9 ms`** (+ `1–8 ms` new block map) | `15–46 ms` VRAM D2D copy; `16.2 s` cold without parking |
| **Tool-result append / follow-up** on active conversation | Live slot + 8-segment long-message tokenizer cache (`TOK_CACHE=1`, parallel `≥ 16K`) | **`53 ms`** TTFT | `379 ms` (`86%` was spent re-tokenizing history) |
| **New conversation** with shared tool schemas & different `cwd` | `PREFIX_FIRST=1` shared host prefix pool (`12` slots, `≥ 1,024` tok spacing) | **`78 ms`** median TTFT (`352/360` hit) | `277 ms` (`111/360` missed when anchoring after `cwd` system message); `918 ms` at `10.4K` cold |
| **Growing session rewrites last turn** | Prompt-end host checkpoint | **`89 ms`** TTFT | `663 ms` with `8,192`-token grid checkpoints alone |
| **User edits trailing question** (`≥ 64K` prompt) | `REUSE_END=256` checkpoint (`end − 256`) + intra-tail launch split (`REUSE_END_IN=1`) | **`108 ms`** TTFT | `292 ms` without intra-tail split; `667 ms` with grid alone |
| **Subagent re-enters** after VRAM pool eviction | `HostTier` L2 page-locked `256 MiB` extent arena (`HOST_PARK=30720`) | **`135 ms`** median TTFT | `1,595 ms` p50 (`2,365 ms` p95) cold recompute |
| **Deep history edit** (arbitrary mid-prompt rewrite) | `REUSE_CK=8192` grid host checkpoints (`every 8,192 tokens`) | **`1,138 ms`** TTFT | `19,149 ms` full cold prefill (`−94.1%`) |

### Class-Weighted Virtual-Time Scheduling and Launch-Boundary Preemption ([`turns.rs`](../../crates/api/src/qwen4engine/turns.rs))

- Requests are classified into `Interactive` or `Background` via `x-astral-priority` or Codex's `x-openai-subagent` header (`ASTRAL_SCHED=1`).
- `Turns` tracks virtual GPU time `vt[class]` weighted by `ASTRAL_Q4_SESSIONS_SHARE` (counting prefill launches at `0.5×` weight because clients see no tokens until prefill finishes) and equalizes `vt` when a class goes idle so sleeping classes accumulate no credit burst.
- Before every `tmax` (`4,096`-token) prefill launch, [`Prefill::launch`](../../crates/api/src/qwen4engine/rounds.rs) checks cancellation and `gate(job, tokens_left)`: a `60K`-token cold background prefill yields at the next launch boundary (`~0.3 s` granularity), keeping a `2K` interactive request's TTFT at **`0.228–0.259 s`** (`+50–60 ms` over solo) instead of waiting **`3.39–3.55 s`** behind head-of-line blocking.
- Between turns, `move_along` paces asynchronous host-to-device / device-to-host block transfers (`ASTRAL_Q4_SESSIONS_MOVE` MiB per `8 ms` round) on dedicated `copy` and `back` CUDA streams so restores overlap active decoding.

---

## 7. Inkling 2 Mini Looped MoE Engine on `sm_89`

Inkling 2 Mini (`26.4B` parameters, `128` experts per layer, `top-8`, `17.63 GB` `UD-Q4_K_XL` GGUF or native safetensors) exercises a completely different execution geometry: `24` physical weight layers applied **`48` times per token** (`prelude` `0..5`, `core` `6..17` looped `R = 3` passes, `coda` `18..23`), with per-pass KV caches (`48` slots = `8` global + `40` sliding-window `SWA`), 4-site short causal convolutions (`19,968` `F32` values/slot ≈ `3.8 MB/sequence`), attention-residual bank mixing, learned relative-position biases (no RoPE), and rank-64 cross-pass `MessageGate` controllers with signed `gain` and `forget` projections.

Key `sm_89` architectural mechanisms implemented in [`crates/model/src/inkling.rs`](../../crates/model/src/inkling.rs) and [`crates/kernels-src/cu/inkling.cu`](../../crates/kernels-src/cu/inkling.cu):

1. **8K → 205,824-Token Single-Card Context (`SWA` Rings + `FP8` Global KV):**
   - Wrapping the `40` sliding-window slots (and DSpark's `2` SWA draft layers) into circular buffers of `n_swa + max(tmax, 8)` rows (`3,072` rows at `tmax = 2,048`) lifted context capacity from `8,192` to `132,096` tokens (`bit-identical` within `8K`, `0.6–0.7%` decode cost).
   - Quantizing the `8` full-attention global slots to `FP8 (E4M3)` with per-`(position, kv_head)` `f32` scales (`amax / 448`, `ASTRAL_KV8=1`) extended single-card capacity to **`205,824` tokens** (`22,496 MiB` plain peak; `23,564 / 24,048 MiB` with DFlash2 / DSpark drafts) at a teacher-forced `128K` KL of `0.0047` (`1.4×` F16's own chunk-size noise, zero flips at margin `≥ 0.5`).
2. **In-Flight Load Diagnosis & 4-Row Shared Verify Attention:**
   - Initial `FP8` global KV decode at `128K` ran only `+3.3%` faster than `F16` (`0.52 TB/s` vs `0.93 TB/s`). Timing-only kernel variants proved `E4M3` unpacking took only `4%`; the kernel was **starved of loads in flight** because 4-byte `FP8` loads carried half the bytes of 8-byte `F16` loads. Doubling to **`8` keys per warp per round** cut a `128K` global visit from `530` to `404 µs` (`87.7 → 99.6 tok/s` at `128K`, `74.4 → 84.2 tok/s` at `200K`; `16` keys spilled and slowed to `897 µs`).
   - Sharing `1` global KV load across **`4` verify rows per block** (`ASTRAL_ATTN_ROWS=4`) while preserving 1-row reduction order lifted `200K` DFlash2 (`k = 7`) decode from **`141.2` to `192.5 tok/s`** (`102.6 → 131.2 tok/s` for DSpark) with **bit-identical** verify logits.
   - Routing `1`-token plain decode through the `1`-row verify path (`T45`) both accelerated `131K` plain decode (`73.9 → 87.7 tok/s`) and made speculative greedy output **token-for-token identical** to plain greedy decode.
3. **1-Wave Single-Row NVFP4 Expert Kernel (`ASTRAL_NVFP4_ITEMS1=1`) & `K22` Prefill Pipeline:**
   - Bandwidth decomposition showed Inkling's `201,024`-row LM head already ran at `945 GB/s` (`99.9%` of measured ceiling), whereas `NVFP4` experts ran at `761 GB/s` because the 8-row grouped kernel used `80` registers (`1.5` waves on `128` SMs). Specializing a `1`-row accumulator form at `56` registers (`6` warps/block, `1` full wave) lifted `1K` plain decode `147.0 → 151.4 tok/s` (bit-identical).
   - On `sm_89`, `2–8`-row `Q8_0` verify/draft products dispatch to `dp4a` (`ASTRAL_SMALL_DP4A=1`, lifting DSpark `173.9 → 206.3 tok/s`, `2.28×` `llama.cpp`), while `1`-row decode stays on tensor cores because `dp4a` decode drifted past the `num-3` hold-out KL gate (`max KL ratio 3.55 > 2.0`).
   - Prefill graph reuse (`K24`), global KV prefetch (`−9.72%`), wider `mma4` MoE tiles (`−4.66%`), and `F16`-accumulated `FP8` attention (`−4.58%`) reduced `130,944`-token prefill from **`29.2 s` to `19.2 s`**.
4. **Loop Dynamics Tooling (`ASTRAL_PASSES=R` and `astral trace`):**
   - Native support for `1..10` loop passes and bit-identical read-only forward probes ([`docs/trace.md`](../trace.md)) established that variable-loop checkpoints (`TML-d24-varloop-research`) tolerate 2-pass prefill within self-noise (`KL 0.00187 / 0.00161` at `8K / 32K`, `0` high-confidence flips), whereas fixed-3-pass `Inkling-2-Mini` exceeds KL limits by `4.6–12.4×` when truncated to 2 passes — even though the varloop checkpoint exhibits stronger negative adjacent-pass update cosine (`99.7% cos < 0`, median `−0.456` vs `57.4%`, median `−0.029`).

---

## 8. Numerical Contracts, Symbolic Fault Simulation, and Production Governance

### 8.1 Three-Tier Numerical Gate Hierarchy

Every optimization is classified before implementation into one of three numerical contracts:

1. **Tier 1 — Bit-Identical (`Class A`):** memory layout, `cp.async` staging, CUDA graphs, VMM paging, `Lazy` deferred recurrent commit, `SAMPLE_SEL` GPU candidate filtering, and small-kernel fusions must produce **identical logit bits, output tokens, and continuable recurrent state**. Two foundational fixes made bit-identity meaningful: replacing non-deterministic `atomicAdd` split-K reductions with fixed-order workspace reduction (`+16 MiB` workspace, `0%` cost at `≥ 128` tokens) and unifying GEMV summation order across all widths `1..8` (previously a `~1e-7` order difference amplified across `40` layers left Layer-39 QSA top-k positions only `34.7%` identical at `T = 1` vs `T > 1`).
2. **Tier 2 — Reference Self-Noise (`num-3`):** finite-precision reorderings (such as F16 attention accumulation or `FP8` global KV) are judged against the reference engine's own batch-size variance (`llama.cpp` `-ub 512` vs `-ub 1`) on paired positions rather than arbitrary absolute logit thresholds (which `llama.cpp` itself violates on `19.4%` of positions, or which fail on `3e-6`-probability tail tokens). Astral's prefill-vs-step divergence measures **`0.36–0.87×`** `llama.cpp`'s own batch-vs-step noise.
3. **Tier 3 — Paired Task Non-Inferiority (`Class B`):** lossy format or precision changes (`IQ3_S` experts, `6-bit` dense/draft, `INT8` expert activations, `F16` prefill residual streams, hybrid LM head) must pass paired `420`-item greedy (`~86%` base accuracy) and `105`-item thinking (`~91%` base accuracy) task sets plus real streaming HTTP client gates.
4. **Negative controls for verification tools themselves:** after catching `selftest` multiplying all-zero `F16` activation planes, `max()` silently skipping `NaN`, and summary scripts accepting missing arms, every new self-test and gate includes mandatory failing mutations (e.g., unwritten planes, non-finite injections, reverted bug regressions).

### 8.2 CPU Symbolic Residency and Fault-Injection Simulator ([`crates/api/src/qwen4engine/sim.rs`](../../crates/api/src/qwen4engine/sim.rs))

Concurrency bugs across `BlockPool`, `HostTier`, `PrefixCache`, and `verify_shares` occur on rare eviction and error paths. `sim.rs` compiles `residency.rs` and `prefix.rs` a **second time on CPU without a GPU**, replacing K/V blocks and recurrent buffers with exact symbolic token-provenance vectors (`GARBAGE = u32::MAX` on unmapped blocks):

- Any continuation that reads another conversation's K/V or recurrent history, any DMA from/to a released extent, or any leaked VMM block / host chunk aborts immediately.
- Across **`3,000` random seeds (`487,286` requests, `1,236,201` merged verify rounds, and `198,196` injected map/copy failures)**, zero cross-conversation state corruption or memory leaks occurred — and the harness uncovered a real host-memory leak on failed D2H demotion (`c0ab882`).

### 8.3 Preset Consolidation, Dead-Code Pruning, and HTTP Security Hardening

- **Immutable versioned preset ([`crates/core/src/settings.rs`](../../crates/core/src/settings.rs)):** `120` scattered production environment variables were consolidated into `--preset qwen4-rtx4090@1` (`114` locked values + machine paths, `ctx = 206,848`, `tmax = 4,096`). At startup, `serve-qwen4` validates every `ASTRAL_*` variable against `SETTINGS` (an exhaustive unit test verifies `SETTINGS` matches every reader in the Rust tree), checks ranges, file existence, and the `NEEDS` dependency graph, and refuses to boot on typos or dead flags.
- **Disassembly-verified kernel pruning (`1e6e59b`, `c0ab882`):** `28` superseded opt-in kernel variants (`−3,343` net lines) were removed after verifying that all `321` functions across the compiled GPU modules disassembled identically before and after.
- **Serving boundary hardening (`cf43a80`, `535540a`):** binds `127.0.0.1` by default; enforces `Host`-header allowlisting (`403` against browser DNS-rebinding attacks); isolates shared prefix caches per tenant via `cache_salt` or `ASTRAL_CACHE_PER_CLIENT=1` and removes tokenizer-cache timing side channels from `/tokenize`; clears the draft context ring on conversation reset; bounds HTTP bodies (`8 MiB` each, `64 MiB` in flight, `16 KB/s` minimum read rate), headers, and tool schemas (`4 MiB`); and falls back to raw `arguments` text when Qwen4 copies unescaped `</parameter>` markup so coding agents can self-correct instead of aborting with HTTP `500`.

---

## 9. Closed Paths and `sm_89` Empirical Boundaries

Across the 10-month engineering log, **55 tested or upper-bounded ideas were closed** and **29 pre-implementation performance predictions realized a median of only `58%` of their predicted gain** (whereas `5 / 9` memory predictions landed within `3%`). Recording the closed boundaries prevents repeating dead ends on `sm_89`:

| Closed Direction | Measured `sm_89` Evidence | Why It Failed / Was Not Adopted |
|---|---|---|
| **Persistent megakernel / massive decode launch fusion** | CUDA Graph boundary = `0.78 µs` vs persistent grid sync `0.63–0.64 µs` (`0.15 µs` delta); `ROUTER_FUSE` removing `80` launches saved only `30–60 µs`; union GPU idle inside decode graph is only `75 µs/step` (`1.5%`) | Upper-bounded at `≤ 3.5%` (`< 0.2 ms/step`), below the `10%` engineering threshold for multi-week megakernel complexity |
| **Fusing 6-bit weight unpack inside INT8 prefill GEMM** | `32K` prefill `+1.8%` slower, `200K` `+2.1%` slower (`16,001 → 16,340 ms`) | Unpacking once per launch into a buffer adds only `0.4–0.6%` while keeping the inner tensor-core MMA loop register-clean |
| **Wider prefill chunks (`--tmax 8192` on Qwen4, `4096` on Inkling)** | Cold prefill `3.5–6.8%` faster | Extra workspace (`~1.23 MiB/tok` on Qwen4, `+1.35 GiB` on Inkling) either exceeds `24 GiB` or starves VRAM session parking (`+15 s` penalty after every subagent) |
| **Qwen4 multi-pass loop adapter (`T3`)** | Thinking tokens `−9%` to `−16%`, but per-token latency `1.9×` slower → total wall clock **`+72%` to `+75%`** (`121` vs `659 tok/s` equal-compute) | Extra loop passes cost far more wall time than shorter chains of thought save |
| **Oracle / block-sparse KV skipping on Inkling (`128K`)** | Retaining `50%` of blocks even with an **oracle** selector still lost up to `0.37` attention mass | Safe zero-loss history skipping on Inkling's global layers is `0` blocks; solved via `FP8` global KV instead |
| **Adaptive block-judged draft length (`BLOCK_JUDGE`) & tail re-ranking** | Best of `36` offline settings `+1.20%`, live `+0.36–0.53%`; SoloSpec-style tail re-selection (`0.03 ms`) cut acceptance to `33–37%` and slowed `200K` `ms/tok` | `ASTRAL_Q4_DRAFT_FLOOR=0.35` is flat across `0.30–0.45`; extra draft heuristics lie inside run-to-run noise |
