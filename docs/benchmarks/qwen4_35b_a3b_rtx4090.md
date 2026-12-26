# Benchmarks: Qwen4-35B-A3B on RTX 4090

> **Language / 语言:** **English** · [简体中文](qwen4_35b_a3b_rtx4090.zh-CN.md)

One RTX 4090 (24,564 MiB, PCIe Gen3 x16, driver 610.57.04) on a 16-core Xeon Silver 4216 host
(62.46 GiB RAM, no swap). Unless marked multi-session below, figures are single-stream: one request
at a time. Measurements were taken between 2026-12-13 and 2026-12-25 with production stopped for the
kernel and gate runs; each figure links to its record in the [lab ledger](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/README.md)
(Chinese). For the underlying memory layout, VMM block pool, kernel dispatch boundaries, and `Lazy`
speculative engine, see the [RTX 4090 Architecture, Kernels, and Systems Report](../design/rtx4090-architecture-and-systems-report.md).

![Qwen4 204.8K Cold Prefill Trajectory and 200K Verify Row Scaling](../assets/diagrams/qwen4_prefill_and_verify.svg)

## Configuration

| | |
|---|---|
| Configuration, tokenizer, embeddings, PLE, dense weights | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) `7d83fac` |
| Dense layers | Q8_0, converted at load (`ASTRAL_Q4_DENSE=q8`); the Gated DeltaNet, sparse-attention, shared-expert and PLE groups limited to six bits and stored packed (`ASTRAL_Q4_DENSE_LOW`, `ASTRAL_Q4_DENSE_Q6`) |
| Attention projections | the 130 BF16 tensors of [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) `b4be5d4` (`ASTRAL_Q4_OVERLAY`) |
| Routed experts | IQ3_S from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) `44ffdcf` (`ASTRAL_Q4_EXPERTS_GGUF`) |
| K/V cache | FP8 (`ASTRAL_Q4_KV=fp8`) |
| Context | 206,848 tokens (`--ctx`); prefill launches of up to 4,096 tokens (`--tmax`) |
| Draft | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) `cb9d9b2` in Q8_0: blocks of 8, so up to 7 drafts verified per round, cut where the draft's probability falls below 0.35 |

[examples/qwen4_rtx4090_serve.sh](../../examples/qwen4_rtx4090_serve.sh) starts today's production settings, the
preset `qwen4-rtx4090` (`astral settings qwen4-rtx4090` prints them). They have moved on since the figures below: up to four
requests in turns on one K/V pool with merged verify rounds, fewer launches a round, and the draft in six bits. Production runs
them with a draft retrained on its own traffic, which is not published; the script takes the public draft.
The kernels measured below are those of fork `4fdf4bf`. The commits after it up to `cc8ebbd` changed
sessions, scheduling and the API, not the kernels; the host-memory tier's gate measured
single-session prefill, decode and time to first token within 0.3% of the build before it
([record](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_hp_20261217/README.md)).

Since 2026-12-19 production also sets `ASTRAL_Q4_Q6MMA_PIPE=1` (fork `9f075d4`), which pipelines
the six-bit verify GEMVs of the small dense matrices (Gated DeltaNet and attention outputs, the
shared expert) with cp.async. The output bits are the same: on a 549-request set (long-document
questions, 420 greedy tasks, 105 thinking tasks) every output was identical, and a speculative
round took 8.579 ms against 8.807 ms (−2.6%; −2.7% on the greedy tasks, −0.8 to −1.0% on the
long-document questions, which accept fewer drafts per round), with cold prefill unchanged ([record](https://github.com/lkyprogramer/CodexGame/blob/2d55e9c6c3677e2e322a44a44aed0a7d180f475e/ledger/tools/q4/results/q4_v1_20261218/README.md)). The tables below predate it.

Since 2026-12-21 production also sets `ASTRAL_Q4_SAMPLE_SEL=1` (fork `b0399f7`). Sampled requests
(temperature above 0, which the release's defaults give chat requests) used to find their candidate
tokens with one GPU block per row, cut them to top_k by bisecting on the host with up to four launches,
and copy each row back on its own: about 0.36 ms of each round. Five kernels with 64 blocks per row
now find the candidate count and the exact k-th largest logit on the GPU and write the candidates
packed, with one synchronization and two copies. The host keeps its sort and cut, so the output bits
are the same: 102 replayed pi requests at xhigh effort gave identical tokens, and a speculative round
took 7.825 ms against 7.990 ms (−2.07%, 95% interval −1.9 to −2.2%); on the 549-request set every
output was identical, the thinking tasks −1.7% per round, the greedy tasks unchanged (they do not
sample) ([record](https://github.com/lkyprogramer/CodexGame/blob/2d43fa06eee381d4bf549c724b695796d5c66d81/ledger/tools/q4/results/q4_s4a_20261221/README.md)).

## Decode

Speculative decoding with DFlash2. Decode time per generated token, taken from the server's own
measure of each answer:

| Workload | Context | ms/token | tok/s | Tokens per round |
|---|---|---|---|---|
| 12 questions on a document, 2 rounds, greedy, 256 tokens each | 32,768 | 3.368 | 297 | 2.27 |
| The same at 204,800 tokens | 204,800 | 3.647 | 274 | 2.13 |
| Synthetic reasoning tasks, greedy and thinking (444 requests, 406K tokens) | short | 1.471 | 680 | – |
| A real pi coding session (main session, median) | growing | – | 299 | – |

Sources: the first three rows are the deployed arm of the HX53 gate ([verdict](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/hx53/verdict.txt)),
the last is the multi-session gate ([record](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_hp_20261217/README.md)), where pi sent its own
sampling settings. Tokens per round counts the accepted drafts plus the one token the verify pass
adds. Acceptance depends on the text, so throughput does too: a round costs 7.6–7.7 ms at these
contexts whether its drafts are accepted or not.

Without a draft, greedy, on the serving path (argmax on the GPU): three texts after an 8,192-token
document and one after 204,800 tokens ([record](https://github.com/lkyprogramer/CodexGame/blob/85da2311a46b39cda8f2d457aeaef23d3cd2ea91/ledger/tools/q4/results/q4_l1_20261213/w59/summary.txt), arm O, the
production build):

| Context | ms/token | tok/s | Bandwidth floor | Share of the floor |
|---|---|---|---|---|
| 8,192 | 4.29–4.39 | 228–233 | 2.985 ms | 68–70% |
| 204,800 | 4.85 | 206 | 3.251 ms | 67% |

The floor is the bytes one step has to read at the card's measured read bandwidth (945.9 GB/s):
2.666 GB of weights in the deployed formats, 0.126 GB of Gated DeltaNet state, the f32 index keys
(0.010 GB at 8,192 tokens, 0.262 GB at 204,800) and the FP8 K/V of the 2,048 kept positions
(0.021 GB) ([byte census](https://github.com/lkyprogramer/CodexGame/blob/85da2311a46b39cda8f2d457aeaef23d3cd2ea91/ledger/tools/q4/results/q4_limit_gap_20261218/README.md)).

These figures replace the 4.95 / 5.42 ms (202 / 184 tok/s, 72% / 67%) first published here. Those
were the wall clock of the `qwen4-prof` tool, which copies the logits to the host and takes the
argmax on the CPU (about 0.64 ms per token that serving does not spend,
[record](https://github.com/lkyprogramer/CodexGame/blob/85da2311a46b39cda8f2d457aeaef23d3cd2ea91/ledger/tools/q4/results/q4_l1_20261213/w63/README.md)), set against a byte census taken before the hybrid
LM head and the six-bit dense groups.

## Prefill

| | Tokens | Time | tok/s |
|---|---|---|---|
| Cold request over HTTP, to the first token | 32,768 | 2.50 s | 13.1K |
| Cold request over HTTP, to the first token | 204,800 | 16.19 s | 12.6K |
| Kernel time of a cold 204,800-token prefill | 204,800 | 15.79 s | 13.0K |
| Appending 8,192 tokens to a 204,800-token session | 8,192 | 0.672 s | 12.2K |
| Next question on the same 204,800-token document (prefix reused), to the first token | – | 77 ms | – |

Sources: HX53 ([verdict](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/hx53/verdict.txt)) for the HTTP rows, window 60
([record](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/w60/README.md)) for the kernel rows. The HTTP times include
tokenization.

## Sessions

A coding agent alternates a long main session with subagents. The server keeps the sessions it
switches away from: in a VRAM reserve (`ASTRAL_Q4_PARK`), then in pinned host memory
(`ASTRAL_Q4_HOST_PARK`). From the multi-session gate (one long main session with subagents,
time to first token; [record](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_hp_20261217/README.md)):

| | p50 | p95 | max |
|---|---|---|---|
| Main session after subagent turns, resumed from VRAM | 86 ms | 99 ms | 103 ms |
| Subagent coming back, restored from host memory | 135 ms | – | – |
| The same, recomputed (host tier off) | 1,595 ms | 2,365 ms | – |

With real clients (one pi session and two Codex sessions taking turns), all 6 continuations
resumed from a parked copy, with a first token after 77–128 ms; only each Codex session's first
request (9K and 114K tokens) was computed cold.

### Prefix checkpoints, VMM block pool, and merged multi-session verify (2026-12-22 to 12-24)

Because Gated DeltaNet updates its 30 recurrent states in place, editing or retrying an earlier turn
cannot slice K/V in place. The production preset `qwen4-rtx4090@1` combines four host checkpoint
anchors with a long-message tokenizer cache and a `5,120 MiB` CUDA VMM `2 MiB` block pool
(`ASTRAL_Q4_KVPOOL=5120`, `ASTRAL_Q4_SESSIONS=4`, `ASTRAL_Q4_LAZY=1`, `ASTRAL_Q4_MERGE=8`):

| Workload / operation (`200K` context unless noted) | Before | Preset `qwen4-rtx4090@1` | Source |
|---|---|---|---|
| Appending tool output / follow-up (long-text tokenizer cache) | `379 ms` | **`53 ms`** TTFT | `v3.0.347` (`HX8`) |
| New conversation sharing tool definitions (`ASTRAL_Q4_PREFIX_FIRST=1`, `360` pi requests) | `277 ms` (`111/360` misses) | **`78 ms`** median TTFT (`8/360` misses) | [`q4_next24_20261224`](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_next24_20261224/README.md) |
| Growing session rewriting its last turn (prompt-end checkpoint) | `663 ms` (`8K` grid only) | **`89 ms`** TTFT | `v3.0.360` (`HX14`) |
| Editing the trailing user question (`end − 256` checkpoint + intra-tail split `≥ 64K`) | `667 → 292 ms` | **`108 ms`** TTFT | `v3.0.383` / `v3.0.391` (`HX26`) |
| Deep mid-history edit (`8,192`-token grid checkpoint) | `19,149 ms` (cold) | **`1,138 ms`** TTFT | `v3.0.344` (`HX5`) |
| Active session switch in VRAM (`BlockPool` slot swap vs D2D copy park) | `15–46 ms` (min `857 MiB` free) | **`0.6–0.9 ms`** + `1–8 ms` map (min **`1,543 MiB`** free) | [`q4_kv1_20261222`](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_kv1_20261222/README.md) |
| Main session decode speed alongside `1 / 2 / 3` active background sessions | `0.650 / 0.643 / 0.634×` solo (turn-by-turn) | **`0.91 / 0.81 / 0.82×`** solo (merged verify; `1.108×` 2-way, `1.305×` 4-way total) | [`q4_kv2_20261222`](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_kv2_20261222/README.md), [`q4_kv3_20261222`](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_kv3_20261222/README.md) |
| Interactive `2K` request arriving during a cold `60K` background prefill (`ASTRAL_SCHED=1`) | `3.39–3.55 s` | **`0.228–0.259 s`** TTFT (`+50–60 ms`, yields at `4,096`-tok launch boundary) | [`q4_sched_20261217`](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_sched_20261217/README.md) |

Additional post-12-21 round improvements in `qwen4-rtx4090@1` (measured individually on paired pi
replays; the full `32K / 204.8K` document panel above was not re-run after them, so percentages are
not multiplied together):

- **Small-kernel verify fusion (`IDX_FUSE`, `GDN_FUSE`, `ATTN_FUSE`, fork `2e0310c`):** `102/102`
  replayed pi requests bit-identical, **`7.512 → 7.366 ms/round` (`−1.94%`)** ([record](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_next24_20261224/README.md)).
- **6-bit tensor-core DFlash2 draft (`ASTRAL_Q4_DRAFT=q6` + `DRAFT_ATTN_TC` + `DRAFT_FUSE` + `DRAFT_PAR`):**
  proposal median **`1.05 → 0.70 ms`** with `3.648 → 3.646` kept tokens/round on held-out text
  ([record](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_next24_20261224/README.md)).
- **Traffic-adapted draft distillation (private weights, not distributed):** on a held-out full day
  of same-user pi sessions (`174` requests), decode `ms/token` dropped **`3.106 → 2.555 ms` (`−17.7%`,
  joint with `KV-3`)**, and a second retraining + 6-bit pass measured **`0.911×` `ms/token`** across
  `360` requests (`0.905×` on `170` unseen sessions); on a distinct `102`-request task mix, round
  time changed by only `−3.6%` (`95% CI [−8.3%, +1.2%]`) ([record 1](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_draftft_20261222/README.md),
  [record 2](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_next24_20261224/README.md)). Public examples use the released DFlash2 weights.

## Same-card reference

NInfer, another engine for this model, reports on an RTX 4090 (its author's figures, not run
here; [record](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/w33/README.md)): greedy decode without a draft at 3.73 ms/token
for short contexts and 4.17 ms at 127K tokens, with experts from the same IQ3_S family; prefill
about 10.6K tok/s at 33K tokens with UD-IQ4_XS. Run on this card, it decodes at 3.79 / 3.85 / 4.08 ms per token at 8K / 32K / 128K
tokens, 12–13% faster than plain decode here. It reads fewer weights per step (2.34 GB against 2.67 GB here): the
hyper-connection matrices, Q8_0 there and BF16 here, are the largest single part of the gap. Prefill is faster here. Seppia, a third engine, reports 3.94 ms per token for short contexts
and 4.36 ms at 224K tokens without a draft (UD-IQ4_XS experts), and a cold prefill of 17,752 tok/s
at 224K tokens, 1.4 times the rate here ([its README](https://github.com/sfumato-ai/seppia);
[comparison](https://github.com/lkyprogramer/CodexGame/blob/85da2311a46b39cda8f2d457aeaef23d3cd2ea91/ledger/tools/q4/results/q4_limit_gap_20261218/README.md)).

## Quality gates

Each kernel change went into production only after a gate against the build before it: greedy
outputs equal token for token, or, for changes that move the numerics, no loss on a 420-item
greedy set and a 105-item thinking set, plus long-context and HTTP checks. The last kernel change
(HX53) passed with 366 against 358 greedy items and 94 against 97 thinking items, inside the
preset bound ([record](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/hx53/README.md)).
