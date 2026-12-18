# Benchmarks: Qwen4-35B-A3B on RTX 4090

One RTX 4090 (24,564 MiB, PCIe Gen3 x16, driver 610.57.04). Requests run one at a time: there is no
batching across requests, so every figure is single-stream. The measurements were taken between
2026-12-13 and 2026-12-17 on the production configuration, with production stopped for the
kernel and gate runs; each figure links to its record in the [lab ledger](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/README.md)
(Chinese).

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

[examples/qwen4_rtx4090_serve.sh](../../examples/qwen4_rtx4090_serve.sh) sets the full environment.
The kernels are those of fork `4fdf4bf`. The commits after it changed sessions, scheduling and
the API, not the kernels; the host-memory tier's gate measured single-session prefill, decode
and time to first token within 0.3% of the build before it
([record](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_hp_20261217/README.md)).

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

Without a draft, from the command line, wall clock per step without a profiler (3 runs each,
[record](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/w63/README.md)):

| Context | ms/token | tok/s | Bandwidth floor | Share of the floor |
|---|---|---|---|---|
| 8,192 | 4.95 | 202 | 3.55 ms | 72% |
| 204,800 | 5.42 | 184 | 3.65 ms | 67% |

The floor is the bytes one step has to read at the card's measured read bandwidth (945.9 GB/s):
3.234 GB of weights, 0.126 GB of Gated DeltaNet state, and at 204,800 tokens about 0.09 GB of
index keys and selected K/V ([byte census](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_21f_20261209/byte_census/README.md)).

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

## Same-card reference

NInfer, another engine for this model, reports on an RTX 4090 (its author's figures, not run
here; [record](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/w33/README.md)): greedy decode without a draft at 3.73 ms/token
for short contexts and 4.17 ms at 127K tokens, with experts from the same IQ3_S family; prefill
about 10.6K tok/s at 33K tokens with UD-IQ4_XS. Plain decode here is about 25% slower, partly
because a step reads more bytes (3.23 GB against the author's 2.8 GB); prefill is faster here.

## Quality gates

Each kernel change went into production only after a gate against the build before it: greedy
outputs equal token for token, or, for changes that move the numerics, no loss on a 420-item
greedy set and a 105-item thinking set, plus long-context and HTTP checks. The last kernel change
(HX53) passed with 366 against 358 greedy items and 94 against 97 thinking items, inside the
preset bound ([record](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/hx53/README.md)).
