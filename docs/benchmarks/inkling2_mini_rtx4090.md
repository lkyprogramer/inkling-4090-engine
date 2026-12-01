# Benchmarks: Inkling 2 Mini on RTX 4090

Single-stream decode on one RTX 4090 (PCIe Gen3 x16, driver 610.57.04), 2026-11-26.

## Method

- Model: unsloth `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf` for both engines. Draft:
  Astral uses the native `mtp.safetensors`; llama.cpp uses `dspark-Inkling-2-Mini-Q8_0.gguf`.
- Prompts: the 32 prompts of `bench/serving/prompts_set_a.json` and `prompts_set_b.json`,
  rendered with the chat template by Astral's `/tokenize` and sent as the same token ids to
  both servers (the tokenizer check shows llama.cpp produces the same ids).
- Requests: streaming `/v1/completions`, 512 tokens, greedy, `ignore_eos`, one at a time,
  context 8,192. One unrecorded warm-up, then 5 repetitions of all 32 prompts per configuration.
- Decode tok/s is `(tokens − 1) / (last chunk − first chunk)`; per prompt the median over the
  5 repetitions, then the mean over prompts. Paired speedups are equal-weight geometric means
  with a 95% case bootstrap ([`paired_stats.py`](../../bench/llamacpp_compare/paired_stats.py)).
- llama.cpp b12751 (`532d674`), `llama-server -ngl 99 -fa on -c 8192 -np 1`; DSpark with
  `--spec-type draft-dspark --spec-draft-n-max 3` or `6`.
- Memory clock 10,251 MHz for almost all samples; GPU temperature at most 74 °C.

## Results

| Configuration | Decode tok/s | Range over prompts | TTFT p50 | ITL p50 / p95 |
|---|---|---|---|---|
| **Astral, no draft** | **143.1** | 143.0–143.3 | 90 ms | 7.01 / 7.05 ms |
| **Astral, DSpark** (adaptive, k ≤ 6) | **173.9** | 141.0–270.7 | 99 ms | 0.21 / 14.4 ms |
| llama.cpp, no draft | 74.7 | 74.6–74.9 | 197 ms | 13.2 / 13.4 ms |
| llama.cpp, DSpark k = 3 | 90.5 | 75.8–120.9 | 176 ms | 0.07 / 26.3 ms |
| llama.cpp, DSpark k = 6 | 86.3 | 65.1–135.8 | 180 ms | 0.05 / 33.1 ms |

| Paired comparison | Speedup (95% CI) |
|---|---|
| Astral vs llama.cpp, no draft | 1.92× (1.914–1.916) |
| Astral DSpark vs llama.cpp DSpark k = 3 | 1.91× (1.87–1.95) |
| Astral DSpark vs Astral no draft | 1.20× (1.14–1.27) |
| llama.cpp DSpark k = 3 vs llama.cpp no draft | 1.20× (1.15–1.26) |

### Update, 2026-11-27: small batches on dp4a

Same method and prompts; llama.cpp was not re-run (same binary and file).

- Fork `3f5a49d` moved the fused decode projections to dp4a on sm_89: 156.6 tok/s without a
  draft and 172.4 with DSpark. That default was taken back because decode then drifts further from
  prefill than the hold-out check allows (num-3 on set B, step vs decode, largest KL 0.082 against
  0.023 for llama.cpp's own -ub 1 vs batch). `ASTRAL_DECODE_DP4A=1` still selects it.
- Now: decode on tensor cores as before, and the Q8_0 products of 2–8-token passes (DSpark verify
  and draft, including the 201,024-row LM head) on dp4a, where the tensor-core kernel read the
  head at about 390 GB/s.

| Configuration | Decode tok/s | Range over prompts | TTFT p50 | ITL p50 / p95 |
|---|---|---|---|---|
| **Astral, no draft** | **142.0** | 141.9–142.0 | 91 ms | 7.07 / 7.10 ms |
| **Astral, DSpark** (adaptive, k ≤ 6) | **206.3** (was 173.9) | 166.3–313.5 | 91 ms | 0.11 / 12.5 ms |

Astral DSpark vs Astral no draft: 1.44× (95% CI 1.37–1.52), up from 1.20×. Against llama.cpp's
DSpark (k = 3, 90.5 tok/s, earlier run): 2.28× by the means (not paired). The verify rows and the
greedy text change at near-ties, which moves the acceptance per prompt.

With a draft, several tokens arrive in one chunk, so the ITL percentiles mix near-zero gaps
with whole verification rounds. The DSpark gain here (1.20×) is below the 1.36× reported for
H100 upstream; acceptance is low on the reasoning-heavy openings of these prompts (14–49% of
drafts accepted in a 16-prompt `spec-generate` run). That gap is not analysed yet.

### Update, 2026-12-01: long contexts, fork `cbfeb12`

Greedy, single stream, one RTX 4090 (driver 610.57.04). Prompts are slices of one fixed token stream;
128 new tokens (256 from 131K on). Medians of 3 alternating runs against a rebuild of `6ae0d2b`
(that build is not the binary of the earlier long-context figures, so only these pairs compare).
Every speculative run matched the greedy text of the plain decode (DFlash2 k = 7, DSpark k = 6).
130,944 and 204,800 tokens use the KV8 cache (the default for long sessions; set explicitly at
130,944), and peak memory is read with the DFlash2 draft loaded.

| Context | Plain | DFlash2 k = 7 | DSpark k = 6 | Cold prefill (plain) | Peak memory, DFlash2 |
|---|---|---|---|---|---|
| 1,000 | 147.7 | 418.3 | 356.1 | 0.195 s | 19,558 MiB |
| 32,768 | 125.9 | 202.8 | 193.8 | 5.54 s | 21,262 MiB |
| 65,536 | 110.1 | 255.2 | 205.3 | 12.10 s | 22,292 MiB |
| 122,624 | 90.2 | 213.2 | – | 26.0 s | 24,062 MiB |
| 130,944 (KV8) | 99.8 | 148.6 | 117.9 | 29.9 s | 22,368 MiB |
| 204,800 (KV8) | 84.5 | 181.4 | 138.3 | 55.35 s | 23,566 MiB |

Versus the rebuilt `6ae0d2b` in the same window: plain decode +0.3% to +0.7%, cold prefill −10% to
−15% (32K and longer), mixed load (T21 burst, DFlash2 + DSpark, 40 requests) 264.1 vs 260.1 tok/s. Speculative tok/s
at 32K, 64K and 131K are not comparable between the two builds: the drafts accepted different text
(DSpark at 130,944: 85 rounds against 76). Prefill capture, instantiate and destroy are 2.9% of a
cold 32K prefill and 1.8% at 204,800 (nsys API trace, which adds about 1%).
