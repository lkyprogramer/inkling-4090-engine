# Changelog

All notable changes to Astral Inference Server are documented here.

## [Unreleased] — inkling-4090-engine fork

Changes in this fork on top of upstream `49a0a2b`.

### Added

- `astral serve-qwen4 --preset qwen4-rtx4090[@1]`: the production settings as one versioned set of 114 values. A variable of the environment goes before the preset's, an empty one takes it away; paths come from the environment. `astral settings [<preset>]` lists every `ASTRAL_*` variable with the values it takes, or a preset's values.
- `serve-qwen4` checks its settings before it loads anything and reports all that is wrong at once: names nothing reads, values out of range, variables that do nothing without another one, missing files. Such an environment started the server before.
- Qwen4-35B-A3B (`qwen4_moe`) on the RTX 4090: `astral serve-qwen4 <dir> (--draft <dir> | --no-draft)`, `astral qwen4-inspect`, an f64 CPU reference transcribed from transformers, and sm_89 kernels for the Gated DeltaNet, indexed sparse attention, MoE, per-layer embedding and hyper-connection layers. Dense layers in Q8_0 (`ASTRAL_Q4_DENSE=q8`; six bits packed for the groups in `ASTRAL_Q4_DENSE_LOW` with `ASTRAL_Q4_DENSE_Q6`), routed experts from an IQ GGUF (`ASTRAL_Q4_EXPERTS_GGUF`), tensors replaced from an overlay (`ASTRAL_Q4_OVERLAY`), FP8 K/V (`ASTRAL_Q4_KV=fp8`), contexts up to 206,848 tokens, DFlash2 speculative decoding with drafts cut at a probability floor (`ASTRAL_Q4_DRAFT_FLOOR`) and prompt lookup (`ASTRAL_Q4_LOOKUP`). On one RTX 4090: decode 297 / 274 tok/s with the draft at 32K / 200K tokens, 228–233 / 206 tok/s without it at 8K / 200K, cold prefill of 200K tokens in 16.2 s; see [docs/benchmarks/qwen4_35b_a3b_rtx4090.md](docs/benchmarks/qwen4_35b_a3b_rtx4090.md) and [examples/qwen4_rtx4090_serve.sh](examples/qwen4_rtx4090_serve.sh).
- Qwen4 verify rounds of 3 to 8 tokens pipeline the six-bit tensor-core GEMVs of matrices with fewer than 256 row blocks (Gated DeltaNet and attention outputs, the shared expert) with a four-stage cp.async staging of rows and inputs (`ASTRAL_Q4_Q6MMA_PIPE=1`, off by default). The per-row arithmetic is unchanged and the outputs are bit-identical. On one RTX 4090 a speculative round costs 2.6% less on a 549-request set (8.807 -> 8.579 ms).
- Qwen4 sampled requests find their candidate tokens on the GPU with 64 blocks per row, including the exact k-th largest logit for top_k, and write them packed, so a round needs one synchronization and two copies instead of a host bisection of up to four launches and one copy per row (`ASTRAL_Q4_SAMPLE_SEL=1`, off by default). The host sort and cut are unchanged and the outputs are bit-identical. On one RTX 4090 a sampled speculative round costs 2.07% less on 102 replayed pi requests (7.990 -> 7.825 ms).
- Qwen4 verify rounds of the rows kernels (`ASTRAL_Q4_LAZY=1`) run three groups of small kernels as fewer launches, each off by default and bit-identical: the attention index's segment top-k and its merge (`ASTRAL_Q4_IDX_FUSE=1`), a Gated DeltaNet visit's convolution, preparation and convolution state (`ASTRAL_Q4_GDN_FUSE=1`), and the sparse attention with its merge and gate (`ASTRAL_Q4_ATTN_FUSE=1`). On one RTX 4090, with all three, 102 replayed pi requests gave identical tokens and a speculative round costs 1.9% less (7.512 -> 7.366 ms).
- Qwen4 draft: matrices in six bits on the tensor cores (`ASTRAL_Q4_DRAFT=q6`), also the LM head rows of `ASTRAL_Q4_DRAFT_VOCAB`; and, for proposals of several conversations (`ASTRAL_Q4_LAZY_DRAFT=1`), attention on the tensor cores (`ASTRAL_Q4_DRAFT_ATTN_TC=1`), convolution with norm, the head preparations and the top-k in fewer or shorter launches (`ASTRAL_Q4_DRAFT_FUSE=1`, bit-identical), and the context rows on a stream of their own (`ASTRAL_Q4_DRAFT_PAR=1`, bit-identical). All off by default. Together a proposal takes 0.70 ms instead of 1.05 on one RTX 4090; six bits keep as many drafts as eight (3.646 against 3.648 tokens a round on the same held-out text). The target still judges every draft.
- Qwen4 shared prefix pool: of two ends of a prompt's leading system turns fewer than `ASTRAL_Q4_PREFIX_MIN` tokens apart, `ASTRAL_Q4_PREFIX_FIRST=1` (off by default) stores the first, which other conversations share, instead of the second, which may name the client's working directory. On 360 requests of pi sessions the ones that found nothing to reuse fell from 111 to 8, and a new session's first token from 270 to 77 ms (medians).
- Qwen4 sessions: prefix and checkpoint reuse across a session's turns (`ASTRAL_Q4_REUSE`); parking of the sessions switched away from in VRAM (`ASTRAL_Q4_PARK=<MiB>`) and in pinned host memory (`ASTRAL_Q4_HOST_PARK=<MiB>`, with `ASTRAL_Q4_DROP_LOAD_CACHE` to free the page cache of load-only files); a shared pool for the prompt's leading tool definitions and system messages (`ASTRAL_Q4_PREFIX_POOL`); `usage.prompt_tokens_details.cached_tokens` reports the reused prompt tokens.
- Qwen4 scheduling (`ASTRAL_SCHED=1`): requests ordered by class, cost and wait; `x-astral-priority: interactive | background` or Codex's `x-openai-subagent` sets the class, and a long background prefill gives way at a launch boundary.
- Qwen4 API: `POST /v1/responses`, the stateless part of the Responses API that Codex uses, and `GET /v1/codex/models` (`ASTRAL_RESPONSES=1`, `ASTRAL_CODEX_CATALOG=<file>`); `thinking_token_budget` / `thinking_budget` with a server default (`ASTRAL_Q4_THINKING_BUDGET`); the release's sampling defaults for chat requests that send none (`ASTRAL_Q4_DEFAULT_SAMPLING=1`); `max_tokens` clamped to the rest of the context (`ASTRAL_CLAMP_MAX_TOKENS=1`); one JSON line per request event (`ASTRAL_REQUEST_LOG=<file>`).
- Inkling 2 Mini decode runs the NVFP4 expert products (layers 0-19) with a one-row form of the grouped items kernel: one token routes each used expert once, so one accumulator does, and 6 warps per block with 56 registers fill an RTX 4090 in one wave (the 8-row form needs 80 registers: 1.5 waves). The per-row arithmetic is unchanged and the outputs are bit-identical. On an RTX 4090, decode 147.0 -> 151.4 tok/s at a 1,024-token prompt and 110.0 -> 112.4 at 65,536 (`ASTRAL_NVFP4_ITEMS1=0` restores the old kernel). `astral kbench nvfp4-items` compares the two.
- Inkling 2 Mini prefill replays the captured graph of a full block (`tmax` rows, flash path, MoE grouped on the GPU) instead of capturing, instantiating and destroying one per block; the key is the active draft and its load epoch, tail blocks and other paths are unchanged (`ASTRAL_PREFILL_REUSE=0` turns it off). Bit-identical prefill logits (f16 2,048–65,536, FP8 K/V up to 200,704) and identical served tokens and draft rounds across draft swaps, a disconnect mid-prefill and plain requests. On an RTX 4090, cold prefill 32K 5.568 → 5.490 s, 128K (FP8 K/V) 29.538 → 29.171 s, 200K 53.439 → 52.811 s.
- FP8 (e4m3) K/V for the 8 global slots of Inkling 2 Mini, one f32 scale per position and KV head (`ASTRAL_KV8=1`; always above 132,096 tokens): contexts up to 205,824 tokens (200K + 1,024). The FP8 split attention takes 8 keys per warp per round (it was bound by loads in flight with 4). On an RTX 4090: 2 GB less memory and +14% decode at 128K (87.7 → 99.6 tok/s), 200K prompt in 61.1 s and decode at 84.2 tok/s; see [docs/hardware/rtx4090.md](docs/hardware/rtx4090.md#fp8-global-kv).
- Inkling 2 Mini verify passes take 4 rows per attention block on the global slots (`ASTRAL_ATTN_ROWS`; 1 restores one row per block): each key is loaded once for those rows instead of once per row, and every row keeps the decode kernel's arithmetic, so the output is bit-identical. On an RTX 4090, DFlash2 (k = 7) after 200K tokens: 141.2 → 192.5 tok/s; after 128K with FP8 K/V: 99.8 → 121.8 (the commit message of b43c180 gives 128.9 → 215.4 and 79.9 → 117.7, which are wrong, see Fixed); see [docs/hardware/rtx4090.md](docs/hardware/rtx4090.md#verify-attention).
- `/v1/chat/completions`: `enable_thinking` (top level or in `chat_template_kwargs`) as in the official template: `false` means `reasoning_effort: "none"` unless an effort is given, other non-boolean values are rejected. The `<|content_tool_error|>` and `<|content_invoke_tool_text|>` channels go to `content`, as in the official response template.
- `astral generate` reads token ids from `@file` (a 200K-token prompt exceeds the argument limit).
- Sampling: `temperature`, `top_p` and `seed` are honoured (they were accepted and ignored); without a temperature, or with 0, decoding stays greedy. Draws are Gumbel noise keyed by (seed, position, token), so a fixed seed gives the same tokens with and without a draft. `ASTRAL_SAMPLE=T,top_p,seed` for the CLI.
- Prefill chunks of 1024 or more tokens run F32 projections as one deterministic GEMM instead of a GEMV per token (`ASTRAL_GEMM_F32=0` turns it off).
- DSpark draft K/V: the two sliding-window draft layers keep a ring of `max(window + block, tmax)` rows instead of every position (bit-identical drafts; `ASTRAL_DRAFT_KV_FULL=1` keeps full rows), and `ASTRAL_DRAFT_KV_F16=1` stores the draft K/V in FP16. On an RTX 4090 the largest DSpark context goes from 73,728 to 106,496 tokens (114,688 with FP16).
- DSpark draft K/V in FP16 by default (`ASTRAL_DRAFT_KV_F32=1` keeps FP32; `ASTRAL_DRAFT_KV_F16` is gone): the largest DSpark context on an RTX 4090 is 114,688 tokens. Identical generated tokens, rounds and acceptance to FP32 after 16K and 100K prompts.
- `ASTRAL_DUMP_FIRST=<k>` for `dump-logits`: score positions k..n_ctx-2 instead of the second half of each chunk (dense long-document diagnosis).
- `ASTRAL_SPEC_LOG=<file>`: one JSON line per DSpark round (position, drafts verified, accepted, wall time).
- Contexts up to 132,096 tokens (128K + 1,024) for Inkling 2 Mini. Sliding-window slots keep a ring of `n_swa + max(tmax, 8)` rows (rounded up to 64) instead of the full capacity, the attention kernels take the row count, and the 8,192 limits are gone except for the simple decode kernel. `ASTRAL_NO_SWA_RING=1` keeps full-length rows for comparison. On an RTX 4090: bit-identical to the previous build within 8K, 128K prompt in 31.8 s and decode at 73.7 tok/s; see [docs/hardware/rtx4090.md](docs/hardware/rtx4090.md#long-context).
- `ASTRAL_TRACE_PREFILL=1` for `astral trace` (prefill all but the last token, then the probed step) and `ASTRAL_DUMP_KINDS` for `dump-final-logits`.
- `ASTRAL_PASSES=R` (1–10) overrides the loop pass count of Inkling 2 Mini checkpoints; the attention-residual bank is sized from the pass count, and the native checkpoint loader passes `loop_config.is_varloop` on as `loop.varying`. Loads and runs the varloop research checkpoint at 1–10 passes; see [docs/hardware/rtx4090.md](docs/hardware/rtx4090.md#pass-count-research).
- `astral trace`: read-only probes of the looped forward pass at chosen decode positions (block mixes, cross-pass messages, loop controllers, routing, attention mass, the stream and a raw lens), recomputed on the host and checked against the device output; see [docs/trace.md](docs/trace.md). Probes off, on and eager give bit-identical logits.
- `ArchProfile::Sm89` for the RTX 4090 (F80 kernel family, FP8 tensor cores reported, no FP4 path); validation level Logic.
- `astral dump-logits <model> <llama kld base> <out>`: token-by-token log-probs in llama.cpp's `--kl-divergence-base` format.
- `astral cmp-prefill` also prints the near-top max difference, where the overall largest difference sits, and KL(step ‖ prefill).
- `bench/llamacpp_compare/`: KLD and top-1 comparison, tokenizer parity, greedy references and teacher-forced verdicts, streaming serving benchmark and paired statistics.
- Docs: [RTX 4090](docs/hardware/rtx4090.md) and [Inkling 2 Mini on RTX 4090](docs/benchmarks/inkling2_mini_rtx4090.md).
- GitHub issue and pull request templates; host-only CI (format, tests, script syntax).
- Coverage diagnostics: `astral dump-verify-logits` (DSpark verify-pass rows, teacher-forced), a `decode` kind in `dump-final-logits` (prefill, then decode steps) and `ASTRAL_DUMP_PREFILL=1` for `dump-logits` (the serving path in llama.cpp's KL-divergence format).

### Removed

- 28 opt-in kernel variants that measured no gain or were superseded, with their settings: `ASTRAL_GDN_C8`, `ASTRAL_GDN_R16`, `ASTRAL_GDN_TWOPASS`, `ASTRAL_GEMV_ILP`, `ASTRAL_GEMV_LONG_U`, `ASTRAL_GEMV_NARROW`, and of Qwen4 `ASTRAL_Q4_` + `AHEAD_VHC`, `DRAFT_S8`, `GEMV_ST`, `HC_MIX_MT`, `HC_MMA_MIN`, `HEAD_DRAFT`, `IDX_K16`, `IDX_MMA2`, `IDX_MMA3`, `IDX_PF`, `IQ_DQ3X`, `IQ_T256`, `MMA_STAGE`, `NOREP1`, `PF_BF16S`, `PF_PIN`, `PF_Y16`, `Q6MMA_WIDE`, `S8_G`, `S8_KS`, `S8_LWS`, `TOPK4`; also `ASTRAL_Q4_DENSE=q8b`. None was on by default or in the production preset. `serve-qwen4` now refuses these names, as it does every name nothing reads.

### Changed

- `spec-generate` reports acceptance as accepted / verified drafts (it divided by rounds × k, which undercounts with the adaptive policy).
- On the RTX 4090 (sm_89) the Q8_0 products of 2–8-token passes (DSpark verify and draft, including the LM head) run with dp4a instead of int8 tensor cores: DSpark 173.9 → 206.3 tok/s on the 32-prompt benchmark. Other GPUs keep tensor cores; `ASTRAL_SMALL_DP4A=1` or `ASTRAL_SMALL_TC=1` forces either.
- Decode is back on tensor cores on the RTX 4090. `3f5a49d` had moved it to dp4a (+10%), but decode then drifts further from prefill than the hold-out check allows (num-3, set B, step vs decode: largest KL 0.082 against 0.023). `ASTRAL_DECODE_DP4A=1` selects dp4a; `ASTRAL_DECODE_MMA` is gone.

### Fixed

- Qwen4 server: a conversation parked before its prefill ended no longer takes an earlier conversation's prompt-end checkpoint along, which could let a later request continue on another conversation's K/V rows (`ASTRAL_Q4_REUSE` with `ASTRAL_Q4_PARK` and `ASTRAL_SCHED`); a checkpoint of another run is not made valid again when a state comes back.
- Qwen4 server: making room on the host while a shared prefix or a parked conversation was being moved could leave a stale index, which ended the engine thread or dropped another conversation. `GET /health` now answers `503` once the engine stopped.
- API: tool and namespace names on `/v1/responses` have at most 128 bytes and the tools' text 4 MiB, with a namespace's description counted for each member; its response objects repeat only the tool fields the server reads; an Inkling message `name` has at most 256 bytes. Call ids are looked up in constant time, and unknown `/v1/responses` fields are logged in one line per request.
- Qwen4 server: a request that ends at a `stop` string keeps its conversation, so the next turn reuses the prefix, and reports the real `cached_tokens`; a tool call that starts before the previous one is closed is no longer lost; the queue limit holds after a job gave way; a parking error no longer drops the conversation being switched to. HTTP requests are bounded (120 s to arrive, 16 KiB a line, 128 headers, 64 KiB of head), and a malformed one gets 400, 413, 431 or 501 instead of a closed connection.
- Qwen4 tool calls that do not parse (an answer that ends inside a call, a parameter the tool does not declare, markup the strict reader refuses) no longer fail the request with `invalid_tool_call`: the call goes to the client with its raw text as `arguments`, which is not JSON, and pi and Codex report the parse error to the model, which writes the call again; nothing runs. The strict reader is unchanged (nothing is cut or guessed), and a raw call sent back in the history renders as it was generated. A call without `<function=NAME>` still fails the request. Seen once in 72 pi tasks at `xhigh`, where the error ended the task.
- Docs: Qwen4 decode without a draft was first given as 202 / 184 tok/s at 8K / 200K (72% / 67% of the bandwidth floor). That was the wall clock of `qwen4-prof`, which copies the logits to the host and takes the argmax on the CPU (about 0.64 ms per token), set against a byte census from before the hybrid LM head and the six-bit dense groups. The serving path measures 228–233 / 206 tok/s, 68–70% / 67% of a 2.985 / 3.251 ms floor; see docs/benchmarks/qwen4_35b_a3b_rtx4090.md.
- `astral spec-generate` times the decode loop itself. It took the whole speculative run minus a separate prefill of the same prompt, so the prefill's run-to-run variation leaked into decode throughput: a few tenths of a second at 200K, more than a 64-token decode takes (the same kernels gave 155.9 and 215.4 tok/s for DFlash2 after 204,800 tokens in two processes; two processes now agree within 0.7%). Output tokens, acceptance counts and kernel times were never affected. Earlier long-prompt speculative throughputs measured this way are replaced or marked in docs/hardware/rtx4090.md.
- Prefill is bit-reproducible run to run. The split-K GEMMs of the prefill path (the grouped tensor-core GEMM and the loop controller's down projection) added their K slices with float `atomicAdd`, so the rounding depended on block timing (two identical runs differed by up to 0.0024 nats KL at single positions). Each split now stores its partial sums in a workspace (16 MiB, reserved per session) and a second kernel adds them in split order. Cost on an RTX 4090: +1.5 ms (2.5%) for a 16-token prefill, none measurable at 128 and 512 tokens. `astral selftest` gains split-K repeatability cases (the GEMM ones only test real inputs since the fix below).
- `Gemv::quantize` also writes the f16 activation plane when the `QAct` keeps one (`QAct::with_f16`). It wrote only the int8 values and scales, so the grouped tensor-core GEMM, which reads the f16 plane, multiplied zeros. Only `astral selftest` used it that way: its split-K GEMM cases compared zero outputs. The model paths fill the plane in their fused norm / quantise kernels and are unaffected. The GEMM cases now check their inputs first: nonzero output, a CPU reference on f16-rounded operands, one changed activation moving only its token's outputs, and a negative control (an unwritten plane must fail).
- `DeviceBuffer::zeroed`, `DeviceBuffer::copy_from_slice` and `VmmRegion::write` wait for the legacy stream before returning, so kernels on non-blocking streams no longer race with the fill or the pageable upload. Seen as 3–4 failing MXFP4 self-test cases on a PCIe Gen3 RTX 4090.
- `quant::tests::mxfp4_block` builds the expected subnormal 2^-128 from bits; `2f32.powi(-128)` is 0.0 in debug builds.

### Performance (RTX 4090, Inkling 2 Mini UD-Q4_K_XL, single stream)

- Decode: 142.0 tok/s without a draft, 206.3 tok/s with DSpark; 1.90× and 2.28× llama.cpp b12751 on the same GGUF.
- The sliding-window ring costs 0.6–0.7 % of decode speed at 1K–7K tokens of context.

## [Unreleased] — upstream

### Changed

- Relicensed from AGPL-3.0-only to Apache-2.0. Releases up to and including 2.5 remain available under AGPL-3.0-only.

### Added

- Inkling 2 Mini loads straight from its native safetensors checkpoint (`astral serve <checkpoint dir>`), converted on load to the same tensors as the GGUF path.
- OpenAI-compatible server (`astral serve`): `/v1/completions`, `/v1/chat/completions` (streaming, stop strings, reasoning output, tool calls), `/v1/models`, `/tokenize`, `/health`.
- Inkling 2 Mini chat template and tokenizer, matching reference token ids.
- Speculative decoding with the Inkling 2 Mini DSpark draft: GPU-side acceptance, short-conv rollback, one CUDA graph per round, adaptive draft length.
- Int8 tensor-core GEMV for 1–8 tokens; grouped MoE GEMV for small batches.
- Fused kernels: depth-mix + RMSNorm + quantisation, attention merge + output gate, router GEMV + top-k, batched loop controllers.
- Programmatic dependent launch on compute capability 9.0+.
- Qwen3.8-27B: native 4-bit decode, wgmma prefill on Hopper.
- Benchmark client and prompt sets (`bench/serving/`).

### Performance (H100 PCIe, Inkling 2 Mini, single stream)

- Decode: 172.0 tok/s (1.32× vLLM) without a draft; 233.3 tok/s (1.11× vLLM) with the DSpark draft.

## [0.0.1]

### Added

- Workspace, GPU wrapper, memory arena, kernel build pipeline, hardware probing, self-tests.
