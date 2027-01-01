# Environment Variables

> **Language / 语言:** **English** · [简体中文](environment_variables.zh-CN.md)

The defaults are the fastest measured configuration. The variables below exist for building, tuning and diagnosing.

`astral settings` lists every variable with the values it takes. [Qwen4 settings by role](qwen4_settings.md) says what each `ASTRAL_Q4_*` variable does and which ones are meant to be changed.

## Presets

`astral serve-qwen4 <dir> --draft <dir> --preset qwen4-rtx4090` runs the settings production uses on an RTX 4090; `astral settings qwen4-rtx4090` prints them. `qwen4-rtx4090@1` names one version: its values never change, and a build that does not have it refuses to start. The preset also sets `--ctx` and `--tmax` when they are not given.

- A variable set in the environment goes before the preset's value; set to nothing (`NAME=`), it takes the value away.
- Paths are the machine's: `ASTRAL_Q4_EXPERTS_GGUF` and `ASTRAL_Q4_OVERLAY` must be set. The preset's `ASTRAL_Q4_HEAD=hybrid` requires `ASTRAL_Q4_DRAFT_VOCAB` (generate one with `astral build-draft-vocab <dir> --input corpus.txt --out ids.txt`), or override `ASTRAL_Q4_HEAD=nvfp4` to start without a vocabulary file (`examples/qwen4_rtx4090_serve.sh` applies this fallback automatically when `DRAFT_VOCAB` is unset). `ASTRAL_REQUEST_LOG` and `ASTRAL_CODEX_CATALOG` may be set optionally.
- `ASTRAL_Q4_EXPERTS_GGUF` accepts trunk routed expert tensors (`blk.<L>.ffn_{gate,up,down}_exps.weight`) in `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, or `Q4_K` (gate and up of each layer must share a type). Any GGUF containing `Q4_K` tensors requires `ASTRAL_Q4_IQ_S8=1`, `ASTRAL_Q4_IQ_T128=1`, and `ASTRAL_Q4_IQ_RAW=1` (checked on the CPU before CUDA startup and by offline inspection). A GGUF may omit specific expert tensors only by listing their exact names in the `astral.qwen4.base_experts` metadata array; delegated layers fall back to the checkpoint's experts, which must be in NVFP4 per-expert format with 64-multiple `hidden_size` and `moe_intermediate_size`.
- `CUDA_MODULE_LOADING=EAGER` is read by the CUDA driver and stays in the environment.

With or without a preset, `serve-qwen4` checks the settings before it loads anything and stops with a list of everything wrong: a name nothing reads (with the nearest one that exists), a value out of range, a variable that does nothing without another one, a file that is not there. The start of its log says which preset runs and what the environment changes.

Without a version the name means the newest, `qwen4-rtx4090@3`: version 2 with `ASTRAL_Q4_IDX_K16=1`, `ASTRAL_Q4_KVPOOL=5840` and `ASTRAL_Q4_SESSIONS_MOVE=32`, so that three conversations of about 150K tokens stay on the device. The attention index then scores keys rounded to f16, and outputs may differ from version 2's. Version 2 is version 1 and four more values, with bit-identical outputs. `ASTRAL_Q4_ATTN_SHARE=1` and `ASTRAL_Q4_COMB_RMS=1` make a decode round 1.7% shorter; `ASTRAL_Q4_PF_LAST_STATE=1` and `ASTRAL_Q4_IQ_NO_F16=both` make a cold 200K prefill 1.9% shorter and take 48 MiB less memory.

### What `qwen4-rtx4090@1` locks (`114` values, `--ctx 206848 --tmax 4096`)

Run `astral settings qwen4-rtx4090@1` for the full sorted key-value list. By subsystem (architectural rationale in [RTX 4090 Architecture Report](../design/rtx4090-architecture-and-systems-report.md)):

| Subsystem | Key preset settings | Purpose |
|---|---|---|
| **Weights & K/V formats** | `DENSE=q8`, `DENSE_LOW=gdn,qsa,shared,ple`, `DENSE_Q6=1`, `HEAD=hybrid`, `KV=fp8`, `DRAFT=q6`, `ARENA=1` | Fits `206,848` context + `tmax 4096` workspace + draft in `24,564 MiB` alongside `ASTRAL_Q4_EXPERTS_GGUF` (`IQ1_M`–`IQ4_XS` / `Q4_K`, e.g. `IQ3_S`, with optional `astral.qwen4.base_experts` NVFP4 fallback) and `ASTRAL_Q4_OVERLAY` (`Swift`) |
| **Prefill kernels** | `P1_PREFILL=all`, `DENSE_S8=1`, `IQ_S8=1`, `HC_MMA=1`, `PF_F16S=1`, `GDN_R8U=5`, `MOE_NOREP=1`, `PLE_WARM=1`, `PF_OVERLAP=1` | `204.8K` cold HTTP TTFT `16.19 s` (`12.6K tok/s`), `32K` `2.50 s` (`13.1K tok/s`) |
| **Decode & verify kernels** | `GRAPH=2`, `PAR=1`, `AHEAD=16`, `AHEAD_V=16`, `AHEAD_VMAX=3`, `IQ_DQ3=1`, `DENSE_TC_MIN=2`, `HC_MIX_TC=2`, `Q6MMA_PIPE=1`, `IDX_FUSE=1`, `GDN_FUSE=1`, `ATTN_FUSE=1` | Width-specialized `sm_89` dispatch (`T = 1`, `2..3`, `4..8`), dual-stream overlap, `cp.async` pipelining, and small-kernel verify fusion |
| **Speculative & sampling** | `LAZY=1`, `LAZY_DRAFT=1`, `DRAFT_FLOOR=0.35`, `DRAFT_TEMP=0.7`, `DRAFT_ATTN_TC=1`, `DRAFT_FUSE=1`, `DRAFT_PAR=1`, `LOOKUP=8`, `SPEC_SAMPLE=1`, `GPU_SAMPLE=1`, `SAMPLE_SEL=1` | Zero-snapshot `Lazy` recurrent commit, `0.70 ms` 6-bit proposals, prompt n-gram lookup, and single-sync GPU `top_k` candidate selection |
| **VMM pool, reuse & scheduling** | `KVPOOL=5120`, `SESSIONS=4`, `MERGE=8`, `PARK=3400`, `HOST_PARK=30720`, `DROP_LOAD_CACHE=1`, `REUSE=1`, `REUSE_CK=8192`, `REUSE_END=256`, `REUSE_END_IN=1`, `PREFIX_POOL=12`, `PREFIX_FIRST=1`, `TOK_CACHE=1`, `SCHED=1` | `2 MiB` VMM zero-copy slot switching (`0.6–0.9 ms`), `4`-session merged verify, `256 MiB` lazy pinned host arena, `4`-anchor GDN checkpoints (`53–108 ms` common edits), and launch-boundary prefill preemption |
| **Serving defaults** | `CLAMP_MAX_TOKENS=1`, `DEFAULT_SAMPLING=1`, `THINKING_BUDGET=16384`, `RESPONSES=1` | Release sampling (`1.0 / 0.95 / 20`), runaway-thinking cap with closing-tag injection, and Codex `/v1/responses` |

## Qwen4 IQ prefill experiment

`ASTRAL_Q4_IQ_NO_F16` requests which extra FP16 activation copies to omit from the P1 routed experts. The published preset is unchanged. Use a fresh session per comparison.

| Value | Candidate |
|---|---|
| `off` (default) | Keep both copies wherever P1 is allocated. |
| `qa` | Omit the SwiGLU output copy only if every down projection takes IQ S8. Test this first. |
| `both` | Also request omission of the input copy. Gate/up must take IQ S8 at every visit and input replication must be off (`ASTRAL_Q4_MOE_NOREP=1`). |
| `qx` | Test the input copy independently, keeping the SwiGLU copy. |

For CPU inspection, set the preset's usual `ASTRAL_Q4_EXPERTS_GGUF`, `ASTRAL_Q4_OVERLAY` and hybrid head's `ASTRAL_Q4_DRAFT_VOCAB` paths. The chunk defaults to the selected preset's maximum.

```sh
ASTRAL_Q4_IQ_NO_F16=both astral qwen4-inspect "$MODEL" --chunk 4096 --iq-planes qwen4-rtx4090@1
```

Use `--iq-planes env` for environment-only settings. The requested chunk represents the session maximum for this check. Inspect `iq_prefill.visits` for each matrix type, dimensions and S8 eligibility. The two decisions are independent. `Blocked` identifies the first weight layer, type, N and K. Logical bytes omitted describe one full visit. Scratch aliasing can reduce the actual memory saving to zero.

The report covers the trunk before draft attachment. Looped sessions retain both copies, as do sessions limited to eight rows. Attaching native MTP restores missing copies for its NVFP4 experts and invalidates captured graphs. Compare the allocation log with the requested mode. GPU comparisons still need bitwise checks of all three SwiGLU paths, shared experts, HC Mix, ordinary and speculative decode, and long prefill. Unset the variable and rebuild the session and graphs to restore the default layout.

## Build

| Variable | Default | Description |
|---|---|---|
| `ASTRAL_CUDA_ARCHS` | `80` | Comma-separated kernel targets, e.g. `89` for RTX 4090 (`sm_89`) or `80,90a` for Ampere/Hopper |

## Runtime

| Variable | Default | Description |
|---|---|---|
| `ASTRAL_CLAMP_MAX_TOKENS` | off | `1` clamps `max_tokens` / `max_completion_tokens` exceeding available context room to the remaining room instead of returning HTTP `400` (on in the preset `qwen4-rtx4090`) |
| `ASTRAL_MAX_BODY_MIB` | `8` | Largest request body; a larger one gets `413` |
| `ASTRAL_BODIES_MIB` | `64` | Bytes of all request bodies being read or parsed at once; a request without room gets `503` before its body is read |
| `ASTRAL_TOKENIZERS` | half the cores | Prompts rendered and tokenised at once; others wait up to 30 seconds, then get `503` |
| `ASTRAL_MAX_OUTPUT_TOKENS` | none | Most output tokens of a request, whatever it asks for (`finish_reason: "length"`) |
| `ASTRAL_MAX_REQUEST_SECONDS` | none | Longest time from a request's first token to its end (`finish_reason: "length"`) |
| `ASTRAL_IGNORE_EOS` | on | `0` refuses requests with `ignore_eos: true` |
| `ASTRAL_CLIENT_REQUESTS` | none | Requests of one client queued or running at once, keyed by peer IP address by default; one more gets `429`. Set `ASTRAL_TRUST_AUTH_CLIENT_KEY=1` behind an authenticating gateway to key by `Authorization` header instead (leave `ASTRAL_CLIENT_REQUESTS` off if a gateway forwards all requests from one IP with one key) |
| `ASTRAL_TRUST_AUTH_CLIENT_KEY` | off | `1`: key `ASTRAL_CLIENT_REQUESTS` by the `Authorization` header hash (falling back to peer IP when absent). Only enable behind a trusted gateway that authenticates clients and blocks direct access, because `astral` does not validate `Authorization` headers |
| `ASTRAL_CLIENT_READS` | none | Connections reading headers or bodies from one IP. Idle keep-alive connections are excluded |
| `ASTRAL_ALLOWED_HOSTS` | none | Comma-separated names taken in the `Host` header beside addresses, `localhost` and `--host`, as `--allowed-host`; `*` takes any |
| `ASTRAL_CACHE_PER_CLIENT` | off | `1`: a request reuses only prefix, tokenization and tool cache entries from its own client (its `Authorization` header, else its address) |
| `ASTRAL_DRAIN_FILE` | unset | Absolute operator-owned marker path. Create the file to block new work, check `GET /drained` locally, remove it to resume. |
| `ASTRAL_SHUTDOWN_TIMEOUT_SECONDS` | `30` | Graceful shutdown drain timeout in seconds after `SIGINT` or `SIGTERM` (overridden by `--shutdown-timeout`) |
| `ASTRAL_Q4_ROW_MAP` | on | Qwen4 reads embedding and PLE rows through read-only mappings for prefill and decode. Set to `0` to use positional reads, also used if mapping fails |
| `ASTRAL_REQUEST_LOG_MIB` | `1024` | Size at which the request log ends |
| `ASTRAL_PDL` | on (cc ≥ 9.0) | `0` disables programmatic dependent launch |
| `ASTRAL_NO_GRAPH` | off | Run decode steps eagerly instead of as CUDA graphs |
| `ASTRAL_ATT_SPLITS` | `32` | Most attention splits in graph-captured multi-token passes |
| `ASTRAL_DECODE_DP4A` | off | dp4a instead of tensor-core GEMVs for decode projections (about 10% faster on an RTX 4090, but decode moves further from prefill; see `decode_q8_mma`) |
| `ASTRAL_SMALL_DP4A` | off (on for sm_89) | dp4a instead of tensor-core GEMVs for 2–8-token passes (DSpark verify and draft); `ASTRAL_SMALL_TC=1` forces tensor cores |
| `ASTRAL_LM_HEAD_Q8` | off | Qwen3.8-27B: quantise the BF16 LM head to Q8_0 at load |

## Speculative decoding

See [speculative decoding](../features/speculative_decoding.md#tuning): `ASTRAL_SPEC_FIXED`, `ASTRAL_SPEC_KMIN`, `ASTRAL_SPEC_POLICY`, `ASTRAL_SPEC_GROW`, `ASTRAL_SPEC_SHRINK`, `ASTRAL_SPEC_LOG`, `ASTRAL_DRAFT_HEAD_FP4`, `ASTRAL_DRAFT_KV_F32`, `ASTRAL_DRAFT_KV_FULL`.

## Fusion switches

Each fused kernel can be split back into its parts, for comparison: `ASTRAL_SIDE_BF16`, `ASTRAL_NO_FUSE_MIX`, `ASTRAL_NO_FUSE_ROUTER`, `ASTRAL_NO_BATCH_CTRL`. Their effect on speed is recorded in the [engineering log](../design/engineering-log.md).
