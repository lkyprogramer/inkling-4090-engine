# Environment Variables

The defaults are the fastest measured configuration. The variables below exist for building, tuning and diagnosing.

`astral settings` lists every variable with the values it takes.

## Presets

`astral serve-qwen4 <dir> --draft <dir> --preset qwen4-rtx4090` runs the settings production uses on an RTX 4090; `astral settings qwen4-rtx4090` prints them. `qwen4-rtx4090@1` names one version: its values never change, and a build that does not have it refuses to start. The preset also sets `--ctx` and `--tmax` when they are not given.

- A variable set in the environment goes before the preset's value; set to nothing (`NAME=`), it takes the value away.
- Paths are the machine's: `ASTRAL_Q4_EXPERTS_GGUF` and `ASTRAL_Q4_OVERLAY` must be set, `ASTRAL_Q4_DRAFT_VOCAB`, `ASTRAL_REQUEST_LOG` and `ASTRAL_CODEX_CATALOG` may be.
- `CUDA_MODULE_LOADING=EAGER` is read by the CUDA driver and stays in the environment.

With or without a preset, `serve-qwen4` checks the settings before it loads anything and stops with a list of everything wrong: a name nothing reads (with the nearest one that exists), a value out of range, a variable that does nothing without another one, a file that is not there. The start of its log says which preset runs and what the environment changes.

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
| `ASTRAL_CLIENT_REQUESTS` | none | Requests of one client queued or running at once, the client being its `Authorization` header, else its address; one more gets `429`. Leave it off behind a gateway that sends all requests with one key |
| `ASTRAL_CLIENT_READS` | none | Connections of one address still sending their request |
| `ASTRAL_ALLOWED_HOSTS` | none | Comma-separated names taken in the `Host` header beside addresses, `localhost` and `--host`, as `--allowed-host`; `*` takes any |
| `ASTRAL_CACHE_PER_CLIENT` | off | `1`: a request reuses only prefixes kept from its own client (its `Authorization` header, else its address) |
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
