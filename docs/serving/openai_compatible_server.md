# OpenAI-Compatible Server

`astral serve` exposes an OpenAI-compatible HTTP API. Existing OpenAI clients work by pointing their base URL at the server.

```bash
astral serve <model> [options]
```

`<model>` is the model's native checkpoint directory (safetensors weights, tokenizer, configuration and draft) or a GGUF file.

## Options

| Option | Default | Description |
|---|---|---|
| `--checkpoint <dir>` | `<model>` | Native checkpoint directory: tokenizer, configuration and default DSpark draft. Required when `<model>` is a GGUF file |
| `--draft <dir>` | checkpoint dir | Override draft directory (auto-detects DSpark and DFlash2 checkpoints) |
| `--draft-alt <dir>` | none | Alternate draft directory for long contexts |
| `--alt-from <n>` | `4096` | Context length threshold (prompt tokens) to switch to `--draft-alt` (requires `--draft-alt`) |
| `--no-draft` | off | Serve without speculative decoding |
| `--k <n>` | `6` | Most drafted tokens verified per round (1–7) |
| `--host <addr>` | `127.0.0.1` | Listen address. `0.0.0.0` serves other machines too; there is no authentication, so put a gateway in front of it |
| `--port <port>` | `8000` | Listen port (0–65535). Use `0` for an OS-assigned port and read the bound address and port from the startup log |
| `--ctx <n>` | `8192` | Context length in tokens (prompt + output); Inkling 2 Mini: up to 205,824, FP8 global K/V above 132,096 |
| `--name <id>` | `inkling-2-mini` | Model id reported by `/v1/models` |
| `--queue <n>` | `64` | Maximum waiting requests (at least 1). A full queue returns `503` |
| `--shutdown-timeout <secs>` | `30` | Positive whole seconds to drain. Overrides `ASTRAL_SHUTDOWN_TIMEOUT_SECONDS` |
| `--cors-allow-origin <origin>` | none | Browser origin that may read responses; repeatable, or a comma-separated list in `ASTRAL_CORS_ALLOWED_ORIGINS`. Without one, no CORS header is sent. For allowed origins, `OPTIONS` preflights reflect validated `Access-Control-Request-Headers` (falling back to the default header list when absent), emit `Vary: Origin, Access-Control-Request-Headers`, and cache for 600 seconds (`Access-Control-Max-Age: 600`), allowing browser OpenAI SDKs to send `x-stainless-*` and similar headers |
| `--allowed-host <name>` | none | Name clients may address the server by, beside addresses, `localhost` and `--host`; repeatable, or a comma-separated list in `ASTRAL_ALLOWED_HOSTS`; `*` takes any. A request with another name in its `Host` header gets `403` (except `/health`, `/ready` and `/metrics`), so that a web page cannot reach the server by rebinding its own name |

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET`, `HEAD` | `/health` | Liveness check: `200` (`ok`) while the engine runs, `503` once it stopped |
| `GET`, `HEAD` | `/ready` | Readiness check: `200` (`ready`) when capacity is available, `503` when the engine is stopped, draining or its live queue is full |
| `GET`, `HEAD` | `/metrics` | Prometheus text format (0.0.4). Restrict access at the gateway |
| `GET`, `HEAD` | `/drained` | Opt-in loopback maintenance status. See below. |
| `GET`, `HEAD` | `/v1/models` | The served model and its context length |
| `GET`, `HEAD` | `/v1/models/{id}` | Single-model lookup (percent-decoded `{id}`); returns `200` with the served model object or `404` (`model_not_found`) |
| `POST` | `/v1/completions` | Text completion; `prompt` is a string or a list of token ids |
| `POST` | `/v1/chat/completions` | Chat completion with the checkpoint's chat template |
| `GET`, `HEAD` | `/v1/codex/models` | Qwen4 with Responses enabled and `ASTRAL_CODEX_CATALOG` configured |
| `POST` | `/v1/responses` | Stateless Qwen4 Responses API with `ASTRAL_RESPONSES=1` |
| `POST` | `/tokenize` | Token ids of a `prompt` or of chat `messages` |

`HEAD` returns the headers and status of the corresponding `GET` without a body. The server reserves capacity for `GET` and `HEAD` on `/health`, `/ready` and `/metrics` under connection pressure. Disabled routes return `404`. Unsupported methods on active routes return `405` with `Allow`. Send JSON with `Content-Type: application/json` on all POST routes.

`/metrics` exposes running and waiting requests, token counts, latency histograms (end-to-end, first token and time per output token), open connections, HTTP counts by route and status class (`astral_http_requests_total`), and streaming termination counts by route and outcome (`astral_stream_outcomes_total` with `outcome` in `completed`, `server_error`, `invalid_tool_call`, `client_disconnected`). The server also writes best-effort `http_request` JSON lines to stderr with method, path, status, duration in milliseconds and, when available, error code (`client_disconnected` when the client left before the end of its reply), the `request_id` and, for a generation, its `generation_id` (`chatcmpl-*`, `cmpl-*` or `resp_*`, the ID of the reply and of the request log). Every reply carries its `request_id` in the `x-request-id` header: the client's own (control characters removed, at most 64 characters), else one the server makes. Only the `503` for too many connections has none.

## Request parameters

| Parameter | Endpoints | Notes |
|---|---|---|
| `model` | both | A string, or absent. One model is served and answers whatever name is given; the answer carries the served id (`--name`). `/v1/responses` requires the served id |
| `messages` | chat | System, user, assistant and tool messages; text content parts |
| `prompt` | completions | A string, a list of token ids, or a one-element list of either |
| `max_tokens` / `max_completion_tokens` | both | Defaults: chat, the rest of the context; completions, 16. Exceeding the remaining context returns `400` with `context_length_exceeded` unless `ASTRAL_CLAMP_MAX_TOKENS=1` is set, which clamps the value to the remaining room (enabled in [examples/qwen4_rtx4090_serve.sh](../../examples/qwen4_rtx4090_serve.sh)) |
| `temperature` | both | Number in `[0, 2]` (default `0`); outside this range or non-numeric returns HTTP `400`. Values `< 1e-3` fall back to greedy decoding |
| `top_p` | both | Number in `[0, 1]` (default `1`); outside this range or non-numeric returns HTTP `400`. Values `< 1e-6` fall back to greedy decoding |
| `top_k` | both | Qwen4 applies a positive integer before `top_p` when sampling. Inkling returns HTTP `400` for positive `top_k` when sampling. Greedy decoding ignores valid `top_k`. Use `0`, `-1`, null or omission to disable it on either model. Invalid values return HTTP `400` |
| `seed` | both | Integer seed for reproducible sampling; non-integers return HTTP `400` |
| `stream` | both | Boolean (`true`/`false`); Server-Sent Events, as the OpenAI API |
| `stream_options.include_usage` | both | Boolean; emits a final chunk with token usage |
| `stop` | both | String or list of up to 16 strings of up to 256 bytes; the text stops before the first match |
| `ignore_eos` | both | Boolean; keep generating past the end-of-answer token |
| `reasoning_effort` | chat | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number in [0, 0.99]; top level, else `chat_template_kwargs`. Invalid types, unknown values or out-of-range numbers return `400` (`invalid_value`) with `param: "reasoning_effort"` |
| `enable_thinking` | chat | Boolean or null, top level or in `chat_template_kwargs` (validated even when `reasoning_effort` is present; non-booleans return `400` `invalid_value` with `param: "enable_thinking"`): `false` means effort `none` (or `off` on Qwen4) when no effort is given; an explicit `reasoning_effort` always wins on both Inkling and Qwen4. Effort `none` on Inkling can still produce some reasoning |
| `thinking_token_budget` / `thinking_budget` | chat (Qwen4), `/v1/responses` | Positive integer (first non-null in order wins); invalid values return `400` (`invalid_value`) naming the field. Ignored on Inkling and `/v1/completions` |
| `tools` | chat | Function tools with a name; calls come back in `tool_calls`. Other tool types and `strict: true` return `400` with `unsupported_value`, on `/v1/responses` too. For Inkling a message's `name`, or the function name a tool result takes from its call, may have at most 256 bytes. On `/v1/responses` tool and namespace names may have at most 128 bytes, and all names and descriptions together 4 MiB, a namespace's description counted once more for each member |
| `tool_choice` | chat | Absent, `null`, or `"auto"` only (enforced on both Inkling and Qwen4); other values return `400` with `unsupported_value` |
| `speculative` | both | Boolean; `false` turns speculative decoding off for this request |
| `cache_salt` | both, `/v1/responses` | A string that is not empty (as in vLLM): the request reuses only prefixes kept from requests with the same one, and leaves its own to them. See [shared caches](#shared-caches) |

For boolean flags (`stream`, `ignore_eos`, `speculative`, `stream_options.include_usage`, `parallel_tool_calls`), omission or `null` selects the default. Other non-boolean values return `400` (`invalid_value`) with the exact `param` path. Chat and Responses support only `true` for an explicit `parallel_tool_calls` value. They reject `false` before generation.

Unsupported OpenAI parameters return `400` (`unsupported_value`) with `param` naming the field when set to non-default values: `response_format` (anything other than `{"type": "text"}`), `n` (anything other than `1`), non-zero `frequency_penalty` or `presence_penalty`, non-empty `logit_bias`, `logprobs` (other than `false`, or `0` on `/v1/completions`), non-zero `top_logprobs`, and `parallel_tool_calls: false`. Explicit no-op defaults (`n: 1`, `frequency_penalty: 0`, `presence_penalty: 0`, `logprobs: false`, `response_format: {"type": "text"}`) and benign hint fields (`user`, `metadata`, etc.) are accepted.

Sampling is active for both Inkling 2 Mini (`astral serve`) and Qwen4-35B-A3B (`astral serve-qwen4`). Requests default to greedy decoding unless sampling is enabled (`temperature >= 1e-3` and `top_p >= 1e-6`; for Qwen4 chat, `ASTRAL_Q4_DEFAULT_SAMPLING=1` supplies the release defaults when sampling parameters are omitted).

## Responses

On `POST /v1/responses`, supply the served `model` and `input`. Pass `reasoning` as an object or `null`. Its `effort` takes a Qwen4 effort string or `null`, and `summary` accepts only `"auto"` or `null`. Omitted or null `temperature`, `top_p` and `top_k` default individually to `1.0`, `0.95` and `20`. The same range and type checks apply as for chat. Omitted or null `tools` is returned as `[]`.

**Compatibility change for `POST /v1/responses` and `POST /v1/chat/completions`.** Earlier builds accepted `strict: true` without enforcing the schema, and `/v1/chat/completions` also hosted tool types and tools without a name. Both streaming and non-streaming requests now return HTTP 400 before generation for any such function, including namespace members. The error identifies the field (for example `tools[1].strict`, `tools[0].tools[1].strict` or, on chat, `tools[1].function.strict`). Omitting `strict` or passing `false` or `null` preserves best-effort calls. Validate their arguments before execution. Other values receive HTTP 400.

Chat responses follow the OpenAI schema. The model's thinking is returned in `message.reasoning_content` (`delta.reasoning_content` when streaming), the answer in `content`, and tool calls in `tool_calls` with `finish_reason: "tool_calls"`. Non-streaming responses always include `usage`; streaming responses emit a final `usage` chunk only when `stream_options.include_usage` is `true`.

### SSE keepalives

While a streaming request waits for its first token or next token (for example during long prefills or queued waits), the server emits a keepalive every 15 seconds:

- `/v1/completions`: SSE comment frames (`: keepalive\n\n`)
- `/v1/chat/completions`: empty-delta `chat.completion.chunk` events (`choices[0].delta = {}`, `finish_reason = null`)
- `/v1/responses`: `response.in_progress` events

### Errors

All endpoints (`/v1/chat/completions`, `/v1/completions`, and `/v1/responses`) return OpenAI-style JSON error bodies:

```json
{
  "error": {
    "message": "...",
    "type": "invalid_request_error",
    "param": "messages",
    "code": "context_length_exceeded"
  }
}
```

Common HTTP statuses and string `error.code` values:

- `400` `context_length_exceeded` (`param`: `messages`, `prompt`, `input`, `max_tokens`, `max_completion_tokens`, or `max_output_tokens`) — prompt or output budget exceeds the context window
- `400` `invalid_value` (`param`: offending field path) — invalid parameter type or range (for example non-boolean `stream` or `stream_options.include_usage`)
- `400` `unsupported_value` (`param`: offending field name) — unsupported non-default OpenAI parameter (for example `response_format`, `n`, `logprobs`, `tool_choice`)
- `404` `model_not_found` — unknown model on `/v1/models/{id}` or `/v1/responses`
- `405` `method_not_allowed` — unsupported method on an active route
- `413` `request_too_large` — request body exceeds `ASTRAL_MAX_BODY_MIB`
- `415` `unsupported_media_type` — missing or incorrect JSON content type, or compressed request body
- `417` `expectation_failed` — unsupported `Expect` value
- `429` `rate_limit_exceeded` — this client has reached its concurrent request limit
- `431` `request_header_fields_too_large` — request line, headers or trailers exceed the limits below
- `500` `invalid_tool_call` / `server_error` — tool-call parsing or generation failure
- `501` `not_implemented` — unsupported transfer coding
- `503` `server_is_overloaded` — queue, connection or body-memory capacity exhausted. A full engine queue returns `Retry-After: 1`
- `503` `engine_unavailable` — engine draining or worker stopped. No `Retry-After` header

Once SSE headers have been sent, a generation error can arrive within an HTTP 200 stream. Check the final event (for example, `response.failed` on Responses). `astral_http_requests_total` counts such a stream as `2xx`; `astral_stream_outcomes_total` and the log's error code say how it ended.

## HTTP/1.1 transport and limits

`astral serve` and `astral serve-qwen4` implement HTTP/1.1 directly on `std::net` (no async runtime or TLS):

- **Request framing**: Supports `Content-Length` and `Transfer-Encoding: chunked` (strict hex chunk sizes, CRLF verification, bounded trailer skipping). Requests with both `Transfer-Encoding` and `Content-Length` are rejected with `400`; unsupported transfer codings return `501`.
- **`Expect: 100-continue`**: After request headers and admission checks pass, the server immediately writes `HTTP/1.1 100 Continue\r\n\r\n` before reading the body. Unsupported `Expect` values return `417 Expectation Failed`.
- **`Content-Encoding`**: Only uncompressed request bodies (absent or `identity`) are supported. Compressed bodies (`gzip`, `br`, `deflate`, etc.) are rejected with `415 Unsupported Media Type` before JSON parsing.
- **Persistent connections (`keep-alive`)**: Non-streaming `200` responses can keep HTTP/1.1 connections open unless the client sends `Connection: close`, capped at **100 requests per connection** and a **5-second idle read timeout** between requests. Idle keep-alive sockets release read quotas and close cleanly on idle timeout or drain; if a follow-up request arrives on a reused connection while draining or when read quotas are exhausted, the server responds with `503` (`engine_unavailable`, or `server_is_overloaded` with `Retry-After: 1`) and `Connection: close`. Expect the connection to close for SSE, errors, draining, reserved probes or a response whose status prefix was sent early.
- **Head and body limits**:
  - Request head: max `16 KiB` per line, `128` header lines, `64 KiB` total head bytes (and the same caps for chunked trailers); larger heads return `431`.
  - Request body: default `8 MiB` per request (`ASTRAL_MAX_BODY_MIB`; larger bodies return `413`), and `64 MiB` across all concurrently read/parsed bodies (`ASTRAL_BODIES_MIB`; exhaustion returns `503`).
- **Timeouts**:
  - Request head read: `5s` (`250ms` on the reserved probe lane).
  - Request body read: `120s` total, with a `5s` grace period and a `16 KiB/s` minimum average receive rate thereafter.
  - Response write: `120s` (`1s` on the reserved fast-probe lane).
  - Keep-alive idle between requests: `5s`.

`ASTRAL_CLIENT_READS` limits concurrent normal-lane reads per peer IP; when saturated (for example behind a shared reverse-proxy IP), new connections fall back to the reserved fast-probe lane so `GET` and `HEAD` on `/health`, `/ready` and `/metrics` still succeed while non-probe routes receive `503` (`server_is_overloaded`) with `Retry-After: 1`. `ASTRAL_CLIENT_REQUESTS` limits concurrent generation and tokenization requests per peer IP across routes. Both are unlimited by default. With `ASTRAL_TRUST_AUTH_CLIENT_KEY=1`, the request limit uses a hash of the Authorization header when present and falls back to the peer IP. Enable this only behind an authenticating gateway that controls the header. A direct client could otherwise rotate headers to evade the limit. [Cache isolation](#shared-caches) is configured separately.

## Current limitations

- Text input only; image parts are rejected.
- HTTP/1.1 over plain TCP only: put a reverse proxy (such as nginx or Caddy) in front for TLS termination, HTTP/2, or transparent request decompression.
- Requests run one at a time, in arrival order, from a bounded queue; on Qwen4, `ASTRAL_Q4_SESSIONS` lets several take turns (below). A client that disconnects cancels its request.

## Qwen4-35B-A3B

```bash
astral serve-qwen4 <dir> (--draft <dir> | --no-draft) [--preset P] [--ctx N] [--tmax N] [--host H] [--port P] [--name S] [--queue N] [--shutdown-timeout N] [--cors-allow-origin O] [--allowed-host H] [--loop <dir> [--passes T]] [--print-settings | --settings-out <file>]
```

The same HTTP server for Qwen4-35B-A3B. `<dir>` is the release checkpoint (configuration, `tokenizer-compat/tokenizer.json`, weights) and `--draft` a DFlash2 draft. Weight formats, kernels and session features are set with environment variables; [examples/qwen4_rtx4090_serve.sh](../../examples/qwen4_rtx4090_serve.sh) starts the production settings, the preset `qwen4-rtx4090` ([presets](../configuration/environment_variables.md#presets)). Defaults: `--ctx 8192`, `--tmax 128` (largest prefill launch, 1–8,192), `--name qwen4-35b-a3b`; `--host`, `--port`, `--queue`, `--shutdown-timeout`, `--cors-allow-origin` and `--allowed-host` behave as above. `--loop <dir>` serves a Looped-Qwen4 checkpoint (requires `--no-draft`), and `--passes <T>` overrides the checkpoint's default `num_passes` (requires `--loop`).

Use `--print-settings` to print one line of redacted JSON and exit before opening the tokenizer or initializing CUDA. Use `--settings-out <file>` to create a new file with the same JSON and continue starting the server. An existing file or a write failure stops startup. See [Qwen4 settings before device startup](../../bench/serving/qwen4_settings.md) for the fields and limitations.

What differs from the Inkling 2 Mini server:

| Item | Qwen4 |
|---|---|
| `reasoning_effort` | `xhigh`, `high` (the default), `low`, `off` (or `none`), top level or in `chat_template_kwargs`; overrides `enable_thinking` when both are sent. Other values or non-strings return `400` (`invalid_value`) with `param: "reasoning_effort"` |
| `preserve_thinking` | Boolean or null (default `true`), top level or in `chat_template_kwargs`: when `false`, drops reasoning from assistant turns before the last user turn. Non-booleans return `400` (`invalid_value`) with `param: "preserve_thinking"` |
| `thinking_token_budget` or `thinking_budget` | Positive integer on Qwen4 chat and Responses. The first non-null field in the order shown wins. This limits thinking tokens per request. When the open reasoning has spent them, the server writes Qwen's closing text and the answer follows. `ASTRAL_Q4_THINKING_BUDGET=<n>` applies to chat and Responses requests that send none |
| Tool names | When the model ends a name early and only one of the request's tools starts so (`exec` for `exec_command`), the server writes the rest of that name and the model goes on with the arguments. A call to any other unknown name reaches a chat client unchanged, so that it can report the error to the model; on `/v1/responses` it fails the answer with `invalid_tool_call` |
| Sampling | With `ASTRAL_Q4_DEFAULT_SAMPLING=1`, a chat request without `temperature`, `top_p` or `top_k` uses the release's 1.0, 0.95 and 20; an explicit `temperature: 0` stays greedy, and `/v1/completions` stays greedy by default |
| `POST /v1/responses`, `GET /v1/codex/models` | With `ASTRAL_RESPONSES=1`: the stateless part of the Responses API that Codex uses, on the same template, parser and queue; `ASTRAL_CODEX_CATALOG=<file>` serves the file as the Codex model catalog |
| `usage.prompt_tokens_details.cached_tokens` | The prompt prefix the engine reused instead of computing it |
| `usage.completion_tokens_details.reasoning_tokens` | Chat: how many of `completion_tokens` are reasoning, without the marker that ends it (also sent by the Inkling server) |
| Scheduling | With `ASTRAL_SCHED=1`, `x-astral-priority: interactive \| background`, or else Codex's `x-openai-subagent`, sets a request's class: interactive requests go first, a waiting background request is promoted after a while, and a background prefill gives way at a launch boundary |
| Concurrent requests | With `ASTRAL_Q4_KVPOOL=<MiB>` and `ASTRAL_Q4_SESSIONS=<n>`, up to `n` requests decode in turns on one pool of K/V blocks; without them, requests run one at a time |

## Shared caches

Qwen4 can reuse prompt prefixes across clients. Cache hits and first-token timing may reveal whether another client sent a guessed prefix. Both Inkling and Qwen4 also cache tokenized text and tools. All these lookups use the request salt.

For separate clients, have the gateway set a distinct nonempty `cache_salt` per client, or enable `ASTRAL_CACHE_PER_CLIENT=1` to include the Authorization header hash (peer IP if absent) in the salt. When both are set, both must match. This setting is independent of `ASTRAL_TRUST_AUTH_CLIENT_KEY`. Clients still share cache capacity. `ASTRAL_Q4_TOK_CACHE=0` disables text and tool tokenization caches on both models. `/tokenize` bypasses them.

## Tool calls that hold their own markup

Qwen4's tool call format does not escape its delimiters: a value that contains `</parameter>` and `<parameter=...>` lines can read as another parameter. The server returns such a call with its raw text as `arguments` when the reading is not certain, and when a parameter begins just as one does in the text of the request's messages (a file the model copies). A model that alters such text while it copies it can still produce a parameter it did not mean; clients should check arguments that matter.

## Request diagnostics

Set `ASTRAL_REQUEST_LOG=/path/to/requests.jsonl` for `astral serve` to append per-request observations. A new file is readable by its owner only, and it ends at `ASTRAL_REQUEST_LOG_MIB` (default 1024): the server then says so once and records nothing more. Use a separate file per serving process. Without the variable, the serving path creates no trace records and performs no additional device reads. An open failure prevents the server from starting. If a write or flush fails after startup, the server reports it once on stderr, disables the request trace, and continues serving. The trace may end with a partial line or lack the terminal event.

Each JSON line has `version`, `boot`, `request_id`, `event`, `elapsed_us` and `data`. The request ID is the ID in the HTTP completion or stream. Pair it with the server's `boot` value to distinguish process restarts. Elapsed times are host wall-clock intervals from the request's submission. Warm-up runs are outside request events.

| Event | Data |
|---|---|
| `request_queued` | Effective `plain` or `spec` mode, prompt token count and output budget. |
| `kv_layout` | Actual capacity, block limit, and visit order. Each visit records cache slot, physical layer, loop pass, F16 or e4m3 format, SWA window and allocated physical rows. A logical position maps to physical row `position % physical_rows` within that slot. Repeated physical layers have separate visits and cache slots. |
| `prefill_block` | Block index, starting position, row count, target-evaluated and committed ends, target path and completed target/draft graph launch counts. Target and draft times include host preparation and synchronization. A cancelled block identifies the next stage skipped. If cancellation reached the draft boundary, the target rows have completed and the logical commit has been skipped. |
| `spec_prime` | The initial proposal graph and its host duration. The next anchor is the first generated token position after the prompt. This stage leaves the target's committed position unchanged. |
| `verify_commit` | One synchronized round graph, its time through host result read, the evaluated and committed ends, accepted draft count, returned token count and next anchor position. This graph includes verification, state commit, and the next proposal. |
| `request_end` | Queue or worker phase, finish reason, committed end and the number of tokens the worker enqueued for the API. A queued cancellation shows zero committed positions. |

All position bounds are zero-based and end-exclusive. A successful target block or verify round covers the worker's target visits in `kv_layout`. With the existing partial-forward diagnostic, `target_visit_slot_limit` restricts prefill target work to slot IDs below that limit. A graph launch is recorded once per completed graph. The layout is reusable for each block or round.

A verify graph at position 64 with three drafts evaluates positions 64–67. If one draft matches, it commits positions 64–65 and returns two tokens. The second returned token is the next anchor at position 66. Its target state is consumed only if a later round accepts work at that position. The worker enqueued count measures channel sends to the HTTP handler. HTTP delivery and the final API finish reason can differ when the handler closes early or applies stop strings.

Use the CPU reader to check a retained request for position, launch and visit consistency. A completed nonempty request needs full prefill evidence and an initial draft launch in speculative mode. An HTTP `length` completion must enqueue its admitted token budget. The worker can report `stop` with zero enqueued tokens if the first sampled token is EOS.

```bash
python3 bench/serving/check_request_log.py /path/to/requests.jsonl chatcmpl-7
```

`ASTRAL_PREFILL_LOG` keeps its stderr fields for lab runs. `ASTRAL_SPEC_LOG` is the explicit numerical diagnostic for speculative rounds. A write or flush failure in that log returns a speculative decode error. With `ASTRAL_SPEC_LOG_PROPOSALS` enabled, it also reads the proposal tokens and next position from the device. Request timings locate work and cancellation boundaries. Profiling graph instantiation or kernel duration requires separate CUDA evidence.

### Qwen4 timing and activity

The worker's `host_rows` array gives the number of host table reads, their total milliseconds and their maximum milliseconds for this request. In single-session scheduling a yielded prefill records its segment in `request_yield`, and `request_end` covers the final segment. Sum counts and totals across those events and take the largest maximum. Warm-up work is excluded. The process-wide `io_read_bytes` delta may include concurrent requests (`io_read_scope=process_window`). `first_ms` starts when the worker starts the request and ends at the first token send. Client time to first token also includes admission, queueing and transport.

For concurrent sessions, `own_ms[1]` includes each full merged decode round experienced by that member. `merged_ms` isolates these full durations and is repeated for every participating member. Only `merged_part_ms` apportions each round by member rows. Sum the shares across all members of the same complete rounds to recover worker elapsed time. None of these fields measures CUDA kernel time.

### Output time limit

`ASTRAL_MAX_REQUEST_SECONDS` starts at the first generated token received by the handler. On expiry the handler requests a halt even during worker silence or SSE backpressure. It allows up to 100 ms for cache accounting and returns `length` (Responses uses `incomplete` with `max_output_tokens`). A late worker completion cannot override the time limit. Stop-string handling allows up to one second for accounting, capped by the remaining output time. Missing acknowledgements count as zero cached tokens. GPU work may still be finishing. Each network write has its own timeout. A stalled client can receive the finish event later or lose the connection before delivery.

### Graceful shutdown and draining

During model loading, `SIGINT` or `SIGTERM` exits immediately with status `128 + signal`. Once listening, both servers start draining and stop accepting connections on the first signal. No marker file is required. Requests that still reach admission during the drain receive `503` (`engine_unavailable`) on `/ready`, generation and tokenization routes, as well as on follow-up requests sent over reused keep-alive connections (truly idle keep-alive sockets close cleanly). New TCP connections may fail outright.

Active handlers and the engine worker share a drain deadline. Set a positive number of seconds with `--shutdown-timeout`, then `ASTRAL_SHUTDOWN_TIMEOUT_SECONDS` if the flag is absent (default `30`). On normal shutdown the server closes the queue and joins the worker. At timeout it requests cancellation and allows a short additional wait. A stuck worker may be detached, so a complete log flush is not guaranteed. A second signal forces immediate exit with status `128 + signal`.

#### Operator marker-file draining (`ASTRAL_DRAIN_FILE`)

`ASTRAL_DRAIN_FILE` remains supported for operators who want to drain traffic and verify quiescence before sending `SIGTERM` (for example, behind a load balancer that polls `/ready` before removing an instance). Set `ASTRAL_DRAIN_FILE` to an absolute path in an existing local directory writable only by the operator. Leave the file absent during normal service. With this option unset the `/drained` endpoint is disabled. Keep `/drained` private and exclude it from reverse proxies. It accepts loopback connections with an allowed Host header.

1. Remove the instance from routing and create an empty regular file at the configured path. Keep it present until shutdown. New generation and tokenization requests get HTTP 503. Previously admitted jobs can finish, including requests that yield and resume. Health can remain green while readiness is false.
2. Poll `GET /drained` locally. Proceed only on HTTP 200 with `requested` and `drained` both true. The live queue (`queued`), dispatched jobs still held by a worker or handler (`dispatched`) and admitted HTTP handlers (`handlers`) must all be zero. Counters can overlap. A marker lookup error blocks admission and cannot authorize shutdown. If a shutdown signal arrives while `ASTRAL_DRAIN_FILE` is configured, in-memory signal draining activates alongside the marker check and `GET /drained` reports `requested: true` (unless marker lookup failed).
3. To cancel maintenance or allow service again before sending a shutdown signal, remove the marker and check `/ready`. A stale marker keeps a restarted instance draining.

`recording` reports request-log availability independently of activity. It is null when logging is unconfigured and false after exhaustion or a write failure. File timestamps and missing events never establish idleness. On older builds without the drain endpoint, confirm quiescence independently before stopping the service.
