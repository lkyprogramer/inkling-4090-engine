# Quickstart

> **Language / 语言:** **English** · [简体中文](quickstart.zh-CN.md)

This guide covers building for an RTX 4090 (`sm_89`) and serving both **Qwen4-35B-A3B** (`astral serve-qwen4` and `examples/qwen4_rtx4090_serve.sh`) and **Inkling 2 Mini** (`astral serve`).

## Qwen4-35B-A3B on RTX 4090

### 1. Build for RTX 4090 (`sm_89`)

Compile `astral` targeting Ada Lovelace (`sm_89`) and verify the CUDA kernels on your GPU:

```bash
ASTRAL_CUDA_ARCHS=89 cargo build --release
./target/release/astral selftest
```

### 2. Start the server

For the default production RTX 4090 configuration (`--preset qwen4-rtx4090`, which resolves to `qwen4-rtx4090@4`: `97` locked settings, `206,848`-token context, `5,840 MiB` CUDA VMM block pool across `4` active sessions, 6-bit dense & DFlash2 draft, `IQ3_S` routed experts, `FP8` K/V, zero-snapshot `Lazy` merged verify, `30,720 MiB` pinned host tier, and `/v1/responses`), use [`examples/qwen4_rtx4090_serve.sh`](../../examples/qwen4_rtx4090_serve.sh). Note that `qwen4-rtx4090@4` (runtime-identical to `@3`, without the 23 retired `Kind::Fixed` shims) enables `ASTRAL_Q4_IDX_K16=1` so the attention index scores keys rounded to `f16` (outputs may differ from `@2`/`@1`); set `PRESET=qwen4-rtx4090@1` to reproduce the historical `@1` benchmark baseline (or `PRESET=qwen4-rtx4090@2` for bit-identical `@2`):

Start immediately with only `MODELS` set (when `DRAFT_VOCAB` is unset, the script falls back to `ASTRAL_Q4_HEAD=nvfp4`):

```bash
MODELS=/path/to/models ./examples/qwen4_rtx4090_serve.sh
```

To upgrade to the measured `ASTRAL_Q4_HEAD=hybrid` head (recovering the 3%–4% draft acceptance gain), build a corpus-derived draft vocabulary (`ids.txt`, at least 16 and up to 65,536 distinct valid IDs) from representative UTF-8 text and pass `DRAFT_VOCAB`:

```bash
./target/release/astral build-draft-vocab /path/to/models/qwen4-nvfp4 --input corpus.txt --out ids.txt
MODELS=/path/to/models DRAFT_VOCAB="$PWD/ids.txt" ./examples/qwen4_rtx4090_serve.sh
```

The script expects `$MODELS` to contain `qwen4-nvfp4/`, `qwen4-dflash2/`, `qwen4-gsq-rco/`, and `swift-attn/` (see the header comments in [`examples/qwen4_rtx4090_serve.sh`](../../examples/qwen4_rtx4090_serve.sh), the [RTX 4090 benchmarks](../benchmarks/qwen4_35b_a3b_rtx4090.md), and the [RTX 4090 architecture report](../design/rtx4090-architecture-and-systems-report.md)). Any trailing flags (such as `--host`, `--port`, or `--name`) are forwarded to `astral serve-qwen4`.

Or invoke the locked preset directly (unversioned `qwen4-rtx4090` resolves to `qwen4-rtx4090@4` with `97` settings and a `5,840 MiB` KV pool; pass `--preset qwen4-rtx4090@1` to pin the historical benchmark baseline):

```bash
ASTRAL_Q4_EXPERTS_GGUF=/path/to/qwen4-gsq-rco/model.gguf \
ASTRAL_Q4_DRAFT_VOCAB="$PWD/ids.txt" \
ASTRAL_Q4_OVERLAY=/path/to/swift-attn \
./target/release/astral serve-qwen4 /path/to/qwen4-nvfp4 \
  --draft /path/to/qwen4-dflash2 \
  --preset qwen4-rtx4090
```

To launch `astral serve-qwen4` without the preset using custom options:

```bash
./target/release/astral serve-qwen4 /path/to/qwen4-nvfp4 --draft /path/to/qwen4-dflash2 --ctx 8192 --tmax 128
```

Pass `--no-draft` instead of `--draft <dir>` to serve without speculative decoding. Defaults are `--ctx 8192`, `--tmax 128`, `--host 127.0.0.1`, `--port 8000`, `--name qwen4-35b-a3b`, and `--queue 64`. See the [Qwen4-35B-A3B server reference](../serving/openai_compatible_server.md#qwen4-35b-a3b) for all options and environment variables.

### 3. Send a request

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "What is 17 * 23?"}], "max_tokens": 400}'
```

Check readiness with `GET /ready` (`200 ready` when the server can accept work, `503` when the queue is full).

---

## Inkling 2 Mini

### 1. Get the model files

Astral runs Inkling 2 Mini from its native checkpoint directory: the safetensors weights, the tokenizer (`tokenizer.json`), the configuration (`config.json`, with `mtp_config`) and the DSpark draft (`mtp.safetensors`).

A GGUF file of the model works too: pass it as the model and the checkpoint directory with `--checkpoint`, for the tokenizer and the draft.

### 2. Start the server

```bash
./target/release/astral serve Inkling-2-Mini/
```

Loading takes about half a minute: weights, draft, and CUDA graph capture. The server is ready when it prints:

```text
astral: serving inkling-2-mini on http://127.0.0.1:8000 (context 8192, draft k = 6)
```

Add `--no-draft` to serve without speculative decoding, `--draft <dir>` to use a DFlash2 block-diffusion draft instead of DSpark (auto-detected from the checkpoint), or `--ctx 205824` (uses FP8 global K/V automatically above `132,096` tokens). See the [server reference](../serving/openai_compatible_server.md) for every option.

### 3. Send a request

With `curl`:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "inkling-2-mini", "messages": [{"role": "user", "content": "What is 17 * 23?"}], "max_tokens": 400}'
```

With the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="inkling-2-mini",
    messages=[{"role": "user", "content": "What is 17 * 23?"}],
    max_tokens=400,
)
print(resp.choices[0].message.content)
```

The model's thinking is returned separately, in `reasoning_content`. More examples are in [`examples/`](../../examples/).

## Offline generation

The CLI can also generate from token ids without a server:

```bash
./target/release/astral generate Inkling-2-Mini/ 64 <token ids...>
./target/release/astral spec-generate Inkling-2-Mini/ Inkling-2-Mini/ 6 512 @prompt.ids
```

`spec-generate` also runs plain decoding afterwards and reports how closely the two outputs agree.
