# 快速上手（Quickstart）

> **语言 / Language:** [English](quickstart.md) · **简体中文**

本指南介绍如何面向单张 RTX 4090（`sm_89`）编译引擎，并启动 **Qwen4-35B-A3B**（`astral serve-qwen4` 与 `examples/qwen4_rtx4090_serve.sh`）或 **Inkling 2 Mini**（`astral serve`）推理服务。

## 在 RTX 4090 上服务 Qwen4-35B-A3B

### 1. 面向 RTX 4090（`sm_89`）构建并自检

指定 Ada Lovelace（`sm_89`）编译 `astral`，并在本机 GPU 上对照 CPU 参考实现运行内核自检：

```bash
ASTRAL_CUDA_ARCHS=89 cargo build --release
./target/release/astral selftest
```

### 2. 启动服务端

若要运行默认生产级 RTX 4090 配置（`--preset qwen4-rtx4090`，解析至 `qwen4-rtx4090@4`：`97` 项锁定参数、`206,848` 上下文、`5,840 MiB` CUDA VMM 虚拟内存块池支撑 `4` 个活跃会话、6-bit 稠密层与 DFlash2 草稿、`IQ3_S` 路由专家、`FP8` K/V、零快照 `Lazy` 跨会话合并 Verify、`30,720 MiB` 主机锁页驻留池及 `/v1/responses` 接口），直接使用 [`examples/qwen4_rtx4090_serve.sh`](../../examples/qwen4_rtx4090_serve.sh)。注意 `qwen4-rtx4090@4`（在 `@3` 基础上移除了 23 项已退役的 `Kind::Fixed` 兼容垫片，运行时行为与 `@3` 一致）启用了 `ASTRAL_Q4_IDX_K16=1`，注意力索引改用舍入到 `f16` 的键打分，输出可能与 `@2`/`@1` 不同；如需复现历史 `@1` 基准基线，可传入 `PRESET=qwen4-rtx4090@1`（或传入 `PRESET=qwen4-rtx4090@2` 使用逐位一致的 `@2`）：

首次启动只需指定 `MODELS`（未设置 `DRAFT_VOCAB` 时，脚本会自动回退到 `ASTRAL_Q4_HEAD=nvfp4`）：

```bash
MODELS=/path/to/models ./examples/qwen4_rtx4090_serve.sh
```

若要升级至实测最优的 `ASTRAL_Q4_HEAD=hybrid` 混合输出头（找回约 3%–4% 的草稿接受率收益），可使用内置命令从代表性 UTF-8 语料生成草稿词表（`ids.txt`，至少 16 个、默认最多 65,536 个有效且不同的 token ID），再通过 `DRAFT_VOCAB` 启动：

```bash
./target/release/astral build-draft-vocab /path/to/models/qwen4-nvfp4 --input corpus.txt --out ids.txt
MODELS=/path/to/models DRAFT_VOCAB="$PWD/ids.txt" ./examples/qwen4_rtx4090_serve.sh
```

脚本默认从 `$MODELS` 目录下读取 `qwen4-nvfp4/`、`qwen4-dflash2/`、`qwen4-gsq-rco/` 与 `swift-attn/`（模型来源与目录约定见 [`examples/qwen4_rtx4090_serve.sh`](../../examples/qwen4_rtx4090_serve.sh) 头部注释、[RTX 4090 基准评测](../benchmarks/qwen4_35b_a3b_rtx4090.zh-CN.md)与[底层架构报告](../design/rtx4090-architecture-and-systems-report.zh-CN.md)）。脚本后的附加命令行参数（如 `--host`、`--port`、`--name`）会原样透传给 `astral serve-qwen4`。

也可以直接通过命令行调用锁定预设（不带版本号的 `qwen4-rtx4090` 会解析至 `qwen4-rtx4090@4`，包含 `97` 项参数与 `5,840 MiB` KV 池；传入 `--preset qwen4-rtx4090@1` 可锁定历史基准基线）：

```bash
ASTRAL_Q4_EXPERTS_GGUF=/path/to/qwen4-gsq-rco/model.gguf \
ASTRAL_Q4_DRAFT_VOCAB="$PWD/ids.txt" \
ASTRAL_Q4_OVERLAY=/path/to/swift-attn \
./target/release/astral serve-qwen4 /path/to/qwen4-nvfp4 \
  --draft /path/to/qwen4-dflash2 \
  --preset qwen4-rtx4090
```

若不使用预设、以最小自定义参数直接启动 `astral serve-qwen4`：

```bash
./target/release/astral serve-qwen4 /path/to/qwen4-nvfp4 --draft /path/to/qwen4-dflash2 --ctx 8192 --tmax 128
```

将 `--draft <dir>` 替换为 `--no-draft` 即可关闭投机解码。未指定预设时的命令行默认值为 `--ctx 8192`、`--tmax 128`、`--host 127.0.0.1`、`--port 8000`、`--name qwen4-35b-a3b`、`--queue 64`。全量参数与环境变量说明见 [Qwen4-35B-A3B 服务端参考](../serving/openai_compatible_server.md#qwen4-35b-a3b) 与[环境变量与预设](../configuration/environment_variables.zh-CN.md)。

### 3. 发送请求

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "What is 17 * 23?"}], "max_tokens": 400}'
```

可通过 `GET /ready` 探测就绪状态（可接收请求时返回 `200 ready`，队列已满时返回 `503`）。

---

## 在 RTX 4090 上服务 Inkling 2 Mini

### 1. 准备模型文件

Astral 支持直接从 Inkling 2 Mini 原生检查点目录加载：包含 safetensors 权重、分词器（`tokenizer.json`）、配置文件（含 `mtp_config` 的 `config.json`）以及 DSpark 草稿权重（`mtp.safetensors`）。

同样支持 GGUF 格式权重：将 `.gguf` 文件作为主模型路径传入，并通过 `--checkpoint <dir>` 指定包含分词器与草稿权重的原生目录即可。

### 2. 启动服务端

```bash
./target/release/astral serve Inkling-2-Mini/
```

加载权重、草稿模型并完成 CUDA Graph 捕获约需半分钟；就绪后会打印：

```text
astral: serving inkling-2-mini on http://127.0.0.1:8000 (context 8192, draft k = 6)
```

传入 `--no-draft` 可关闭投机解码；传入 `--draft <dir>` 可改用 DFlash2 块扩散草稿模型（自动识别草稿类型）；传入 `--ctx 205824` 可启用满血 200K 上下文（超过 `132,096` tokens 时自动开启 `FP8` 全局 K/V）。完整选项见[服务端参考](../serving/openai_compatible_server.md)。

### 3. 发送请求

使用 `curl`：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "inkling-2-mini", "messages": [{"role": "user", "content": "What is 17 * 23?"}], "max_tokens": 400}'
```

使用 OpenAI Python SDK：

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

模型的思考过程会单独在 `reasoning_content` 字段返回（并在 `usage.completion_tokens_details.reasoning_tokens` 中单独计量思考 token 数）。更多调用示例见 [`examples/`](../../examples/)。

## 命令行离线生成

无需启动 HTTP 服务，也可直接输入 token id 进行离线生成与投机一致性校验：

```bash
./target/release/astral generate Inkling-2-Mini/ 64 <token ids...>
./target/release/astral spec-generate Inkling-2-Mini/ Inkling-2-Mini/ 6 512 @prompt.ids
```

`spec-generate` 会在投机生成结束后自动沿同一路径运行无草稿解码，并输出两者的逐位置吻合度报告。
