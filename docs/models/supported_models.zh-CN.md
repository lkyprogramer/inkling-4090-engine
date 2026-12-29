# 支持模型列表（Supported Models）

> **语言 / Language:** [English](supported_models.md) · **简体中文**

Astral 中的每一种模型架构均在底层逐内核原生实现，并逐层对照参考实现完成数值精度校验。

| 模型 | 架构标识与结构特征 | 权重来源 | HTTP 服务 | 投机解码 | 校验基线与文档 |
|---|---|---|---|---|---|
| **Inkling 2 Mini** | `inkling2_loop`（循环 MoE，跨 3 遍核心循环共 48 次层访问、注意力残差库、4 站点短卷积） | 原生 safetensors 目录或 GGUF | ✅ `serve`（RTX 4090 单卡最高 `205,824` 上下文） | ✅ DSpark（`mtp.safetensors`）或 DFlash2（`--draft <dir>`） | 逐层对照 `llama.cpp` 校验；见 [Inkling RTX 4090 评测](../benchmarks/inkling2_mini_rtx4090.md) |
| **Qwen3.8-27B** | 混合 Gated DeltaNet + 注意力架构 | safetensors 主投影须为 MXFP4（每字节两个值，每 32 个权重一个 E8M0 标度字节），嵌入、输出头与线性注意力 A/B 使用 BF16 | 仅 CLI | — | 贪婪输出与 vLLM 一致 |
| **Qwen4-35B-A3B** | `qwen4_moe`：30 层 Gated DeltaNet + 10 层索引稀疏注意力（`QSA`），256 专家（激活 top-8），逐层 n-gram 词嵌入（`PLE`），4 流超连接（`HC`） | 原生 safetensors 目录；路由专家支持从 IQ GGUF 加载（`ASTRAL_Q4_EXPERTS_GGUF`），注意力支持加载覆盖层（`ASTRAL_Q4_OVERLAY`） | ✅ `serve-qwen4 --preset qwen4-rtx4090@1`（`206,848` 上下文，`4` 会话 VMM 块池） | ✅ 6-bit DFlash2 + `Lazy` 合并 Verify + 提示词查找 | 对照转写自 transformers 的 `f64` CPU 参考实现逐层校验；见 [Qwen4 评测](../benchmarks/qwen4_35b_a3b_rtx4090.zh-CN.md) 与 [底层架构报告](../design/rtx4090-architecture-and-systems-report.zh-CN.md) |

## 输入模态与分词说明

- 当前仅支持纯文本输入，暂不支持向 Inkling 2 Mini 与 Qwen4-35B-A3B 传入图像输入。
- 直接使用检查点自带的分词器与聊天模板；Astral 原生移植的聊天模板渲染器产出的 token id 序列与官方参考实现完全一致。
