# Astral Inference Server（`inkling-4090-engine`）文档中心

> **语言 / Language:** [English](README.md) · **简体中文**

`inkling-4090-engine` 是面向单张 **RTX 4090（`sm_89`）** 深度定制的 Astral Inference Server 分支，基于 Rust（`15` 个工作区 crate）与手写 CUDA C++ 内核构建，在零 Python 运行时依赖下承载 **Qwen4-35B-A3B**（`206,848` token 上下文）与 **Inkling 2 Mini**（`205,824` token 上下文）推理服务。

## 底层架构与技术报告

- **[《单张 RTX 4090 上的 200K 上下文 MoE 推理引擎：底层架构、内核与系统技术报告》](design/rtx4090-architecture-and-systems-report.zh-CN.md)**（[English](design/rtx4090-architecture-and-systems-report.md)）：完整覆盖 `24 GiB` 显存 + `62.46 GiB` 无 swap 主机双池预算、CUDA VMM `2 MiB` `BlockPool`、`sm_89` 行宽特化预填充/解码/验证内核、零快照 `Lazy` 投机解码、`4` 会话合并 Verify 图、四锚点 GDN 前缀检查点、CPU 符号故障注入模拟器与 `sm_89` 证伪路径档案
- [确定性 SVG 架构图生成脚本](assets/diagrams/make_diagrams.py)：纯 Python 标准库一键生成中英双语架构图 —— [`qwen4_dual_pool_vmm.zh-CN.svg`](assets/diagrams/qwen4_dual_pool_vmm.zh-CN.svg)、[`qwen4_prefill_and_verify.zh-CN.svg`](assets/diagrams/qwen4_prefill_and_verify.zh-CN.svg)、[`qwen4_lazy_merged_verify.zh-CN.svg`](assets/diagrams/qwen4_lazy_merged_verify.zh-CN.svg) 与 [`qwen4_agent_latency_ladder.zh-CN.svg`](assets/diagrams/qwen4_agent_latency_ladder.zh-CN.svg)（及对应英文 `.svg`）
- [Qwen4 代码逐行审查与微基准审计](design/qwen4-code-review-20261221.md)（中文，2026-12-22）：内核与主机侧 P0/P1 微基准实测与审查记录
- [循环前向探针（`astral trace`）](trace.md)：零扰动导出并校验循环 MoE 的跨遍消息、门控与路由分布

## 快速开始

- [安装与构建](getting_started/installation.md)：环境依赖、不改动宿主机驱动构建 `sm_89` 二进制、运行 `astral selftest`
- [快速上手](getting_started/quickstart.zh-CN.md)（[English](getting_started/quickstart.md)）：启动 Qwen4-35B-A3B（`--preset qwen4-rtx4090`）或 Inkling 2 Mini 并发送请求

## 服务与核心特性

- [OpenAI 兼容服务端参考](serving/openai_compatible_server.md)：`/v1/chat/completions`、`/v1/completions`、Codex `/v1/responses`、请求体配额、`Host` 头 DNS 重绑定防护、`cache_salt` 前缀隔离、请求诊断日志及 [Qwen4-35B-A3B 服务专节](serving/openai_compatible_server.md#qwen4-35b-a3b)
- [投机解码机制详解](features/speculative_decoding.zh-CN.md)（[English](features/speculative_decoding.md)）：Qwen4 6-bit Tensor-Core `DFlash2` + `Lazy` 零快照递推提交 + 跨会话合并 Verify + 提示词 n-gram 查找，以及 Inkling `DSpark` / `DFlash2`
- [环境变量与版本化预设](configuration/environment_variables.zh-CN.md)（[English](configuration/environment_variables.md)）：`--preset qwen4-rtx4090@1` 114 项锁定参数拆解、启动期依赖图校验与运行时调优开关

## 基准评测与硬件指南

- [基准评测：RTX 4090 上的 Qwen4-35B-A3B](benchmarks/qwen4_35b_a3b_rtx4090.zh-CN.md)（[English](benchmarks/qwen4_35b_a3b_rtx4090.md)）：冷预填充（`204.8K` `16.19 s`）、无草稿解码（达理论带宽下限 `67–70%`）、`DFlash2` 投机解码、多锚点 Agent TTFT（`53–135 ms`）、VMM `BlockPool` 槽位切换（`0.6–0.9 ms`）、跨会话合并验证及同卡 `NInfer` / `Seppia` 对照
- [基准评测：RTX 4090 上的 Inkling 2 Mini](benchmarks/inkling2_mini_rtx4090.md) 与 [H100 上游基线](benchmarks/inkling2_mini.md)
- [RTX 4090（`sm_89`）硬件专题指南](hardware/rtx4090.md)：Ada 与 Hopper 内核差异、`205,824` 上下文 `FP8` 全局 KV、4 行共享 Verify 注意力、`llama.cpp` 数值一致性对标与可变循环遍数实验
- [支持模型列表](models/supported_models.zh-CN.md)（[English](models/supported_models.md)）与 [支持硬件列表](hardware/supported_hardware.md)
- [`llama.cpp` 对标评测工具集](../bench/llamacpp_compare/README.md)

## 上游设计基线

- [总体设计规范](design/spec.md)、分模块规范 [design/spec/](design/spec/)、架构决策记录 [ADRs](design/adr/)、[上游工程日志](design/engineering-log.md)（A100 / H100 基线）与 [Inkling RTX 4090 初期审查报告](design/inkling-4090-review-and-validation-20261201.md)（中文，2026-12-01）
- [上游原始 README](UPSTREAM_README.md)：Synthetic Minds 原始项目说明（H100 评测、版本说明与引用信息）
