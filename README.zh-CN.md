<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logos/synthetic-minds-logo-dark.png">
    <img alt="Synthetic Minds" src="docs/assets/logos/synthetic-minds-logo-light.png" width=50%>
  </picture>
</p>

<h1 align="center">Astral Inference Server (<code>inkling-4090-engine</code>)</h1>

<h3 align="center">
基于 Rust 与手写 <code>sm_89</code> CUDA 的单卡 200K 上下文 MoE 推理与 Coding Agent 服务引擎
</h3>

<p align="center">
| <a href="README.md"><b>English</b></a> | <a href="docs/design/rtx4090-architecture-and-systems-report.zh-CN.md"><b>底层架构报告</b></a> | <a href="docs/README.zh-CN.md"><b>文档中心</b></a> | <a href="docs/benchmarks/qwen4_35b_a3b_rtx4090.zh-CN.md"><b>Qwen4 基准评测</b></a> | <a href="docs/benchmarks/inkling2_mini_rtx4090.md"><b>Inkling 评测</b></a> | <a href="docs/getting_started/quickstart.zh-CN.md"><b>快速上手</b></a> | <a href="CONTRIBUTING.md"><b>贡献指南</b></a> |
</p>

> [!IMPORTANT]
> **关于本分支。** `inkling-4090-engine` 是 Synthetic Minds LTD 开源项目 [Astral Inference Server](https://github.com/syntheticminds-lab/Astral-Inference-Server) 的非官方工程分支，专为单张 **24 GiB GeForce RTX 4090（`sm_89`，PCIe Gen3 x16）** 深度定制：在生产环境中承载 **Qwen4-35B-A3B**（`206,848` token 活跃上下文容量）的 Coding Agent（pi、Codex）高强度推理，并支持 **Inkling 2 Mini**（`205,824` token 上下文）的循环 MoE 研究。本项目与 Synthetic Minds LTD 无隶属或背书关系；“Astral” 为其商标，此处仅用于指明代码来源。Crate 与二进制名称保持不变；上游原始说明文档保留于 [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md)。

---

## 单张 24 GiB RTX 4090 核心特性总览

构建于上游 `49a0a2b` 之上（`15` 个 Rust crate 共约 `65K` 行 Rust + 约 `17K` 行手写 CUDA C++，零 Python 运行时依赖），围绕 `8.1 GB/s` PCIe Gen3 主机链路与 `62.46 GiB` 无 swap 主机内存两道硬边界进行全栈协同设计：

- **Qwen4-35B-A3B 满血 206,848 上下文服务（`astral serve-qwen4 --preset qwen4-rtx4090@3`）：** 将 40 层混合线性递推（`30` 层 Gated DeltaNet）+ 索引稀疏注意力（`10` 层 `QSA`）、256 专家 MoE 的每步激活权重全部常驻显存，仅将 `20.02 GiB` 的第 2 层 3-gram `PLE` + 词嵌入表以及降级休眠会话置于主机内存。
- **200K 上下文下亚 100 ms 的 Coding Agent 多轮续写体验：** 依托四锚点递推状态检查点（`PREFIX_FIRST` 共享工具前缀锚点、`8,192` token 固定网格、`end − 256` 尾部检查点配尾内二分、以及提示词末尾检查点）与长消息分段分词缓存，在 `200K` 上下文下将工具返回追加压至 **`53 ms`**、新建会话压至 **`78 ms`**、末尾提问编辑压至 **`89–108 ms`**，CUDA VMM `2 MiB` 块池内的活跃会话显存切换压至 **`0.6–0.9 ms`**。
- **零快照 `Lazy` 投机解码与跨会话合并 Verify：** 将 GDN 与 PLE 的原地递推状态提交延迟至下一轮接受长度揭晓之后（草稿被拒时 **0 字节快照、0 字节回滚**），并通过设备基址偏移表 `tab` 将最多 `4` 个并发会话（总计 `≤ 8` 行）合并进同一张预捕获 CUDA Graph 验证，在叠加 `1 / 2 / 3` 个后台会话并发时使交互主会话仍保持单跑 **`0.91 / 0.81 / 0.82×`** 的解码速度。
- **Inkling 2 Mini 循环 MoE 引擎（`astral serve`）：** 原生 `sm_89` 移植（无草稿吞吐达 `llama.cpp` 的 `1.90–1.92×`，开启 DSpark 达 `2.28×`），通过 `3,072` 行 SWA 环形缓冲 + `FP8 (E4M3)` 全局 KV 解锁单卡 `205,824` 上下文（`200K` DFlash2 达 `192.5 tok/s`），`131K` 冷预填充降至 `19.2 s`，并支持可变循环遍数（`ASTRAL_PASSES=1..10`）与零扰动位级一致的循环动力学探针（`astral trace`）。
- **严密数值验证与生产工程治理：** 三层数值门控契约（逐位一致、参考引擎自噪声、`420 + 105` 配对任务集）、无 GPU 的 CPU 符号驻留与故障注入模拟器（`3,000` 个随机种子、`487,286` 次请求、`198,196` 次主动故障注入零泄漏零串扰）、加载前全量校验的 `120` 项不可变版本化预设，以及编译期 `cuobjdump` SASS 硬件操作码静态门控。

完整的双池内存公式、内核宽度特化分派表与证伪实验档案请参阅：**[《单张 RTX 4090 上的 200K 上下文 MoE 推理引擎：底层架构、内核与系统技术报告》](docs/design/rtx4090-architecture-and-systems-report.zh-CN.md)**（[English Version](docs/design/rtx4090-architecture-and-systems-report.md)）。

---

## Qwen4-35B-A3B（`serve-qwen4`）

![Qwen4 双池内存预算与 CUDA VMM 2 MiB 块池架构](docs/assets/diagrams/qwen4_dual_pool_vmm.zh-CN.svg)

### 单张 RTX 4090 实测性能（`24,564 MiB`，PCIe Gen3 x16）

使用 `ASTRAL_CUDA_ARCHS=89 cargo build --release` 编译，并通过 [examples/qwen4_rtx4090_serve.sh](examples/qwen4_rtx4090_serve.sh) 一键启动最新锁定生产预设（`qwen4-rtx4090@3`，`120` 项参数、`5,840 MiB` KV 池）。下方历史基准评测表基于 `qwen4-rtx4090@1` 采集（设置 `PRESET=qwen4-rtx4090@1` 可复现）；详细评测方法、负载定义与台账回执链接见：**[docs/benchmarks/qwen4_35b_a3b_rtx4090.zh-CN.md](docs/benchmarks/qwen4_35b_a3b_rtx4090.zh-CN.md)**。

| 评测维度 | 负载与测量口径 | 实测结果 |
|---|---|---|
| **投机解码（`DFlash2`）** | `32K` / `204.8K` 长文档多轮问答（贪婪，HTTP 端到端） | **`297` / `274 tok/s`**（`3.37` / `3.65 ms/tok`） |
| **投机解码（`DFlash2`）** | 真实 `pi` Coding Agent 生产会话（采样模式，中位数） | **`299 tok/s`**（各生产窗口 `290–311 tok/s`） |
| **无草稿解码（Plain）** | 服务路径（GPU argmax），`8K` / `204.8K` 上下文 | **`228–233` / `206 tok/s`**（达 `945.9 GB/s` 带宽理论下限的 `68–70%` / `67%`） |
| **冷启动预填充（HTTP TTFT）** | 冷请求经 HTTP 至首 token 输出，`32K` / `204.8K` tokens | **`2.50 s` / `16.19 s`**（`13.1K` / `12.6K tok/s`；纯内核 `15.79 s`） |
| **冷预填充重写演进轨迹** | `204,800` token CLI 门控（`M2a` → `H-S` 基线 → `P12`） | **`127.3 s` → `54.7 s` → `17.49 s`**（同一 `H-S` 权重上提速 `3.13×`） |
| **Agent 前缀与多轮复用（`200K`）** | 工具追加 / `PREFIX_FIRST` 新会话 / 末尾编辑 / `8K` 网格深层编辑 | **`53 ms` / `78 ms` / `89–108 ms` / `1,138 ms`** TTFT |
| **多级会话驻留与切换** | VMM `BlockPool` 槽位切换 / L1 显存恢复 / L2 主机锁页恢复 | **`0.6–0.9 ms` / `86 ms` p50 / `135 ms` p50**（对比无主机层冷重算 `1,595 ms`） |
| **多会话合并 Verify** | 叠加 `1 / 2 / 3` 个后台会话时的主会话速率保持比（`MERGE=8` vs 轮转） | **`0.91 / 0.81 / 0.82×`** 单跑速率（未合并轮转为 `0.65 / 0.64 / 0.63×`；4 路总吞吐 `1.305×`） |

已纳入 `--preset qwen4-rtx4090@1` 的后续逐位一致单轮加速项（各项独立配对实测，未与上表长文档基准做乘法叠加）：
- **`ASTRAL_Q4_Q6MMA_PIPE=1`：** 对 `< 256` 行块的 6-bit Tensor-Core 稠密 GEMV 实施 4 级 `cp.async` 流水（`549` 条请求上 `8.807 → 8.579 ms/轮`，**`−2.6%`**）。
- **`ASTRAL_Q4_SAMPLE_SEL=1`：** 每行 64 个 GPU 线程块单次同步完成候选过滤与精确 `top_k` 阈值选取（`102` 条采样 `pi` 请求上 `7.990 → 7.825 ms/轮`，**`−2.07%`**）。
- **`ASTRAL_Q4_IDX_FUSE` + `GDN_FUSE` + `ATTN_FUSE`：** Verify 路径索引 top-k、GDN 卷积预处理与稀疏注意力门控细粒度内核融合（`102` 条 `pi` 请求上 `7.512 → 7.366 ms/轮`，**`−1.94%`**）。
- **`ASTRAL_Q4_DRAFT=q6` + `DRAFT_ATTN_TC` + `DRAFT_FUSE` + `DRAFT_PAR`：** 6-bit Tensor-Core DFlash2 草稿将单次提案耗时从 **`1.05 ms` 压至 `0.70 ms`**，每轮保留 token 数维持 `3.648 → 3.646`。

![200K Coding Agent 首 Token 响应与会话切换延迟阶梯](docs/assets/diagrams/qwen4_agent_latency_ladder.zh-CN.svg)

### 核心底层设计机制

1. **按张量族精细配比的混合精度预算：** 路由专家采用 `GSQ-RCO IQ3_S`（立省 `4.66 GiB`，解锁 `--tmax 4096`），稠密主干组（`gdn,qsa,shared,ple`）采用 `6-bit` 紧凑打包，注意力投影叠加 `130` 个 Swift BF16 覆盖张量（缩短 `24%` 思考长度），LM Head 采用 `Q8_0`（`64K` 高频词）+ `NVFP4`（`182,751` 长尾词）混合头，K/V 采用 `FP8`（每 `4,096` token 仅 `40 MiB`），DFlash2 草稿采用 `6-bit` Tensor Core。
2. **CUDA VMM `2 MiB` `BlockPool` 与主机 `256 MiB` 锁页区间池 `Arena`：** 启动期预分配 `2,920 × 2 MiB`（`qwen4-rtx4090@3` 为 `5,840 MiB`，较 `@1` 的 `2,560 × 2 MiB` 扩容）物理显存块并按需映射至固定虚拟地址槽位 `StateSlot`（`~408 MiB` 固定递推/索引态 + 动态 K/V），使预捕获 CUDA Graph 在零拷贝会话切换下始终有效，并通过 `MemAvailable ≥ floor + host_table_bytes` 水位护栏保护主机侧 `20.02 GiB` PLE 页缓存不被锁页内存挤出。
3. **零快照 `Lazy` 延迟递推提交与基址表合并 Verify：** `LazyRec[2]` 将 GDN 与 PLE 的原地状态写入推迟到下一轮确认接受前缀后捎带执行；设备侧行基址表 `tab` 将 `1–4` 个会话的最多 `8` 行合并进单张 Verify 图（单会话 `8` 行 `8.10 ms` vs 4 会话 `8` 行 `8.52 ms`）。
4. **面向 Coding Agent 的生产服务栈：** 同时提供 `/v1/chat/completions` 与无状态 Codex `/v1/responses`，支持 `reasoning_effort`（`xhigh` / `high` / `low` / `off`）、`thinking_token_budget`（默认 `16,384` 并自动注入闭合思考标签）、工具调用未转义分隔符的原始参数兜底、带预填充发射边界抢占的分类加权虚拟时间调度（交互 TTFT `3.4 s → 0.23 s`）、`Host` 头 DNS 重绑定拦截与 `cache_salt` 租户前缀隔离。

---

## Inkling 2 Mini（`serve`）

- **RTX 4090（`sm_89`）移植与跨流竞态根因修复：** 新增 `ArchProfile::Sm89`（`F80` `mma.sync` + `cp.async` 内核族），修复 legacy 默认流与非阻塞工作流的初始化竞态（`d17a519`），解锁单卡 `205,824` 上下文容量（`3,072` 行滑动窗口环 + 每 warp 8 键并发加载的 `FP8` `E4M3` 全局 KV + 4 行共享逐位一致 Verify 注意力），定制 `56` 寄存器单波 `NVFP4_ITEMS1` 专家解码内核，支持 `ASTRAL_PASSES=1..10` 可变循环遍数及零扰动 `astral trace` 探针（详见 [RTX 4090 硬件说明](docs/hardware/rtx4090.md)）。
- **参考引擎精度对标工具：** `astral dump-logits`（兼容 `llama.cpp` `--kl-divergence-base` 格式）、`astral cmp-prefill` 与 [bench/llamacpp_compare](bench/llamacpp_compare/README.md)。

在单张 RTX 4090 上使用同一份 `Inkling-2-Mini-UD-Q4_K_XL.gguf` 与 `llama.cpp` `b12751` 配对实测（[8K 基准](docs/benchmarks/inkling2_mini_rtx4090.md)，[200K 与 K22 详情](docs/hardware/rtx4090.md)）：

| 评测负载 | Astral（本分支） | `llama.cpp` `b12751` | 加速比与说明 |
|---|---|---|---|
| `8K` 无草稿解码 | **`142.0–151.4 tok/s`** | `74.7 tok/s` | **`1.90–1.92×`** 配对加速（启用 `NVFP4_ITEMS1` 在 `1K` 下达 `151.4 tok/s`） |
| `8K` `DSpark` 投机解码（`k ≤ 6`） | **`206.3–209.1 tok/s`** | `90.5 tok/s`（`k = 3`） | **`2.28×`**（`2–8` 行 Verify/草稿投影分派至 `dp4a`） |
| `204,800` 解码，`FP8` 全局 KV（`DFlash2` / `DSpark` / 无草稿） | **`192.5` / `138.3` / `84.5 tok/s`** | — | 每块 4 行共享全局 KV Verify；与普通贪婪解码逐 token 一致 |
| `130,944` 冷启动预填充（`K22` 流水线） | **`19.2 s`**（原为 `29.2 s`） | — | Graph 跨块复用 + KV8 预取 + `mma4` MoE + F16 累加 FP8 注意力 |
| 相对 `llama.cpp` 的数值一致性 | KL 均值 `0.0018`，p99 `0.023` | 自身 `-ub 512` vs `-ub 1`：`0.0020` / `0.028` | Prefill 与单步解码差异仅为 `llama.cpp` 自身批大小噪声的 `0.36–0.87×` |

---

## 支持模型矩阵

| 模型 | 启动子命令 | 单卡实测最大上下文（`24 GiB`） | 投机解码支持 | 核心文档 |
|---|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4_moe`) | `astral serve-qwen4` | **`206,848`**（`FP8` K/V，VMM `BlockPool`） | `DFlash2`（`6-bit` TC）+ `8`-gram 查找 | [基准评测](docs/benchmarks/qwen4_35b_a3b_rtx4090.zh-CN.md) · [底层架构报告](docs/design/rtx4090-architecture-and-systems-report.zh-CN.md) |
| **Inkling 2 Mini** (`inkling2_loop`) | `astral serve` | **`205,824`**（`FP8` 全局 K/V + SWA 环形缓冲） | `DSpark`（`mtp.safetensors`）与 `DFlash2` | [RTX 4090 移植](docs/hardware/rtx4090.md) · [8K 基准评测](docs/benchmarks/inkling2_mini_rtx4090.md) |
| **Qwen3.8-27B** | CLI | `8,192+` | — | [支持模型列表](docs/models/supported_models.zh-CN.md) |

---

## 快速开始

在 Linux 主机上面向 RTX 4090（`sm_89`）从源码构建（需支持 CUDA 12+ 的 NVIDIA 驱动、`nvcc` 12.8+ 与稳定版 Rust 工具链）：

```bash
ASTRAL_CUDA_ARCHS=89 cargo build --release
./target/release/astral hw                        # 检查 sm89 硬件配置档与频率
./target/release/astral selftest                  # 对照 CPU 参考实现运行 GPU 内核全量自检
./target/release/astral settings qwen4-rtx4090    # 查看 qwen4-rtx4090@3 锁定的 120 项参数
```

以锁定生产预设（`qwen4-rtx4090@3`、`--ctx 206848 --tmax 4096`、`5,840 MiB` VMM K/V 块池、多级会话驻留、DFlash2、Chat + Responses 双接口）启动 **Qwen4-35B-A3B**：

首次启动无需额外词表即可直接运行（未设置 `DRAFT_VOCAB` 时自动回退至 `ASTRAL_Q4_HEAD=nvfp4`）：

```bash
MODELS=/path/to/models ./examples/qwen4_rtx4090_serve.sh
```

若要升级至实测 `hybrid` 混合输出头，可使用 `astral build-draft-vocab` 从语料生成草稿词表（详见[快速上手](docs/getting_started/quickstart.zh-CN.md)）：

```bash
./target/release/astral build-draft-vocab /path/to/models/qwen4-nvfp4 --input corpus.txt --out ids.txt
MODELS=/path/to/models DRAFT_VOCAB="$PWD/ids.txt" ./examples/qwen4_rtx4090_serve.sh
```

或从原生 safetensors 目录 / GGUF 文件启动 **Inkling 2 Mini**：

```bash
./target/release/astral serve /path/to/Inkling-2-Mini/
```

### 文档导航

- **架构与深度报告：** [RTX 4090 底层架构、内核与系统技术报告](docs/design/rtx4090-architecture-and-systems-report.zh-CN.md)（[English](docs/design/rtx4090-architecture-and-systems-report.md)） · [Qwen4 代码审查与微基准审计](docs/design/qwen4-code-review-20261221.md) · [循环前向探针 `astral trace`](docs/trace.md)
- **服务与配置参考：** [OpenAI 兼容服务端参考](docs/serving/openai_compatible_server.md) · [投机解码机制详解](docs/features/speculative_decoding.zh-CN.md) · [环境变量与预设](docs/configuration/environment_variables.zh-CN.md)
- **硬件与基准评测：** [Qwen4-35B-A3B RTX 4090 评测](docs/benchmarks/qwen4_35b_a3b_rtx4090.zh-CN.md) · [Inkling 2 Mini RTX 4090 评测](docs/benchmarks/inkling2_mini_rtx4090.md) · [RTX 4090 (`sm_89`) 硬件说明](docs/hardware/rtx4090.md) · [文档中心](docs/README.zh-CN.md)
- **安装与上游说明：** [安装指南](docs/getting_started/installation.md) · [快速上手](docs/getting_started/quickstart.zh-CN.md) · [上游原始 README](docs/UPSTREAM_README.md)

针对本分支的 Issue 与 PR 请提交至 [lkyprogramer/inkling-4090-engine](https://github.com/lkyprogramer/inkling-4090-engine/issues)；与上游共有的问题请提交至上游仓库。

## 许可证

Copyright (c) 2026 Synthetic Minds LTD. Astral Inference Server 基于 Apache License 2.0（`Apache-2.0`）开源；详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。“Astral” 与 “Astral Inference Server” 为 Synthetic Minds LTD 的商标。
