# 基准评测：RTX 4090 上的 Qwen4-35B-A3B

> **语言 / Language:** [English](qwen4_35b_a3b_rtx4090.md) · **简体中文**

测试平台：单张 RTX 4090（`24,564 MiB`，PCIe Gen3 x16，驱动版本 `610.57.04`），宿主机为 16 核 Xeon Silver 4216（`62.46 GiB` 物理内存，关闭 swap）。除下文特别标明“多会话”的小节外，其余指标均为单流测试（同一时刻单个请求）。所有测量完成于 2026-12-13 至 2026-12-25 期间，内核与门控评测时均已停止生产流量；每一项数字均附有指向[实验台账仓库](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/README.md)原始回执的链接。关于底层双池内存布局、VMM 虚拟内存块池、内核宽度分派边界与 `Lazy` 投机解码机制，请参阅[《RTX 4090 底层架构、内核与系统技术报告》](../design/rtx4090-architecture-and-systems-report.zh-CN.md)。

![Qwen4 204.8K 冷启动预填充轨迹与 200K Verify 行宽扩展曲线](../assets/diagrams/qwen4_prefill_and_verify.zh-CN.svg)

## 模型与权重配置

| 项目 | 配置来源与运行格式 |
|---|---|
| 模型配置、分词器、词嵌入、PLE、稠密层权重 | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) `7d83fac` |
| 稠密层（Dense layers） | 加载时转为 `Q8_0`（`ASTRAL_Q4_DENSE=q8`）；其中 Gated DeltaNet、稀疏注意力、共享专家与 PLE 四组进一步限制为 `6-bit` 并紧凑打包存储（`ASTRAL_Q4_DENSE_LOW`、`ASTRAL_Q4_DENSE_Q6`） |
| 注意力投影覆盖层 | [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) `b4be5d4` 的 130 个 BF16 张量（`ASTRAL_Q4_OVERLAY`） |
| 路由专家（Routed experts） | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) `44ffdcf` 中的 `IQ3_S`（`ASTRAL_Q4_EXPERTS_GGUF`） |
| K/V 缓存 | `FP8`（`ASTRAL_Q4_KV=fp8`） |
| 上下文与预填充块大小 | `206,848` tokens（`--ctx`）；单次预填充发射上限 `4,096` tokens（`--tmax`） |
| 投机草稿模型（Draft） | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) `cb9d9b2`（首版门控为 `Q8_0`，终态预设为 `6-bit`）：块大小 8（每轮最多验证 7 个草稿 token），在草稿贪婪 top-1 概率低于 `0.35` 处截断 |

[examples/qwen4_rtx4090_serve.sh](../../examples/qwen4_rtx4090_serve.sh) 启动当前生产环境的锁定预设 `qwen4-rtx4090`（可通过 `astral settings qwen4-rtx4090` 打印完整键值）。相比下方首版单流门控表格，终态预设已进一步演进为：共享同一 VMM K/V 块池的最多 `4` 会话轮转与跨会话合并 Verify、更少的每轮内核发射次数，以及 `6-bit` Tensor-Core 草稿模型。生产机器上加载了针对自身流量蒸馏的私有草稿权重（未公开分发）；示例脚本使用公开 DFlash2 权重。
下方首版解码与预填充基础表测自引擎提交 `4fdf4bf`。从 `4fdf4bf` 到 `cc8ebbd` 之间的提交仅改动了会话管理、调度与 API 而未触碰计算内核；主机驻留层门控实测确认单流预填充、解码与 TTFT 与此前构建的偏差在 `0.3%` 以内（[回执记录](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_hp_20261217/README.md)）。

自 2026-12-19 起，生产环境启用了 `ASTRAL_Q4_Q6MMA_PIPE=1`（提交 `9f075d4`），通过 `cp.async` 对小尺寸稠密矩阵（GDN 与注意力输出投影、共享专家）的 `6-bit` Verify GEMV 进行 4 级流水重叠。输出比特完全不变：在 549 条请求集（长文档问答、420 题贪婪评测、105 题思考评测）上每一条输出逐 token 一致，单轮投机验证耗时从 `8.807 ms` 降至 `8.579 ms`（`−2.6%`；贪婪任务集 `−2.7%`，每轮接受草稿较少的长文档问答 `−0.8%` 至 `−1.0%`），冷预填充不变（[回执记录](https://github.com/lkyprogramer/CodexGame/blob/2d55e9c6c3677e2e322a44a44aed0a7d180f475e/ledger/tools/q4/results/q4_v1_20261218/README.md)）。下方基础表测于该提交之前。

自 2026-12-21 起，生产环境启用了 `ASTRAL_Q4_SAMPLE_SEL=1`（提交 `b0399f7`）。此前采样请求（`temperature > 0`，即官方默认聊天采样参数）使用每行单线程块统计候选、在主机侧通过最多 4 次发射二分求 `top_k` 并逐行拷回，每轮约占 `0.36 ms`。新实现通过每行 64 个 GPU 线程块的 5 个内核直接在设备端算出候选数与精确第 `k` 大 logit 并紧凑写出，仅需一次同步与两次拷贝。主机侧排序与截断逻辑不变，输出逐位一致：102 条 `xhigh` 思考强度的 pi 回放请求生成了完全相同的 token，单轮投机耗时从 `7.990 ms` 降至 `7.825 ms`（`−2.07%`，95% 置信区间 `−1.9%` 至 `−2.2%`）；549 条请求集输出全部一致，其中思考任务单轮 `−1.7%`，不走采样的贪婪任务不变（[回执记录](https://github.com/lkyprogramer/CodexGame/blob/2d43fa06eee381d4bf549c724b695796d5c66d81/ledger/tools/q4/results/q4_s4a_20261221/README.md)）。

## 解码性能（Decode）

启用 DFlash2 投机解码，按服务端自身对每条回答记录的生成耗时统计每 token 解码时间：

| 评测负载 | 上下文长度 | ms/token | tok/s | 每轮产出 token 数 |
|---|---|---|---|---|
| 单篇文档 12 个问题 × 2 轮问答，贪婪解码，每次生成 256 tokens | 32,768 | 3.368 | 297 | 2.27 |
| 同一负载扩展至 204,800 tokens 文档 | 204,800 | 3.647 | 274 | 2.13 |
| 综合推理任务集，含贪婪与思考模式（444 条请求，共生成 406K tokens） | 短上下文 | 1.471 | 680 | – |
| 真实 pi 编程会话（主会话，中位数） | 持续增长 | – | 299 | – |

数据来源：前三行取自 HX53 门控的上线实验组（[门控结论](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/hx53/verdict.txt)），最后一行取自多会话门控（[回执记录](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_hp_20261217/README.md)，由 pi 客户端发送其自身采样参数）。“每轮产出 token 数”统计被接受的草稿数加上 Verify 自身产出的 1 个锚点后继 token。草稿接受率随文本可预测性变化，吞吐也随之变化：在上述长上下文下，无论草稿是否被接受，单轮验证固定约 `7.6–7.7 ms`。

关闭草稿模型（无草稿贪婪解码，服务路径 GPU argmax）：分别在 8,192 token 文档后续写三段文本、在 204,800 token 文档后续写一段文本（[回执记录](https://github.com/lkyprogramer/CodexGame/blob/85da2311a46b39cda8f2d457aeaef23d3cd2ea91/ledger/tools/q4/results/q4_l1_20261213/w59/summary.txt)，O 组生产构建）：

| 上下文长度 | ms/token | tok/s | 带宽理论下限 | 占理论下限比例 |
|---|---|---|---|---|
| 8,192 | 4.29–4.39 | 228–233 | 2.985 ms | 68–70% |
| 204,800 | 4.85 | 206 | 3.251 ms | 67% |

带宽理论下限等于单步必须读取的字节数除以本卡实测 DRAM 读取带宽（`945.9 GB/s`）：包含部署格式下的 `2.666 GB` 模型权重、`0.126 GB` Gated DeltaNet 状态、`F32` 稀疏注意力块索引键（`8,192` 下 `0.010 GB`，`204,800` 下 `0.262 GB`）以及 `2,048` 个选中位置的 `FP8` K/V（`0.021 GB`）（[字节普查回执](https://github.com/lkyprogramer/CodexGame/blob/85da2311a46b39cda8f2d457aeaef23d3cd2ea91/ledger/tools/q4/results/q4_limit_gap_20261218/README.md)）。

上述服务路径数字修正了本页最初发布时的 `4.95 / 5.42 ms`（`202 / 184 tok/s`）：旧数字测自诊断工具 `qwen4-prof` 的挂钟时间，该工具每步把全词表 logits 拷回主机做 CPU argmax（多花了真实服务路径不存在的约 `0.64 ms/tok`，[核查回执](https://github.com/lkyprogramer/CodexGame/blob/85da2311a46b39cda8f2d457aeaef23d3cd2ea91/ledger/tools/q4/results/q4_l1_20261213/w63/README.md)），且当时对比的是尚未引入混合 LM Head 与 6-bit 稠密层前的旧字节普查。

## 预填充性能（Prefill）

| 场景 | Token 数 | 耗时 | 吞吐（tok/s） |
|---|---|---|---|
| HTTP 冷启动请求（含分词，至首 token 输出） | 32,768 | 2.50 s | 13.1K |
| HTTP 冷启动请求（含分词，至首 token 输出） | 204,800 | 16.19 s | 12.6K |
| 204,800 token 冷预填充纯 GPU 内核耗时 | 204,800 | 15.79 s | 13.0K |
| 向已有 204,800 token 会话追加 8,192 tokens | 8,192 | 0.672 s | 12.2K |
| 同一篇 204,800 token 文档继续提问（命中前缀复用，至首 token） | – | 77 ms | – |

数据来源：HTTP 行取自 HX53（[门控结论](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/hx53/verdict.txt)），纯内核行取自 Window 60（[回执记录](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/w60/README.md)）。HTTP 时间包含服务端模板渲染与分词耗时。

## 多会话驻留、VMM 块池与跨会话合并验证

Coding Agent 在长主会话与多个短子代理之间高频穿插。服务端将切走的会话先保留在显存驻留区（`ASTRAL_Q4_PARK` / `ASTRAL_Q4_KVPOOL`），空间不足时再惰性降级至主机锁页内存池（`ASTRAL_Q4_HOST_PARK`）。在多会话门控测试（一个长主会话穿插多个子代理的首 token 响应时间；[回执记录](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_hp_20261217/README.md)）中：

| 会话恢复路径 | p50 | p95 | max |
|---|---|---|---|
| 子代理结束后切回主会话（从显存直接恢复） | 86 ms | 99 ms | 103 ms |
| 已被挤出显存的子代理再次重入（从主机锁页内存恢复） | 135 ms | – | – |
| 同一重入场景，关闭主机驻留层（被迫冷重算） | 1,595 ms | 2,365 ms | – |

在真实多客户端联调（1 个 pi 会话与 2 个 Codex 会话交替请求）中，全部 6 次续写均命中驻留副本，首 token 响应时间 `77–128 ms`；仅两个 Codex 会话各自的首条请求（9K 与 114K tokens）走冷启动预填充。

### 前缀检查点、CUDA VMM 块池与跨会话合并 Verify（2026-12-22 至 12-24 终态升级）

由于 Gated DeltaNet 原地更新 30 层递推状态，修改或重试早期轮次无法通过简单截断 K/V 实现。终态生产预设 `qwen4-rtx4090@1` 将四类主机检查点锚点、长消息分词缓存与 `5,120 MiB` 的 CUDA VMM `2 MiB` 虚拟内存块池（`ASTRAL_Q4_KVPOOL=5120`、`ASTRAL_Q4_SESSIONS=4`、`ASTRAL_Q4_LAZY=1`、`ASTRAL_Q4_MERGE=8`）融为一体：

| 负载与操作场景（未注明处均为 `200K` 上下文） | 优化前 | 终态预设 `qwen4-rtx4090@1` | 台账来源 |
|---|---|---|---|
| 追加工具输出 / 正常跟进提问（长文本分段分词缓存） | `379 ms` | **`53 ms`** TTFT | `v3.0.347` (`HX8`) |
| 共享工具定义的新建会话（`ASTRAL_Q4_PREFIX_FIRST=1`，`360` 条 pi 请求） | `277 ms`（`111/360` 未命中） | **`78 ms`** 中位 TTFT（仅 `8/360` 未命中） | [`q4_next24_20261224`](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_next24_20261224/README.md) |
| 增长会话改写最后一轮（提示词末尾检查点） | `663 ms`（仅 `8K` 网格） | **`89 ms`** TTFT | `v3.0.360` (`HX14`) |
| 编辑末尾用户提问（`end − 256` 检查点 + `≥ 64K` 尾内二分发射） | `667 → 292 ms` | **`108 ms`** TTFT | `v3.0.383` / `v3.0.391` (`HX26`) |
| 历史中间深处编辑（`8,192` token 固定网格检查点） | `19,149 ms`（冷重算） | **`1,138 ms`** TTFT | `v3.0.344` (`HX5`) |
| 活跃会话显存切换（`BlockPool` 零拷贝槽位交换 vs D2D 拷贝驻留） | `15–46 ms`（最低余量 `857 MiB`） | **`0.6–0.9 ms`** + `1–8 ms` 映射（最低余量 **`1,543 MiB`**） | [`q4_kv1_20261222`](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_kv1_20261222/README.md) |
| 叠加 `1 / 2 / 3` 个后台活跃会话时的主会话解码速度保持比 | `0.650 / 0.643 / 0.634×` 单跑（轮转） | **`0.91 / 0.81 / 0.82×`** 单跑（合并验证；2 路总吞吐 `1.108×`，4 路 `1.305×`） | [`q4_kv2_20261222`](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_kv2_20261222/README.md), [`q4_kv3_20261222`](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_kv3_20261222/README.md) |
| `60K` 后台冷预填充期间到达的 `2K` 交互请求（`ASTRAL_SCHED=1`） | `3.39–3.55 s` | **`0.228–0.259 s`** TTFT（`+50–60 ms`，在 `4,096` tok 发射边界让出） | [`q4_sched_20261217`](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_sched_20261217/README.md) |

2026-12-21 之后合入 `qwen4-rtx4090@1` 的单轮加速项（均在配对 pi 回放集上独立实测；未重跑上方 `32K / 204.8K` 长文档问答面板，故各百分比不做乘法叠加）：

- **Verify 细粒度内核融合（`IDX_FUSE`、`GDN_FUSE`、`ATTN_FUSE`，提交 `2e0310c`）：** `102/102` 条 pi 回放请求逐位一致，单轮耗时 **`7.512 → 7.366 ms/轮`（`−1.94%`）**（[回执记录](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_next24_20261224/README.md)）。
- **6-bit Tensor-Core DFlash2 草稿模型（`ASTRAL_Q4_DRAFT=q6` + `DRAFT_ATTN_TC` + `DRAFT_FUSE` + `DRAFT_PAR`）：** 单次草稿提案中位耗时 **`1.05 → 0.70 ms`**，留出集每轮接受 token 数保持 `3.648 → 3.646`（[回执记录](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_next24_20261224/README.md)）。
- **针对真实流量的草稿蒸馏微调（私有权重，未公开分发）：** 在同用户次日留出的一整天真实 pi 会话（`174` 条请求）上，解码 `ms/token` 下降 **`3.106 → 2.555 ms`（`−17.7%`，与 `KV-3` 联合上线实测）**；第二轮重训 + 6-bit 压缩在 `360` 条请求上实测达 **`0.911×` `ms/token`**（其中 `170` 个未见会话为 `0.905×`）；但在分布差异较大的另一组 `102` 条回放任务上，单轮时间变化仅为 `−3.6%`（`95% CI [−8.3%, +1.2%]`）（[回执 1](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_draftft_20261222/README.md)，[回执 2](https://github.com/lkyprogramer/CodexGame/blob/4090-report/ledger/tools/q4/results/q4_next24_20261224/README.md)）。公开脚本均默认使用官方发布的 DFlash2 权重。

## 同卡外部引擎对照（Same-card reference）

面向同一模型的另一推理引擎 NInfer 在 RTX 4090 上报告（作者公布数字；[对照记录](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/w33/README.md)）：采用同一 `IQ3_S` 家族专家的无草稿贪婪解码在短上下文下为 `3.73 ms/token`、`127K` 下为 `4.17 ms/token`；采用 `UD-IQ4_XS` 专家在 `33K` 下预填充约为 `10.6K tok/s`。在本机同一张 RTX 4090 上实测 NInfer，其在 `8K / 32K / 128K` 下的无草稿解码为 `3.79 / 3.85 / 4.08 ms/token`，比本引擎无草稿解码快 `12–13%`。字节拆解显示其每步读取的权重更少（`2.34 GB` 对比本引擎的 `2.67 GB`），其中超连接混合矩阵在 NInfer 中为 `Q8_0` 而本引擎保留了 `BF16`（因其 `Q8_0` 化在本引擎冷预填充门控中退化 `+10%`），构成了差距中最大的单一来源；冷预填充速度则是本引擎更快。第三个引擎 Seppia 报告（未在本机复测）在 `UD-IQ4_XS` 专家下短上下文无草稿解码 `3.94 ms/token`、`224K` 下 `4.36 ms/token`，以及 `224K` 冷预填充 `17,752 tok/s`（约为本引擎的 `1.4` 倍；见 [Seppia README](https://github.com/sfumato-ai/seppia) 与[极限差距拆解回执](https://github.com/lkyprogramer/CodexGame/blob/85da2311a46b39cda8f2d457aeaef23d3cd2ea91/ledger/tools/q4/results/q4_limit_gap_20261218/README.md)）。

## 质量门控（Quality gates）

任何内核改动只有在相对前一生产版本通过严格配对门控后方可上线：要么贪婪输出逐 token 完全一致；要么（针对改变浮点数值精度的改动）在 `420` 题贪婪评测集与 `105` 题思考评测集上证明无精度损失，并同时通过长上下文与真实 HTTP 流式门控。最后一次改变浮点数值的内核提交（HX53）以贪婪 `366` 对 `358`、思考 `94` 对 `97` 在预设容差界内通过门控（[回执记录](https://github.com/lkyprogramer/CodexGame/blob/eb3bd81ffd3e8c9c9bc25c829b04d8a3dbce99b1/ledger/tools/q4/results/q4_l1_20261213/hx53/README.md)）。
