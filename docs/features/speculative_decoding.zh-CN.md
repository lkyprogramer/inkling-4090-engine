# 投机解码（Speculative Decoding）

> **语言 / Language:** [English](speculative_decoding.md) · **简体中文**

Astral 同时为 **Qwen4-35B-A3B**（`astral serve-qwen4`，结合 DFlash2 块扩散草稿模型与提示词 n-gram 查找）以及 **Inkling 2 Mini**（`astral serve`，支持 DSpark `mtp.safetensors` 或 DFlash2）提供无损投机解码加速。在两套引擎中，每一个草稿 token 都由目标模型严格验证：贪婪解码与普通单步解码逐 token 完全一致，采样解码通过精确残差重采样（`min(1, p/q)`）严格保持目标模型的真实输出概率分布。

---

## Qwen4-35B-A3B（`serve-qwen4`，生产预设 `qwen4-rtx4090@1`）

![零快照 Lazy 延迟递推提交与跨会话合并 Verify](../assets/diagrams/qwen4_lazy_merged_verify.zh-CN.svg)

Qwen4 融合了 30 层原地更新状态的 Gated DeltaNet（`GDN`）线性递推层、10 层带索引稀疏注意力（`QSA`）层以及第 2 层 `PLE` 短卷积 n-gram 词嵌入表。要在 `206,848` 超长上下文与多会话并发场景下实现极速且无损的投机解码，引擎依赖六项核心底层机制（完整架构推演见[《RTX 4090 底层架构、内核与系统技术报告》第 5 节](../design/rtx4090-architecture-and-systems-report.zh-CN.md#5-零快照-lazy-投机解码与跨会话合并-verify)）：

1. **零快照 `Lazy` 延迟递推提交（`ASTRAL_Q4_LAZY=1`）：** 直接验证 `7` 个草稿 token 会原地覆写约 `104 MiB` 的 GDN 与 PLE 递推态，传统做法必须在每轮前对 `61` 个缓冲区做预快照并在部分被拒时回滚或补跑。`Lazy` 模式下，投机验证行**绝不原地覆写**实时递推状态：第 `n` 轮将预处理好的 GDN/PLE 输入暂存至双槽环 `LazyRec[2]`，接受判定后主机以 `O(1)` 开销记录保留切片 `Unmade { nth, k0, k }`（**草稿被拒时 0 字节拷贝**），并在第 `n + 1` 轮层访问开头先把已接受前缀折入状态再评估新草稿行。输出结果与 `CommitMode::StateOnly` **逐位一致（bit-identical）**。
2. **跨会话基址表合并 Verify（`ASTRAL_Q4_MERGE=8`）：** 由于 `200K` 下 Verify 延迟在 `8` 行以内增长平缓（单会话 `1` 行 `4.85 ms` vs `8` 行 `8.10 ms`，超过 `8` 行则跳升至 `22.3–23.2 ms`），内核通过每次发射前上传的基址偏移表 `tab` 寻址各会话缓冲区。同一张预捕获 CUDA Graph 可跨 `1–4` 个活跃 VMM `StateSlot` 合并最多 `8` 行（`2 × 4` 行 `8.34 ms`，`4 × 2` 行 `8.52 ms`），使叠加 `1 / 2 / 3` 个后台会话并发时的主会话解码速率从逐轮轮转的 `0.65 / 0.64 / 0.63×` 跃升至 **`0.91 / 0.81 / 0.82×`**。
3. **6-bit Tensor-Core DFlash2 + 64K 高频词表头（单次提案 `0.70 ms`）：** DFlash2 主干权重及其按多语种真实词频选取的前 `65,536` 行 LM Head 全部以 `6-bit` 跑在 Tensor Core 上（`ASTRAL_Q4_DRAFT=q6`、`DRAFT_ATTN_TC=1`、`DRAFT_FUSE=1`、`DRAFT_PAR=1`），将单次提案延迟从 `1.58 → 1.05 → 0.70 ms` 压缩逾半，同时维持每轮保留 token 数持平（`3.648 → 3.646`）。草稿在贪婪 top-1 概率低于 `ASTRAL_Q4_DRAFT_FLOOR=0.35` 处自动截断；目标模型其余 `182,751` 个长尾词表行使用 `NVFP4` Tensor Core（`ASTRAL_Q4_HEAD=hybrid`）。
4. **采样草稿与 GPU 并行 `top_k` 候选筛选（`ASTRAL_Q4_DRAFT_TEMP=0.7`、`SAMPLE_SEL=1`）：** 面对采样请求，草稿侧从 top-16 候选中按 `0.7 × temperature` 采样提案（仍按贪婪 top-1 概率截断以保持接受分布无偏）；Verify 侧通过每行 64 个 GPU 线程块在设备端直接求出精确 `top_k` 阈值并紧凑打包候选，仅需单次同步（`7.990 → 7.825 ms/轮`，`−2.07%`，逐位一致）。
5. **提示词 n-gram 查找（`ASTRAL_Q4_LOOKUP=8`）：** 在回退调用 DFlash2 前先从提示词中零模型开销提案精确匹配的 n-gram 续写（`200K` 一次性建表 `4.9 ms`，此后每轮仅 `0.1 µs`），在长上下文 Agent 任务上带来 `+3.8%` 同输出端到端挂钟提速。
6. **跨行宽一致的 GEMV 求和顺序：** 目标模型每一个矩阵在 `T = 1..8` 所有行宽下强制采用完全相同的浮点归约顺序，防止 `~1e-7` 的舍入偏差经 `40` 层放大后改变第 39 层 `QSA` 稀疏注意力选出的 top-k 历史块。

---

### 合批贪心回读实验

`ASTRAL_Q4_MERGE_GREEDY_AHEAD=1` 依赖 `ASTRAL_Q4_MERGE`，默认关闭。合批校验中至少有两个实际解码的成员且含贪心请求时，引擎沿用校验流，在图捕获之外依次排入已请求的采样候选、GPU argmax 和页锁定缓冲区回读。各行保持原有的会话顺序，校验和贪心结果共用一次等待。采样额外回读仍可能需要单独等待。单路、全采样和 `ASTRAL_GPU_GREEDY=0` 沿用原路径。

设备验收时，同一构建按 A B B A 交替关闭和开启开关。固定提示、种子、会话顺序和校验行，覆盖 2、4、6、8 行、仅补状态的空成员、混合批次中采样与贪心的两种前后顺序、拒绝和全接受。分别检查直接发射、图回放及捕获失败回退，并切换 `ASTRAL_Q4_CAND_AHEAD`。逐位比对贪心选择、采样 token、接受长度、提交位置和下一轮输出。另测单路、CPU 贪心和全采样对照。

用 CUDA 时间线统计命中轮数、argmax 执行次数、拷贝和同步次数。每个命中轮次应只有一次贪心回读，较基线少一次流同步。另查候选溢出后的追加拷贝和整行 logits 回退。排队或等待失败时应跳过结果消费，重置受影响状态后再重试。按实际命中率报告主机空档和轮时变化。全采样流量无此项收益。

---

## Inkling 2 Mini（`serve`，DSpark 与 DFlash2）

### 工作原理

- **草稿模型（Draft）** 是一个 3 层稠密 Transformer：
  - 每个目标模型 token 导出四处隐藏状态：进入第 5、23、41 次层访问前的残差流，以及最终归一化输出。
  - 每个草稿层混合这四路特征并投影写入草稿自身的 K/V 缓存。
  - 单步草稿提案在草稿缓存上双向运行一个 8-token 块（上轮最后接受的 1 个锚点 token + 7 个掩码 token）。
  - 循环马尔可夫头（Recurrent Markov Head）自左向右将掩码位置输出转化为草稿 token。
- **单轮验证（Round）** 在一次批处理目标模型前向中同时评估锚点与 *k* 个草稿 token：接受最长匹配前缀以及目标模型在该位置产出的下 1 个 token，将目标模型的短卷积状态回滚到已接受前缀末端，随后推进草稿缓存并提案下一块。
- **整轮单图捕获：** 验证、接受判定、短卷积回滚与草稿提案全部捕获在同一张 CUDA Graph 内，主机端仅需读回本轮新产出的 token。

### 自适应草稿长度（Adaptive draft length）

草稿每轮最多可提案 7 个 token，但验证更多草稿会增加单轮耗时，且接受率随文本内容波动。Astral 每轮动态调整 *k*：

- 若上一轮草稿全部被接受，下一轮多验证 1 个草稿；
- 若发生提前拒绝，下一轮少验证 1 个草稿；
- *k* 始终保持在 `ASTRAL_SPEC_KMIN`（默认 `2`）与服务端 `--k`（默认 `6`）之间，且仅生成下一轮实际会用到的 *k* + 1 个草稿。

在 16 条提示词基准上，自适应长度达到 `241.2 tok/s`（固定 *k* = 3 为 `234.6 tok/s`）。

#### 累积概率窗口策略（Chance window，DFlash2 贪婪请求自位置 32,768 起默认启用）

DFlash2 选择器为每个草稿位置给出 16 个候选分数的 softmax 置信度。启用累积概率窗口策略时（DFlash2 贪婪请求在解码位置超过 `ASTRAL_SPEC_CHANCE_FROM=32768` 后的默认策略；设置 `ASTRAL_SPEC_POLICY=burst` 可全局恢复突发步进规则），每轮固定生成全部 7 个草稿，下一轮仅验证累积置信度乘积不低于 `tau`（默认 `0.65`）的最长前缀（至少验证 1 个）。采样请求与 DSpark 草稿继续使用突发步进规则。离线评测（T55）跨越短上下文至 200K 的 5 个深度显示，该策略相比突发步进规则最差提升 `7.7%`、平均提升 `9.3%`。

### 采样请求耦合噪声（DFlash2 C1K）

采样请求（`temperature > 0`）通过 `argmax(logits / T + g)` 抽取每个 token，其中 Gumbel 噪声 `g` 由基于 `(seed, position, token_id)` 的 Philox 生成，保证开启或关闭投机解码在固定随机种子下产出一致结果。

配合 DFlash2 时，草稿选择器以温度 `rho * T` 并复用目标模型在该位置完全相同的随机噪声从 16 个候选中抽样（C1K）。当草稿分布逼近目标分布时，两者选中同一 token 的概率显著高于纯贪婪草稿（T54 在 18 组提示词与 3 组采样参数下实测首草稿命中率从 `0.704` 升至 `0.755`）。

### Inkling 调优开关

| 环境变量 | 默认值 | 作用说明 |
|---|---|---|
| `ASTRAL_SPEC_FIXED=1` | 关闭 | 每轮固定验证 `--k` 个草稿 |
| `ASTRAL_SPEC_KMIN` | `2` | 自适应策略每轮最少验证的草稿数 |
| `ASTRAL_SPEC_POLICY=burst` | DFlash2 贪婪长上下文用 chance，其余用 burst | 强制所有请求使用突发步进规则（chance 窗口验证累积置信度 `≥ ASTRAL_SPEC_TAU` 的前缀） |
| `ASTRAL_SPEC_TAU` | `0.65` | Chance 窗口累积置信度阈值 |
| `ASTRAL_SPEC_CHANCE_FROM` | `32768` | 启用 Chance 窗口的起始解码位置（`0` 表示所有 DFlash2 贪婪请求均启用） |
| `ASTRAL_SPEC_POLICY=model` | burst | 根据逐位置历史接受率与实测轮耗时动态选 *k* |
| `ASTRAL_SPEC_GROW`、`ASTRAL_SPEC_SHRINK` | `1`、`dec` | 突发步进规则的增长/收缩步长（`dec`、`jump`、`half`） |
| `ASTRAL_DRAFT_HEAD_FP4=1` | 关闭 | 为草稿基础 logits 保存一份 NVFP4 LM Head 副本 |
| `ASTRAL_DRAFT_KV_F32=1` | 关闭（默认 `f16`） | 将草稿 K/V 存为 `f32`（显存翻倍）；默认 `f16` 在 16K 与 100K 下生成的 token、轮数与接受率与 `f32` 完全相同 |
| `ASTRAL_DRAFT_KV_FULL=1` | 关闭 | 草稿滑动窗口层也保留全长位置（默认使用 `max(window + block, tmax)` 环形缓冲，草稿结果逐位一致） |
| `ASTRAL_DF2_C1K=<rho>` | `0.75` | 采样请求下 DFlash2 草稿温度相对于请求温度的倍率；设为 `0` 保持贪婪草稿选择 |
| `ASTRAL_SPEC_LOG=<file>` | 关闭 | 每轮追加一行 JSON 日志：解码位置、验证草稿数、接受数与单轮挂钟毫秒数 |

### 正确性核验

`astral spec-generate` 会在投机解码完成后沿输出序列重跑单步普通解码，并报告两者 top-1 选择不一致的位置；在 32 条基准提示词默认配置下，分歧仅出现在 logit 差距不超过 `0.95` 的近似平局位置（而在启用 `T45` 统一单行与多行 Verify 注意力路径的 FP8 全局 KV 配置下，投机贪婪与普通贪婪逐 token 完全一致）。
