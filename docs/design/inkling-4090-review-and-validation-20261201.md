# Inkling 4090 引擎代码审查与改造验收

2026-12-01 · 引擎 `main@cbfeb12` · 实验计划 v3.0.53（`4090-report@bb7e9028`） · A1/R3，单张 RTX 4090（SM89，24,564 MiB），驱动 610.57.04。[引擎快照][engine] · [实验室 07 台账][ledger]

## 12 月 1 日 29 真机验收

本轮在 29 的一张 RTX 4090 上串行执行。模型为 A1 UD-Q4_K_XL，候选源码 `0457bc1`，服务二进制 SHA-256 为 `41a38c571cc0dd1c82842b9884203139ca5cc6c45a035c1696dc5db3cb3dd47e`。驱动为 610.57.04。每组记录启动命令、服务 PID、退出码与驱动指纹。原始日志位于 29 的 `$LAB/scratch/inkling-host-0457bc1/gpu-01`，控制机归档位于 `~/.codex/evidence/inkling-host-repairs-20261201/gpu-01`。

| 真机检查 | 观察结果 | 适用范围 |
|---|---|---|
| CUDA kernel 与 llama.cpp golden | `selftest` 102/102。`verify-model` 覆盖 48 个槽位，每槽 5 行、宽度 2304，终态覆盖 200058 项 logits。终态最大绝对差 0.0605，预填、解码和参考的贪心 token 均为 152717。 | A1 的既定数值门与冻结 golden。 |
| T45 真实 verify 图逐行对照 | 固定 DP4A 和单行 attention，DSpark k=6 共 33 轮、231 行，DFlash2 k=7 共 29 轮、232 行。463 行对独立逐 token 解码的全词表逐位相同。两臂分别有 29、24 次拒绝后接下一轮。只改查询位置 2048 附近的一项 logit，argmax 保持相同，判定器仍准确拒绝。 | 4 篇冻结文档，覆盖 63/64/65、1023/1024/1025、2047/2048/2049、3071/3072/3073。两种 k 的容量分别固定为 3103、3105。生产默认四行 attention 用相同清单、容量和 DP4A 重跑，DSpark 231 行、DFlash2 232 行也全部逐位相等。 |
| T59 真实 HTTP 与取消 | 外层 rc=0，12 格均得到预期结果。旧 d735c91 在 plain 和 DSpark 各复现 5/7 个协议失败，候选两种模式各通过 t59b 7/7、t59a 2/2、t50-api 7/7 和追加协议 4/4。真实写半关闭后返回完整 256-token 响应。14,745-token 请求在首个 2,048-token 块前收到 RST，随后短请求分别用 0.338 s、0.340 s 完成，对应不取消对照的首 token 为 2.378 s、2.395 s。 | 两个服务的已验证 PID、二进制 SHA、完整生命周期与两道 verdict 均归档。上述 RST 时延是各一次诊断样本。 |
| 草稿分配的同版本 A/B | 只逆应用 `a25a49e` 得到对照，真实服务按 A/B/B/A 启停，两对 DFlash2 ready 后驻留显存都是 20,392 → 20,350 MiB，节约 42 MiB。定向请求内采样峰值为 20,410 → 20,368 MiB。DSpark 的两对驻留差均为 0 MiB。 | 单服务、相同容量/模型，至少 8 次 ready 后按进程采样。请求内为采样所见峰值。 |
| 自然草稿状态 | 相同 scratch 对照，p00/p05/p10 各生成 256 token。DSpark 的 359 轮、DFlash2 的 255 轮，共 614 轮的完整提案、接受数、设备提交位置、拒绝后续轮与输出相同。 | 六个自然续写配对，k 分别固定为 6、7。 |
| 请求级模式选择 | 同一 DSpark 服务交替关闭和开启草稿，和纯目标服务对照。ctx=8192、prompt=8100 时，plain 可用输出位为 91，开启 k=6 后为 84。真实 HTTP 的文本和 usage 匹配，事件确认关闭时跳过草稿图。相同短输入的 CLI 三条路径另验 64 个精确 token ID。 | HTTP 暴露文本与用量，精确 token 对拍来自 CLI。 |

### T60 R01 真实任务与交接

同一二进制分别启动 plain 和默认 DSpark k=6，实际 Pi 1.6.0 在独立文件工作区运行。每臂尝试 8/8 题，28 个 HTTP 请求都已与同一服务进程的 `(boot, request_id)` 和 worker 终态对账。两臂各有 1/8 自主完成，AT002 的真实文件修改通过全部 3 个隐藏测试。其余 7 题均在两次成功的读取命令后用尽第三轮 1,024-token 输出预算，服务只交付了思考文本，工作区没有改动。8 题中没有触发单题 60 秒超时。每臂合计通过 15/35 个隐藏测试，部分通过包括初始代码已有的行为。

逐题参与者耗时、relay 收尾及独立判题之和，plain 为 79.475 s，DSpark 为 52.233 s。其中七个失败题分别花费 66.230 s 与 43.027 s。AT002 两次交付分别用 13.245 s 和 9.206 s。每题各一次，两臂第一轮 8/8 的原始请求字节和渲染 token 相同，后续 20/20 的完整 token 序列不同。第一次真实 `ls -la` 带回的父目录时间即有差异。这些时间记录了本次任务成本。同输入推理性能、改造前后任务质量提升及策略采用仍待独立证据。[R01 分题回执](https://github.com/lkyprogramer/CodexGame/blob/codex/inkling-lab-host-fixes-20261201/docs/inkling-4090-lab-v3.0/tools/t60/results/r01_20261201.md)

KVX-00 对 56 次真实请求逐字节重放 `/tokenize`，每臂有 20 对同题相邻请求。每臂各有 12 个完整 prefill 块落在请求共享前缀内，历史执行合计分别为 3.732 s、3.772 s。两臂均从第 0 行重新预填，实际跳块节省为 0。目录时间修复在控制机上用真实工具输出和 Rust 模板做了正反例。R01 原件保留，R02 尚未运行。

**接手入口。** 引擎工作分支为 `codex/inkling-host-fixes-20261201`，Lab 工具与台账在 `codex/inkling-lab-host-fixes-20261201`。Lab 已合入 Claude 的 v3.0.56 研究更新。SSE 三对端到端性能对照、当前候选的 T50 完整采样、DFlash2 请求级模式切换三个项目暂停。已有 DFlash2 逐行数值、自然提案和显存结果可直接复用。原生全量量化对拍另缺同源主权重 shard。优先级、保留的二进制与恢复命令已列入 07 台账。[实验交接](https://github.com/lkyprogramer/CodexGame/blob/codex/inkling-lab-host-fixes-20261201/docs/inkling-4090-lab-v3.0/docs/07_tasks.md#r01-handoff)

**后续（2026-12-01 下午，Claude 在 29 上执行，main 已快进到 `54f09c3`）。** 上面“暂停”的三项都已跑完、退出码 0：候选 T50（贪心 p00 / p05 / p10 与采样 2 prompt × 2 设定，256 token 与 plain 一致）、DFlash2 请求模式（HTTP 正确性、容量边界与独立 CLI token 一致）、SSE 新旧对照（输出一致，解码差异不超波动，峰值显存候选少 42 MiB；32K 首 token 少 41 ms，3 对样本太少，不作结论）。补充：同一二进制的完整 G2 在 `41a38c57…` 上全绿（V4 KL 0.00198，T14 150.3 / 209.2 tok/s）；T59 共 12 格加两个协议格全过；其中两条断连检查在同一格内各跑 FIN 与 RST，候选断连 0.5 s 后发的短请求 0.05–0.06 s 完成（同一短请求在空闲服务上 0.06–0.07 s）。R02 仍未运行：需要装有 Pi 的控制机。回执在 CodexGame `4090-report` 分支 lab v3.0.59（`docs/inkling-4090-lab-v3.0/tools/t59/results/20261201_*`、`tools/t16/results/g2/20261201_41a38c57/`、`tools/t50/results/`）。待验证：v3.0.57 合入时 GPT 改动里未逐一读完的文件见 07 的合入评估。

## 上卡前的控制机与静态构建验收

**引擎修复已在独立分支提交。** 候选来自 `codex/inkling-host-fixes-20261201`，Linux SM89 二进制源码为 `0457bc1`。后续提交改进了离线观测判定和文档。实验工具在 CodexGame 的 `codex/inkling-lab-host-fixes-20261201`。两个工作分支分别吸收了上游引擎 `bc2dda8` 与 Lab v3.0.55（`0e9aca20`）的实测与修订。下面的既有审查保留了修复前的代码与数据，当前排期以 v3.0.55 的 07 台账为准。

| 改动和可回退提交 | 已验证的行为 | 上卡还要证明什么 |
|---|---|---|
| 工具帧闭合 `971e298`、增量解码 `f637180`、嵌套参数与 thinking 预算 `4a1fd32` | 真实 tokenizer 和回环 HTTP/SSE 都拒绝缺闭合或无效参数，长度截断保留 `length`。与 checkpoint 模板固定样例的 184 个 token 一致。4,096-token 中英文输出逐字节一致，控制机 release 交替测量，chat 解析中位数 805.24 → 3.14 ms，completions 793.75 → 2.99 ms。 | 真实 Pi 的工具副作用、重试和任务完成时间。 |
| 请求模式和状态 `81583a5`、`1693693`、`85b6f76`、`a4ef0d7` | 8,192 容量、8,100-token prompt、k=6 时 plain 剩 91，spec 剩 84。plain 跳过草稿 prefill。取消在已同步的块边界生效，等待中的已取消请求可让出槽位。真实 TCP 覆盖写半关闭获得完整 200/500、SSE、普通 close、RST 和静默连接。 | 在同一 worker 上取消长 prefill，再接短请求，核对取消边界和短请求结果。非流式半关闭后若客户端先读完探测前缀再退出，TCP 可能到下次写入才通知。 |
| 权重和内存 `25a8f1a`、`fe43d53`、`9db94d6`、`a25a49e`、`f26490d` | A1 的真实 GGUF 头 744 张量通过，24 层 rel-bias 均为 F32 [16,1024]。量化拒绝 NaN、无穷值和无法表示的 scale。合成 BF16 embedding [201024,2304] 的新旧输出均为 492,106,752 字节，SHA-256 完全相同，峰值 RSS 从 2.59 GiB 降至 0.47 GiB。CPU 分配计划显示 DFlash2 避免了 39.43 MiB 的四块 DSpark 专用缓冲。 | 真机测进程驻留/峰值，逐轮对比 DSpark 与 DFlash2 的 proposal、接受数、拒绝后下一轮和最终输出。正式 native 全量对拍另缺同源主权重及其同一转换规则的 GGUF。29 的 A3 有草稿、缺主 shard，A4 属于另一个 revision。 |
| 数值门、观测和基准 | 错误 verify 实验组合被显式拒绝。G2/teacher forcing 绑定冻结清单与完整位置，verify-model 同时检查参考层、终态、有限值和形状。T45 分开检查生产 verify 每一行及保留/拒绝后的自然轨迹。请求观测沿实际 API/Session 记录 KV 格式、visit/slot/物理行、prefill 与 verify 已计算/提交的位置，能识别“只发出下一 token 却计为已提交 KV”的负例。SSE 使用 finish、usage、输出预算和配对 prompt；T53 记录子进程 rc 与在途 PID 显存。 | 先验证数值、事务边界和取消，再比较无 profiler 的 TTFT、末个有效输出与任务耗时。日志为 opt-in，主机耗时含同步；逐 proposal 的读回单列诊断，不能混入计时臂。[观测字段与检查器](../serving/openai_compatible_server.md) |

**历史数字重新划定了可用范围。** 对 `t53/20261201T034716Z` 的 424 份历史文件复算，96 个主矩阵、6 个 DSpark 补齐和 36 个 KV8/F16 格有完整日志及退出码。KV8 汇总的 18 个 1 MiB 都采于进程退出后。两个引擎版本的 51 对中有 27 对生成序列不同，KV8/F16 的 18 对中有 12 对不同。它们可用于比较固定输出预算的耗时。T21 的 12 次旧归档均可在排除两组各四轮的 service warm-up 后按请求归因，旧 SSE 缺少 finish/usage 的部分保留缺测。v3.0.55 台账的 T53 为 PASS、T57/T62 为 NO_BENEFIT，T59 仍 RUNNING，T60/T63 为 NOT_RUN。归档复算与本次 CPU 夹具均不改变这些任务状态。Qwen 只保留原审查记录。

**测试回执。** Rust 1.100.0 的 `cargo fmt --all --check` 通过，真实 tokenizer 下 `cargo test --workspace --offline` 为 86 通过、0 失败、1 项缺同源资产的完整对拍 ignored。引擎 Python 数值、SSE/观测、SASS 判定合计 42 项通过。Lab 在 29 用 `CUDA_VISIBLE_DEVICES=-1` 跑完整 Python 主机夹具，Lab 合并提交 `357c2dbe` 为 114/114，包含真实操作系统回环 TCP 与仅用 CPU 的 M1 单测。G2、T45 单独目录的 7 和 15 项测试也通过。历史 T59 的 12 格为归档复算，本次两格补测已有 CPU 负控，真实协议仍待下一窗口。CodexGame 的 typecheck、lint、单测、集成和构建也已通过。

**截至 16:36（上海时间）的真机准备。** 驱动为 610.57.04。三份二进制已用用户态 CUDA 12.8 构建，SM89 的七个 fatbin、12 条具名 SASS 指令检查已通过。控制机保存了构建身份与原始日志。

| 用途 | 29 上的文件，路径相对 `~/inkling-lab-v3/` | 二进制 SHA-256 前 16 位 |
|---|---|---|
| 候选 | `scratch/inkling-host-0457bc1/candidate/target/release/astral` | `41a38c571cc0dd1c` |
| 同一候选，仅还原 DSpark scratch 分配 | `scratch/inkling-host-0457bc1/scratch-reference/target/release/astral` | `e2b9405ff11c59d0` |
| cbfeb12 数值参考，仅给 dump-final-logits 增加固定容量与回执 | `scratch/inkling-ref-cbfeb12-v2/target/release/astral` | `8f300dec10049639` |
| T59 已登记的历史负控 d735c91 | `runs/t59/20261201T030828Z/astral-base` | `624ddf36da9c8849` |

1. 在单卡空档，先跑候选 `selftest`、适用的 `verify-model`、T45 的 DSpark/DFlash2 逐行与 scratch 配对。有采样的臂再跑 T50。数值清单已经用 T20 D 组 4 篇真实 token 文档冻结，k=7、tmax=2048，覆盖 63/64/65、窗口和 3072 行物理环边界，SHA-256 为 `51f65585f0320f64014944be5fa8f9574cf2c7079232bb78f54ed8270f90fdca`。DSpark k=6 使用单独冻结的同源清单，SHA-256 为 `3930fd11c912a5bc86539fdc9bf9266c1422ece5cd451f0191ee7d1225f23425`。prompt 与候选分别放在自己的目录。
2. 同一候选运行 T59 的预构建模式，使用 d735c91 的已登记预期，核对 SHA、四个服务的实际生命周期、原 12 格、两个候选协议格、外层 rc。协议通过后再进入 T60 的 8 题 tiny。CPU 已冻结 8 份原题及 verifier 哈希，AT002 在干净目录中回放真实文件操作，正确解通过 3/3，可信错误解通过公开测试、隐藏测试仅 2/3。真实 Pi 得分与任务耗时仍待执行。
3. T53 补测优先补缺失的进程内显存与不可配对的数据。K24、kbench 热点、长上下文 KV 格式、训练沿 07 原排期推进。本轮没有为它们占卡，也没有改动 29 服务、驱动设置或生产目录。

## 修复前的审查依据

**先让工具结果和实验判定可信，再优化长输出、prefill 和 KV。** 工具调用可能被错当作成功，投机验证的一个实验组合会漏读历史，部分测试也会接受不完整的输出。如果把这些结果交给自动搜索，错误候选可能胜出。近期性能改动优先选已有实测依据的流式解码。KV 格式和 kernel 候选按真实请求的输入长度、输出长度与完成质量选择。

**大部分准备工作可在控制机完成，GPU 验收沿用 29 的独占实验窗口。** 测试候选只需临时二进制，涉及 HTTP 的项目再启一个回环服务。长期安装或替换常驻服务不构成验收条件。07 维护排期和状态，本文记录引擎修复、证据和进入各窗口的条件。[单卡排期][roadmap] · [现场运行约定][runbook]

## 1. 代码问题与可判定的修复

| 问题 | 已有证据与影响 | 修改位置和通过条件 |
|---|---|---|
| **P1　工具调用被误执行或误判完成** | 真实 tokenizer 驱动 Rust parser，正常工具帧、结尾缺原生闭合标记的完整 JSON、缺 `args` 的 JSON，都返回 1 条调用。遇到非法 JSON，正常 EOS 分支会把原文放进正文并返回 `stop`。Pi 可能执行未闭合的调用，或在没有调用时结束这一轮。 | parser 跟踪每个工具帧的显式闭合，要求 `args` 为对象。非法整批走可识别的错误响应，截断保留 `length`。用正常帧、EOS 前缺闭合、缺参数、一好一坏、长度截断分别跑 HTTP 与 SSE，并在真实客户端用无副作用工具核对执行次数、参数和最终任务状态。[解析][chat] · [响应收尾][finish] |
| **P1　断开连接后，长 prefill 继续占卡** | 单 worker 在 prefill 前和发 token 时检查取消，块循环内没有检查。归档中 204,800-token plain prefill 三次为 55.329–55.377 s。已取消的排队请求仍占一个槽。TCP 客户端发完整请求后只关闭写端，当前 `peek` 逻辑也会把它判作断开。 | 在块边界和 draft ingest 前检查取消，释放已撤销的排队项。完整请求后的读端 EOF 单独无法区分半关闭和断连，应保留半关闭时读取响应的能力，复用显式取消、连接重置或写失败等确定信号。CPU 用可控分块与本地 TCP 分别验证取消、撤销排队和写端半关闭。29 用同一服务排入长短两个请求，在取消已确认后最多跑完当前块，后一请求的输出与独立会话一致。[worker][worker] · [断连检测][http] · [prefill][prefill] |
| **P1　实验开关组合使 verify 漏读 KV** | `ASTRAL_SMALL_MMA=1` 与 `ASTRAL_ATTN_SPLIT_PREFILL=1` 同开时，verify 图以 `pos0=0` 捕获，选中一个不循环的 64-key split。对位置 2048 的首个全局 query，索引复算为 64/2049 个 key。结论来自源码与 CPU 枚举，默认路径使用循环 split。 | 可先显式拒绝该组合，让自动搜索报告不支持。若保留组合，令 verify 的 splits 覆盖实际回放位置，校验 workspace 容量与尾行。在 29 用同一 token 前缀、同一注意力实现的 teacher forcing，对拍位置 63/64/65、2048 的实际 verify 各行 logits，再测接受、拒绝及继续解码。[图捕获][verify] · [split 计算][splits] |
| **P2　关闭投机后仍写草稿 KV，并额外扣容量** | `ctx=8192`、prompt 8100、`k=6`、请求输出 90 时，现有规则下纯目标进程可用 91 个位置，加载草稿的进程只给 84 个。即使传 `speculative:false`，prefill 仍采集特征并捕获、回放每块草稿写入图。 | 在预算计算前确定请求的有效模式，让容量和 prefill 使用同一决定。CPU 验以上边界和真实超额拒绝。29 比较纯目标、草稿驻留但关闭投机、草稿启用三臂。中间臂应无 draft ingest，目标输出与纯目标逐位一致。紧接着开启草稿的下一请求也须正确。[请求预算][budget] · [草稿写入][ingest] |
| **P2　研究权重加载丢失轴和数值语义** | `attn_rel_bias.weight` 的预期 GGUF 维度为 `[16,1024]`。等元素数的转置也能通过，kernel 仍按 `distance * n_rel + lane` 取值。Native MXFP8 转码的另一个 CPU 算例中，整块 NaN 与整块零生成相同的 34 字节 Q8_0。正式权重是否包含这类异常尚无证据。 | GPU 上传前按配置检查权重名称、轴和类型。非有限值在 native 转码时报告 tensor、expert、行。用等元素转置和 NaN 负例，加合法资产的量化字节/数值对拍。完整对拍显式提供 `ASTRAL_TEST_CKPT`、`ASTRAL_TEST_GGUF` 并记录比较的张量数。[权重加载][weights] · [Q8 编码][quant] · [资产对拍][native] |

原生工具帧由 `<|end_message|>` 关闭。第一项的关键负例是在 JSON 完整、该标记尚未出现时遇到 EOS。

### 验证程序自身的缺口

| 归属 | 复现或源码证据 | 验收改动 |
|---|---|---|
| 引擎 teacher forcing、Lab G2 | 空 continuation、空 score 加相同 argmax 就能让 `teacher_forced_verdicts.py` 返回 0 个检查位置且通过。G2 合成输入里 16 个 case 各只检查 1 个位置也可通过。历史 V8 归档确有 16×512 个位置。 | 从独立冻结清单读取 case、位置、采样预算及合法终止，核对覆盖和唯一性。零样本、短样本、缺项、重复、NaN 均需失败。保留原 G2 的近似数值容差，T45/T50 的精确声明另核对逐 token 序列。[teacher forcing][tf] · [G2][g2] |
| 引擎 T45 诊断 | `t45-diff` 的多行臂实际调用 eager prefill，只对比捕获的层输出。生产 verify 图另走逐行 LM head、argmax、采样和提交接受前缀的分支。 | 保留层级定位。用现有 `dump-verify-logits` 比较真实图各行，并用自然生成的 token SHA 与拒绝后的下一轮覆盖提交。引入只扰动 verify 输出的负例。强制 token 转储可定位数值差异，自然生成负责检验状态推进。[T45 两臂][t45] · [真实 verify 转储][dump] |
| 引擎 SM89 SASS | 用 CPU 替身分别模拟反汇编非零退出、反汇编仅含无关 kernel，两者都得到 `PASS`。CI 目前只跑 host。 | 传播 `cuobjdump` 退出码，按本次架构逐一匹配预期模块、函数和指令，结果写到本次空目录。CPU 测负例，有 CUDA 12.8 工具链后对 SM89 真实 fatbin 检查，优先加入实测命中的 NVFP4 MoE、MMA、KV8 路径。[静态检查][sass] · [CI][ci] |
| 引擎 SSE 基准、Lab T53 采集 | 发布用 benchmark 将两段文本、`server_error` 和 `[DONE]` 算出 66.7 tok/s。T53 替身输出重复的错误长度计时并退出 42，脚本仍写 `DONE`。29 的 KV8 补测 18 项“峰值”全为 1 MiB，脚本在推理进程退出后取值。 | SSE 核对无错误、有效 finish、usage 和预期输出长度，区分首个内容、最后内容、连接结束。文本 chunk 不能充当 token 数。T53 按格保留原日志、子进程 rc 和唯一匹配的预期长度，全部预期格有明确结论后发布汇总。显存在进程存活时采样。先用旧原件离线重判，只补缺失字段或受影响的格。[SSE 基准][sse] · [Lab 采集][t53sh] |

## 2. 已有性能证据与下一步选择

**流式解码是优先级最高的 CPU 改动。** 当前 chat 每个 token 都重解本段的完整前缀，completions 也会重解已有 IDs。对与 29 文件 SHA-256 一致的真实 tokenizer 和同一段中英文输入，Rust release 模式三次中位数如下。现有依赖 `tokenizers 0.21.4` 的 `decode_stream` 已能复用。切换时按输出段管理解码状态，保留跨 token 的 UTF-8 和待确认的 stop 后缀。[chat 热路径][chat-decode] · [completions 热路径][completion-decode]

| 输出 tokens | 现有 parser | 增量解码 | 核对结果 |
|---:|---:|---:|---|
| 1,024 | 49.0 ms | 0.8 ms | 正文逐字相同 |
| 2,048 | 194.5 ms | 1.4 ms | 正文逐字相同 |
| 4,096 | 774.2 ms | 3.0 ms | 正文逐字相同 |

以上为控制机的解析时间。29 上用相同输出轨迹核对 HTTP/SSE 的正文、分段、停止与工具语义，再测最后一个有效输出的交付时间。协议修复和解析加速各留一个可单独对照的版本。

**KV8 是否合算取决于要生成多少 token。** 29 的 A1 plain 以同一二进制交替做 F16/KV8，各三次。预填返回首 token，后续 127 个 decode 步共得到 128 个输出。中位数和日志里的实际输出如下。每种格式在相同输入的三次重复中都产生相同序列。[KV 格式选择][kv8] · [T53 口径][t53spec]

| 输入 tokens | Prefill，F16 → KV8 | Decode，F16 → KV8 | 两种格式的相同前缀 |
|---:|---:|---:|---:|
| 32,768 | 5.559 → 5.623 s | 125.8 → 131.8 tok/s | 42 / 128 |
| 65,536 | 12.074 → 12.367 s | 110.1 → 119.1 tok/s | 96 / 128 |
| 122,624 | 25.877 → 27.150 s | 90.3 → 102.0 tok/s | 128 / 128 |

在最后一行，用 `prefill 秒数 + 127 / decode tok/s` 估算为 27.28 → 28.40 s。按该点速率外推，需要约 1,000 个后续 decode 步才能抵消 1.273 s 的 prefill 差。这个交叉点仍需在长输出上实测。42/128 和 96/128 表明自由生成发生分叉，有损 KV 的数值误差用已有 T44 全词表 KLD、num-4L 和长上下文检索复核，任务质量用 T60 独立 verifier 判定。能同时容纳两种格式的桶才做配对，高于 F16 容量的桶另报可运行性。采用时比较同任务成功率、完成时间、重试数和在途显存峰值。

| 候选 | 投入依据 | 何时投入 29 |
|---|---|---|
| 短上下文 MoE、长上下文 attention | 1K plain 的 `astral_gemm_nvfp4_items` 占 traced kernel 时间 30.4%。65,536 时 `astral_ink_attn_split` 占 28.5%，NVFP4 MoE 占 22.8%。同一张图的回放间隙仅占 trace 跨度的 0.5%–0.6%。融合还可能减少 kernel 固定开销与中间访存。 | T53 ⑧ 先选一项，用真实 shape、布局和 dtype 在 kbench 上跑正确性参考和 CUDA event 重复计时。只有无 profiler 的请求配对支持，才登记速度收益。[T53 ⑦/⑧][t53spec] |
| Prefill 图复用 | 目标图按块捕获，有草稿还会建立 ingest 图。32K 的整进程 trace 有 18 次 instantiate，合计 87 ms，其中也含请求外工作。 | 先离线做 T53 ⑦ 的按请求/块归因，区分满块、尾块、草稿与真正 plain。可移除的关键路径超过重复测量波动时，只缓存已证明形状、地址和状态稳定的一类图，再比较无 profiler 的整次 prefill。[目标图与草稿图][prefill] |
| DFlash2 scratch、native 冷启动 | A1 默认形状下，DFlash2 分配约 39.43 MiB 仅 DSpark 使用的 scratch。Native embedding 的 BF16 与整张 F32 展开缓冲同时存活，按尺寸约 2.59 GiB 主机内存。两者都是静态计算。 | 按草稿类型分配后，上卡核对驻留/峰值、proposal、接受数与输出。Native 转码先在有真实资产的 CPU 主机分块读取、复用缓冲，逐块比对量化字节并量 RSS。只在声明加载到可服务时间或推理等价时做 29 验证。[草稿分配][scratch] · [native 转码][conversion] |

**底座先接生产路径的两个实际消费者。** 目前 `Session` 直接分配各 visit 的 KV，`astral-kvcache`、`astral-obs`、`astral-sched` 仍是占位。第一步在 API→Session 入口传递请求实际选中的 plain/spec 与 KV 配置。在真实 prefill、verify、commit 边界记录 request ID、块长、visit、已消费/已提交位置、耗时及取消结果。HTTP 取消测试与 T53 归因可复用这些事件，T63 用普通文件保存回执。T62 对开启 DFlash2 时跳过旧块 ingest 有独立的读窗和首轮 proposal/score 验收，与关闭投机请求的修复分别归因。[Session 分配][session] · [KV crate](../../crates/kvcache/src/lib.rs) · [观测 crate](../../crates/obs/src/lib.rs) · [调度 crate](../../crates/sched/src/lib.rs) · [T63 底座][t63]

## 3. 改造后在哪里验证

| 验证位置 | 可在该层结案的工作 | 进入下一层的条件 |
|---|---|---|
| **控制机 CPU，0 GPU 分钟** | 修复判定器、历史日志重判、协议/断连/队列夹具、模式与容量边界、轴与 NaN 负例。用真实 tokenizer 比较增量解码和完整解码，覆盖中英文、跨 token 的 stop、reasoning/工具切段及流式与非流式。完整资产可在任何能读取它的 CPU 机器上做转换对拍。 | 工具与判定器类改动在正反例和历史复算都通过时可以结案。声称真实 HTTP、CUDA 数值、显存、TTFT 或任务墙钟收益的改动继续下测。保留候选身份和第一处失败。 |
| **有 CUDA 工具链的 Linux x86_64 构建机，0 GPU 分钟** | 以固定 Rust、CUDA 12.8 用户态工具和 `ASTRAL_CUDA_ARCHS=89` 构建候选，验证 fatbin 架构、符号和 SASS。可在其他兼容构建机执行。若借用 29，用独立源码目录和 build 输出，避开对 CPU、内存或 I/O 敏感的正式测时。 | 记录引擎 commit、构建参数、二进制 SHA-256、真实反汇编及负例结果。编译通过只结算静态检查。 |
| **29 单卡，独立候选，按改动选测** | 改了模型/CUDA/状态路径，先做 `selftest`、适用的 `verify-model` 和定向数值测试。改 verify 时走真实各行 logits 和自然生成，覆盖跨块、拒绝后续写、reset、SWA 回绕及实际草稿。T45 比 greedy 序列，涉及采样时再跑 T50 同 seed。只改 HTTP 或 CPU parser 时跑 T59 真实服务配对。 | 在同一窗口内用冻结输入交替跑基准与候选，固定模型/tokenizer、容量、KV、草稿、k、采样、冷/热状态。历史基准用于定位，同窗基准用于结论。用同输入重复估计噪声。数值、协议或取消回收失败时停止该候选，保留日志与基准。 |
| **29 的真实任务窗口** | T59 全项通过，驱动退出 0，内层给出 `T59_VERDICT PASS`。核对 T60 使用同一候选 SHA-256 后，用同一真实 Pi 客户端和干净工具工作区跑 8 题 tiny。对照终态、工具副作用、退出原因，以及从任务发出到独立判题通过的耗时，失败和重试均计入。 | 8 题验证链路与归因。需要采用某项策略时再按 T60 做 30 题筛选及相应确认。只修测量脚本无需排这段 GPU 时间。[任务合同][tasks] |

常用入口如下。第一组在引擎根目录执行，第二组在已备妥工具链和冻结资产的独立候选目录执行。这里列的是后续验证入口。

```sh
cargo fmt --all --check
cargo test --workspace
(cd bench/llamacpp_compare && python3 -m unittest -v test_logit_compare)
```

```sh
ASTRAL_CUDA_ARCHS=89 cargo build --release -p astral-cli
ASTRAL_CUDA_ARCHS=89 bash ci/check_fatbin.sh
```

在目标机器按现场手册加载已有 CUDA 12.8 工具环境后再执行静态检查。新判定逻辑须先通过上文的两个反汇编负例。

实际 verify 转储示例中，`CAND` 为已校验 SHA 的候选可执行文件，`A1` 为目标 GGUF，`DRAFT` 为对应草稿目录，`K` 为固定草稿数，`MANIFEST` 冻结输入与待比较的位置，`OUT` 为本次新目录。将转储交给逐位置比较器。自然生成回归另以相同 seed 对比目标输出与下一轮状态。

```sh
ASTRAL_SPEC_FIXED=1 "$CAND" dump-verify-logits "$A1" "$DRAFT" "$K" "$MANIFEST" "$OUT"
```

## 4. 对现有排期的影响

2026-12-01 15:36（上海时间）对 29 的只读检查显示，无活动 GPU 计算进程，显存 1 MiB。现场 Strata 单元为 `inactive/disabled`。T53 主队列在 14:44 写入 `DONE`，KV8 补测写入 `KV8_DONE`。实验室 v3.0.53 台账登记 T53 和 T59 为 `RUNNING`，T59-B 已合入。T60、T62、T63 和 T52 登记为 `NOT_RUN`，其中 T62 已积累 CPU 证据。一次空闲读数仅描述采样时刻。T53 的完成度以按格复核和 ⑦/⑧ 的独立回执为准。[07 台账][ledger] · [T53 补测规格][t53spec]

v3.0.53 的 T59 判定器已覆盖基准/候选 × DSpark/无草稿 × 三个 HTTP 客户端共 12 格。它按基准提交登记已知失败，候选缺项、失败或退出码矛盾均不能通过。工具帧、半关闭、长 prefill 中断需要新增夹具及逐项判定，与这 12 格的结果一并验收。台账另列嵌套键序及 `max_tokens` 与 thinking 的覆盖缺口。若后续改用 `cbfeb12` 做新对照，先登记其预期结果，旧 `d735c91` 的五项预期失败仅适用于旧基准。[当前判定器][t59judge] · [T60 准入][ledger]

**T59 驱动的退出码也要归档。** 本次在控制机用 GNU Bash 5.2 和 GNU sed 4.9 运行，7 个判定器用例通过。3 个端到端夹具中 2 个通过，余下的负控组在“候选 plain 未启动、旧的模型列表仍响应”场景出现一次误放行（退出 0）。单独复跑该场景时，内层仍报 12 格 PASS，但驱动检出服务已退出，以 1 正确拒绝。此现象见于 macOS 上的桩，29 的真实服务是否受影响尚未验证。先在兼容 Linux 的 CPU 环境复核该负控，让桩明确同步就绪与退出，并能标识响应所属实例。T60 的真机放行同时读取外层退出码、内层结果、候选 SHA 和 T59 剩余协议用例，历史归档仍按其原口径解释。[驱动脚本][t59wrapper] · [端到端夹具][t59tests]

1. **现在就能并行。** 在控制机先收紧 teacher forcing、SSE、SASS 负例与 Lab 的 G2/T53 判定，重读已有原件。同时可准备 T59 的 parser/取消/预算夹具和 T63/T60 共用的 8 题清单。单人可按各自验收条件分开实现。`chat.rs` 的闭合语义先固定，再切换增量解码。共享 `Session::prefill` 的取消与草稿模式分别验收后组合。这里不消耗 M1、T53 或 T52 的 GPU 时段。
2. **需要卡的工作排在已有窗口内串行做。** 协议候选并入 T59 的短 HTTP 窗口，再把真实任务交给独立的 T60。T53 先离线还原图和热点，只为缺项或触发条件成立的候选补卡。T62 仍以同身份的草稿导入占长 prefill 关键路径 ≥3% 开启 GPU 原型。M1 → T53 → T52 的主线优先占用其已排时段。T52 的 LPW02 继续按原有前置条件推进，工具协议和流式解码的修复只约束使用这些行为的验收。额外候选若装不进窗口，推迟该候选。单卡上两个独立模型进程或训练与基准同时运行会争用显存和计算资源，不能产出有效的性能对照。取消测试里的两个客户端共同访问**一个** worker，属于该用例的负载。[窗口预算][roadmap]
3. **临时投放和恢复。** 将候选与原件放在不同的 run-ID 目录，用完整路径选择二进制。真实 HTTP 只绑定空闲的 `127.0.0.1` 实验端口。基准与候选轮流加载。每臂各记 SHA、模型身份、环境、退出码及独立结果目录，避免覆盖在跑任务的 `LATEST` 或历史原件。候选失败，结束该临时进程，后续继续使用已归档基准。现场生产停启按 08 手册及当时状态处理。在当前 Strata 保持停止的安排下，使用会自动拉起生产的旧窗口脚本会改变现场状态。所列实验使用已有驱动、时钟与权限，归因先用 nsys、CUDA event 和归档。[现场运行约定][runbook]

T60 的既有预算为 tiny 双臂执行与判题上限 24 分钟，模型装载、准备和取消清理另计。30 题双臂筛选上限 6 小时。应把后者作为单独档期。此次审查没有产生新的 GPU 时间预订。[原预算][roadmap]

### 基线、原始记录与范围

- 本次审查固定快照用 Rust 1.100.0 做 host-only 验证，`cargo fmt --all --check` 通过，`cargo test --workspace` 为 60 通过、0 失败、1 项完整资产对拍被标记 ignored。Python 比较器 18 项通过。CPU 反例和解析时间属于改造前证据，修复版各项仍待按上表执行。
- v3.0.53 的归档用 `python3 -I tools/t59/t59_verdict.py tools/t59/results --archived` 在控制机复算，得到 `T59_VERDICT PASS (12 cells, 0 errors)`。另在 29 只读重算了下列候选二进制的 SHA-256，与归档身份相同。纯 Python 的归档复算可直接在 macOS 执行。shell 端到端夹具在控制机应使用 Bash 5.x 和 GNU sed。已复现系统 Bash 3.2 在 `set -u` 展开空的 `d[@]` 时退出，而 BSD sed 的 `0,/True/s//False/` 在该夹具中保留原值，让本应失败的静默错误样本实际仍为成功。二者均可在控制机验证。
- 29 上基准为 `~/inkling-lab-v3/runs/t59/20261201T030828Z/astral-cand`，SHA-256 为 `ae02000b34c98fdf8f482cf198f0a892fd1517fb1ae9fd97590b9370b9ddc9ef`。T53 原件在 `~/inkling-lab-v3/runs/t53/20261201T034716Z/`。查 kernel 用 `kern_1000.txt`、`kern_65536.txt`、`gaps_{1000,65536}.txt`，查建图用 `pf_api.txt`，查长度分桶用 `kv8/plain_<长度>_<f16或kv8>_<轮次>.log`。显存 1 MiB 的采集错误仅涉及该次 KV8 补测的峰值列。
- **Qwen 仅登记。** `qwen-generate` 初始化无条件为可选 GDN kernel 申请 100、140.5、198.5 KiB 动态共享内存，SM89 单块上限为 99 KiB。结论来自源码与硬件规格。Qwen 支持不在本轮范围，资源预算为零。将来若重开，可按设备上限选择现有 recurrence fallback，再做专属回归。[初始化][qwen] · [NVIDIA Ada 规格][ada]

[engine]: https://github.com/lkyprogramer/inkling-4090-engine/tree/cbfeb12f9ef8b9e3da36e21460cdc61fc9de7acb
[ledger]: https://github.com/lkyprogramer/CodexGame/blob/bb7e9028f5a1b0a19d6854f739c7b4d37bb56d06/docs/inkling-4090-lab-v3.0/docs/07_tasks.md
[roadmap]: https://github.com/lkyprogramer/CodexGame/blob/bb7e9028f5a1b0a19d6854f739c7b4d37bb56d06/docs/inkling-4090-lab-v3.0/STRATEGY.md#roadmap
[runbook]: https://github.com/lkyprogramer/CodexGame/blob/bb7e9028f5a1b0a19d6854f739c7b4d37bb56d06/docs/inkling-4090-lab-v3.0/docs/08_runbooks.md#L8
[tasks]: https://github.com/lkyprogramer/CodexGame/blob/bb7e9028f5a1b0a19d6854f739c7b4d37bb56d06/docs/inkling-4090-lab-v3.0/STRATEGY.md#task-evaluation
[t63]: https://github.com/lkyprogramer/CodexGame/blob/bb7e9028f5a1b0a19d6854f739c7b4d37bb56d06/docs/inkling-4090-lab-v3.0/docs/07_tasks.md#t63-foundation
[t53spec]: https://github.com/lkyprogramer/CodexGame/blob/bb7e9028f5a1b0a19d6854f739c7b4d37bb56d06/docs/inkling-4090-lab-v3.0/docs/07_tasks.md#t53-attribution
[g2]: https://github.com/lkyprogramer/CodexGame/blob/bb7e9028f5a1b0a19d6854f739c7b4d37bb56d06/docs/inkling-4090-lab-v3.0/tools/t16/g2_judge.py#L62
[t59wrapper]: https://github.com/lkyprogramer/CodexGame/blob/bb7e9028f5a1b0a19d6854f739c7b4d37bb56d06/docs/inkling-4090-lab-v3.0/tools/t59/t59.sh#L34
[t59tests]: https://github.com/lkyprogramer/CodexGame/blob/bb7e9028f5a1b0a19d6854f739c7b4d37bb56d06/docs/inkling-4090-lab-v3.0/tests/test_t59.py#L146
[t59judge]: https://github.com/lkyprogramer/CodexGame/blob/bb7e9028f5a1b0a19d6854f739c7b4d37bb56d06/docs/inkling-4090-lab-v3.0/tools/t59/t59_verdict.py
[t53sh]: https://github.com/lkyprogramer/CodexGame/blob/bb7e9028f5a1b0a19d6854f739c7b4d37bb56d06/docs/inkling-4090-lab-v3.0/tools/t53/t53.sh#L52
[chat]: ../../crates/api/src/chat.rs#L271
[finish]: ../../crates/api/src/lib.rs#L376
[worker]: ../../crates/api/src/engine.rs#L142
[http]: ../../crates/api/src/http.rs#L58
[prefill]: ../../crates/model/src/inkling.rs#L829
[verify]: ../../crates/model/src/inkling.rs#L1077
[splits]: ../../crates/model/src/inkling.rs#L1954
[budget]: ../../crates/api/src/lib.rs#L236
[ingest]: ../../crates/model/src/inkling.rs#L878
[weights]: ../../crates/model/src/inkling.rs#L306
[quant]: ../../crates/quant/src/lib.rs#L935
[native]: ../../crates/loader/src/inkling_checkpoint.rs#L516
[tf]: ../../bench/llamacpp_compare/teacher_forced_verdicts.py#L29
[t45]: ../../crates/cli/src/main.rs#L577
[dump]: ../../crates/cli/src/main.rs#L866
[sass]: ../../ci/check_fatbin.sh#L49
[ci]: ../../.github/workflows/ci.yml
[sse]: ../../bench/serving/benchmark_serving.py#L31
[chat-decode]: ../../crates/api/src/chat.rs#L284
[completion-decode]: ../../crates/api/src/lib.rs#L302
[kv8]: ../../crates/model/src/inkling.rs#L1550
[scratch]: ../../crates/model/src/dspark.rs#L690
[conversion]: ../../crates/loader/src/inkling_checkpoint.rs#L385
[session]: ../../crates/model/src/inkling.rs#L630
[qwen]: ../../crates/kernels/src/qwen.rs#L97
[ada]: https://docs.nvidia.com/cuda/ada-tuning-guide/index.html#occupancy
