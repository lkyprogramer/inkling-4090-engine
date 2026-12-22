# `inkling-4090-engine` 代码评审与优化改造清单（Qwen4 推理优先）

> **评审基线**：`main@ce70e3a`（2026-12-21），69,534 行（Rust + CUDA，16 个 workspace crate）。行号均指这一基线。
> **核实**：2026-12-22 对初稿的 28 项逐项对照源码核实。不成立的已删除，部分成立的已改写，严重度按生产环境（单卡 RTX 4090、内网、nginx + gateway 之后）重新评定。
> **标注**：未加标注的代码事实都是读源码确认的；[事实] = 有实测或实际运行；[推断] = 由代码或已有数据推出；[待验证] = 需要上卡或运行才能确定。2026-12-22 完成 P0 和 P1 后，各项末尾补了**状态**。**性能实测见[回执](https://github.com/lkyprogramer/CodexGame/tree/4090-report/ledger/tools/q4/results/q4_p0p1_20261222)。**
> **测试基线**：CI 运行 `cargo fmt --check` 和 `cargo test --workspace`，没有 clippy 门禁。[事实] 4090 上 `cargo clippy --release --workspace --all-targets` 退出码 0，去重后 65 条警告（31 条是常量 `chunks_exact` / `chunks_exact_mut`，12 条是复杂类型）。

---

## 执行摘要

**进度（2026-12-22）**：P0 六项已修复，**当天已部署**（[回执](https://github.com/lkyprogramer/CodexGame/tree/4090-report/ledger/tools/q4/results/q4_p0_deploy_20261222)）；P1 五项全部测完，**没有一项达到开工条件，均不改代码**；P2 未开始。

没有发现 Critical 或 High 问题。28 项中 13 项 Medium、15 项 Low（严重度是评审时的评定）：

| 维度 | Medium | Low | 结论 |
|---|---|---|---|
| Qwen4 推理性能 | PERF-3、6、9 | PERF-1、2、4、5、7、8、10 | 已逐项实测：每轮 7 次上传共约 50 µs，最多省约 28 µs；bank conflict 不在瓶颈上；行块切小反而更慢 |
| 安全与内存 | SEC-1、2、4，MEM-1、2、4 | SEC-3、5、6、7，MEM-3、5 | HTTP 缺少上限和超时；`switch()` 出错时泄漏 host 停放空间；混合 LM head 在评分路径上可能越界读 |
| 正确性 | QUAL-1、2、4、5 | QUAL-3、6 | 队列上限判断、连续工具调用丢标记、`stop` 命中后丢前缀缓存，这三项改动小、应先修 |

**建议顺序**：下一步做 P2。性能上只剩 PERF-2、4、7、8 这类很小的项，改到相关代码时顺手做。

---

## 一、Qwen4 推理性能（RTX 4090 / `sm_89`）

当前生产配置的实测值（[基准文档](../benchmarks/qwen4_35b_a3b_rtx4090.md)）：

- 无草稿贪心 decode：8K 上下文 4.29–4.39 ms/tok，204K 为 4.85 ms/tok，约为显存带宽下限的 67–70%；NInfer 短上下文 3.73 ms/tok，仍有 15–18% 差距；
- 投机解码（DFlash2 + 采样）：S4-a 之后 7.825 ms/轮（之前 7.990）；
- 冷 prefill：12.6–13.1K tok/s；Seppia 17.75K tok/s，约 1.4 倍。

```mermaid
flowchart LR
    A["HTTP / Tokenizer<br/>PERF-10"] --> B["调度与停放<br/>PERF-8、PERF-9"]
    B --> C["Host 准备与上传<br/>PERF-6、PERF-7"]
    C --> D["Prefill<br/>PERF-3、PERF-5"]
    C --> E["Draft / Verify / Decode<br/>PERF-1、PERF-4"]
    D --> F["采样 S4-a<br/>PERF-2"]
    E --> F
    F --> G["SSE 与 Lookup<br/>PERF-9、PERF-10"]
```

数值类别：**A 类** = 输出逐位不变；**B 类** = 舍入会变，要过质量门。

### 1.1 GPU kernel

#### [Low] PERF-1：`astral_gemv_q6_mma_p` 每个 SM 只能放 1 个 block（A 类）
- **位置**：[`gemv.cu:5004-5089`](../../crates/kernels-src/cu/gemv.cu#L5004-L5089)、[`ops.rs:1232-1236`](../../crates/kernels/src/ops.rs#L1232-L1236)、[`ops.rs:1755-1768`](../../crates/kernels/src/ops.rs#L1755-L1768)
- **现状**：共享内存为 `4 × (3328 + 1056·T) + 4096` B，T=4 时 34,304 B，T=7 时 46,976 B，T=8 时 51,200 B。两个 T=8 block 需要 102,400 B，比上限 101,376 B 多 1,024 B，所以 T=8 只能 1 block/SM（8 / 48 warp）。T=4–7 的实际占用取决于驱动选的 carveout [待验证]：代码只调了 `set_max_dynamic_shared`，没有调 `set_carveout`。
- **为什么是 Low**：走这个 kernel 的主要矩阵只有 65 或 128 个行块（GDN out、attn out、共享专家），4090 有 128 个 SM，全部 block 本来就能同时驻留。只提高占用率不会增加并行度 [推断]。
- **收益上限**：[事实] V1 实测 T=8 时 GDN out（30 次/轮）10.34 µs、attn out（10 次/轮）10.36 µs，流式下限 8.18 µs；共享专家与路由专家并行，不在关键路径上。所以上限约 87 µs/轮，约 1.1% [推断]。
- **做法**：把 `red` 复用到 stage 缓冲（T=8 降到 47,104 B），**同时**把行块切小（例如 8 行/block），占用率才有用。x 占 T=8 共享内存的 66%；改为直接读 x 可以省下它，但 K=4096、T=8 时 x 有 128 KiB，L1 装不下。
- **状态：关闭，不做**。[事实] 微基准（2048 × 4096，逐位一致）：8 行/block 加 `red` 复用的 5 种形式在 T=2、4、5、8 都更慢；T=8 最好 13.35 µs（x 直接读），现行 10.14 µs，流式下限 8.24 µs。

#### [Low] PERF-2：`ASTRAL_Q4_SAMPLE_SEL` 固定启动 7 次 kernel，非收窄行多扫一遍词表（A 类）
- **位置**：[`qwen4.cu:4363-4499`](../../crates/kernels-src/cu/qwen4.cu#L4363-L4499)、[`qwen4.rs:1883-1907`](../../crates/kernels/src/qwen4.rs#L1883-L1907)
- **现状**：每次发射 `sel_max`、`sel_count`、3 次 `sel_pass`、`sel_thresh`、`sel_emit`，共 7 次（注释写的 "five launches" 要改）。不收窄的行里 `sel_pass` 会提前返回，但 `sel_thresh` 仍重扫整行，得到的计数与 `s.pcnt` 相同。
- **收益**：[事实] S4 第一步测得约一半轮次需要收窄（3 次 launch 47.5%，4 次 2.1%），所以不收窄并非绝大多数情况。整个采样调用约 36 µs，能省的只有每轮几微秒 [推断]。
- **做法**：`!narrow && !over` 时令 `pcnt2 = pcnt` 后返回；`k == 0 || k > cap` 时 host 跳过 `sel_pass`。可顺手改，不单独立项。

#### [Medium] PERF-3：稀疏注意力 `astral_q4_attn_sparse8_mma_g1u` 的 bank conflict 与重复乘 scale（只影响 prefill）
- **位置**：[`qwen4.cu:1648-1656`](../../crates/kernels-src/cu/qwen4.cu#L1648-L1656)、[`qwen4.cu:2636-2848`](../../crates/kernels-src/cu/qwen4.cu#L2636-L2848)。只在一次超过 16 个 token 的 launch 中使用，decode 和 verify 不走这里。
- **现状**：
  1. `SPARSE_VST = 72` B（18 个字）。`gq=7, t4=2/3` 与 `gq=0, t4=0/1` 落在同一 bank，PV 读 `vt` 时有 2-way 冲突。
  2. PV 内层对每个片段都调 `q4_e4m3x2_scaled`，每线程每 split 64 次；scale 只与 slot 有关，与 256 维无关。
  3. K 和 V 都是同步读取，没有 `cp.async`。
- **做法**：
  - 先做 1（A 类）。**不能只改步长**：64 B 会变成读写都 4-way；80 / 112 B 读无冲突但写 2-way，72 / 88 / 104 B 写无冲突但读 2-way。需要 XOR swizzle 之类的地址变换。注意 K 和 V 共用 `kvb`。
  - 再评估 2：把 scale 提到 split 外会改变舍入，是 B 类，要过质量门。
  - 3 单独做微基准，收益 [待验证]。
- **状态：1、2 关闭，不做**。[事实] 去掉整个 PV 阶段的诊断 kernel 与完整 kernel 耗时相同（K=512、70 个 query：69.8 对 70.0 µs；8 split 时 77.2 对 75.0 µs），更早的诊断测得 PV 占 0.9%、QK 占 10.8%。时间花在读取 K/V 上，消 bank conflict 和外提 scale 都省不出时间。

#### [Low] PERF-4：不同长度的 verify 图之间，read-ahead 的 turn 会误判，使第一次预取提前退出（A 类）
- **位置**：[`session.rs:1399-1404`](../../crates/model/src/qwen4/session.rs#L1399-L1404)、[`session.rs:4253-4260`](../../crates/model/src/qwen4/session.rs#L4253-L4260)、[`qwen4.cu:4728-4747`](../../crates/kernels-src/cu/qwen4.cu#L4728-L4747)
- **现状**：捕获图时 `launches` 持续递增，每个图固化了不同的 id 段。从 t=2 的图切到 t=1 的图时，旧的 `turn` 落在 `((seen - id) & 63) - 1 < 31` 内，block 0 以外的 block 提前退出；t=3→2、t=1→3 同理。只涉及 t≤3（`AHEAD_VMAX=3`），而且每次 launch 约 40 次预取中只有第一次受影响。
- **做法**：每次 `launch_kernels` 开始时把 `launches` 置 0，各图用同一段 id（40→1 的差为 39，不会误判）。不需要 CAS。

#### [Low] PERF-5：其他 kernel 的候选改进（收益均 [待验证]）
- **Indexer 打分**（生产用 `astral_q4_idx_score_mma`，[`qwen4.cu:3288-3535`](../../crates/kernels-src/cu/qwen4.cu#L3288-L3535)）：成对的 32-bit store 有 2-way 写冲突，改成 `uint2` store 可消除（`mma16` 已这样写）；每个 `k0` 的 20 次标量 LDS 可换成 5 次 `ldmatrix`。A 类，只影响 prefill。**状态：关闭，不做**。[事实] 微基准（128 行 × 51,712 块，逐位一致）：现行 97.11 µs，`uint2` 97.38 µs，再加 `ldmatrix` 102.35 µs。
- **Prefill 稠密 int8（`s8_lw`）**：[事实] 约为 mma 峰值的 22.5%，瓶颈尚未定位。代码注释记录的旧版本 `s8_lc` 受 L2 tag 请求限制（93%）。先用 ncu 定位，再决定改什么。
- **单 token 的 Q6 GEMV**（[`gemv.cu:164-195`](../../crates/kernels-src/cu/gemv.cu#L164-L195)）：标量加载加 I2F 转换，只在 T=1 时使用，可以试向量化加载。
- **MoE 排序**（[`gemv.cu:1004-1022`](../../crates/kernels-src/cu/gemv.cu#L1004-L1022)、[`gemv.cu:4406-4434`](../../crates/kernels-src/cu/gemv.cu#L4406-L4434)）：线程 0 串行扫描 256 个专家，只在 prefill 使用。
- **默认架构**（[`build.rs:50`](../../crates/kernels-src/build.rs#L50)）：不设 `ASTRAL_CUDA_ARCHS` 时编 `sm_80`，用不上 Ada 的原生 FP8 转换。安装文档已要求 4090 设 89；可在构建时打印警告。
- **已测过、没有收益，不要重做**：[事实] `S8_LWS=3/4`、`IDX_MMA2`、`IDX_MMA3`、`IDX_PF`、`ASTRAL_Q4_DENSE=q8b`（每 128 个值共享 scale）。

### 1.2 Host 与 serving

#### [Medium] PERF-6：每轮投机有 7 次同步上传（A 类，decode 侧首选）
- **位置**：[`gpu/src/lib.rs:423-455`](../../crates/gpu/src/lib.rs#L423-L455)、[`draft.rs:580-590`](../../crates/model/src/qwen4/draft.rs#L580-L590)、[`draft.rs:381`](../../crates/model/src/qwen4/draft.rs#L381)、[`session.rs:4051-4058`](../../crates/model/src/qwen4/session.rs#L4051-L4058)
- **现状**：每次上传都是 pageable `cuMemcpyHtoD` 加 legacy stream 同步，这是修复上传乱序时有意加的。每轮 7 次：`propose` 的 `xin` / `pos` / `token`，`upload` 的 `emb` / `ple_rows` / `pos`，`ingest_rows` 的 `pos`。`xin` 有 64 KB，其中 56 KB 是不变的 `mask_row`，每轮重新拼接并上传。
- **收益**：初稿估计每轮 100–250 µs，没有实测，可能偏高 [推断]：S4 第一步的 trace 显示 host 往返集中在采样阶段，draft 阶段 120.6 µs 中 109.7 µs 是 kernel。**先测量，每轮能省 ≥0.1 ms 再写代码。**
- **做法**：`mask_row` 在 `GpuDraft::open` 时写一次，每轮只传第 0 行；小输入改用常驻 `PinnedBuffer`，异步排入 `self.stream`。复用 pinned 缓冲前必须确认上一轮的拷贝已完成。
- **状态：关闭，不做**。[事实] 微基准测“上传 + 150 µs kernel + 同步”相对无上传多出的时间：`propose` 25.3 µs，`upload` 16.6 / 19.9 / 22.8 µs（t = 2 / 5 / 8），`ingest_rows` 5.1 µs，每轮合计约 50 µs。最快的写法（`cuMemcpyHtoDAsync` 直接从 pageable 内存拷到目标 stream，由驱动暂存）约 22 µs；pinned 异步反而更慢。每轮最多省约 28 µs，低于 0.1 ms 的开工条件。
- **另**：`DeviceBuffer::from_slice` 先清零再覆盖，只影响加载时间。

#### [Low] PERF-7：embedding 逐 token 单线程读取，`PleHash::ids` 每 token 分配一次
- **位置**：[`session.rs:4110-4162`](../../crates/model/src/qwen4/session.rs#L4110-L4162)、[`ple_hash.rs:133-140`](../../crates/model/src/qwen4/ple_hash.rs#L133-L140)
- **现状**：`embed_tokens` 每个 token 按名字查一次表、`pread` 一次；PLE 已缓存位置并多线程读取。
- **收益**：[事实] 整个准备阶段每次 decode launch 约 0.1 ms，每个 4,096 token 的 prefill 块不超过 20 ms；`PF_OVERLAP=1` 下除第一块外都与 GPU 计算重叠。
- **做法**：缓存 `embed_tokens` 的位置，或常驻内存（约 1 GiB，要先算主机内存）；`slot` 移到循环外。

#### [Low] PERF-8：`unpark_host_copies` 为分配缓冲多做一次整份状态拷贝
- **位置**：[`session.rs:3231-3237`](../../crates/model/src/qwen4/session.rs#L3231-L3237)
- **现状**：用 `self.checkpoint(&mut tmp)` 取得缓冲，把即将被覆盖的约 150 MiB 状态拷贝并同步一次。分配本身是需要的。拷贝约 0.2 ms [推断]，而一次恢复实测 19–35 ms。会话处于 `poisoned` 状态时，`checkpoint` 会先报错，请求退回冷启动。
- **做法**：增加只分配、不拷贝的 `alloc_checkpoint`。

#### [Medium] PERF-9：每个请求首轮重建 Lookup 表，以及几处可省的工作（A 类）
- **位置**：[`qwen4engine.rs:1042-1104`](../../crates/api/src/qwen4engine.rs#L1042-L1104)、[`qwen4engine.rs:1368`](../../crates/api/src/qwen4engine.rs#L1368)、[`qwen4engine.rs:1453`](../../crates/api/src/qwen4engine.rs#L1453)、[`engine.rs:290-305`](../../crates/api/src/engine.rs#L290-L305)、[`request_log.rs:39-56`](../../crates/model/src/request_log.rs#L39-L56)
- **现状**：
  1. `LOOKUP=8` 时每个请求新建哈希表（200K 上下文约 8 MiB），第一次 `propose` 在引擎线程上索引整个 prompt。前缀命中的长会话也要付这笔开销，耗时 [待验证]。
  2. 新的共享前缀写入 prefix pool 时，锚点 prefill 也算 LM head 并把约 1 MiB logits 拷回后丢弃；只在首次建立前缀时发生。
  3. 采样时 `c.clone()` 复制候选；生产默认 `top_k` 为 20，量很小。
  4. `RequestTrace::record` 在持有 `pending` 锁时写日志并 flush（到页缓存，不是 fsync）。
- **状态：1 关闭，不做**。[事实] 建表加首次索引：8K 0.4 ms、50K 1.2 ms、100K 2.4 ms、200K 4.9 ms，每个请求只付一次；之后每轮约 0.1 µs。
- **做法**：2 增加不取 logits 的 prefill；3 改为移动所有权；4 把记录移到锁外。

#### [Low] PERF-10：API 层的零散 CPU 开销
- **分词缓存**（[`qwen4chat.rs:319-409`](../../crates/api/src/qwen4chat.rs#L319-L409)）：FIFO 淘汰（命中不刷新）、最多 8 段、没有字节上限；在锁内比对前缀并克隆。可改为有总字节上限的 LRU，在锁外比对。
- **SSE**（[`http.rs:162-167`](../../crates/api/src/http.rs#L162-L167)）：`sse_send` 在 `TCP_NODELAY` 下每帧 3 次 `write_all`，合并成一次即可（`sse_event` 已是一次；**已合并**，[`4057e1a`](https://github.com/lkyprogramer/inkling-4090-engine/commit/4057e1a)）。[`lib.rs:557-576`](../../crates/api/src/lib.rs#L557-L576) 每 250 ms 做一次最长 1 ms 的断连检查。
- **每请求重复工作**：[`lib.rs:519`](../../crates/api/src/lib.rs#L519) 和 [`responses.rs:793`](../../crates/api/src/responses.rs#L793) 克隆整个 prompt；`budget_end` 每次重新分词；`/proc/self/io` 每次读取；请求结束时重算 `prefix_marks`；Responses 每 15 s keepalive 克隆 `base`。

---

## 二、安全与内存

生产服务在内网，位于 nginx 和 gateway 之后。如果直接暴露端口，SEC-1 和 SEC-2 要提前处理。

### 2.1 HTTP 与 API

#### [Medium] SEC-1：HTTP 解析没有长度上限和超时
- **位置**：[`http.rs:22-64`](../../crates/api/src/http.rs#L22-L64)、[`lib.rs:182-204`](../../crates/api/src/lib.rs#L182-L204)
- **现状**：请求行和 header 用 `read_line` 读取，没有字节数和条数上限，一个不发换行的连接可以持续占用内存；连接没有读写超时，96 个（`queue + 32`）空闲连接就能占满名额；满载时的 503 在 accept 循环里同步写出，慢客户端会卡住 accept。
- **修复**：请求行和单条 header 上限 8 KiB，header 最多 64 条、共 64 KiB；设置读写超时；503 用很短的写超时。流式响应的写超时要大于正常的 token 间隔。
- **状态：已修复**（[`4057e1a`](https://github.com/lkyprogramer/inkling-4090-engine/commit/4057e1a)，已部署）。整个请求须在 120 s 内收完；单行上限 16 KiB、header 最多 128 条、共 64 KiB（比原建议宽，避免误拒 cookie 较长的客户端）；写超时 120 s，accept 循环里的 503 为 100 ms；body 缓冲随到达的数据增长，不按声明长度预分配。出错时返回 400 / 413 / 431 / 501，不再直接断开。

#### [Medium] SEC-2：默认监听 `0.0.0.0`，CORS 为 `*`，不检查 Content-Type
- **位置**：[`cli/src/main.rs:2790`](../../crates/cli/src/main.rs#L2790)、[`cli/src/main.rs:2861`](../../crates/cli/src/main.rs#L2861)、[`http.rs:131`](../../crates/api/src/http.rs#L131)、[`http.rs:152`](../../crates/api/src/http.rs#L152)
- **影响**：能访问该端口的浏览器里，任意网页都能跨域发请求并读取回答。
- **修复**：默认 `--host 127.0.0.1`，CORS 改为显式开启，JSON 路由要求 `application/json`。会改变默认行为，改前检查部署脚本是否显式传 `--host`。

#### [Low] SEC-3：HTTP 解析不够严格
- **位置**：[`http.rs:28-63`](../../crates/api/src/http.rs#L28-L63)
- **现状**：重复的 `Content-Length` 后者覆盖前者；允许 header 名与冒号间有空格；只拒绝 `chunked`，忽略其他 `Transfer-Encoding`；header 未结束就 EOF 时继续处理。每个连接只处理一个请求并关闭，实际难以构成请求走私。
- **修复**：拒绝冲突的 `Content-Length` 和所有 `Transfer-Encoding`，截断的请求返回 400。可与 SEC-1 一起改。
- **状态：已修复**（同上）。header 名含空白、无冒号的行、`Content-Length` 带符号或为空也返回 400。

#### [Medium] SEC-4：Inkling 聊天模板会把用户文本编码成控制 token
- **位置**：[`chat.rs:148-177`](../../crates/api/src/chat.rs#L148-L177)、[`lib.rs:358-375`](../../crates/api/src/lib.rs#L358-L375)
- **现状**：模板和用户文本拼成一个字符串后编码，文本中的控制标记会成为真正的控制 token，可以伪造系统角色。只影响 Inkling；Qwen4 已把数据段用单独的分词器编码。
- **修复**：复用 Qwen4 的分段编码。

#### [Low] SEC-5：开销和日志没有上限
- `stop` 的数量和长度没有上限，每个 token 都扫描（[`lib.rs:397-407`](../../crates/api/src/lib.rs#L397-L407)）；[`responses.rs:543-556`](../../crates/api/src/responses.rs#L543-L556) 和 [`qwen4chat.rs:686-731`](../../crates/api/src/qwen4chat.rs#L686-L731) 用线性查找，输入很多时是 O(N²)。
- 每个未知 JSON 键打印一行日志（[`responses.rs:242-244`](../../crates/api/src/responses.rs#L242-L244)）。
- 请求日志用默认权限创建，没有轮转（[`request_log.rs:17`](../../crates/model/src/request_log.rs#L17)）；默认记录输出 token，可用 `ASTRAL_REQUEST_LOG_TOKENS=0` 关闭（[`qwen4engine.rs:911`](../../crates/api/src/qwen4engine.rs#L911)）。
- **修复**：给 `stop` 设上限；日志权限 0600，并按大小轮转。

### 2.2 CUDA FFI 与显存

#### [Medium] MEM-1：异步拷贝和图重放是安全函数，但要求调用方保证缓冲存活
- **位置**：[`gpu/src/lib.rs:708-787`](../../crates/gpu/src/lib.rs#L708-L787)、[`gpu/src/graph.rs:22-93`](../../crates/gpu/src/graph.rs#L22-L93)
- **现状**：`copy_*_pinned_async` 和 `GraphExec::launch` 是安全的 `pub fn`，缓冲在完成前必须存活这一条件只写在注释里；捕获闭包 panic 时不会调用 `cuStreamEndCapture`。没有发现实际出错的生产路径，这是接口问题。
- **修复**：原建议标为 `unsafe fn`，**行不通**：调用方 `astral-model` 等 14 个 crate 都声明了 `#![forbid(unsafe_code)]`。如果要做，应由 `PinnedBuffer` 记录未完成的拷贝，并在释放前等待。PERF-6 已关闭，不再有前置要求，降为 Low。
- **状态：部分完成**（[`3d2a4d7`](https://github.com/lkyprogramer/inkling-4090-engine/commit/3d2a4d7)）：`Stream::capture` 的闭包 panic 时会结束捕获。`begin_capture` / `end_capture` 这一对接口仍由调用方保证配对。

#### [Medium] MEM-2：`switch()` 中途出错会泄漏 host 停放空间
- **位置**：[`qwen4engine.rs:569-636`](../../crates/api/src/qwen4engine.rs#L569-L636)、[`session.rs:1669-1703`](../../crates/model/src/qwen4/session.rs#L1669-L1703)
- **现状**：目标会话先从 `park.lanes` 移除，之后有几处 `?` 可能提前返回（查询空闲显存、腾空间、`take_chain`）。只在 CUDA 或内部错误时发生；届时目标会话丢失，它在 `HostStore` 中的空间不再归还，累计后停放容量变小。
- **说明**：提前移除目标是有意设计（见 572-574 行注释：预算不计目标，但复制时仍要求放得下），不要改掉。在途 DMA 是否会访问已释放的显存 [待验证]：普通 `cuMemFree` 通常会等待 GPU 完成，但文档没有明确保证。
- **状态：已修复**（[`4057e1a`](https://github.com/lkyprogramer/inkling-4090-engine/commit/4057e1a)，已部署）。停放当前会话的步骤移到 `park_held`；它或随后的 `take_chain` 出错时，目标放回 `park.lanes`，会话和空间都不丢。没有单测（需要真实 session），靠读代码确认。

#### [Low] MEM-3：`astral_q4_idx_blocks{,16}` 没有按容量钳位
- **位置**：[`qwen4.cu:416-449`](../../crates/kernels-src/cu/qwen4.cu#L416-L449)、[`qwen4.rs:1346-1385`](../../crates/kernels/src/qwen4.rs#L1346-L1385)
- **现状**：与 [`qwen4.rs:5-6`](../../crates/kernels/src/qwen4.rs#L5-L6) 承诺的设备端钳位不一致。`Session::launch` 已检查 `pos + t <= capacity`，目前不可达，属于加固。
- **修复**：传入 `nbmax`，增加 `b >= nbmax` 时返回。

#### [Medium] MEM-4：部分 GEMV 入口不检查矩阵布局
- **位置**：[`ops.rs:497-532`](../../crates/kernels/src/ops.rs#L497-L532)、[`ops.rs:1642-1680`](../../crates/kernels/src/ops.rs#L1642-L1680)、[`session.rs:4754-4758`](../../crates/model/src/qwen4/session.rs#L4754-L4758)
- **现状**：
  1. 混合 LM head（`ASTRAL_Q4_HEAD=hybrid`）的类型标为 `Q8_0`，而主缓冲只有 1 字节占位。`launch_tf32`、`launch_q8_s8_l`、`launch_mma`、`launch_q8_mma4`、`launch_q`、`launch_q_multi*` 都不检查 `split`。
  2. **有可达路径** [推断，未运行]：`ASTRAL_P1_PREFILL=all` 且一次取超过 8 行 logits 时，`mm()` 会把 LM head 交给 `launch_tf32`，按完整矩阵越界读取。`qwen4-turns --score` 把 `lmax` 设为 `tmax`（[`cli/src/main.rs:1190`](../../crates/cli/src/main.rs#L1190)），用生产开关运行时满足条件；线上服务的 `lmax` 是草稿块大小 8，不受影响。
  3. `tc_head` 不被 `launch_q` / `launch_mma` / `launch_items` 拒绝；`q6` 只在 `launch_q8_mma4`、`q8_mma4_exact`、`multi_t_ok` 漏检（其余入口已检查）。
  4. `read_ahead` 是安全函数，却接受裸设备地址（[`qwen4.rs:696-706`](../../crates/kernels/src/qwen4.rs#L696-L706)）。
- **修复**：先在 `tf32_fits` 和各入口拒绝 `split` / `tc_head` / `q6`，让 `mm()` 回到 `launch_ids`；长期把这些布局做成独立的 `GemvType` 变体。
- **状态：已修复**（[`3d2a4d7`](https://github.com/lkyprogramer/inkling-4090-engine/commit/3d2a4d7)、[`cc5dbb4`](https://github.com/lkyprogramer/inkling-4090-engine/commit/cc5dbb4)，已部署）。各入口都检查 `GemvMatrix::plain_rows` 和 `q6`。`read_ahead` 没有标 `unsafe`，改为只接受由 `DeviceBuffer` 构造的 `AheadSpan`，不再接受裸地址。[事实] selftest 新用例确认 TF32 入口拒绝 split 和 tile 两种 LM head；部署门里 `qwen4-turns --score` 用生产开关跑通了多行 LM head 路径，但须加 `ASTRAL_Q4_MOE_NOREP=0`：该开关只按 8 个 token 分配复制激活的缓冲，而 `p0_prefix` 对照要关掉 P1 跑整段，否则报 `qwen4 rep out` 退出（未修）。

#### [Low] MEM-5：`VirtualRange`、`Context::bump` 与 `PinnedBuffer` 的边界情况
- **位置**：[`gpu/src/vmm.rs:80-107`](../../crates/gpu/src/vmm.rs#L80-L107)、[`gpu/src/lib.rs:213-268`](../../crates/gpu/src/lib.rs#L213-L268)、[`gpu/src/lib.rs:680-703`](../../crates/gpu/src/lib.rs#L680-L703)
- **现状**：`map_up_to` 在 `cuMemSetAccess` 成功前就更新 `mapped`；bump 作用域是整个 context 级的，其他线程的分配也会进入，锁毒化时引用环不会解除；`PinnedBuffer::drop` 忽略注销错误。都只在出错或多线程分配时才有影响。
- **修复**：成功后再更新 `mapped`；记录注销错误。

### 2.3 模型文件解析

两项都需要加载恶意或损坏的本地模型文件才会触发。

#### [Low] SEC-6：GGUF 偏移相加没有溢出检查
- **位置**：[`loader/src/lib.rs:304-315`](../../crates/loader/src/lib.rs#L304-L315)、[`loader/src/lib.rs:188-227`](../../crates/loader/src/lib.rs#L188-L227)
- **现状**：`t.offset + t.n_bytes` 在 release 下会回绕，绕过重叠和 EOF 检查；元数据按声明的长度分配，没有先和剩余文件长度比较；没有张量且数据段起点超过文件尾时，`coverage()` 的减法也会下溢。
- **修复**：用 `checked_add`；分配前检查剩余长度。

#### [Low] SEC-7：Safetensors 校验不完整，`inkling_checkpoint` 不检查文件名
- **位置**：[`loader/src/safetensors.rs:68-84`](../../crates/loader/src/safetensors.rs#L68-L84)、[`loader/src/inkling_checkpoint.rs:65-75`](../../crates/loader/src/inkling_checkpoint.rs#L65-L75)
- **现状**：偏移和 shape 乘积没有溢出检查；未知 dtype 跳过字节数检查；不检查 `data_offsets` 的长度；`weight_map` 中的文件名直接拼接，可以指向目录之外（`SafetensorsSet` 已拒绝这类名字）。
- **修复**：改用 checked 运算，拒绝未知 dtype，复用 `SafetensorsSet` 的文件名检查。

---

## 三、正确性与可维护性

### 3.1 正确性

#### [Medium] QUAL-1：队列上限用 `==` 判断，重新入队后可能失效
- **位置**：[`engine.rs:290-295`](../../crates/api/src/engine.rs#L290-L295)、[`engine.rs:343-350`](../../crates/api/src/engine.rs#L343-L350)
- **现状**：队列已满时，让出的请求经 `requeue` 放回，长度变成 `capacity + 1`，此后 `submit` 不再拒绝，直到长度回落到上限。
- **修复**：两处 `==` 改为 `>=`，并加回归测试。
- **状态：已修复**（[`4057e1a`](https://github.com/lkyprogramer/inkling-4090-engine/commit/4057e1a)，已部署）。[事实] 新测试在旧逻辑下失败。

#### [Medium] QUAL-2：调度器选择与让出的标准不一致
- **位置**：[`engine.rs:137-155`](../../crates/api/src/engine.rs#L137-L155)、[`qwen4engine.rs:1346-1380`](../../crates/api/src/qwen4engine.rs#L1346-L1380)
- **现状**：`pick` 考虑等待时间，`yields_to` 只比较成本。等了较久的长请求被选中后，可能立刻让给新来的短请求，最多白切换 2 次（`MAX_YIELDS`）；prefill 按锚点切块后，剩余量会被低估。[事实] 生产请求重叠约 0.5%，影响有限。
- **修复**：两处使用同一评分；剩余量按已提交位置计算。

#### [Low] QUAL-3：`Drop` 中对锁 `unwrap`
- **位置**：[`engine.rs:372-393`](../../crates/api/src/engine.rs#L372-L393)、[`engine.rs:447`](../../crates/api/src/engine.rs#L447)
- **现状**：持锁线程 panic 后，若另一次 panic 展开时执行到这些 `Drop`，进程会中止。
- **修复**：`Drop` 中改用 `unwrap_or_else(|e| e.into_inner())`。

#### [Medium] QUAL-4：工具调用解析的三处问题
- **位置**：[`qwen4chat.rs:536-554`](../../crates/api/src/qwen4chat.rs#L536-L554)、[`qwen4chat.rs:747-771`](../../crates/api/src/qwen4chat.rs#L747-L771)、[`qwen4chat.rs:823-891`](../../crates/api/src/qwen4chat.rs#L823-L891)
- **现状**：
  1. **主要问题**：模型没有先关闭上一个 `<tool_call>` 就开始下一个时，第二个标记被丢弃，两次调用拼成一条损坏的调用。
  2. 历史消息里的参数是原始调用文本时，不检查其中的函数名与 `function.name` 是否一致（客户端本来就控制自己的历史，影响小）。
  3. `<parameter=K>` 后只接受 `\n`；函数名不检查换行和 `<`。解析失败时会原样返回给客户端，不会丢内容。
- **修复**：在 `Part::ToolCall` 中遇到新的 `<tool_call>` 时，先结束当前调用再开始新的；补充三种情况的测试。
- **状态：第 1 条已修复**（[`4057e1a`](https://github.com/lkyprogramer/inkling-4090-engine/commit/4057e1a)，已部署）。当前调用已写完 `</function>` 时开始下一个调用；否则标记在参数值里，按文本保留。[事实] 新测试在旧逻辑下失败。第 2、3 条影响小，未改。

#### [Medium] QUAL-5：命中 `stop` 字符串后丢失前缀缓存
- **位置**：[`lib.rs:620-635`](../../crates/api/src/lib.rs#L620-L635)、[`qwen4engine.rs:1226-1230`](../../crates/api/src/qwen4engine.rs#L1226-L1230)
- **现状**：HTTP 线程命中 `stop` 后直接退出，引擎按取消处理并调用 `pc.forget()`，下一轮要从头 prefill；`cached_tokens` 报 0；在响应写完之前引擎还会继续生成。只影响发送 `stop` 的客户端。
- **修复**：区分“命中 stop”和“客户端断开”；命中时立即通知引擎停止，保留已提交的前缀，并返回真实的 `cached_tokens`。
- **状态：已修复**（[`4057e1a`](https://github.com/lkyprogramer/inkling-4090-engine/commit/4057e1a)，已部署）。新增 `Job::halt`：HTTP 端命中后置位，并等引擎的 `Done`；引擎按命中 stop token 处理。[事实] 引擎侧和 HTTP 侧两个新测试在旧逻辑下都失败。[事实] 真实模型上，命中 `stop` 后的下一轮由复用 0 个 token 变为复用整个提示（约 5,300 个）。

#### [Low] QUAL-6：边界输入处理
- **量化**（[`quant/src/lib.rs:1397-1457`](../../crates/quant/src/lib.rs#L1397-L1457)）：`quantize_q8_0_into` 对最大绝对值不超过约 3.7e-37 的非零块报错；`quantize_q8_0_rows` 不拒绝 NaN，scale 为无穷时会产生 NaN；`quantize_nvfp4` 把 ±inf 编码为 0；`quantize_modelopt_nvfp4` 在 `v / d` 溢出时取 4.0 而不是 6.0（正常权重到不了）。
- **Responses**（[`responses.rs:907-948`](../../crates/api/src/responses.rs#L907-L948)、[`responses.rs:298-309`](../../crates/api/src/responses.rs#L298-L309)）：出错时不关闭已打开的 item；`reasoning` 不是对象时被忽略而不是报错；采样参数出错时一律报 `temperature`；不支持请求级 thinking 预算（用服务器默认值，有注释说明）。
- **随机种子**（[`lib.rs:459`](../../crates/api/src/lib.rs#L459)、[`responses.rs:747`](../../crates/api/src/responses.rs#L747)）：先读 `next_id` 再递增，同一秒的并发请求可能得到相同的默认种子。
- **参数检查**：`idx_select` 不检查 `c == 0`，`idx_prep` 不检查 `idim == 0`；奇数行且 `split` 的 Inkling 权重会在 [`inkling_checkpoint.rs:388-396`](../../crates/loader/src/inkling_checkpoint.rs#L388-L396) 越界 panic。正常模型都不会触发。
- **`astral-mem`**（[`slab.rs:70-136`](../../crates/mem/src/slab.rs#L70-L136)、[`arbiter.rs:62-94`](../../crates/mem/src/arbiter.rs#L62-L94)）：块 ID 没有代际，旧 ID 可能释放新块；仲裁器不合并或拆分空闲块。目前只有 selftest 使用，接入生产前再处理。

### 3.2 可维护性

| 问题 | 证据 | 建议 |
|---|---|---|
| 环境变量过多，文档缺失 | 约 275 个 `ASTRAL_*`（其中 `ASTRAL_Q4_*` 139 个），[`environment_variables.md`](../configuration/environment_variables.md) 只有 28 行；读取时机和错误处理不统一 | 增加生产预设和集中的配置结构，启动时统一校验；先把[生产脚本](../../examples/qwen4_rtx4090_serve.sh)用到的变量写进文档 |
| 文件过大，kernel 变体重复 | [`gemv.cu`](../../crates/kernels-src/cu/gemv.cu) 7,041 行、[`session.rs`](../../crates/model/src/qwen4/session.rs) 5,346 行、[`qwen4.cu`](../../crates/kernels-src/cu/qwen4.cu) 4,975 行、[`ops.rs`](../../crates/kernels/src/ops.rs) 3,674 行、[`cli/main.rs`](../../crates/cli/src/main.rs) 3,216 行；稀疏注意力 9 个变体，`idx_score_mma*` 5 个 | 先删除已证明没有收益的变体，再考虑拆分和模板化；每一步都用 selftest 确认逐位不变 |
| 诊断和无用 kernel 进入生产 | [`qwen4.cu:2852`](../../crates/kernels-src/cu/qwen4.cu#L2852)、[`qwen4.cu:3061`](../../crates/kernels-src/cu/qwen4.cu#L3061) 是诊断专用（结果不正确）；`astral_gemm_nvfp4_mma6` 没有调用方 | 诊断 kernel 放到编译开关之后，删除 `mma6` |
| 占位 crate 与小问题 | `astral-sched` 只有 7 行；`astral-runtime` 421 行，没有 crate 依赖它；`--host ::1` 绑定失败（`[::1]` 可以）；`AstralError` 没有实现 `source()`；[`gpu/src/lib.rs:281`](../../crates/gpu/src/lib.rs#L281) 直接比较架构主版本；65 条 clippy 警告 | 清理占位 crate；先修警告，再在 CI 中加 clippy 门禁 |

---

## 四、改造路线

### P0：小改动，先修（已部署）
QUAL-1、QUAL-4 第 1 条、QUAL-5、MEM-4、MEM-2、SEC-1 / SEC-3 已进 `main`（[`4057e1a`](https://github.com/lkyprogramer/inkling-4090-engine/commit/4057e1a)、[`3d2a4d7`](https://github.com/lkyprogramer/inkling-4090-engine/commit/3d2a4d7)、[`cc5dbb4`](https://github.com/lkyprogramer/inkling-4090-engine/commit/cc5dbb4)）。

- [事实] 4090 上 `cargo fmt --check` 和 clippy 退出码 0；`astral-api` 75 项、`astral-model` 77 项单测通过。
- [事实] 生产运行时剩余显存约 1 GB，跑不下完整 selftest。用新增的 `ASTRAL_SELFTEST_ONLY=<组名,...>` 跑了 12 组：10 组共 40 个用例通过，`head_tc` 和 `q8_s8_l` 显存不足，没有跑成。
- **部署门**（2026-12-22，[回执](https://github.com/lkyprogramer/CodexGame/tree/4090-report/ledger/tools/q4/results/q4_p0_deploy_20261222)）：[事实] 完整 selftest 875/875；Pi 回放 102/102 与原生产相同，每轮耗时比 0.9981；真实客户端 HTTP 门和 `stop` 后的前缀复用通过；`--score` 加 `ASTRAL_Q4_MOE_NOREP=0` 后通过。[待验证] `switch()` 出错路径，以及真实模型上的连续工具调用。

### P1：性能，先测后改（全部关闭）
| 项目 | 开工条件 | 实测 | 结论 |
|---|---|---|---|
| PERF-6 每轮同步上传 | 每轮可省 ≥0.1 ms | 最多约 28 µs | 不做 |
| PERF-9 Lookup 首轮建表 | 200K 时明显 | 4.9 ms，每请求一次 | 不做 |
| PERF-3 `vt` bank conflict、scale 外提 | 微基准有收益 | PV 占 kernel 约 0.9% | 不做 |
| PERF-5 indexer 的 `uint2` / `ldmatrix` | 微基准有收益 | +0.3% / +5.4%（变慢） | 不做 |
| PERF-1 行块切小并复用 `red` | 明显低于 10.08 µs | 13.35 µs（现行 10.14 µs） | 不做 |

数据和基准源码见[回执](https://github.com/lkyprogramer/CodexGame/tree/4090-report/ledger/tools/q4/results/q4_p0p1_20261222)。PERF-2、PERF-4、PERF-8 改到相关代码时一起做。

**验收规则**（以后的性能改动沿用）：A 类先过 selftest 逐位比较，再用 Pi 回放集确认输出逐 token 相同；B 类另过质量门。是否部署看预先写定的服务器门：每轮耗时比 ≤0.985，且配对 95% 区间上界 <1；冷 prefill 比 ≤1.03。

### P2：工程治理
1. SEC-2 默认监听地址与 CORS；SEC-4 Inkling 分段编码。
2. 生产配置预设和环境变量文档。
3. 删除无收益的 kernel 变体和占位 crate，再拆分大文件。
4. 其余 Low 项随相关改动处理。
