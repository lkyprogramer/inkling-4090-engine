# `inkling-4090-engine` 全面代码评审报告（Qwen4 推理优先）

> **评审基线**：`main@ce70e3a`（2026-12-21） · 代码总量 **69,534 行**（Rust + CUDA，16 个 workspace crate）
> **评审重点**：代码质量与正确性、安全性（HTTP/API、Unsafe/FFI、Loader/Quant）、**Qwen4-35B-A3B（RTX 4090 / `sm_89`）端到端推理性能**
> **静态/测试验证基线**：Rust `1.100.0`（Edition 2024）下 `cargo test --workspace` **全部通过**（200+ 单测 0 失败，1 项需本地资产 `ignored`）；`cargo clippy --workspace --all-targets -- -W clippy::all` 存在 **50+ 警告**（主要为复杂类型、常量 `chunks_exact`、大 enum 变体等）。

---

## 执行摘要与整体评分

`inkling-4090-engine` 展现了极高的底层工程水准与性能追求：在单张 RTX 4090（24 GiB，PCIe Gen3 x16）上实现了 Qwen4-35B-A3B + DFlash2 206K 上下文、~297–299 tok/s 投机解码和 ~13K tok/s prefill；`unsafe` 边界收缩纪律良好（[`astral-api`](../../crates/api/src/lib.rs#L15) 与 [`astral-kvcache`](../../crates/kvcache/src/lib.rs#L14) 启用 `#![forbid(unsafe_code)]`，无 `memmap2` 引发的 `SIGBUS` UB，Qwen4 聊天模板采用双 tokenizer 严格隔离控制 token）；所有关键数值优化均有严格的质量门禁与回归测试支撑。

但随着 Qwen4 密集迭代（M0 → L4 / S4-a），代码在**安全边界、并发/内存生命周期、Qwen4 关键热路径性能以及可维护性**上积累了一批高价值隐患与优化空间：

| 评审维度 | 评级 | Critical | High | Medium | Low | 核心结论 |
|---|---:|---:|---:|---:|---:|---|
| **Qwen4 推理性能（GPU + Host）** | B+ | 0 | 7 | 7 | 1 | `q6_mma_p` 仅 16.7% 占用率、`sample_sel` 7 次启动/4 次全词表扫描、稀疏注意力 PV 冗余 ALU + bank conflict、`read_ahead` 跨 Graph 提前中止、每轮 7 次同步 H2D 往返、`unpark_host` 多余全量拷贝、`Lookup` 首轮 8 MiB 卡顿 |
| **安全性（网络 / FFI / 解析器）** | C+ | 3 | 9 | 5 | 1 | HTTP `read_line` 无上限 OOM/Slowloris、`0.0.0.0` + `CORS *`、安全 API 暴露异步 DMA / Graph UAF、`switch()` 异常路径 DMA UAF + 永久泄漏、GGUF/Safetensors 整数溢出、`idx_blocks` 越界写 `bkeys`、`ops.rs` 缺失 `split`/`q6`/`tc_head` 校验 |
| **代码质量与正确性** | B- | 0 | 6 | 7 | 4 | `JobQueue::submit` `==` 致队列上限失效、`ASTRAL_SCHED` pick/yield 抖动、274 个 `ASTRAL_*` 环境变量失控、单文件高达 7K/5.3K 行、9 份复制粘贴稀疏注意力内核、`build.rs` 漏听 `.cu/.cuh` 改动且默认 `sm_80` |

> [!IMPORTANT]
> 本报告中所有 **Critical / High** 结论均已对照源码逐行二次核验，排除误报；文末第四节给出了按 **P0（立即修复）→ P1（高收益性能/架构改进）→ P2（中长期重构）** 排序的可执行路线图。

---

## 一、Qwen4 推理性能深度分析（RTX 4090 / `sm_89` 优先）

在 [`docs/benchmarks/qwen4_35b_a3b_rtx4090.md`](../benchmarks/qwen4_35b_a3b_rtx4090.md#L63-L125) 中，当前生产配置在单张 RTX 4090 上：
- 无草稿贪心 decode：**4.29–4.39 ms/tok**（8K）/ **4.85 ms/tok**（204K），达显存带宽下限的 **67–70%**（对比 NInfer 短上下文 3.73 ms/tok 仍有 15–18% 差距）；
- 投机解码（DFlash2 + 采样）：**~7.82 ms/round**；
- 冷 prefill（204K）：**12.6–13.0K tok/s**（对比 Seppia 17.7K tok/s 有 ~1.4× 差距）。

下面沿 Qwen4 完整推理链路定位 **GPU Kernel** 与 **Host/Serving 协同** 两端最显著的真实性能瓶颈：

```mermaid
flowchart LR
    A["HTTP / Tokenizer<br/>(FIFO缓存锁竞争, 重复env读取)"] --> B["Scheduler & Park<br/>(锁内同步flush, unpark多拷150MiB)"]
    B --> C["Host Prepare & Upload<br/>(4096次单线程pread, 7次sync H2D)"]
    C --> D["GPU Prefill / Verify / Decode<br/>(q6_mma_p 16.7%占用, sparse8 2-way冲突,<br/>read_ahead跨图早退, GDN 8x冗余写)"]
    D --> E["GPU Sampling (S4-a)<br/>(7次launch, 4-7次全词表扫描)"]
    E --> F["SSE Stream & Lookup<br/>(Lookup首轮8MiB卡顿, 3次write_all, 1ms peek)"]
```

### 1.1 GPU Kernel 性能热点（CUDA / `sm_89`）

#### [High] PERF-1：`astral_gemv_q6_mma_p`（`ASTRAL_Q4_Q6MMA_PIPE=1`）在 `T=4..8` 时被锁死在 **1 block/SM（16.7% 占用率）**
- **位置**：[`gemv.cu:5004-5089`](../../crates/kernels-src/cu/gemv.cu#L5004-L5089)、[`ops.rs:567-572, 1232-1236, 1755-1768`](../../crates/kernels/src/ops.rs#L1232-L1236)
- **问题分析**：
  最新上线的 A 类流水线 kernel（commit `9f075d4`）按阶段分配共享内存 `SB = 16 * 208 + 1056 * T`，4 级流水再加上末尾独立的 4,096 B 归约区 `red`：
  - `T = 4..7` 需要 34.3–47.0 KB，但 [`ops.rs:1234`](../../crates/kernels/src/ops.rs#L1234) 只调了 `set_max_dynamic_shared(Q6P_MAX_SMEM)` 而**未调用 `set_carveout(100)`**，默认 64 KB carveout 下双 block 均超限，被锁在 1 block/SM；
  - `T = 8`（DFlash2 满块 verify）总计 **51,200 B**，`2 × 51,200 = 102,400 B > 101,376 B`（`sm_89` 最大 99 KB 可用共享内存），**仅超出 512 字节**就导致即便 100% carveout 也只能跑 **1 block/SM（8 warps / 48 = 16.7%）**，对 129–255 行块的矩阵（如 QSA/GDN/PLE 投影）造成 2-wave 尾效应；
  - 同时，用 `cp.async.cg`（绕过 L1）把 f32 `x` 搬入 smem 占用了 **71.8% 的 smem** 与 **71% 的 `cp.async` 指令数**，而 `x` 总大小仅 `<= 64 KB`，且在 128 个 SM 间完全广播复用。
- **优化建议**：
  1. **零数值风险立即可得**：在循环结束后执行 `cp_async_wait<0>(); __syncthreads();` 并将 `red`（4,096 B）复用在 `q6p_smem` 首部（与 `astral_gemv_bf16_mma_st` 一致），并在 [`ops.rs:1234`](../../crates/kernels/src/ops.rs#L1234) 增加 `x.set_carveout(100)?`。`T=8` smem 降至 **47,104 B**，占用率立刻翻倍至 **2 blocks/SM**；
  2. **进一步提速**：不再将 `x` 通过 `cp.async.cg` 搬入 smem（改为直接 `__ldg` 命中 L1/L2 广播，或只存 f16 `x`），smem 降至 **13.3 KB**（4–6 blocks/SM），`cp.async` 发射量减少 3.5×。

#### [High] PERF-2：`ASTRAL_Q4_SAMPLE_SEL`（S4-a）无条件启动 7 个 Kernel，常规路径多做 1–2 次全词表扫描
- **位置**：[`qwen4.cu:4363-4499`](../../crates/kernels-src/cu/qwen4.cu#L4363-L4499)、[`qwen4.rs:1883-1907`](../../crates/kernels/src/qwen4.rs#L1883-L1907)
- **问题分析**：
  最新提交 `b0399f7` 虽将采样候选筛选缩减至一次同步，但仍有明显冗余开销：
  1. 注释称"five launches"，实际每次无条件发射 **7 个 kernel**（`sel_max`、`sel_count`、3×`sel_pass`、`sel_thresh`、`sel_emit`）。即便 `k == 0 || k > cap`（静态无需 narrow），仍发射 3 次 `sel_pass`；
  2. 在 99% 常见非 narrow 路径（`total <= 4096`），`th == m - span == lo`，[`astral_q4_sel_thresh:4451-4455`](../../crates/kernels-src/cu/qwen4.cu#L4451-L4455) 却再次**全量重扫 248,320 个 logits（每行 ~1 MB，8 行 ~8 MB）**去重算已经存在于 `s.pcnt[blockIdx.x]` 中的完全相同的计数；
  3. 全部 5 类 kernel 均用标量 `float s.l[i]` 加载而非 `float4` 向量化加载；`astral_q4_sel_emit`（L4472–4476）在每个 block 重复做 $O(R^2 B)$ 前缀和。
- **优化建议**：
  1. `k == 0 || k > cap` 时 Host 侧跳过 3 次 `sel_pass`；
  2. `astral_q4_sel_thresh` 在 `!narrow && !over` 时直接 `if (threadIdx.x == 0) s.pcnt2[blockIdx.x] = s.pcnt[blockIdx.x];` 立即返回，直接省掉 1 次全词表 DRAM 读；
  3. `stride % 4 == 0` 时改用 `float4` 向量化扫描；长远可在 `sel_count` 中乐观写出候选（溢出再回退 radix），将常见路径压缩至 **2 次 launch / 2 次扫描**。

#### [High] PERF-3：稀疏注意力 `astral_q4_attn_sparse8_mma_g1u` 存在 2-way Bank Conflict 与 5× 冗余 PV 反量化 ALU
- **位置**：[`qwen4.cu:1648, 1653-1656, 2636-2848`](../../crates/kernels-src/cu/qwen4.cu#L2636-L2848)（生产配置：`ATTN_MMA=1, ATTN_NS=4, ATTN_KV1=1, ATTN_VT=3`）
- **问题分析**：
  1. **PV 阶段冗余乘 scale**：[`L2814-2822`](../../crates/kernels-src/cu/qwen4.cu#L2814-L2822) 对每个 `(kq, mi)` 的 4 个片段都调用 `q4_e4m3x2_scaled`（每线程每 split 64 次 × 6 指令 ≈ **384 条 ALU 指令**只为了服务 16 条 `mma.m16n8k16`）。而 `vss[s]` 仅依赖 slot `s`、与 256 维 `d` 无关，相当于把同一标量乘法重复了 256 次；
  2. **`vt` 共享内存 2-way Bank Conflict**：`SPARSE_VST = 72` B（18 words）。当 `gq = 7, t4 = {2, 3}` 时 `(7 * 18 + t4) % 32 = {0, 1}`，与 `gq = 0, t4 = {0, 1}` 精确冲突，导致每次 PV 读 `vt` 全部触发 2-way conflict；
  3. **同步加载 + 每 split 6 次 `__syncthreads()`**：`K` 和 `V` 均同步读取，无 `cp.async` 掩盖全局 gather 延迟。
- **优化建议**：
  - 每 split 求一次 `vmax = max(vss[s])`，将 `vss[s] / vmax` 提前乘入 `pt[hh][s]`（保持 `l` 不变），累加器跨 split 乘 `vmax_prev / vmax_cur`，PV 内部改用单指令 `q4_e4m3x2_h`（省 ~320 条 ALU 指令/split/thread，且避免 V 的 f16 二次舍入）；
  - 将 `SPARSE_VST` 改为 64 B 并采用 16B XOR swizzle 彻底消除读写 bank conflict，同时缩小 `kvb` 共享内存；尝试对下个 split 的 `K` 用 `cp.async` 预取。

#### [High] PERF-4：`astral_q4_read_ahead` 与 CUDA Graph 交互存在模 64 碰撞，跨 `t` 切换时导致 L2 预取首层失效
- **位置**：[`session.rs:1399-1404, 4253-4260`](../../crates/model/src/qwen4/session.rs#L1399-L1404)、[`qwen4.cu:4728-4747`](../../crates/kernels-src/cu/qwen4.cu#L4728-L4747)
- **问题分析**：
  `warm_graphs()` 按顺序捕获 `t=1(false)`、`t=1(true)`、`t=2(true)`、`t=3(true)` 四个图，而 `Ahead::launches` 跨图持续递增，分别把字面量常量 `id = 1..40`、`41..80`、`81..120`、`121..160` 固化进了各个 CUDA Graph！
  在 [`qwen4.cu:4731, 4740`](../../crates/kernels-src/cu/qwen4.cu#L4731-L4740) 中，只有 `self == 0`（block 0 thread 0）写 `*turn = id`，其余 15 个 block 在首轮循环即检查 `((seen - id) & 63u) - 1u < 31u`。在 DFlash2 + `DRAFT_FLOOR=0.35` 下，不同 verify 长度高频切换：
  - `t=2`（末层留 `*turn = 120`）切到 `t=1`（首层 `id = 41`）：`((120 - 41) & 63) - 1 = 14 < 31` → **15/16 个 block 立刻提前 `yield` 退出**！
  - `t=3` → `t=2`（`160 → 81`）、`t=1` → `t=3`（`80 → 121`）同样命中 `< 31`！
  - 此外，`st.global.cg.u32 [turn], id` 非单调覆盖，两路流重叠时旧 launch 的 block 0 若晚执行还会把 `turn` 写回旧值。
- **优化建议**：每次 `launch_kernels` 开始时（捕获与执行一致）将 `self.launches` 重置为 0（使所有图统一使用 `id = 1..40`，`40 → 1` 的差为 `39 >= 31` 永不碰撞），并将 `turn` 更新改为单调 CAS。

#### [Medium] PERF-5：Prefill Dense Int8 MMA (`s8_lw`)、Decode Q6 GEMV、Indexer MMA 与 GDN/MoE 的额外可挖潜力
- **Prefill Dense Int8 (`gemm_q8_0_s8_lw`, [`gemv.cu:5506-5628`](../../crates/kernels-src/cu/gemv.cu#L5506-L5628))**：每 16 条 `mma.m16n8k32.s8` 配 160 条 FP32 缩放 ALU 指令，在 `sm_89` 上严重受限于 FP32 发射管线（是 prefill 落后 Seppia 1.4× 的主因之一）；且生产用 2-stage `s8_lw` 而非 `s8_lws3` 或 `b128 + s8_g4`（每 128 共享 scale 可将 FP32 epilogue 压减 4×）。
- **Indexer Scoring (`astral_q4_idx_score_mma*`, [`qwen4.cu:3288-3535`](../../crates/kernels-src/cu/qwen4.cu#L3288-L3535))**：`ksm`/`qs` 写入采用拆分的 32-bit store 引发 2-way conflict（合并为 64-bit `uint2` store 即可消除）；每 `k0` 步发 20 条标量 `LDS` 可替换为 5 条 `ldmatrix.m8n8.x4`；`mma3` 同时保活 `float2 fa[16], fb[16]` 导致高寄存器压力。
- **Decode Q6 GEMV (`q6_load8`/`q6_dot8`, [`gemv.cu:164-195`](../../crates/kernels-src/cu/gemv.cu#L164-L195))**：每次标量 32b+16b 加载加 8 条 `I2F` 转换（`sm_89` 吞吐仅 `FFMA` 的 1/4），可向量化并用 float-bias 技巧避开 `I2F`。
- **GDN 冗余写回与 MoE 串行前缀和**：[`qwen.cu:687`](../../crates/kernels-src/cu/qwen.cu#L687)（`astral_qw_gdn_recur8u5`，生产开启 `ASTRAL_GDN_R8U=5`）在 8-lane shuffle 归约后**全部 8 个 lane 重复写回同一全局地址 `ob[t * ostride]`**（30 层 GDN 全路径 8× 冗余 store，加 `if ((lane & 7u) == 0u)` 即可修复）；[`gemv.cu:1004-1022, 4406-4434`](../../crates/kernels-src/cu/gemv.cu#L1004-L1022) 中 `astral_moe_sort_slots` 和 `astral_moe_mma_items` 均由 `threadIdx.x == 0` 单线程串行扫描 256 专家，可改为 256 线程 warp-shuffle 并行 scan。
- **构建默认架构陷阱 ([`build.rs:50`](../../crates/kernels-src/build.rs#L50))**：未设 `ASTRAL_CUDA_ARCHS` 时默认编 `sm_80`，导致所有 FP8 转换指令退化为多指令软件模拟而非 Ada 原生 1-cycle `cvt.rn.f16x2.e4m3x2`。

---

### 1.2 Host / CPU-GPU 协同与 Serving 热路径瓶颈

#### [High] PERF-6：每轮 Qwen4 投机解码存在 **7 次同步 pageable H2D + `cuStreamSynchronize(0)`** 与冗余常量拷贝
- **位置**：[`gpu/src/lib.rs:423-455`](../../crates/gpu/src/lib.rs#L423-L455)、[`draft.rs:580-590, 381`](../../crates/model/src/qwen4/draft.rs#L580-L590)、[`session.rs:4051-4058`](../../crates/model/src/qwen4/session.rs#L4051-L4058)
- **问题分析**：
  为修复 legacy stream 与 non-blocking stream 乱序，[`DeviceBuffer::copy_from_slice`](../../crates/gpu/src/lib.rs#L423-L437) 和 `copy_prefix_from_slice` 每次都执行 pageable `cuMemcpyHtoD_v2` + `cuStreamSynchronize(NULL)`。在 Qwen4 每轮投机解码（~7.8 ms）关键路径上连续发生 **7 次**：
  1. `GpuDraft::propose`：`xin`（**64 KB，其中后 7 行 56 KB 是永不变的常量 `mask_row`！每次还 `Vec::with_capacity` 分配拼接**）、`pos`（4 B）、`token`（32 B）→ **3 次同步往返**；
  2. `Session::upload`：`emb`、`ple_rows`、`pos` → **3 次同步往返**；
  3. `GpuDraft::ingest_rows`：`pos`（4 B）→ **1 次同步往返**。
  在 PCIe Gen3 x16 上预计每轮白白消耗 **~100–250 µs（约 1.5–3% 轮次延迟）**。此外 `DeviceBuffer::from_slice`（L416）先 `cuMemsetD8` 清零再全量覆盖，启动加载 20 GB 权重多做一倍清零开销。
- **优化建议**：
  - 将 `self.xin[1..nb]` 在 `GpuDraft::open` 时一次性写入 `mask_row`，每轮仅上传第 0 行（8 KB）；
  - 为热路径小输入（`xin[0]`, `pos`, `token`, `emb`, `ple_rows`）预分配常驻 `PinnedBuffer`，通过 `copy_*_from_pinned_async(..., &self.stream)` 异步入队到 `self.stream`，**彻底消除每轮 7 次 `cuStreamSynchronize(0)`**；
  - `DeviceBuffer::from_slice` 改为 `uninit` 分配后直接拷贝。

#### [High] PERF-7：`Session::prepare` 单线程 4,096 次 `embed_tokens` 查表 + `pread`，以及 `PleHash::ids` 每 token 堆分配
- **位置**：[`session.rs:4110-4162`](../../crates/model/src/qwen4/session.rs#L4110-L4162)、[`ple_hash.rs:133-140`](../../crates/model/src/qwen4/ple_hash.rs#L133-L140)
- **问题分析**：
  - `PLE` 表的读取已在加载时用 `set.locate()` 缓存了 `TensorLoc` 并使用最多 8 线程并发读，但同一函数 [`Session::prepare:4114-4125`](../../crates/model/src/qwen4/session.rs#L4114-L4125) 读取 `embed_tokens.weight` 时，对每个 chunk 的 4,096 个 token 竟在**单线程循环内做 4,096 次 `BTreeMap` 字符串查找 + 4,096 次 `pread` 系统调用**；在 1–8 token decode/verify 关键路径上，每次也要同步执行 `1 + 16 = 17` 次/token 的 `pread`（8 token = 136 次系统调用）与 4–5 次 `Vec` 堆分配；
  - [`PleHash::ids:135`](../../crates/model/src/qwen4/ple_hash.rs#L135) 在 token 循环内部执行 `let mut slot = vec![window[pos]; self.ngram];`，每个 4,096-token prefill chunk 触发 4,096 次堆分配；
  - [`session.rs:4204-4217`](../../crates/model/src/qwen4/session.rs#L4204-L4217) 中 `ASTRAL_Q4_PF_PIN=1` 将下一块的 `emb`/`ple` 异步拷入排在主 `self.stream` 上所有 40 层算完之后、同步之前，实际未与计算重叠。
- **优化建议**：缓存 `embed_tokens` 的 `TensorLoc`（甚至因 `embed_tokens` 仅 1.01 GiB，可在主机内存常驻只读 `Vec<u16>`，彻底消除 decode/verify 阶段的 embedding `pread` 与 `embed_row` 延迟）；将 `PleHash::ids` 的 `slot` 提到循环外或用栈数组 `[i64; 8]`；`PF_PIN` 使用独立 copy stream + Layer 1 完成后的 event 重叠 H2D 与 Layers 2..40。

#### [High] PERF-8：`Session::unpark_host_copies` 每次恢复额外执行 ~150 MiB GPU 分配、全量 D2D 拷贝与同步
- **位置**：[`session.rs:3231-3237`](../../crates/model/src/qwen4/session.rs#L3231-L3237)
- **问题分析**：
  为构造一个临时 `Checkpoint` 缓冲区，`unpark_host_copies` 调用了 `self.checkpoint(&mut tmp)?`——这不仅新分配 ~130–150 MiB 显存，还会把当前 GPU 上即将丢弃的全部 GDN/PLE/Draft 状态做一遍完整 D2D 拷贝并 `stream.synchronize()`，随即被 `ck_from_host` 全量覆盖！更糟的是，若 session 当前处于 `poisoned` 状态，`self.checkpoint` 会因 `self.usable()?` 直接报错，导致无法通过 `unpark_host` 恢复（而 `unpark` 本身不要求 `usable`）。
- **优化建议**：提取 `Session::alloc_checkpoint(&self) -> Result<Checkpoint>` 仅分配空缓冲（或复用 `Session` 内部常驻 staging checkpoint），跳过无意义的 D2D 拷贝、同步与 `usable()` 检查。

#### [High] PERF-9：`Lookup::new` 首轮同步建表卡顿 + `qwen4engine` 锚点多余 1 MiB Logits 拷贝与 `RequestLog` 锁内刷盘
- **位置**：
  - [`qwen4engine.rs:1042-1104, 1428, 1514`](../../crates/api/src/qwen4engine.rs#L1042-L1104)
  - [`qwen4engine.rs:1368`](../../crates/api/src/qwen4engine.rs#L1368) & [`qwen4engine.rs:1453`](../../crates/api/src/qwen4engine.rs#L1453)
  - [`engine.rs:229-241, 257, 291, 296-304`](../../crates/api/src/engine.rs#L290-L305) & [`request_log.rs:39-56`](../../crates/model/src/request_log.rs#L39-L56)
- **问题分析**：
  1. **Prompt Lookup 首轮卡顿**：生产开启 `ASTRAL_Q4_LOOKUP=8`，每次请求都新建 `Lookup`（200K 上下文分配并清零 **8 MiB** 哈希表），并在第 1 轮投机时于 GPU 引擎主线程上同步对全部 200,000 个 token 计算 8-gram 哈希并随机写入（跨 L3 cache thrashing），导致即使 199K 前缀命中（TTFT 80 ms），首轮仍出现显著延迟尖峰；
  2. **Prefix-Pool 锚点白算/白拷 logits**：[`qwen4engine.rs:1368`](../../crates/api/src/qwen4engine.rs#L1368) 对中间锚点调用 `prefill_until_marked`，不仅多跑一次 LM head，还同步 D2H 拷贝 ~1 MiB 全词表 logits 后直接丢弃；
  3. **投机采样热路径克隆候选列表**：[`qwen4engine.rs:1453`](../../crates/api/src/qwen4engine.rs#L1453) 对拥有所有权的 `found` 借用后执行 `c.clone()`，每轮最多克隆 8 × 4096 对（256 KB）；
  4. **调度器锁内同步磁盘 `flush()`**：`JobQueue::submit` / `Pending::take` 在持有 `pending` 全局互斥锁期间调用 `RequestTrace::record`，而后者持有 `RequestLog` 锁执行 JSON 序列化与 `out.flush()`，磁盘抖动会直接阻塞 GPU worker 与所有 HTTP 线程。
- **优化建议**：
  - 将 `Lookup` 表随会话前缀增量维护（或仅索引最近窗口如 32K + 异步建表）；
  - 为 `Session` 提供 `prefill_no_logits` 供锚点 prefill 使用；
  - 对 `found` 使用 `into_iter()` / `mem::take` 消除 `c.clone()`；
  - 将 `RequestTrace::record` 移出 `pending` 锁作用域，并改为有界后台日志写线程批量刷盘。

#### [Medium] PERF-10：API/Serving 层其余 CPU 开销（Tokenizer 缓存、SSE、每请求冗余）
- **Tokenizer 缓存（[`qwen4chat.rs:319-409`](../../crates/api/src/qwen4chat.rs#L319-L409)）**：`seg_cache` 使用 FIFO（命中不刷新热系统提示词，8 次大工具输出后即被淘汰）、无总字节上限（最多 8×64 MiB）、在持有全局 `Mutex` 期间对多 MB 字符串逐字节跑 LCP 与 `Vec` 克隆；且 `enc_cuts` 无视 `self.par=false` 仍 `thread::scope` 派生 16 个 OS 线程。建议改为带总字节上限的 LRU、`Arc` 共享、锁外比对与固定线程池。
- **SSE 帧写放大与 1 ms 阻塞 `peek()`（[`http.rs:86-90, 162-167`](../../crates/api/src/http.rs#L86-L167)、[`lib.rs:557-576`](../../crates/api/src/lib.rs#L557-L576)）**：`TCP_NODELAY` 下 `sse_send` 每 token 触发 3 次 `write_all` 系统调用且每 token 构造 `serde_json::Value` 树；`client_disconnected` 每 250 ms 做一次 1 ms 超时的阻塞 `peek()`，即使在正常流式吐字期间也引入每秒 4 次 1 ms 抖动；`/v1/responses` 每 15 s keepalive 深克隆整个 `base`（含完整 `instructions` 与 `tools_given`）。建议单缓冲一次性 `write_all`、流式写成功时重置断连检查计时器（或使用非阻塞 `peek`）。
- **每请求冗余工作**：[`lib.rs:519`](../../crates/api/src/lib.rs#L519) 与 [`responses.rs:793`](../../crates/api/src/responses.rs#L793) 克隆整份 `prompt: Vec<u32>`（高达 ~1 MiB）仅为了后面取 `.len()`；`budget_end()` 每请求重新 tokenize 常量串；每次请求重复读 `/proc/self/io`（即使 `trace.is_none()`）及多次 `std::env::var`；每次结束后无论是否开启 `ASTRAL_SCHED` 都整段重算 `prefix_marks(&held)`。

---

## 二、全面安全审计

### 2.1 HTTP 服务器与 API 安全

#### [Critical] SEC-1：HTTP 解析器无行长/头数上限、无 Socket 超时与提前预分配 64 MiB（OOM & Slowloris DoS）
- **位置**：[`http.rs:10, 22-64`](../../crates/api/src/http.rs#L22-L64)、[`lib.rs:182-204`](../../crates/api/src/lib.rs#L182-L204)
- **风险证明**：
  1. `read_line(&mut line)` 和 header 循环中的 `read_line(&mut h)` **没有任何字节数或头数量限制**，单个恶意连接持续发送不含 `\n` 的字节即可耗尽主机全部内存（OOM 崩溃）；
  2. `let mut body = vec![0u8; len]`（L61）在读取任何 body 字节前按 `Content-Length` 立即分配最高 64 MiB；96 个连接（默认 `queue + 32`）各发 50 字节头即可瞬间占用 **6 GiB RAM**；
  3. 全链路未设置 `read_timeout` / `write_timeout`，96 个空连接永久占满连接槽导致 `/health`、`/ready` 及所有合法请求持续 503；且 `listen()` 主线程在 L193 同步写 503 错误响应，慢客户端可卡死整个 accept 循环。
- **修复**：用 `Read::take` 限制请求行（如 8 KiB）、单条 header（8 KiB）、header 总数（64 条）和总头大小（64 KiB）；`body` 按 `len.min(64 KiB)` 初始容量增量读取；对连接设置读写超时，accept 满载时对 503 写设极短超时或直接关连。

#### [High] SEC-2：无鉴权服务默认监听 `0.0.0.0` + 通配 `CORS: *` + 不校 `Content-Type`（浏览器本地劫持 / 内网未授权访问）
- **位置**：[`cli/src/main.rs:2790, 2861`](../../crates/cli/src/main.rs#L2861)、[`http.rs:131, 152`](../../crates/api/src/http.rs#L131)
- **风险证明**：尽管 [`SECURITY.md`](../../SECURITY.md#L9-L11) 声明服务无认证、不应暴露公网，但 `serve` 与 `serve-qwen4` 默认 `--host 0.0.0.0`；且所有响应硬编码 `Access-Control-Allow-Origin: *`，同时不校验 `Content-Type: application/json`。开发者本机浏览器访问的任意恶意网页可直接发起免预检（`text/plain`）跨域 `POST http://127.0.0.1:8000/v1/chat/completions`（甚至携带 `ignore_eos: true` 占满 200K 生成并读取响应或驱逐会话缓存）。
- **修复**：默认 `--host` 改为 `127.0.0.1`；将 CORS 改为显式 opt-in（`--cors-origin`）；对 JSON `POST` 路由强制要求 `Content-Type: application/json`；建议提供可选 `--api-key` 鉴权及限制 `ignore_eos`。

#### [High] SEC-3：HTTP/1.1 帧解析与请求走私（Request Smuggling）缺陷
- **位置**：[`http.rs:28-63`](../../crates/api/src/http.rs#L28-L63)
- **风险证明**：
  - 重复的 `Content-Length` 静默覆盖（CL.CL 走私）；
  - `k.trim()` 允许 header 名与 `:` 间含空白（违反 RFC 9112 §5.1）；
  - `Transfer-Encoding` 仅拒绝包含 `"chunked"` 的值，忽略其余编码及 `TE+CL` 组合；
  - 读到 header 末尾前遇 EOF（L39–40）直接 `break` 并继续处理截断请求。
- **修复**：严格按 RFC 9112 拒绝重复不同的 `Content-Length`、拒绝任何 `Transfer-Encoding`、禁止 header 名含空白、要求空行终止 header 并在畸形请求时返回 HTTP 400/413/501（目前 [`lib.rs:212`](../../crates/api/src/lib.rs#L212) 直接断开无响应）。

#### [High] SEC-4：Inkling 聊天模板存在控制 Token 注入（Prompt Injection）
- **位置**：[`chat.rs:148-177`](../../crates/api/src/chat.rs#L148-L177)、[`lib.rs:358-375`](../../crates/api/src/lib.rs#L358-L375)
- **风险证明**：Qwen4 在 [`qwen4chat.rs:228-235`](../../crates/api/src/qwen4chat.rs#L228-L235) 正确剥离了 `added_tokens` 防止数据段被编码为控制 token，但 Inkling 路径把模板标签与用户输入拼成一个字符串后调用 `app.tok.encode(text, false)`——在 HF `tokenizers` 中 `add_special_tokens=false` 仍会匹配文本里的 `added_tokens`，用户或工具输出中嵌入 `<|end_message|><|message_system|>...` 即可伪造系统角色与工具调用。
- **修复**：在 Inkling `chat.rs` 中复用 Qwen4 的双 tokenizer 分段编码机制。

#### [Medium] SEC-5：算法复杂度 DoS、优先级头欺骗、日志洪水与敏感数据落盘
- **复杂度 DoS**：`stop` 字符串数量与长度无上限，每 token 执行 $O(\sum |s|^2)$ 扫描（[`lib.rs:397-407`](../../crates/api/src/lib.rs#L397-L407)）；[`responses.rs:543-556`](../../crates/api/src/responses.rs#L543-L556) 与 [`qwen4chat.rs:686-731`](../../crates/api/src/qwen4chat.rs#L686-L731) 使用 `Vec` 线性查找构成 $O(N^2)$。
- **优先级头欺骗 & 日志洪水**：任意客户端可发 `x-astral-priority: interactive` 抢占后台队列；[`responses.rs:242-244`](../../crates/api/src/responses.rs#L242-L244) 对每个未知 JSON 键无限制 `eprintln!`；内部 `Event::Error` 原文透传给客户端。
- **请求日志权限与隐私**：[`request_log.rs:17`](../../crates/model/src/request_log.rs#L17) 以默认 umask（通常 `0644` 全局可读）且跟随符号链接打开日志文件，无大小上限/轮转；[`qwen4engine.rs:911`](../../crates/api/src/qwen4engine.rs#L911) 默认记录完整生成 token IDs（可还原明文回复）。建议 `0600` + `O_NOFOLLOW` + 轮转上限，默认关闭输出 token 记录。

---

### 2.2 Unsafe Rust、CUDA FFI 与 GPU 内存安全

#### [Critical] MEM-1：`astral-gpu` 安全 API 暴露异步 DMA 主机 UAF/竞态 UB 与 CUDA Graph UAF
- **位置**：[`gpu/src/lib.rs:708-787, 669-703`](../../crates/gpu/src/lib.rs#L708-L787)、[`gpu/src/graph.rs:22-93`](../../crates/gpu/src/graph.rs#L22-L93)
- **风险证明**：
  1. `copy_*_pinned_async` / `copy_range_{to,from}_host_async` 均为**安全 `pub fn`**，但安全调用方在返回后可立即 `drop(pinned_buf)`（触发 `cuMemFreeHost`/`munmap`）或调用 `as_mut_slice()`（与 GPU DMA 并发读写同一主机内存），在纯安全 Rust 中构成 **Host DMA UAF 与数据竞争 UB**；
  2. `GraphExec::launch` 为安全 `pub fn` 却未持有被捕获的 `DeviceBuffer`/`PinnedBuffer`，释放缓冲后重放图即触发 GPU/Host UAF；且 `Stream::capture`（[`graph.rs:26-30`](../../crates/gpu/src/graph.rs#L26-L30)）在闭包 panic 时不会调用 `cuStreamEndCapture`，导致流永久卡在捕获态。
- **修复**：将异步 DMA 与 `GraphExec::launch` 标记为 `unsafe fn`（或通过持有所有权的 Transfer/Graph Guard 保证同步）；在 `Stream::capture` 中用 RAII Drop Guard 保证 panic 时必调 `cuStreamEndCapture` + `cuGraphDestroy`。

#### [Critical] MEM-2：`qwen4engine::switch` 异常路径导致在途 DMA UAF 与数百 MiB 锁页内存永久泄漏
- **位置**：[`qwen4engine.rs:569-636`](../../crates/api/src/qwen4engine.rs#L569-L636)、[`session.rs:1669-1703`](../../crates/model/src/qwen4/session.rs#L1669-L1703)
- **风险证明**：
  [`switch()`](../../crates/api/src/qwen4engine.rs#L569) 在 L569 就先将 `target` 从 `park.lanes` 移除，随后执行多个可能以 `?` 提前返回的调用（L576 `device_free()?`、L577 `make_room()?`、L578 `free_device()?`、L585/592/607 `pc.take_chain()?`）。一旦其中任一调用失败退出：
  - 若 `target` 为 `Tier::Dev { p, copy: Some(c) }`：`p` 的显存立即被 `cuMemFree` 释放，而 `ht.copy` 流上的异步 GPU→Host DMA 可能仍在读 `p`、写 `c.h` → **GPU DMA UAF / 内存破坏**，且 `c.h` 的 `HostStore` extent 永久泄漏；
  - 若 `target` 为 `Tier::Host(h)`：`HostParked` 无 `Drop` 回收逻辑，数百 MiB 锁页 extent 永久从 `HostStore` 泄漏；
  - 正常路径上，提前移除 `target` 但尚未释放其显存，还会让 `make_room` 误判可用空间，迫使其它活跃会话提前降级到 Host。
- **修复**：不要在 `make_room`/`park` 之前移除 `target`（或在 `target` 外包 RAII 守卫确保异常时放回 `park.lanes` 或经 `park.release()` 安全回收）。

#### [High] MEM-3：`astral_q4_idx_blocks{,16}` 缺少 `capacity` 钳位导致 `bkeys` 越界写
- **位置**：[`qwen4.cu:416-449`](../../crates/kernels-src/cu/qwen4.cu#L416-L449)、[`qwen4.rs:1346-1385`](../../crates/kernels/src/qwen4.rs#L1346-L1385)
- **风险证明**：[`qwen4.rs:5-6`](../../crates/kernels/src/qwen4.rs#L5-L6) 承诺设备端位置均由 kernel 钳位，`astral_q4_idx_store` 与所有下游 kernel 均对 `capacity` 钳位，唯独 `astral_q4_idx_blocks` / `astral_q4_idx_blocks16` 未传入 `nbmax = capacity / c`，一旦设备端 `pos_p[0] + ntok > capacity` 即发生 `bkeys` 全局显存越界写。
- **修复**：传入 `nbmax = capacity / c` 并增加 `if (b >= nbmax || ...) return;`。

#### [High] MEM-4：`ops.rs` 缺失 `split` / `q6` / `tc_head` 布局校验，及 `qwen4.rs` 安全 `read_ahead` 接受裸 `u64` 指针
- **位置**：[`ops.rs:449-532, 1650, 2002, 2402, 2591, 2797-2827, 3116-3244`](../../crates/kernels/src/ops.rs#L497-L532)、[`qwen4.rs:281-284, 696-706`](../../crates/kernels/src/qwen4.rs#L696-L706)
- **风险证明**：
  1. `GemvMatrix::upload_head_split`（生产 `ASTRAL_Q4_HEAD=hybrid`）将 `ty` 设为 `Q8_0` 并用 **1 字节占位缓冲** `qs`/`aux`，但 `launch_tf32`、`launch_q8_s8_l`、`launch_mma`、`launch_q8_mma4`、`launch_q_multi*`、`launch_q` 均未拒绝 `m.split.is_some()`，调用即越界读数 MB；
  2. `upload_q6`（生产 `ASTRAL_Q4_DENSE_Q6=1`）显存小 25%，而 `launch_q8_mma4` / `q8_mma4_exact` / `multi_t_ok` 漏检 `!m.q6`；
  3. `upload_head_tc`（`tc_head: true`）未被常规 NVFP4 启动器拒绝；
  4. `Qwen4Ops::read_ahead` 是安全函数却直接解引用调用方传入的裸 `u64` 设备地址数组。
- **修复**：在共享矩阵校验中统一拒绝不匹配标志（最佳方案是将 `Q6`、`HeadSplit`、`Nvfp4HeadTc` 拆为独立 `GemvType` 枚举变体由编译器穷举检查）；将 `read_ahead` 标为 `unsafe fn` 或仅接受 `&DeviceBuffer` 构造 `AheadSpans`。

#### [High] MEM-5：`VirtualRange::map_up_to`、`Context::bump` 别名/环泄漏与 `PinnedBuffer::drop`
- **位置**：[`gpu/src/vmm.rs:22-24, 80-107`](../../crates/gpu/src/vmm.rs#L80-L107)、[`gpu/src/lib.rs:198, 213-268, 680-703`](../../crates/gpu/src/lib.rs#L680-L703)
- **风险证明**：
  - `VirtualRange::map_up_to` 在 `cuMemSetAccess` 之前就更新 `self.mapped`，失败时留下无权限却被标为“已映射”的区域；`round_up` 乘法未检查溢出；
  - `Context::bump` 为全局上下文级可变状态，跨线程 `DeviceBuffer::zeroed` 会静默切入他人 `BumpScope` 并被 `set_carved` 别名覆盖；且 `Context -> Mutex<Option<Arc<Bump>>> -> VirtualRange -> Arc<Context>` 形成引用环，锁毒化时 `BumpScope::drop` 静默跳过清理导致永久泄漏；
  - `PinnedBuffer::drop` 忽略 `cuMemHostUnregister` 错误并无条件 `munmap`（且未加 `#[cfg(target_os = "linux")]` 破坏 Windows 链接）；
  - [`session.rs:4208-4217`](../../crates/model/src/qwen4/session.rs#L4208-L4217) 若 `pf_pin` 第 2 次 `copy_prefix_from_pinned_async` 报错 `?` 早退，会跳过 L4217 同步，导致第 1 次 DMA 在途时 `PinnedBuffer` 被释放。

---

### 2.3 模型文件解析器安全（`crates/loader`）

#### [High] SEC-6：GGUF 解析器 `t.offset + t.n_bytes` 整数溢出 & 元数据内存放大 OOM
- **位置**：[`loader/src/lib.rs:188-227, 276, 304-315, 377`](../../crates/loader/src/lib.rs#L304-L315)
- **风险证明**：
  - `t.offset + t.n_bytes` 未做溢出检查，构造对齐的 `offset = u64::MAX - 31, n_bytes = 128` 在 release 下回绕绕过重叠与 EOF 校验，并在 `read_tensor_range` 回绕读取文件头；
  - `Reader::string` / `Gguf::open` 在验证文件剩余长度前即按 header 声明长度预分配最高 64 MiB/100 MiB；且 `MAX_KV`（65536）× 3 层嵌套 `Value::Array`（每个 1B 元素在内存中占 32B `Value`）可使数 MB 恶意 GGUF 放大至数十 GB OOM。
- **修复**：全面采用 `checked_add`/`checked_mul`，分配前校验不超过剩余文件长度，并增加元数据全局内存/节点配额。

#### [High] SEC-7：Safetensors 解析器整数溢出、未知 dtype 绕过与 `inkling_checkpoint` 路径穿越
- **位置**：[`loader/src/safetensors.rs:68-84, 108`](../../crates/loader/src/safetensors.rs#L68-L84)、[`loader/src/inkling_checkpoint.rs:65-75, 530`](../../crates/loader/src/inkling_checkpoint.rs#L65-L75)、[`loader/src/safetensors_set.rs:46, 51-57`](../../crates/loader/src/safetensors_set.rs#L46-L57)
- **风险证明**：
  - `base + b > size` 与 `shape.iter().product()` 均未检查溢出，且未知 `dtype` 令 `esize = 0` 跳过全部字节数校验；
  - `inkling_checkpoint::Source::open` 直接 `dir.join(f)` 拼接 `weight_map` 文件名，未拦截绝对路径或 `../` 路径穿越；`SafetensorsSet` 与 `inkling_checkpoint` 均无 JSON 文件大小上限且未防符号链接逃逸目录。
- **修复**：Safetensors 全面用 checked 算术并拒绝未知 dtype / 校验 `data_offsets.len() == 2`；`inkling_checkpoint` 复用 `SafetensorsSet` 校验逻辑并校验 `canonicalize()` 落于目录内；限制 JSON 读取大小。

---

## 三、代码质量、正确性与可维护性审计

### 3.1 逻辑与并发正确性缺陷

#### [High] QUAL-1：`JobQueue::submit` 用 `==` 而非 `>=`，`requeue` 后队列容量上限永久失效
- **位置**：[`engine.rs:290-295, 343-350`](../../crates/api/src/engine.rs#L290-L295)
- **证据**：当队列已满（`len == capacity`）且运行中的请求通过 `rx.requeue(job)` 放回队头后，`p.jobs.len()` 变为 `capacity + 1`。此后 `submit()` 判断 `if p.jobs.len() == self.capacity` 恒为 `false`，导致队列上限被彻底突破、无限入队（同时 `/ready` 一直返回 `false`）。
- **修复**：将 L290 与 L292 的 `==` 改为 `>=`。

#### [High] QUAL-2：调度器 `ASTRAL_SCHED=1` 的 `pick` / `yields_to` 策略冲突致无谓抢占抖动
- **位置**：[`engine.rs:137-155`](../../crates/api/src/engine.rs#L137-L155)、[`qwen4engine.rs:1346-1380`](../../crates/api/src/qwen4engine.rs#L1346-L1380)
- **证据**：`pick()` 使用老化后得分 `cost - AGING * waited`，而 `yields_to()` 忽略老化直接比较原始 `x.cost * 4 < left`。一个等待 25s 的 100K 交互请求赢了 `pick()`，刚做完 `switch()`/`park()`/`unpark()` 就在第 0 块被 20K 新请求抢占，放回队列后又立刻赢 `pick()`，连续空转耗尽 `MAX_YIELDS = 2`。此外 `run_tokens` 用初始 `start + n * tmax` 估算 `left`，遇到 prefix-pool 锚点切块后会低估剩余 token。
- **修复**：统一 `yields_to` 与 `pick` 的老化评分并在 `switch()` 之前检查抢占；用 `job.prompt.len() - s.committed()` 精确计算 `left`。

#### [High] QUAL-3：多处锁毒化 `.unwrap()` 可在 `Drop` 时引发双 Panic 进程中止
- **位置**：[`engine.rs:286, 313, 320, 327, 333, 345, 355, 366, 374, 390, 447`](../../crates/api/src/engine.rs#L372-L393)、[`request_log.rs:40`](../../crates/model/src/request_log.rs#L40)
- **证据**：`Drop for JobReceiver` 与 `Drop for Engine` 中直接 `lock().unwrap()`，一旦持锁期间 panic，栈展开调用 `Drop` 会直接触发 double-panic abort。
- **修复**：`Drop` 及所有队列锁获取改用 `unwrap_or_else(|e| e.into_inner())` 或安全降级。

#### [High] QUAL-4：Qwen4 工具调用解析与原始回退（`11f28ca`）存在名称绕过、嵌套丢 tag 与 CRLF 不一致
- **位置**：[`qwen4chat.rs:536-554, 747-771, 823-891`](../../crates/api/src/qwen4chat.rs#L536-L554)
- **证据**：
  1. `tool_call()` 命中 `raw_call_text(args)` 时完全忽略 `tc.function.name`，客户端若传 `{"name":"read","arguments":"<function=exec>..."}` 会把 `<function=exec>` 注入提示词；
  2. `Qwen4Parser::push` 在 `Part::ToolCall` 状态下收到第二个 `<tool_call>` 时走默认分支并被 `TokenDecoder` 静默丢弃，导致两条调用拼成一条损坏的原始调用；
  3. `parse_call` 在 `<function=...>` 处接受 `\r\n`，但在 `<parameter=K>` 后只认 `\n`（L872）且 `CLOSE = "\n</parameter>"` 会把 `\r` 留在值尾部；函数名未像 `raw_call_name` 一样拒绝 `\n`/`\r`/`<`。
- **修复**：回退路径要求 `raw_call_name(raw) == Some(name)`；处理 `Part::ToolCall` 内嵌套 `<tool_call>`；统一 `\r\n` 处理与函数名字符集校验。

#### [High] QUAL-5：命中 `stop` 字符串时清空前缀缓存且 `cached_tokens` 归零
- **位置**：[`lib.rs:553, 626-630, 667`](../../crates/api/src/lib.rs#L620-L635)、[`qwen4engine.rs:1226-1230`](../../crates/api/src/qwen4engine.rs#L1226-L1230)
- **证据**：客户端 stop 字符串命中后 HTTP 线程直接 `break`，未收到 `Event::Done` 导致 `cached_tokens` 恒报 `0`；且丢弃 `rx` 触发 worker 报 `"cancelled"`，使 `qwen4engine` 调用 `pc.forget()` 彻底销毁整段对话 KV 缓存，同时 GPU 在响应序列化期间仍在白算。
- **修复**：在预填完成时发送 `Event::Started { cached }`；命中 stop 立即 `cancel.store(true)`；区分正常 stop 截断与异常取消，保留已提交前缀。

#### [High] QUAL-6：量化边界数值 Bug、状态机与内存池边界缺陷
- **Q8_0 亚正规数与 NaN/Inf（[`quant/src/lib.rs:1397-1406, 1441-1457`](../../crates/quant/src/lib.rs#L1397-L1457)、[`session.rs:182-211`](../../crates/model/src/qwen4/session.rs#L182-L211)）**：
  - `quantize_q8_0_into` 对合法极小有限权重（`0 < amax <= 3.73e-37`）因 `1.0 / d` 溢出为 `inf` 而误报失败；
  - `quantize_q8_0_rows` 吞掉 `NaN`、在 f16 scale 下溢时除 `0.0`，且在 scale 为 `+inf` 时生成 `0 * +inf = NaN` 块；
  - `session.rs` 中 `bf16_rows_q8_0_b128` 漏检 `dh == 0x7c00 || !id.is_finite()` 且未 clamp；
  - `quantize_nvfp4` 将 `±inf` 编码为 `0.0`，`quantize_modelopt_nvfp4` 在 `v/d` 溢出时选 `4.0` 而非 `6.0`。
- **`SlabPool` ABA 与 `BudgetArbiter` Floor 违约（[`mem/src/slab.rs:8-11, 70-136`](../../crates/mem/src/slab.rs#L70-L136)、[`mem/src/arbiter.rs:62-94`](../../crates/mem/src/arbiter.rs#L62-L94)）**：`BlockId` 无代际计数，`trim()` + `grow()` 后旧 ID 会静默释放新活跃块；`BudgetArbiter` 仅按精确块大小复用无合并/分裂，会导致已承诺的 `floor` 配额分配失败。
- **其余中等级正确性问题**：
  - [`responses.rs:907-948`](../../crates/api/src/responses.rs#L907-L948)：`fail()` 未关闭流式中已打开的 `reasoning`/`message` item；`"reasoning"` 未校对象类型；`sampling()` 报错硬编码 `param: "temperature"`；忽略请求级 `thinking_token_budget`；[`lib.rs:459`](../../crates/api/src/lib.rs#L459) 与 [`responses.rs:747`](../../crates/api/src/responses.rs#L747) 在 `next_id.fetch_add` 前读 `next_id` 导致同秒并发请求默认 seed 碰撞；
  - [`hostpark.rs:138-157, 259-318`](../../crates/model/src/qwen4/hostpark.rs#L138-L157)：`Arena::free` 未检查重叠/重复释放，`HostStore` 无 `Drop` 等待后台 `growing` 线程，且 `alloc` 在 `chunks + reserved == max` 时未尝试回收已完成的 `growing` 线程；
  - [`qwen4.rs`](../../crates/kernels/src/qwen4.rs#L1346-L1955)：多个 launcher 缺少 `0` 维度校验（`idx_prep` `idim=0` host 除零、`idx_select` `c=0` GPU 除零 / `ih=0` 越界读）以及 `u32` 乘法先溢出再扩 `usize`（影响 1M 上下文扩展）；
  - [`session.rs:4571-4666`](../../crates/model/src/qwen4/session.rs#L4571-L4666)：`pub fn cand_rows` / `logits_row` / `greedy_rows` 未校验 `rows <= self.s.lmax`；
  - [`inkling_checkpoint.rs:388-396`](../../crates/loader/src/inkling_checkpoint.rs#L388-L396)：奇数 `n` 且 `split == true` 时 `src_row` 越界 panic；`Gguf::coverage` 在 0-tensor 文件上可能下溢。

---

### 3.2 架构与可维护性债务

| 类别 | 量化指标 / 源码证据 | 影响与建议 |
|---|---|---|
| **环境变量爆炸与文档严重滞后** | 全仓库共 **274 个** `ASTRAL_*` 环境变量（其中 `ASTRAL_Q4_*` 占 **139 个**），[`qwen4_rtx4090_serve.sh`](../../examples/qwen4_rtx4090_serve.sh#L28-L54) 需导出 75+ 变量才能启动生产模式；而 [`environment_variables.md`](../configuration/environment_variables.md) 仅 28 行。各处 `std::env::var` 散落（有启动读、有每请求读、有 `OnceLock`、有静默忽略非法值、有报错）。 | 引入显式 `Qwen4Profile::Rtx4090Prod` 预设 + 集中式 `Qwen4RuntimeConfig` 结构体，启动时一次性校验所有开关与互斥组合，淘汰已证伪的实验开关。 |
| **巨型单文件与海量复制粘贴 Kernel** | [`gemv.cu`](../../crates/kernels-src/cu/gemv.cu)（7,041 行）、[`session.rs`](../../crates/model/src/qwen4/session.rs)（5,346 行）、[`qwen4.cu`](../../crates/kernels-src/cu/qwen4.cu)（4,975 行）、[`ops.rs`](../../crates/kernels/src/ops.rs)（3,674 行）、[`cli/main.rs`](../../crates/cli/src/main.rs)（3,216 行）。`qwen4.cu` 含 9 份近乎相同的稀疏注意力拷贝（~1,600 行）和 5 份 `idx_score_mma`；`gemv.cu` 含 9+ 份 `s8`、14+ 份 `bf16`、16+ 份 `hc_mix`。 | 将 `session.rs` 按职责拆分为 `weights_load.rs`、`prefix_cache.rs`、`parking.rs`、`forward.rs`、`sampling.rs`；CUDA 内核用 C++17 `template` + `if constexpr` 合并同类变体，清理落选实验内核。 |
| **构建脚本隐患 & 诊断内核进生产** | [`build.rs:43`](../../crates/kernels-src/build.rs#L43) 仅 `rerun-if-changed=cu`（Linux 下修改 `.cu/.cuh` 不更新目录 mtime，**`cargo build` 静默跳过 CUDA 重编**！）；[`qwen4.cu:2852, 3061`](../../crates/kernels-src/cu/qwen4.cu#L2852) 两个标明"DIAGNOSTIC ONLY, wrong results"的 kernel 与死代码 `astral_gemm_nvfp4_mma6` 被编入生产 fatbin 并在启动时加载。 | `build.rs` 逐文件输出 `cargo:rerun-if-changed=<file>`；默认 `ASTRAL_CUDA_ARCHS=89`；用 `#ifdef ASTRAL_DEV_KERNELS` 隔离诊断/基准 kernel，删除死 kernel。 |
| **空壳/孤立 Crate & Clippy 债务** | `astral-sched`（7 行空壳）、`astral-runtime`（421 行完全未被引用）、`astral-mem`（仅 `selftest` 使用）；CLI 解析（[`cli/main.rs:2870`](../../crates/cli/src/main.rs#L2870)）先取 `a[i+1]` 再匹配选项且不支持 IPv6 `::1`；`clippy --all-targets` 存在 50+ 警告；`AstralError::source()` 未实现；`gpu/src/lib.rs:281` 直接判断 `major >= 9` 违反 `arch.rs` 规范。 | 归档或清理占位 crate；补齐 CLI 校验与 IPv6 绑定；纳入 CI `cargo clippy -- -D warnings` 门禁。 |

---

## 四、分阶段整改与性能优化路线图

### P0：立即修复（安全、内存破坏与静默错误）
1. **HTTP 防护与帧合规**（[`http.rs`](../../crates/api/src/http.rs)、[`cli/src/main.rs`](../../crates/cli/src/main.rs)）：增加行长/头数限制、流式读 body、Socket 读写超时、RFC 9112 CL/TE 校验；默认 `--host 127.0.0.1`、关闭通配 CORS、强制校验 `Content-Type: application/json`。
2. **修复 GPU / Host 内存安全漏洞**：
   - [`qwen4engine.rs:569`](../../crates/api/src/qwen4engine.rs#L569)：修复 `switch()` 提前 `remove(target)` 引发的 DMA UAF 与 `HostParked` 泄漏；
   - [`qwen4.cu:416-449`](../../crates/kernels-src/cu/qwen4.cu#L416-L449)：给 `astral_q4_idx_blocks{,16}` 增加 `b < nbmax` 边界钳位；
   - [`ops.rs`](../../crates/kernels/src/ops.rs)：补齐 `m.split` / `m.q6` / `m.tc_head` 校验；将 [`gpu/src/lib.rs`](../../crates/gpu/src/lib.rs) 异步 DMA、`GraphExec::launch`、`read_ahead` 收紧 `unsafe` 边界并修复 `Stream::capture` panic 清理与 `VirtualRange::map_up_to` 回滚；
   - [`build.rs`](../../crates/kernels-src/build.rs)：补齐逐文件 `rerun-if-changed`。
3. **修复高危逻辑与解析器 Bug**：
   - [`engine.rs:290, 292`](../../crates/api/src/engine.rs#L290-L292)：`==` 改为 `>=`，消除 `Drop` 锁 `unwrap()`；
   - [`loader/src/lib.rs`](../../crates/loader/src/lib.rs) / [`safetensors.rs`](../../crates/loader/src/safetensors.rs) / [`inkling_checkpoint.rs`](../../crates/loader/src/inkling_checkpoint.rs)：修复整数溢出、未知 dtype 绕过与路径穿越；
   - [`qwen4chat.rs`](../../crates/api/src/qwen4chat.rs)：修复工具回退函数名校验与嵌套 `<tool_call>`；[`chat.rs`](../../crates/api/src/chat.rs)：修复 Inkling 控制 token 注入；
   - [`quant/src/lib.rs`](../../crates/quant/src/lib.rs)：修复 Q8_0 极小亚正规数与 NaN/Inf 处理。

### P1：高性价比 Qwen4 RTX 4090 推理性能优化（优先上卡 A/B 验证）
1. **`astral_gemv_q6_mma_p` 占用率翻倍（零数值变化，A 类）**：`red` 复用 `q6p_smem` + `set_carveout(100)`，再评估去除 `x` smem staging（目标：1 → 2 → 4+ blocks/SM）。
2. **消除每轮投机 7 次 `cuStreamSynchronize(0)` 与 `mask_row` 重复拷贝（A 类）**：常驻 `PinnedBuffer` 异步入队 `self.stream` + `xin[1..nb]` 一次性初始化 + 缓存 `embed_tokens` `TensorLoc`（或常驻主机内存）。预计单轮省 **100–250 µs**。
3. **`ASTRAL_Q4_SAMPLE_SEL` 减扫描（A 类）**：`!narrow` 时跳过 `sel_thresh` 全词表重扫、`k=0` 跳过 `sel_pass`、向量化 `float4` 扫描。
4. **`astral_q4_attn_sparse8_mma_g1u` PV 缩放外提 + XOR Swizzle 消 Bank Conflict**：消除 ~320 条 ALU/split/thread 与 2-way conflict（需过数值门禁）。
5. **快速低成本修复（均为 A 类）**：`qwen.cu:687` 消除 GDN 8× 冗余全局写；`read_ahead` 每 launch 重置 `launches=0` 消除跨图早退；`unpark_host_copies` 去掉多余 ~150 MiB D2D 拷贝与同步；`qwen4engine.rs:1368` 锚点 prefill 跳过 logits D2H；`RequestLog` 移出 `pending` 锁改后台写；`Lookup` 避免 200K 首轮全量重哈希；`stop` 字符串命中保留前缀缓存。

### P2：架构收敛与工程化治理
1. **收敛 274 个环境变量**：固化 `Qwen4Profile` 生产预设与集中式配置校验，同步更新 [`environment_variables.md`](../configuration/environment_variables.md)。
2. **拆分巨型文件与模板化 CUDA 内核**：拆分 `session.rs` / `cli/main.rs`，使用 C++17 模板收拢 `qwen4.cu` / `gemv.cu` 重复内核变体并隔离诊断 kernel。
3. **补齐可观测与测试基线**：清理 `astral-sched` / `astral-runtime` 占位 crate，修复 `SlabPool` ABA 与 `BudgetArbiter` 合并分裂，推进 `cargo clippy --workspace --all-targets -- -D warnings` 及 `compute-sanitizer` 定期门禁。
