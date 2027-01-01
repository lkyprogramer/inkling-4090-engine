# 环境变量与版本化预设（Environment Variables & Presets）

> **语言 / Language:** [English](environment_variables.md) · **简体中文**

引擎默认配置即对应当前硬件上实测最优的通用路径；下方环境变量用于编译期目标架构指定、生产预设加载、精细性能调优与线上诊断。

运行 `astral settings` 可列出所有受支持的环境变量及其合法取值范围。每个 `ASTRAL_Q4_*` 变量的用途和分类（部署可调、回滚、诊断、已固定）见 [Qwen4 settings by role](qwen4_settings.md)（英文）。

## 版本化预设（Presets）

`astral serve-qwen4 <dir> --draft <dir> --preset qwen4-rtx4090` 一键启用单张 RTX 4090 生产环境的完整配置集；运行 `astral settings qwen4-rtx4090` 可打印全部键值。带版本号的 `qwen4-rtx4090@1` 锁定该版共 `114` 项参数永不改变——若未来构建移除了该版本会直接拒绝启动，杜绝静默漂移。在命令行未显式传入 `--ctx` 与 `--tmax` 时，预设也会自动将其设为 `206,848` 与 `4,096`。

- **覆盖与取消：** 进程环境变量优先级高于预设值；将某变量设为空串（`NAME=`）即可显式取消预设中的对应项。
- **本机文件路径由环境变量提供：** 启动预设时必须设置 `ASTRAL_Q4_EXPERTS_GGUF` 与 `ASTRAL_Q4_OVERLAY`。预设的 `ASTRAL_Q4_HEAD=hybrid` 需要 `ASTRAL_Q4_DRAFT_VOCAB`（可用 `astral build-draft-vocab <dir> --input corpus.txt --out ids.txt` 生成），也可覆盖 `ASTRAL_Q4_HEAD=nvfp4` 跳过词表直接启动（未设置 `DRAFT_VOCAB` 时 `examples/qwen4_rtx4090_serve.sh` 会自动应用该回退）。`ASTRAL_REQUEST_LOG` 与 `ASTRAL_CODEX_CATALOG` 按需可选。
- `CUDA_MODULE_LOADING=EAGER` 由 NVIDIA CUDA 驱动直接读取，保留在外部环境中设置。

无论是否使用预设，`serve-qwen4` 在加载任何权重文件之前都会一次性静态检查全部环境变量，并汇总输出所有错误后中止启动：不存在的变量名（附带最近似拼写提示）、超出范围的数值、缺少前置依赖开关的孤立变量、以及不存在的文件路径。启动日志首行会记录当前生效的预设版本及被外部环境变量覆盖的差集。

不带版本号时取最新的 `qwen4-rtx4090@4`（`97` 项有效参数）：在版本 3 基础上移除了 23 项已退役的 `Kind::Fixed` 兼容垫片，运行时行为与版本 3 完全一致。版本 3 在版本 2 的基础上设 `ASTRAL_Q4_IDX_K16=1`、`ASTRAL_Q4_KVPOOL=5840`、`ASTRAL_Q4_SESSIONS_MOVE=32`，三个约 15 万 token 的会话可以同时留在显存；注意力索引改用舍入到 f16 的键打分，输出可能与版本 2 不同。版本 2 在版本 1 的基础上加 4 项，输出逐位不变：`ASTRAL_Q4_ATTN_SHARE=1`、`ASTRAL_Q4_COMB_RMS=1`（每轮解码快 `1.7%`）、`ASTRAL_Q4_PF_LAST_STATE=1`、`ASTRAL_Q4_IQ_NO_F16=both`（`200K` 冷预填快 `1.9%`，少占 `48 MiB` 显存）。

### `qwen4-rtx4090@1` 锁定的 `114` 项配置子系统拆解（`--ctx 206848 --tmax 4096`）

运行 `astral settings qwen4-rtx4090@1` 查看完整字典序键值清单。按底层子系统归纳如下（各项架构设计依据与实测收益见[《RTX 4090 底层架构、内核与系统技术报告》](../design/rtx4090-architecture-and-systems-report.zh-CN.md)）：

| 子系统 | 预设核心开关（省略 `ASTRAL_Q4_` / `ASTRAL_` 前缀） | 设计目的与实测效果 |
|---|---|---|
| **权重与 K/V 精度格式** | `DENSE=q8`、`DENSE_LOW=gdn,qsa,shared,ple`、`DENSE_Q6=1`、`HEAD=hybrid`、`KV=fp8`、`DRAFT=q6`、`ARENA=1` | 配合 `ASTRAL_Q4_EXPERTS_GGUF`（`IQ3_S`）与 `ASTRAL_Q4_OVERLAY`（`Swift`），将 `206,848` 上下文 + `tmax 4096` 工作区 + 草稿模型装入 `24,564 MiB` 显存 |
| **冷启动预填充内核** | `P1_PREFILL=all`、`DENSE_S8=1`、`IQ_S8=1`、`HC_MMA=1`、`PF_F16S=1`、`GDN_R8U=5`、`MOE_NOREP=1`、`PLE_WARM=1`、`PF_OVERLAP=1` | `204.8K` HTTP 冷启动 TTFT `16.19 s`（`12.6K tok/s`），`32K` `2.50 s`（`13.1K tok/s`） |
| **Decode 与 Verify 内核** | `GRAPH=2`、`PAR=1`、`AHEAD=16`、`AHEAD_V=16`、`AHEAD_VMAX=3`、`IQ_DQ3=1`、`DENSE_TC_MIN=2`、`HC_MIX_TC=2`、`Q6MMA_PIPE=1`、`IDX_FUSE=1`、`GDN_FUSE=1`、`ATTN_FUSE=1` | 按活跃行宽（`T = 1`、`2..3`、`4..8`）特化 `sm_89` 内核分派、双流并行、4 级 `cp.async` 流水与细粒度 Verify 融合 |
| **投机解码与 GPU 采样** | `LAZY=1`、`LAZY_DRAFT=1`、`DRAFT_FLOOR=0.35`、`DRAFT_TEMP=0.7`、`DRAFT_ATTN_TC=1`、`DRAFT_FUSE=1`、`DRAFT_PAR=1`、`LOOKUP=8`、`SPEC_SAMPLE=1`、`GPU_SAMPLE=1`、`SAMPLE_SEL=1` | 零快照 `Lazy` 递推提交、`0.70 ms` 6-bit 草稿提案、提示词 n-gram 查找，以及单次同步 GPU `top_k` 候选筛选 |
| **VMM 块池、前缀复用与调度** | `KVPOOL=5120`、`SESSIONS=4`、`MERGE=8`、`PARK=3400`、`HOST_PARK=30720`、`DROP_LOAD_CACHE=1`、`REUSE=1`、`REUSE_CK=8192`、`REUSE_END=256`、`REUSE_END_IN=1`、`PREFIX_POOL=12`、`PREFIX_FIRST=1`、`TOK_CACHE=1`、`SCHED=1` | `2 MiB` VMM 零拷贝会话切换（`0.6–0.9 ms`）、`4` 会话合并 Verify、`256 MiB` 惰性主机锁页池、四锚点 GDN 检查点（常规续写/编辑 `53–108 ms`）与发射边界预填充抢占 |
| **服务端默认行为** | `CLAMP_MAX_TOKENS=1`、`DEFAULT_SAMPLING=1`、`THINKING_BUDGET=16384`、`RESPONSES=1` | 官方默认采样参数（`1.0 / 0.95 / 20`）、思考 token 预算硬上限与闭合标签注入，以及 Codex `/v1/responses` 接口 |

## Qwen4 IQ 预填实验

`ASTRAL_Q4_IQ_NO_F16` 控制 P1 路由专家可省略的 FP16 激活副本。发布预设保持原值，每次对照新建会话。

| 取值 | 申请的布局 |
|---|---|
| `off`（默认） | 已分配 P1 的会话保留两份副本 |
| `qa` | 先测这一项。所有 down 都走 IQ S8 时，省略 SwiGLU 输出的 FP16 副本 |
| `both` | 另申请省略输入副本。所有 gate/up 都需走 IQ S8，且 `ASTRAL_Q4_MOE_NOREP=1` |
| `qx` | 单独验证输入副本，保留 SwiGLU 输出副本 |

CPU 预检沿用预设要求的 `ASTRAL_Q4_EXPERTS_GGUF`、`ASTRAL_Q4_OVERLAY` 和混合输出头的 `ASTRAL_Q4_DRAFT_VOCAB` 路径。省略 `--chunk` 时采用所选预设的最大行数。

```sh
ASTRAL_Q4_IQ_NO_F16=both astral qwen4-inspect "$MODEL" --chunk 4096 --iq-planes qwen4-rtx4090@1
```

仅使用环境变量时传 `--iq-planes env`。预检把 `--chunk` 当作会话最大行数。`iq_prefill.visits` 列出每次访问的矩阵类型、尺寸和 S8 资格。两组独立决定是否保留，`Blocked` 给出首个阻挡层、类型、N 和 K。逻辑省写量按单次满块访问计算，工作区复用可能使实际显存节省为零。

预检按尚未挂载原生 MTP 的主干计算。循环模型和最多八行的会话保留双副本。挂载原生 MTP 时会为 NVFP4 专家补齐缺失副本并清理旧图。实验按会话分配日志确认实际布局。GPU 窗口仍需逐位核对三种 SwiGLU 路径、共享专家、HC Mix、普通和投机解码及长预填。取消变量并重建会话和图可恢复原布局。

## 构建期变量（Build）

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `ASTRAL_CUDA_ARCHS` | `80` | 逗号分隔的 CUDA 内核编译目标架构，例如 RTX 4090（`sm_89`）填 `89`，Ampere/Hopper 填 `80,90a` |

## 运行时通用变量（Runtime）

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `ASTRAL_CLAMP_MAX_TOKENS` | 关闭 | 设为 `1` 时，若请求的 `max_tokens` / `max_completion_tokens` 超出剩余上下文空间，自动钳位至剩余空间而非返回 HTTP `400`（`qwen4-rtx4090` 预设中默认开启） |
| `ASTRAL_MAX_BODY_MIB` | `8` | 单个请求体最大字节数（MiB）；超出返回 HTTP `413` |
| `ASTRAL_BODIES_MIB` | `64` | 全局同时处于读取或解析中的请求体总内存上限（MiB）；配额不足时在读取请求体前直接返回 `503` |
| `ASTRAL_TOKENIZERS` | CPU 核心数的一半 | 最大并发模板渲染与分词线程数；超出者在队列最多等待 30 秒，超时返回 `503` |
| `ASTRAL_MAX_OUTPUT_TOKENS` | 无上限 | 服务端强制限制的单次请求最大输出 token 数（达到后返回 `finish_reason: "length"`） |
| `ASTRAL_MAX_REQUEST_SECONDS` | 无上限 | 从请求产出首 token 到结束的最长允许秒数（达到后返回 `finish_reason: "length"`） |
| `ASTRAL_IGNORE_EOS` | 允许 | 设为 `0` 时拒绝携带 `ignore_eos: true` 的请求 |
| `ASTRAL_CLIENT_REQUESTS` | 无上限 | 单客户端允许同时排队或运行的最大请求数，默认严格按连接源 IP 计数（超出返回 `429`）；若部署在鉴权网关之后，可显式设置 `ASTRAL_TRUST_AUTH_CLIENT_KEY=1` 改按 `Authorization` 头区分客户端（若前置网关以同一源 IP 和同一密钥转发所有请求请勿开启） |
| `ASTRAL_TRUST_AUTH_CLIENT_KEY` | 关闭 | 设为 `1` 时，`ASTRAL_CLIENT_REQUESTS` 改按 `Authorization` 请求头哈希区分客户端（无该头时回退源 IP）。仅在可信鉴权网关之后启用，因为 `astral` 本身不校验 `Authorization` 头，直连暴露时未认证客户端可通过轮换该头绕过并发限制 |
| `ASTRAL_CLIENT_READS` | 无上限 | 单源 IP 同时读取请求头或请求体的连接数。等待下一条请求的空闲连接不占用该配额 |
| `ASTRAL_ALLOWED_HOSTS` | 无 | 除字面 IP、`localhost` 与 `--host` 之外，允许出现在 `Host` 请求头中的逗号分隔域名白名单（等价于 `--allowed-host`，防浏览器 DNS 重绑定；设为 `*` 放行任意主机名） |
| `ASTRAL_CACHE_PER_CLIENT` | 关闭 | 设为 `1` 时，仅复用同一客户端的前缀、分词和工具缓存。客户端按 `Authorization` 区分，缺失时使用源 IP |
| `ASTRAL_DRAIN_FILE` | 未启用 | 受控目录下的绝对路径。创建标记文件后停止接收新任务，在本机查询 `GET /drained` 确认排空，移除文件后恢复接收 |
| `ASTRAL_SHUTDOWN_TIMEOUT_SECONDS` | `30` | 收到 `SIGINT` 或 `SIGTERM` 后等待在途请求完成的秒数，命令行 `--shutdown-timeout` 优先 |
| `ASTRAL_Q4_ROW_MAP` | 开启 | Qwen4 预填和解码通过只读内存映射读取嵌入表和 PLE 表。设为 `0` 或映射失败时改用按位置读取 |
| `ASTRAL_REQUEST_LOG_MIB` | `1024` | 请求事件日志文件体积上限（MiB，文件权限强制为 `0600`） |
| `ASTRAL_PDL` | 开启（计算能力 ≥ 9.0） | 设为 `0` 禁用 Hopper Programmatic Dependent Launch |
| `ASTRAL_NO_GRAPH` | 关闭 | 逐内核即时发射解码步，不使用 CUDA Graph |
| `ASTRAL_ATT_SPLITS` | `32` | 图捕获多 token 路径中的最大注意力分片数 |
| `ASTRAL_DECODE_DP4A` | 关闭 | Inkling 单步解码投影改用 `dp4a` 替代 Tensor-Core GEMV（在 RTX 4090 上快约 10%，但与 prefill 的 KL 偏差超出留出集门控；详见 `decode_q8_mma`） |
| `ASTRAL_SMALL_DP4A` | 关闭（`sm_89` 默认开启） | Inkling `2–8` token 批次（DSpark Verify 与草稿）使用 `dp4a` 替代 Tensor-Core GEMV；`ASTRAL_SMALL_TC=1` 可强制切回 Tensor Core |
| `ASTRAL_LM_HEAD_Q8` | 关闭 | Qwen3.8-27B：加载时将 BF16 LM Head 量化为 `Q8_0` |

## 投机解码变量（Inkling）

详见[投机解码调优参数表](../features/speculative_decoding.zh-CN.md#inkling-调优开关)：`ASTRAL_SPEC_FIXED`、`ASTRAL_SPEC_KMIN`、`ASTRAL_SPEC_POLICY`、`ASTRAL_SPEC_GROW`、`ASTRAL_SPEC_SHRINK`、`ASTRAL_SPEC_LOG`、`ASTRAL_DRAFT_HEAD_FP4`、`ASTRAL_DRAFT_KV_F32`、`ASTRAL_DRAFT_KV_FULL`。

## 融合内核对照开关（Inkling）

用于实验对比的融合拆分开关：`ASTRAL_SIDE_BF16`、`ASTRAL_NO_FUSE_MIX`、`ASTRAL_NO_FUSE_ROUTER`、`ASTRAL_NO_BATCH_CTRL`，各开关对延迟的实测影响记录于[上游工程日志](../design/engineering-log.md)。
