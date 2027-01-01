# Qwen4 settings by role

Every `ASTRAL_Q4_*` variable (written here without that prefix), its value in `qwen4-rtx4090@3` (empty: not set) and what it does. [Environment variables](environment_variables.md) explains presets; `astral settings` prints the values each one takes. A test in `crates/core/src/settings.rs` compares this page with the sources, so a new variable needs a row here.

## Deploy

A machine or its traffic decides the value: files, formats, memory, scheduling, request defaults.

| Variable | `@3` | What it does |
|---|---|---|
| `DEFAULT_SAMPLING` | `1` | a request without sampling fields takes the release's |
| `DENSE` | `q8` | format of the dense trunk matrices |
| `DENSE_LOW` | `gdn,qsa,shared,ple` | groups of dense matrices held to fewer bits |
| `DENSE_Q6` | `1` | the DENSE_LOW groups packed in six bits |
| `DRAFT` | `q6` | format of the draft's matrices |
| `DRAFT_FLOOR` | `0.35` | drafts are kept while the product of their probabilities is above this |
| `DRAFT_TEMP` | `0.7` | a sampled request's drafts are drawn at this many times its temperature |
| `DRAFT_VOCAB` |  | file with the token ids proposals score |
| `DROP_LOAD_CACHE` | `1` | page cache of files read only at the start is given back |
| `EXPERTS_GGUF` |  | file with the routed experts (`IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`; `Q4_K` requires `IQ_S8=1`, `IQ_T128=1`, `IQ_RAW=1`; tensors listed in `astral.qwen4.base_experts` fall back to NVFP4 checkpoint experts with 64-multiple dimensions) |
| `HEAD` | `hybrid` | how the LM head is held and which rows proposals score |
| `HOST_PARK` | `30720` | MiB of host memory for parked conversations |
| `HOST_PARK_FLOOR` |  | MiB of host memory left free |
| `HOST_PARK_IDLE` |  | seconds until an empty host chunk is given back |
| `HOST_PARK_TTL` |  | seconds until an unused conversation is dropped |
| `IDX_K16` | `1` | the index's block keys kept as f16: 126 MiB less a conversation (@3) |
| `KV` | `fp8` | format of the K / V cache |
| `KVPOOL` | `5840` | MiB of device memory all conversations' states share |
| `KVPOOL_STATES` |  | most states on the device at a time |
| `KVPOOL_WARM` |  | states beside the first with their graphs captured at the start |
| `LOOKUP` | `8` | a draft is taken from the prompt itself where its last this many tokens occurred before |
| `LOOKUP_MIN` |  | fewest tokens such a draft must have |
| `MERGE` | `8` | rows of a verify shared by several conversations |
| `MERGE_SIDE` |  | background conversations merged beside an interactive one |
| `OVERLAY` |  | directory of tensors read in place of the checkpoint's |
| `PARK` | `3400` | parking on the device; with KVPOOL only whether it is on |
| `PARK_MIN` |  | shortest conversation that is parked |
| `PLE_READERS` |  | threads that read a launch's host rows |
| `PLE_WARM` | `1` | the host tables are read into the page cache at the start |
| `PREFIX_FIRST` | `1` | of two close prefix ends the first is stored |
| `PREFIX_MIN` |  | shortest shared prefix that is stored |
| `PREFIX_POOL` | `12` | number of shared prefixes kept |
| `REUSE_CK` | `8192` | tokens between host checkpoints of a prompt |
| `REUSE_END` | `256` | tokens before a prompt's end with one more checkpoint |
| `REUSE_END_IN_MIN` | `65536` | shortest prefill that is split for it |
| `REUSE_TAIL` | `2` | prompt-end checkpoints kept on the host |
| `SESSIONS` | `4` | conversations that run at a time |
| `SESSIONS_MOVE` | `32` | MiB of a state moved beside a round (@3) |
| `SESSIONS_SHARE` |  | percent of the time interactive requests get beside background ones |
| `THINKING_BUDGET` | `16384` | thinking budget of a request that sends none |
| `TOK_CACHE_BYTES` |  | size of that cache |

## Rollback

Off, or its default, goes back to a simpler or older path that is still maintained.

| Variable | `@3` | What it does |
|---|---|---|
| `ATTN_SHARE` | `1` | K and V of a verify read once for the heads that share them (@2) |
| `COMB_RMS` | `1` | the same for decode and verify, with the norm (@2) |
| `GPU_SAMPLE` | `1` | sampling candidates found on the GPU; 0 draws from the whole row on the host |
| `GRAPH` | `2` | launches replayed from captured graphs; 0 launches every kernel |
| `IQ_NO_F16` | `both` | the f16 copies of the prefill's expert activations left out (@2) |
| `LAZY` | `1` | verifies that leave the recurrent state in place |
| `LAZY_DRAFT` | `1` | the same for the draft |
| `PAR` | `1` | independent work of a layer on a second stream |
| `PF_LAST_STATE` | `1` | the last layer keeps only its state in all but the last prefill launch (@2) |
| `REUSE` | `1` | prompts continue from the state the server holds |
| `SPEC_SAMPLE` | `1` | sampled requests run in speculative rounds |

## Diagnose

For tests, ablations and measurements. Not for serving.

| Variable | `@3` | What it does |
|---|---|---|
| `AHEAD_MB` |  | most MiB one read-ahead launch reads (64) |
| `ARGMAX_MB` |  | greedy choice over 128 blocks a row |
| `DENSE_KEEP` |  | groups that stay BF16, for ablations |
| `DENSE_LOW_MAX` |  | largest value of those groups (31: six bits) |
| `DRAFT_NB` |  | proposals run only the first rows of a block |
| `DRAFT_TAIL` |  | what is done with a proposal's later rows |
| `HC_Q8` |  | the mixers' down matrices in eight bits: a numeric change that was not taken |
| `HOST_PARK_AHEAD` |  | every parked state is copied to the host at once |
| `PROFILE` |  | numerics profile of the command-line session |
| `QSA_KEEP_ALL` |  | index scores left out where every block is kept: no gain measured |
| `ROUTE_LOG` |  | log of the routed experts |
| `SKIP_UNUSED_TAPS` |  | taps nobody reads are left out of a prefill: no gain measured |
| `TMAX` |  | launch size of the scoring command |
| `TOK_TEST_JSON` |  | tokenizer file of a test |
| `TOK_TEST_TEXT` |  | text of a test |

## Fixed

Every published preset has the same value, and nothing else is measured any more. Do not change them on their own. Where `astral settings` prints `Fixed`, the sources no longer have the other path: the variable is still accepted with this value, so presets and scripts keep working, and refused with another.

| Variable | `@3` | What it does |
|---|---|---|
| `AHEAD` | `16` | weight read-ahead into the L2 cache for one-token launches, in blocks |
| `AHEAD_UP` | `1` | also read ahead the mixers' BF16 up matrices |
| `AHEAD_V` | `16` | read-ahead for verify launches, in blocks |
| `AHEAD_VMAX` | `3` | largest verify the read-ahead runs for |
| `ARENA` | `1` | all weights in one reserved address range |
| `ATTN_FUSE` | `1` | sparse attention, merge and gate of a verify in one launch |
| `ATTN_KV1` | `1` | prefill attention with one shared K / V buffer |
| `ATTN_MMA` | `1` | prefill attention on tensor cores |
| `ATTN_NS` | `4` | splits a prefill attention block takes |
| `ATTN_VT` | `3` | form of the prefill attention kernel |
| `BF16_L` | `1` | BF16 matrices of a prefill on f16 tensor cores, 128 x 128 tiles |
| `BF16_M` | `1` | the same in 64 x 64 tiles where the grid is small |
| `BF16_MW` | `1` | form of the 64 x 64 kernel |
| `BF16_TC_MIN` | `2` | a verify of more rows than this runs BF16 matrices on tensor cores |
| `CAND_AHEAD` | `1` | sampling candidates selected behind the verify's own kernels |
| `COMB_INJ` | `1` | expert combine kept in registers by the stream inject (prefill) |
| `DENSE_MMA` | `f16` | operand type of the dense prefill GEMM |
| `DENSE_S8` | `1` | dense prefill GEMM on int8 tensor cores |
| `DENSE_TC_MIN` | `2` | a verify of more rows than this runs six-bit matrices on tensor cores |
| `DFEED_LAST` | `1` | the draft is fed only before the last mark and the end of a prefill |
| `DFEED_TAIL` | `1` | the draft is fed only its window before each stop |
| `DRAFT_ATTN2` | `1` | the draft's attention in two launches |
| `DRAFT_ATTN_TC` | `1` | the draft's attention on tensor cores |
| `DRAFT_FUSE` | `1` | the draft's small kernels joined |
| `DRAFT_PAR` | `1` | the draft's context rows on a stream of their own |
| `FAST_SMALL` | `1` | kernels for the shapes of a few rows |
| `GDN_FUSE` | `1` | convolution, preparation and state update of a verify in one launch |
| `GEMM_L` | `1` | f16 prefill GEMM in 128 x 128 tiles |
| `HC_FUSE` | `1` | the mixer's GEMM and combine in one prefill kernel |
| `HC_IRMS` | `1` | stream inject and norm in one kernel |
| `HC_LAZY` | `1` | stream norms applied where the streams are read |
| `HC_MIX2` | `1` | prefill mixer kernel with two blocks per SM |
| `HC_MIX64` | `1` | prefill mixer kernel in 64-row blocks |
| `HC_MIX_TC` | `2` | a verify of more rows than this mixes on tensor cores |
| `HC_MMA` | `1` | the prefill mixer on tensor cores |
| `IDX_FUSE` | `1` | index top-k of a verify in one launch |
| `IDX_G` | `1` | prefill index launches in groups of 128 queries |
| `IDX_MMA` | `1` | prefill index scores on tensor cores |
| `IDX_ROWS` |  | index scores of a few rows with the keys read once |
| `IQ_DQ` | `1` | routed experts of a verify on int8 dot products |
| `IQ_DQ3` | `1` | the same with fewer integer instructions |
| `IQ_LB` | `1` | int8 prefill kernels for the formats under three bits |
| `IQ_MMA` |  | routed experts of a prefill on tensor cores |
| `IQ_MRX` | `1` | routed experts of a verify, a kernel per number of rows |
| `IQ_RAW` | `1` | expert blocks copied whole to shared memory (required for `Q4_K` experts) |
| `IQ_S8` | `1` | int8 prefill kernels for the routed experts (required for `Q4_K` experts) |
| `IQ_SWQ` | `1` | SwiGLU and quantisation at the end of the gate and up kernel |
| `IQ_T128` | `1` | prefill work items of up to 128 tokens (required for `Q4_K` experts) |
| `IQ_W8` | `1` | the same on 8 warps |
| `MIX_Q` | `1` | the prefill mixer writes quantised activations |
| `MOE_NOREP` | `1` | prefill experts read each token's activations in place |
| `P1_ROUTER` | `1` | the prefill router on tensor cores |
| `PF_F16S` | `1` | f16 residual streams in a prefill |
| `PF_NL0` | `1` | only the last prefill launch computes logits |
| `PF_OVERLAP` | `1` | the next launch's host rows are built while one runs |
| `PREQ` | `1` | gated norms write quantised activations |
| `Q6MMA_PIPE` | `1` | six-bit kernel with loads ahead for small matrices |
| `QX_SHARE` | `1` | the shared expert reads the routed experts' activations |
| `REC_DIRECT` | `1` | a verify's projections write the state record themselves |
| `REUSE_END_IN` | `1` | that checkpoint inside the last launch |
| `ROUTER_FUSE` | `2` | the router of a verify in one kernel |
| `ROW_MAP` | `1` | host tables read through a memory map |
| `S8_LW` | `1` | form of the int8 dense prefill kernel |
| `S8_SC` | `1` | the same with scales read ahead |
| `SAMPLE_SEL` | `1` | candidate selection with one wait |
| `SCRATCH_ALIAS` | `1` | work buffers that are never live together share memory |
| `SNAP_BATCH` | `1` | snapshot copies in one launch |
| `SPARSE_G` |  | prefill attention with a block per K / V head |
| `SPEC_SAMPLE_LEAD` | `0` | plain steps before them |
| `SWQ8` | `1` | SwiGLU writes quantised activations |
| `TOK_CACHE` | `1` | token ids of prompt segments are cached |
| `TOK_PAR` | `1` | long segments are tokenised in parallel |
| `TOK_PAR_MIN` | `16384` | shortest segment for that |
| `TOK_PREFIX` | `1` | a segment that grew continues from the cached one |
| `TOPK2` | `1` | index top-k with warp histograms |
| `TOPK3` | `1` | index top-k with four scores a thread |
| `TOPK5` | `1` | index top-k with one wide histogram |
| `TOPK_SEG` | `1` | index top-k of small groups in segments |
