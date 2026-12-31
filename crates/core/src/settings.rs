// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The ASTRAL_* environment variables: every name with the values it takes, and named, versioned sets of values (presets).
//!
//! All readers go through [`var`] and [`var_os`]: a variable of the process's environment first, then the preset in use. With a preset in use an
//! empty variable takes the preset's value away.

use crate::{AstralError, Result};
use std::collections::BTreeMap;
use std::env::VarError;
use std::ffi::OsString;
use std::fmt;
use std::sync::OnceLock;

/// The values a variable takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// 0 or 1.
    Flag,
    /// On by being there, whatever its value.
    Set,
    /// A whole number in this range.
    Num(u64, u64),
    /// A number in this range.
    Real(f64, f64),
    /// One of these.
    One(&'static [&'static str]),
    /// A file or directory that exists.
    File,
    /// Whatever its reader takes.
    Text,
    /// Nothing reads it any more: the workspace does what this value asked for, and takes no other.
    Fixed(&'static str),
}

use Kind::*;

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Flag => f.write_str("0 or 1"),
            Set => f.write_str("any value enables"),
            Num(lo, ANY) => write!(f, "integer >= {lo}"),
            Num(lo, hi) => write!(f, "integer {lo}..={hi}"),
            Real(lo, hi) => write!(f, "float {lo:?}..={hi:?}"),
            One(of) => write!(f, "one of: {}", of.join(", ")),
            File => f.write_str("existing file or dir"),
            Text => f.write_str("text"),
            Fixed(only) => write!(f, "fixed: {only}"),
        }
    }
}

/// Functional category of an `ASTRAL_*` setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    Deploy,
    Runtime,
    Rollback,
    Diagnose,
    Fixed,
    Speculative,
    Build,
}

impl Role {
    pub const ALL: &'static [Role] = &[Role::Deploy, Role::Runtime, Role::Rollback, Role::Diagnose, Role::Fixed, Role::Speculative, Role::Build];

    pub const fn name(self) -> &'static str {
        match self {
            Role::Deploy => "Deploy",
            Role::Runtime => "Runtime",
            Role::Rollback => "Rollback",
            Role::Diagnose => "Diagnose",
            Role::Fixed => "Fixed",
            Role::Speculative => "Speculative",
            Role::Build => "Build",
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Role::Deploy => "deploy",
            Role::Runtime => "runtime",
            Role::Rollback => "rollback",
            Role::Diagnose => "diagnose",
            Role::Fixed => "fixed",
            Role::Speculative => "speculative",
            Role::Build => "build",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "deploy" => Some(Role::Deploy),
            "runtime" => Some(Role::Runtime),
            "rollback" => Some(Role::Rollback),
            "diagnose" => Some(Role::Diagnose),
            "fixed" => Some(Role::Fixed),
            "speculative" => Some(Role::Speculative),
            "build" => Some(Role::Build),
            _ => None,
        }
    }

    /// Roles shown by default when running `astral settings` without filters.
    pub const fn is_operator_default(self) -> bool {
        matches!(self, Role::Deploy | Role::Runtime)
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Metadata for one `ASTRAL_*` environment variable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Setting {
    pub name: &'static str,
    pub kind: Kind,
    pub role: Role,
    pub description: &'static str,
}

const fn s(name: &'static str, kind: Kind, role: Role, description: &'static str) -> Setting {
    Setting { name, kind, role, description }
}

const ANY: u64 = u64::MAX;
/// Most MiB a size may ask for.
const MIB: u64 = 1 << 24;

/// Every variable the workspace reads, sorted (a test compares it with the sources).
pub const SETTINGS: &[Setting] = &[
    s("ASTRAL_ALLOWED_HOSTS", Text, Role::Runtime, "Comma-separated Host header names accepted beside addresses and localhost (* for any)"),
    s("ASTRAL_ATTN_F16ACC", Flag, Role::Diagnose, "Use f16 accumulation in attention kernels (1 enables; 0 disables for KV8)"),
    s("ASTRAL_ATTN_Q", Text, Role::Diagnose, "Select attention query quantization kernel mode"),
    s("ASTRAL_ATTN_QK", Flag, Role::Diagnose, "Enable int8 QK dot products in attention (0 disables)"),
    s("ASTRAL_ATTN_ROWS", Text, Role::Diagnose, "Override row tiling for attention kernels"),
    s("ASTRAL_ATTN_SIMPLE", Set, Role::Diagnose, "Force simple single-token attention path"),
    s("ASTRAL_ATTN_SPLIT_PREFILL", Set, Role::Diagnose, "Use split-KV attention during prefill"),
    s("ASTRAL_ATT_SPLITS", Text, Role::Rollback, "Maximum attention splits in graph-captured multi-token passes (default 32)"),
    s("ASTRAL_BODIES_MIB", Num(1, MIB), Role::Runtime, "Total MiB of request bodies being read or parsed concurrently (default 64)"),
    s("ASTRAL_CACHE_PER_CLIENT", Flag, Role::Runtime, "Isolate prefix, tokenization, and tool cache entries per client"),
    s("ASTRAL_CARVEOUT", Text, Role::Diagnose, "Override shared-memory carveout percentage for CUDA kernels"),
    s("ASTRAL_CLAMP_MAX_TOKENS", Flag, Role::Runtime, "Clamp max_tokens exceeding available context room instead of returning HTTP 400"),
    s("ASTRAL_CLIENT_READS", Num(1, ANY), Role::Runtime, "Maximum concurrent connections reading headers or bodies per client IP"),
    s("ASTRAL_CLIENT_REQUESTS", Num(1, ANY), Role::Runtime, "Maximum queued or active requests per client before returning HTTP 429"),
    s("ASTRAL_CODEX_CATALOG", File, Role::Runtime, "Path to Codex tool catalog file used by /v1/responses"),
    s("ASTRAL_CORS_ALLOWED_ORIGINS", Text, Role::Runtime, "Comma-separated browser origins allowed by CORS"),
    s("ASTRAL_CTX", Text, Role::Diagnose, "Override context length for Inkling CLI diagnostic commands"),
    s("ASTRAL_CUDA_ARCHS", Text, Role::Build, "Comma-separated CUDA sm architectures to compile (e.g. 89 or 80,90a; default 80)"),
    s("ASTRAL_DECODE_DP4A", Set, Role::Rollback, "Use dp4a instead of tensor-core GEMVs for decode projections"),
    s("ASTRAL_DECODE_LEGACY", Set, Role::Rollback, "Fall back to legacy single-token decode kernel path"),
    s("ASTRAL_DF2_C1K", Text, Role::Speculative, "Override DFlash2 C1K context window parameter"),
    s("ASTRAL_DRAFT_HEAD_FP4", Set, Role::Speculative, "Quantize Q8_0 draft LM head to NVFP4 for speculative decoding"),
    s("ASTRAL_DRAFT_KV_F32", Set, Role::Speculative, "Store speculative draft KV cache in f32 instead of f16"),
    s("ASTRAL_DRAFT_KV_FULL", Set, Role::Speculative, "Keep full-length KV cache in speculative draft instead of sliding window"),
    s("ASTRAL_DRAIN_FILE", Text, Role::Runtime, "Absolute marker file path; when present, block new requests for draining"),
    s("ASTRAL_DUMP_CONTEXT", Text, Role::Diagnose, "Dump layer context tensors during CLI diagnostic runs"),
    s("ASTRAL_DUMP_FIRST", Text, Role::Diagnose, "First token position to include in diagnostic tensor dumps"),
    s("ASTRAL_DUMP_KINDS", Text, Role::Diagnose, "Comma-separated pass kinds to dump (default step,prefill,decode)"),
    s("ASTRAL_DUMP_PREFILL", Set, Role::Diagnose, "Include prefill pass in diagnostic logit dumps"),
    s("ASTRAL_DUMP_VERIFY_ALL_ROWS", Set, Role::Diagnose, "Dump logits for all verify rows instead of only the final row"),
    s("ASTRAL_EAGER_DIAG", Text, Role::Diagnose, "Run eager diagnostic comparison for the given pass width"),
    s("ASTRAL_F16ACC", Set, Role::Diagnose, "Select f16 accumulation mode for quantized GEMM kernels"),
    s("ASTRAL_GDN_R8", Flag, Role::Rollback, "Enable 8-row GDN recurrence kernel"),
    s("ASTRAL_GDN_R8U", One(&["0", "2", "4", "5"]), Role::Rollback, "Select unroll variant for 8-row GDN kernel"),
    s("ASTRAL_GDN_R8V", Flag, Role::Rollback, "Enable vectorized 8-row GDN kernel"),
    s("ASTRAL_GDN_RECUR", Set, Role::Rollback, "Force recurrent GDN path instead of chunked prefill"),
    s("ASTRAL_GEMM_F32", Flag, Role::Rollback, "Use f32 GEMM path where available (0 disables)"),
    s("ASTRAL_GEMV_R", Text, Role::Diagnose, "Override row-per-warp count for NVFP4 GEMV kernels"),
    s("ASTRAL_GEMV_V1", Set, Role::Rollback, "Use v1 NVFP4 GEMV kernel instead of v2"),
    s("ASTRAL_GPU_GREEDY", Flag, Role::Rollback, "Run greedy argmax on the GPU (0 selects on host)"),
    s("ASTRAL_HC_TILE", Flag, Role::Diagnose, "Enable tiled hyper-connection kernel variant"),
    s("ASTRAL_HOST_MOE_GROUP", Set, Role::Diagnose, "Group MoE expert routing on the host for debugging"),
    s("ASTRAL_IGNORE_EOS", Flag, Role::Runtime, "Allow requests to set ignore_eos=true (0 refuses; default 1)"),
    s("ASTRAL_INK_PREFIX", Num(0, 64), Role::Runtime, "Number of prefix cache checkpoints kept for Inkling sessions"),
    s("ASTRAL_KV8", Set, Role::Runtime, "Store Inkling KV cache in 8-bit format to extend maximum context"),
    s("ASTRAL_LM_HEAD_Q8", Set, Role::Runtime, "Quantize BF16 LM head to Q8_0 at load time (Qwen3.5)"),
    s("ASTRAL_LS_DIAG", Set, Role::Diagnose, "Collect per-pass early-exit diagnostics for looped models"),
    s("ASTRAL_LS_GEN", Text, Role::Diagnose, "Extra tokens to generate in looped-model diagnostic runs"),
    s("ASTRAL_MAX_BODY_MIB", Num(1, MIB), Role::Runtime, "Maximum HTTP request body size in MiB before returning 413 (default 8)"),
    s("ASTRAL_MAX_OUTPUT_TOKENS", Num(1, ANY), Role::Runtime, "Hard cap on generated output tokens per request"),
    s("ASTRAL_MAX_REQUEST_SECONDS", Num(1, ANY), Role::Runtime, "Hard cap on request duration in seconds from first token"),
    s("ASTRAL_MMA4", Set, Role::Rollback, "Disable 4-warp NVFP4 MMA kernel path"),
    s("ASTRAL_MMA_BLOCKS_PER_SM", Num(1, ANY), Role::Diagnose, "Override target blocks per SM for MMA kernels"),
    s("ASTRAL_MMA_INT8", Set, Role::Rollback, "Disable int8 MMA kernel path"),
    s("ASTRAL_MMA_V1", Set, Role::Rollback, "Fall back to v1 MMA kernel"),
    s("ASTRAL_MMA_V3", Set, Role::Rollback, "Disable v3 fragment MMA kernel"),
    s("ASTRAL_MMA_VARIANT", Text, Role::Diagnose, "Select specific MMA kernel variant by name"),
    s("ASTRAL_MOE_GROUP", Flag, Role::Rollback, "Enable grouped MoE dispatch"),
    s("ASTRAL_MOE_MMA4", Flag, Role::Rollback, "Use 4-warp MMA for MoE experts (0 disables)"),
    s("ASTRAL_MOE_SITU_FUSE", Flag, Role::Rollback, "Fuse in-situ MoE expert operations (0 disables)"),
    s("ASTRAL_MOE_SORT", Flag, Role::Rollback, "Sort tokens by expert before MoE dispatch"),
    s("ASTRAL_MX_VIA_NVFP4", Set, Role::Rollback, "Run MXFP4 projections through the NVFP4 path instead of native MXFP4"),
    s("ASTRAL_MX_WR", Text, Role::Diagnose, "Override warps-per-row for MXFP4 GEMV kernels"),
    s("ASTRAL_NO_ADD_RMS", Set, Role::Rollback, "Disable fused residual-add and RMSNorm kernel"),
    s("ASTRAL_NO_BATCH_CTRL", Set, Role::Rollback, "Disable batched control flow in small-batch passes"),
    s("ASTRAL_NO_FRAG", Set, Role::Rollback, "Disable pre-packed MMA fragment layout for weights"),
    s("ASTRAL_NO_FUSE_MIX", Set, Role::Rollback, "Disable fused mixer kernel"),
    s("ASTRAL_NO_FUSE_ROUTER", Set, Role::Rollback, "Disable fused MoE router kernel"),
    s("ASTRAL_NO_GRAPH", Set, Role::Rollback, "Run decode steps eagerly instead of CUDA graphs"),
    s("ASTRAL_NO_PREFILL", Set, Role::Diagnose, "Process prompt tokens one by one instead of batched prefill in CLI tools"),
    s("ASTRAL_NO_SPLITK", Set, Role::Rollback, "Disable split-K GEMM parallelization"),
    s("ASTRAL_NO_SWA_RING", Set, Role::Rollback, "Disable ring-buffer layout for sliding-window attention KV cache"),
    s("ASTRAL_NO_WGMMA", Set, Role::Rollback, "Disable Hopper WGMMA kernels"),
    s("ASTRAL_NVCC_DEFINES", Text, Role::Build, "Extra whitespace-separated preprocessor defines passed to nvcc"),
    s("ASTRAL_NVFP4_ITEMS1", Flag, Role::Rollback, "Use single-row NVFP4 items kernel for decode (0 disables)"),
    s("ASTRAL_P1_PREFILL", One(&["0", "dense", "moe", "all"]), Role::Runtime, "Select which prefill layers use P1 packed int8 kernels"),
    s("ASTRAL_PASSES", Text, Role::Diagnose, "Override loop pass count for Inkling looped models"),
    s("ASTRAL_PDL", Flag, Role::Rollback, "Enable programmatic dependent launch on cc >= 9.0 (0 disables)"),
    s("ASTRAL_PREFILL_DP4A", Set, Role::Rollback, "Disable dp4a prefill path"),
    s("ASTRAL_PREFILL_EAGER", Set, Role::Rollback, "Run prefill eagerly instead of captured CUDA graphs"),
    s("ASTRAL_PREFILL_LOG", Set, Role::Diagnose, "Log prefill chunk dispatch details"),
    s("ASTRAL_PREFILL_PDL", Set, Role::Rollback, "Enable programmatic dependent launch during prefill"),
    s("ASTRAL_PREFILL_REUSE", Flag, Role::Rollback, "Reuse captured prefill graphs across launches (0 disables)"),
    s("ASTRAL_PROF_PHASES", Text, Role::Diagnose, "Comma-separated phase names to mark during qwen4-prof runs"),
    s("ASTRAL_PROF_ROUTE_IDS", Flag, Role::Diagnose, "Record routed expert IDs during qwen4-prof runs"),
    s("ASTRAL_PROF_VERIFY", Text, Role::Diagnose, "Override verify mode during qwen4-prof runs"),
    s("ASTRAL_Q4_AHEAD", Num(0, 1024), Role::Fixed, "Weight read-ahead into L2 cache for one-token launches, in blocks"),
    s("ASTRAL_Q4_AHEAD_MB", Num(1, 1024), Role::Diagnose, "Maximum MiB one read-ahead launch reads (default 64)"),
    s("ASTRAL_Q4_AHEAD_UP", Flag, Role::Fixed, "Also read ahead the mixers' BF16 up matrices"),
    s("ASTRAL_Q4_AHEAD_V", Num(0, 1024), Role::Fixed, "Read-ahead for verify launches, in blocks"),
    s("ASTRAL_Q4_AHEAD_VMAX", Num(1, 16), Role::Fixed, "Largest verify width the read-ahead runs for"),
    s("ASTRAL_Q4_ARENA", Flag, Role::Fixed, "Place all weights in one reserved address range"),
    s("ASTRAL_Q4_ARGMAX_MB", Flag, Role::Diagnose, "Run greedy argmax over 128 blocks per row"),
    s("ASTRAL_Q4_ATTN_FUSE", Fixed("1"), Role::Fixed, "Sparse attention, merge, and gate of a verify in one launch"),
    s("ASTRAL_Q4_ATTN_KV1", Flag, Role::Fixed, "Prefill attention with one shared K / V buffer"),
    s("ASTRAL_Q4_ATTN_MMA", Flag, Role::Fixed, "Run prefill attention on tensor cores"),
    s("ASTRAL_Q4_ATTN_NS", Num(1, 64), Role::Fixed, "Number of splits a prefill attention block takes"),
    s("ASTRAL_Q4_ATTN_SHARE", Flag, Role::Rollback, "Read K and V of a verify once for heads that share them (@2)"),
    s("ASTRAL_Q4_ATTN_VT", Num(0, 3), Role::Fixed, "Form of the prefill attention kernel"),
    s("ASTRAL_Q4_BF16_L", Flag, Role::Fixed, "BF16 prefill matrices on f16 tensor cores in 128 x 128 tiles"),
    s("ASTRAL_Q4_BF16_M", Flag, Role::Fixed, "BF16 prefill matrices in 64 x 64 tiles where the grid is small"),
    s("ASTRAL_Q4_BF16_MW", Num(0, 4), Role::Fixed, "Form of the 64 x 64 BF16 kernel"),
    s("ASTRAL_Q4_BF16_TC_MIN", Num(1, 64), Role::Fixed, "Verify row threshold above which BF16 matrices run on tensor cores"),
    s("ASTRAL_Q4_CAND_AHEAD", Fixed("1"), Role::Fixed, "Select sampling candidates behind the verify's own kernels"),
    s("ASTRAL_Q4_COMB_INJ", Fixed("1"), Role::Fixed, "Keep expert combine in registers for prefill stream inject"),
    s("ASTRAL_Q4_COMB_RMS", Flag, Role::Rollback, "Fuse expert combine, stream inject, and norm for decode and verify (@2)"),
    s("ASTRAL_Q4_DEFAULT_SAMPLING", Flag, Role::Deploy, "Use release sampling defaults when a request omits sampling fields"),
    s("ASTRAL_Q4_DENSE", One(&["bf16", "q8"]), Role::Deploy, "Format of the dense trunk matrices"),
    s("ASTRAL_Q4_DENSE_KEEP", Text, Role::Diagnose, "Comma-separated dense matrix groups kept in BF16 for ablations"),
    s("ASTRAL_Q4_DENSE_LOW", Text, Role::Deploy, "Comma-separated dense matrix groups held to fewer bits"),
    s("ASTRAL_Q4_DENSE_LOW_MAX", Num(1, 127), Role::Diagnose, "Largest quantized value for DENSE_LOW groups (31 = six bits)"),
    s("ASTRAL_Q4_DENSE_MMA", One(&["tf32", "f16"]), Role::Fixed, "Operand type of the dense prefill GEMM"),
    s("ASTRAL_Q4_DENSE_Q6", Flag, Role::Deploy, "Pack DENSE_LOW groups in six bits"),
    s("ASTRAL_Q4_DENSE_S8", Flag, Role::Fixed, "Run dense prefill GEMM on int8 tensor cores"),
    s("ASTRAL_Q4_DENSE_TC_MIN", Num(1, 64), Role::Fixed, "Verify row threshold above which six-bit matrices run on tensor cores"),
    s("ASTRAL_Q4_DFEED_LAST", Flag, Role::Fixed, "Feed the draft only before the last mark and the end of a prefill"),
    s("ASTRAL_Q4_DFEED_TAIL", Fixed("1"), Role::Fixed, "Feed the draft only its window before each stop"),
    s("ASTRAL_Q4_DRAFT", One(&["bf16", "q8", "q6"]), Role::Deploy, "Format of the draft model's matrices"),
    s("ASTRAL_Q4_DRAFT_ATTN2", Flag, Role::Fixed, "Run the draft's attention in two launches"),
    s("ASTRAL_Q4_DRAFT_ATTN_TC", Fixed("1"), Role::Fixed, "Run the draft's attention on tensor cores"),
    s("ASTRAL_Q4_DRAFT_FLOOR", Real(0.0, 1.0), Role::Deploy, "Keep drafts while the product of their probabilities exceeds this floor"),
    s("ASTRAL_Q4_DRAFT_FUSE", Fixed("1"), Role::Fixed, "Join the draft's small kernels"),
    s("ASTRAL_Q4_DRAFT_NB", Text, Role::Diagnose, "Limit draft proposals to only the first rows of a block"),
    s("ASTRAL_Q4_DRAFT_PAR", Fixed("1"), Role::Fixed, "Run the draft's context rows on a separate stream"),
    s("ASTRAL_Q4_DRAFT_TAIL", One(&["off", "one", "fb"]), Role::Diagnose, "Control how a proposal's later rows are handled"),
    s("ASTRAL_Q4_DRAFT_TEMP", Real(0.05, 2.0), Role::Deploy, "Scale factor applied to request temperature when sampling drafts"),
    s("ASTRAL_Q4_DRAFT_VOCAB", File, Role::Deploy, "File containing token IDs scored by hybrid-head proposals"),
    s("ASTRAL_Q4_DROP_LOAD_CACHE", Flag, Role::Deploy, "Release OS page cache for files read only at startup"),
    s("ASTRAL_Q4_EXPERTS_GGUF", File, Role::Deploy, "GGUF file containing quantized routed experts"),
    s("ASTRAL_Q4_FAST_SMALL", Flag, Role::Fixed, "Use specialized kernels for shapes with a few rows"),
    s("ASTRAL_Q4_GDN_FUSE", Fixed("1"), Role::Fixed, "Convolution, preparation, and state update of a verify in one launch"),
    s("ASTRAL_Q4_GEMM_L", Flag, Role::Fixed, "Run f16 prefill GEMM in 128 x 128 tiles"),
    s("ASTRAL_Q4_GPU_SAMPLE", Flag, Role::Rollback, "Select sampling candidates on the GPU (0 draws on host)"),
    s("ASTRAL_Q4_GRAPH", Num(0, 2), Role::Rollback, "CUDA graph capture level (2 replays captured graphs; 0 launches eagerly)"),
    s("ASTRAL_Q4_HC_FUSE", Fixed("1"), Role::Fixed, "Fuse the mixer's GEMM and combine in one prefill kernel"),
    s("ASTRAL_Q4_HC_IRMS", Fixed("1"), Role::Fixed, "Fuse stream inject and norm in one kernel"),
    s("ASTRAL_Q4_HC_LAZY", Fixed("1"), Role::Fixed, "Apply stream norms where the streams are read"),
    s("ASTRAL_Q4_HC_MIX2", Flag, Role::Fixed, "Run prefill mixer kernel with two blocks per SM"),
    s("ASTRAL_Q4_HC_MIX64", Flag, Role::Fixed, "Run prefill mixer kernel in 64-row blocks"),
    s("ASTRAL_Q4_HC_MIX_TC", Num(1, 64), Role::Fixed, "Verify row threshold above which mixers run on tensor cores"),
    s("ASTRAL_Q4_HC_MMA", Fixed("1"), Role::Fixed, "Run the prefill mixer on tensor cores"),
    s("ASTRAL_Q4_HC_Q8", Flag, Role::Diagnose, "Store mixers' down matrices in eight bits (ablation)"),
    s("ASTRAL_Q4_HEAD", One(&["dense", "nvfp4", "hybrid"]), Role::Deploy, "LM head format and which rows draft proposals score"),
    s("ASTRAL_Q4_HOST_PARK", Num(0, MIB), Role::Deploy, "MiB of host memory reserved for parked conversations"),
    s("ASTRAL_Q4_HOST_PARK_AHEAD", Num(0, 1), Role::Diagnose, "Copy every parked state to the host at once"),
    s("ASTRAL_Q4_HOST_PARK_FLOOR", Num(0, MIB), Role::Deploy, "MiB of host memory to leave free when parking conversations"),
    s("ASTRAL_Q4_HOST_PARK_IDLE", Num(0, ANY), Role::Deploy, "Seconds until an empty host park chunk is returned to the OS"),
    s("ASTRAL_Q4_HOST_PARK_TTL", Num(0, ANY), Role::Deploy, "Seconds until an unused parked conversation is dropped"),
    s("ASTRAL_Q4_IDX_FUSE", Fixed("1"), Role::Fixed, "Run index top-k of a verify in one launch"),
    s("ASTRAL_Q4_IDX_G", Flag, Role::Fixed, "Launch prefill index scoring in groups of 128 queries"),
    s("ASTRAL_Q4_IDX_K16", Flag, Role::Deploy, "Store index block keys as f16 (126 MiB less per conversation; @3)"),
    s("ASTRAL_Q4_IDX_MMA", Flag, Role::Fixed, "Run prefill index scores on tensor cores"),
    s("ASTRAL_Q4_IDX_ROWS", Flag, Role::Fixed, "Score index of a few rows with keys read once"),
    s("ASTRAL_Q4_IQ_DQ", Flag, Role::Fixed, "Run routed experts of a verify on int8 dot products"),
    s("ASTRAL_Q4_IQ_DQ3", Flag, Role::Fixed, "Int8 verify expert dot products with fewer integer instructions"),
    s("ASTRAL_Q4_IQ_LB", Flag, Role::Fixed, "Use int8 prefill kernels for formats under three bits"),
    s("ASTRAL_Q4_IQ_MMA", Flag, Role::Fixed, "Run routed experts of a prefill on tensor cores"),
    s("ASTRAL_Q4_IQ_MRX", Flag, Role::Fixed, "Use width-specialized verify expert kernel per row count"),
    s("ASTRAL_Q4_IQ_NO_F16", One(&["off", "qa", "qx", "both"]), Role::Rollback, "Omit extra f16 copies of prefill expert activations (@2)"),
    s("ASTRAL_Q4_IQ_RAW", Flag, Role::Fixed, "Copy expert blocks whole to shared memory"),
    s("ASTRAL_Q4_IQ_S8", Flag, Role::Fixed, "Use int8 prefill kernels for routed experts"),
    s("ASTRAL_Q4_IQ_SWQ", Fixed("1"), Role::Fixed, "Fuse SwiGLU and quantization at the end of gate/up kernel"),
    s("ASTRAL_Q4_IQ_T128", Flag, Role::Fixed, "Group prefill work items up to 128 tokens"),
    s("ASTRAL_Q4_IQ_W8", Flag, Role::Fixed, "Run 128-token prefill work items on 8 warps"),
    s("ASTRAL_Q4_KV", One(&["f16", "fp8"]), Role::Deploy, "Format of the K / V cache"),
    s("ASTRAL_Q4_KVPOOL", Num(0, MIB), Role::Deploy, "MiB of device memory shared by all conversations' KV states"),
    s("ASTRAL_Q4_KVPOOL_STATES", Num(2, 8), Role::Deploy, "Maximum conversation states resident on the device at once"),
    s("ASTRAL_Q4_KVPOOL_WARM", Num(0, 7), Role::Deploy, "Extra states beyond the first with CUDA graphs captured at startup"),
    s("ASTRAL_Q4_LAZY", Flag, Role::Rollback, "Leave recurrent state in place during verify passes"),
    s("ASTRAL_Q4_LAZY_DRAFT", Flag, Role::Rollback, "Leave recurrent state in place for the draft model"),
    s("ASTRAL_Q4_LOOKUP", Num(2, 64), Role::Deploy, "N-gram length for prompt-lookup speculative drafting"),
    s("ASTRAL_Q4_LOOKUP_MIN", Num(1, 64), Role::Deploy, "Minimum draft tokens required from prompt lookup"),
    s("ASTRAL_Q4_MERGE", Num(0, 8), Role::Deploy, "Maximum verify rows shared across concurrent conversations"),
    s("ASTRAL_Q4_MERGE_SIDE", Num(1, 3), Role::Deploy, "Maximum background conversations merged beside an interactive one"),
    s("ASTRAL_Q4_MIX_Q", Fixed("1"), Role::Fixed, "Prefill mixer writes quantized activations"),
    s("ASTRAL_Q4_MOE_NOREP", Flag, Role::Fixed, "Prefill experts read each token's activations in place"),
    s("ASTRAL_Q4_OVERLAY", File, Role::Deploy, "Directory of overlay tensors read in place of checkpoint tensors"),
    s("ASTRAL_Q4_P1_ROUTER", Fixed("1"), Role::Fixed, "Run the prefill router on tensor cores"),
    s("ASTRAL_Q4_PAR", Flag, Role::Rollback, "Overlap independent work of a layer on a second CUDA stream"),
    s("ASTRAL_Q4_PARK", Num(0, MIB), Role::Deploy, "MiB for device parking (with KVPOOL, nonzero enables parking)"),
    s("ASTRAL_Q4_PARK_MIN", Num(1, ANY), Role::Deploy, "Shortest conversation length eligible for parking"),
    s("ASTRAL_Q4_PF_F16S", Flag, Role::Fixed, "Use f16 residual streams during prefill"),
    s("ASTRAL_Q4_PF_LAST_STATE", Flag, Role::Rollback, "Last layer keeps only its state on non-final prefill launches (@2)"),
    s("ASTRAL_Q4_PF_NL0", Flag, Role::Fixed, "Compute logits only on the final prefill launch"),
    s("ASTRAL_Q4_PF_OVERLAP", Fixed("1"), Role::Fixed, "Build next launch's host rows while the current launch runs"),
    s("ASTRAL_Q4_PLE_READERS", Num(1, 64), Role::Deploy, "Number of threads reading a launch's host PLE rows"),
    s("ASTRAL_Q4_PLE_WARM", Flag, Role::Deploy, "Warm host PLE tables into the OS page cache at startup"),
    s("ASTRAL_Q4_PREFIX_FIRST", Flag, Role::Deploy, "Store the first of two close shared prefix ends"),
    s("ASTRAL_Q4_PREFIX_MIN", Num(1, ANY), Role::Deploy, "Shortest shared prefix length eligible for storage"),
    s("ASTRAL_Q4_PREFIX_POOL", Num(0, 1024), Role::Deploy, "Number of shared prefixes kept in the prefix pool"),
    s("ASTRAL_Q4_PREQ", Fixed("1"), Role::Fixed, "Gated norms write quantized activations"),
    s("ASTRAL_Q4_PROFILE", Text, Role::Diagnose, "Numerics profile for command-line Qwen4 sessions"),
    s("ASTRAL_Q4_Q6MMA_PIPE", Flag, Role::Fixed, "Six-bit kernel with pipelined loads ahead for small matrices"),
    s("ASTRAL_Q4_QSA_KEEP_ALL", Flag, Role::Diagnose, "Skip index scores when every block is kept (ablation)"),
    s("ASTRAL_Q4_QX_SHARE", Fixed("1"), Role::Fixed, "Shared expert reads routed experts' quantized activations"),
    s("ASTRAL_Q4_REC_DIRECT", Fixed("1"), Role::Fixed, "Verify projections write the state record directly"),
    s("ASTRAL_Q4_REUSE", Flag, Role::Rollback, "Continue prompts from server-held conversation state"),
    s("ASTRAL_Q4_REUSE_CK", Num(0, ANY), Role::Deploy, "Tokens between host checkpoints of a prompt"),
    s("ASTRAL_Q4_REUSE_END", Num(0, ANY), Role::Deploy, "Tokens before a prompt's end to place an extra checkpoint"),
    s("ASTRAL_Q4_REUSE_END_IN", Flag, Role::Fixed, "Place the prompt-end checkpoint inside the last prefill launch"),
    s("ASTRAL_Q4_REUSE_END_IN_MIN", Num(0, ANY), Role::Deploy, "Shortest prefill split for an in-launch prompt-end checkpoint"),
    s("ASTRAL_Q4_REUSE_TAIL", Num(0, 8), Role::Deploy, "Number of prompt-end checkpoints kept on the host"),
    s("ASTRAL_Q4_ROUTER_FUSE", Num(0, 2), Role::Fixed, "Run the verify router in one fused kernel"),
    s("ASTRAL_Q4_ROUTE_LOG", Flag, Role::Diagnose, "Log routed expert selections"),
    s("ASTRAL_Q4_ROW_MAP", Flag, Role::Fixed, "Read host embedding/PLE tables through a memory map (0 uses pread)"),
    s("ASTRAL_Q4_S8_LW", One(&["0", "1", "2", "4", "5", "6"]), Role::Fixed, "Variant of the int8 dense prefill kernel"),
    s("ASTRAL_Q4_S8_SC", Flag, Role::Fixed, "Read scales ahead in the int8 dense prefill kernel"),
    s("ASTRAL_Q4_SAMPLE_SEL", Fixed("1"), Role::Fixed, "Run GPU candidate selection with a single synchronization wait"),
    s("ASTRAL_Q4_SCRATCH_ALIAS", Flag, Role::Fixed, "Share scratch memory between buffers that are never live together"),
    s("ASTRAL_Q4_SESSIONS", Num(1, 4), Role::Deploy, "Maximum conversations running concurrently"),
    s("ASTRAL_Q4_SESSIONS_MOVE", Num(1, 256), Role::Deploy, "MiB of conversation state moved between host and GPU beside a round (@3)"),
    s("ASTRAL_Q4_SESSIONS_SHARE", Num(50, 90), Role::Deploy, "Percent of scheduling share reserved for interactive requests beside background ones"),
    s("ASTRAL_Q4_SKIP_UNUSED_TAPS", Flag, Role::Diagnose, "Skip unread taps during prefill (ablation)"),
    s("ASTRAL_Q4_SNAP_BATCH", Fixed("1"), Role::Fixed, "Batch state snapshot copies into one launch"),
    s("ASTRAL_Q4_SPARSE_G", Flag, Role::Fixed, "Run prefill attention with one block per K / V head"),
    s("ASTRAL_Q4_SPEC_SAMPLE", Flag, Role::Rollback, "Run sampled requests in speculative decoding rounds"),
    s("ASTRAL_Q4_SPEC_SAMPLE_LEAD", Num(0, 64), Role::Fixed, "Plain decode steps before speculative rounds on sampled requests"),
    s("ASTRAL_Q4_SWQ8", Fixed("1"), Role::Fixed, "SwiGLU writes quantized activations"),
    s("ASTRAL_Q4_THINKING_BUDGET", Num(1, ANY), Role::Deploy, "Default thinking-token budget when a request specifies none"),
    s("ASTRAL_Q4_TMAX", Num(1, 8192), Role::Diagnose, "Launch chunk size for the scoring command"),
    s("ASTRAL_Q4_TOK_CACHE", Flag, Role::Fixed, "Cache token IDs of prompt segments"),
    s("ASTRAL_Q4_TOK_CACHE_BYTES", Num(0, ANY), Role::Deploy, "Maximum size in bytes of the prompt-segment token ID cache"),
    s("ASTRAL_Q4_TOK_PAR", Flag, Role::Fixed, "Tokenize long prompt segments in parallel"),
    s("ASTRAL_Q4_TOK_PAR_MIN", Num(0, ANY), Role::Fixed, "Shortest segment length eligible for parallel tokenization"),
    s("ASTRAL_Q4_TOK_PREFIX", Flag, Role::Fixed, "Continue tokenization from a cached prefix when a segment grows"),
    s("ASTRAL_Q4_TOK_TEST_JSON", Text, Role::Diagnose, "Tokenizer JSON path for tokenizer tests"),
    s("ASTRAL_Q4_TOK_TEST_TEXT", Text, Role::Diagnose, "Input text path for tokenizer tests"),
    s("ASTRAL_Q4_TOPK2", Flag, Role::Fixed, "Index top-k with warp histograms"),
    s("ASTRAL_Q4_TOPK3", Flag, Role::Fixed, "Index top-k with four scores per thread"),
    s("ASTRAL_Q4_TOPK5", Flag, Role::Fixed, "Index top-k with one wide histogram"),
    s("ASTRAL_Q4_TOPK_SEG", Flag, Role::Fixed, "Index top-k of small groups in segments"),
    s("ASTRAL_Q8_MMA4", Flag, Role::Rollback, "Use 4-warp Q8 MMA kernel (0 disables)"),
    s("ASTRAL_Q8_MMA4_MIN", Text, Role::Diagnose, "Minimum row count threshold for 4-warp Q8 MMA kernel"),
    s("ASTRAL_Q8_WARP_ROWS", One(&["1", "2", "4"]), Role::Rollback, "Rows per warp for Q8 GEMV kernels"),
    s("ASTRAL_Q8_WARP_ROWS_MIN_N", Num(0, ANY), Role::Diagnose, "Minimum N dimension to use multi-row Q8 GEMV kernels"),
    s("ASTRAL_RECAPTURE", Set, Role::Diagnose, "Force CUDA graph recapture on each pass"),
    s("ASTRAL_REQUEST_LOG", Text, Role::Runtime, "File path for structured JSONL request logging"),
    s("ASTRAL_REQUEST_LOG_MIB", Num(1, MIB), Role::Runtime, "Maximum request log size in MiB before rotation/stop (default 1024)"),
    s("ASTRAL_REQUEST_LOG_ROUNDS", Flag, Role::Runtime, "Include per-round speculative decoding stats in request logs"),
    s("ASTRAL_REQUEST_LOG_TOKENS", Flag, Role::Runtime, "Include token counts/details in request logs (0 disables)"),
    s("ASTRAL_RESPONSES", Flag, Role::Runtime, "Enable the OpenAI-compatible /v1/responses endpoint"),
    s("ASTRAL_RESPONSES_MAX_OUTPUT", Num(1, ANY), Role::Runtime, "Default max output tokens for /v1/responses requests"),
    s("ASTRAL_SAMPLE", Text, Role::Diagnose, "Sampling parameters for CLI generate diagnostic runs"),
    s("ASTRAL_SCHED", Flag, Role::Runtime, "Enable launch-boundary prefill preemption scheduler"),
    s("ASTRAL_SELFTEST_ONLY", Text, Role::Diagnose, "Filter astral selftest to kernels matching this substring"),
    s("ASTRAL_SGEMM2", Flag, Role::Rollback, "Use SGEMM v2 kernel path (0 disables)"),
    s("ASTRAL_SHARED_ROWS", Set, Role::Diagnose, "Override shared-expert row tiling"),
    s("ASTRAL_SHUTDOWN_TIMEOUT_SECONDS", Num(1, ANY), Role::Runtime, "Graceful shutdown drain timeout in seconds (default 30; overridden by --shutdown-timeout)"),
    s("ASTRAL_SIDE_BF16", Set, Role::Rollback, "Disable fused BF16 side-projection kernel"),
    s("ASTRAL_SIM_SEEDS", Num(1, ANY), Role::Diagnose, "Number of simulation seeds for scheduler simulator tests (default 60)"),
    s("ASTRAL_SMALL_DP4A", Set, Role::Rollback, "Use dp4a instead of tensor-core GEMVs for 2-8 token passes"),
    s("ASTRAL_SMALL_MMA", Set, Role::Rollback, "Disable small-batch MMA path for 2-8 token passes"),
    s("ASTRAL_SMALL_TC", Set, Role::Rollback, "Force tensor cores for 2-8 token passes"),
    s("ASTRAL_SPEC_CHANCE", Flag, Role::Speculative, "Enable chance-based adaptive speculation in qwen4-spec"),
    s("ASTRAL_SPEC_CHANCE_FROM", Text, Role::Speculative, "Starting step threshold for chance-based speculative policy"),
    s("ASTRAL_SPEC_DECAY", Text, Role::Speculative, "Exponential decay factor for adaptive speculative draft length"),
    s("ASTRAL_SPEC_FIXED", Text, Role::Speculative, "Use fixed draft length instead of adaptive speculation policy"),
    s("ASTRAL_SPEC_FORCE", Text, Role::Speculative, "Force specific speculative draft tokens in CLI tests"),
    s("ASTRAL_SPEC_GROW", Text, Role::Speculative, "Step size to grow adaptive speculative draft length"),
    s("ASTRAL_SPEC_HASH", Flag, Role::Speculative, "Enable n-gram hash table drafting in qwen4-spec"),
    s("ASTRAL_SPEC_KMIN", Text, Role::Speculative, "Minimum adaptive speculative draft length (default 2)"),
    s("ASTRAL_SPEC_LOG", Text, Role::Speculative, "File path to log speculative decoding acceptance telemetry"),
    s("ASTRAL_SPEC_LOG_PROPOSALS", Set, Role::Speculative, "Include per-proposal details in speculative decoding log"),
    s("ASTRAL_SPEC_NO_CHECK", Set, Role::Speculative, "Skip greedy reference agreement check in spec-generate"),
    s("ASTRAL_SPEC_POLICY", Text, Role::Speculative, "Select adaptive speculative decoding policy (burst, model, chance)"),
    s("ASTRAL_SPEC_PROFILE", Set, Role::Speculative, "Print per-phase timing breakdown for speculative decoding"),
    s("ASTRAL_SPEC_REPS", Text, Role::Speculative, "Number of repetitions for spec-generate benchmark runs"),
    s("ASTRAL_SPEC_SCORE_ROWS", Set, Role::Speculative, "Log verify row scores in spec-generate"),
    s("ASTRAL_SPEC_SHRINK", Text, Role::Speculative, "Shrink mode for adaptive speculative draft length"),
    s("ASTRAL_SPEC_TAU", Text, Role::Speculative, "Confidence threshold tau for chance-based speculative policy"),
    s("ASTRAL_STATE_COMMIT", Flag, Role::Rollback, "Use state-only commit mode for Qwen4 verify rounds"),
    s("ASTRAL_STEP_TIMING", Set, Role::Diagnose, "Print per-step timing in Inkling sessions"),
    s("ASTRAL_T45_TAP", Set, Role::Diagnose, "Enable layer taps on multi-token T45 passes"),
    s("ASTRAL_TAP_LAYER", Text, Role::Diagnose, "Layer index to tap during diagnostic runs"),
    s("ASTRAL_TEST_CKPT", Text, Role::Diagnose, "Checkpoint directory path for loader integration tests"),
    s("ASTRAL_TEST_GGUF", Text, Role::Diagnose, "GGUF file path for loader integration tests"),
    s("ASTRAL_TEST_TOKENIZER", Text, Role::Diagnose, "Tokenizer path for chat-template unit tests"),
    s("ASTRAL_TMAX", Text, Role::Diagnose, "Override maximum prefill chunk size for Inkling sessions"),
    s("ASTRAL_TOKENIZERS", Num(1, 1024), Role::Runtime, "Maximum prompts rendered and tokenized concurrently (default half the CPU cores)"),
    s("ASTRAL_TOUCH", Text, Role::Diagnose, "Warm weight pages before timing in Inkling CLI tools"),
    s("ASTRAL_TRACE_FLOATS", Text, Role::Diagnose, "Maximum float elements dumped per tensor in trace mode"),
    s("ASTRAL_TRACE_LENS", Flag, Role::Diagnose, "Record logit-lens projections in trace mode (0 disables)"),
    s("ASTRAL_TRACE_PREFILL", Set, Role::Diagnose, "Trace prefill passes in astral trace"),
    s("ASTRAL_TRACE_SPARSE", Set, Role::Diagnose, "Use sparse probing in trace mode"),
    s("ASTRAL_TRACE_VALIDATE", Text, Role::Diagnose, "Validation scope for astral trace (e.g. all)"),
    s("ASTRAL_TRUST_AUTH_CLIENT_KEY", Flag, Role::Runtime, "Key ASTRAL_CLIENT_REQUESTS by Authorization header hash behind a trusted gateway"),
    s("ASTRAL_WARM_PREFILL", Text, Role::Diagnose, "Warmup prefill length before timing in Inkling CLI tools"),
    s("ASTRAL_WGMMA1", Set, Role::Rollback, "Use single-warp-group WGMMA kernel variant"),
];

/// A variable that does nothing, or something else, without another one.
const NEEDS: &[(&str, &str)] = &[
    ("ASTRAL_Q4_AHEAD_UP", "ASTRAL_Q4_AHEAD"),
    ("ASTRAL_Q4_AHEAD_V", "ASTRAL_Q4_AHEAD"),
    ("ASTRAL_Q4_AHEAD_VMAX", "ASTRAL_Q4_AHEAD"),
    ("ASTRAL_Q4_PF_LAST_STATE", "ASTRAL_Q4_PF_NL0"),
    ("ASTRAL_Q4_IQ_DQ3", "ASTRAL_Q4_IQ_DQ"),
    ("ASTRAL_Q4_LAZY_DRAFT", "ASTRAL_Q4_LAZY"),
    ("ASTRAL_Q4_MERGE", "ASTRAL_Q4_LAZY"),
    ("ASTRAL_Q4_MERGE", "ASTRAL_Q4_SESSIONS"),
    ("ASTRAL_Q4_DRAFT_TEMP", "ASTRAL_Q4_LAZY_DRAFT"),
    ("ASTRAL_Q4_SESSIONS", "ASTRAL_Q4_KVPOOL"),
    ("ASTRAL_Q4_SESSIONS", "ASTRAL_Q4_REUSE"),
    ("ASTRAL_Q4_KVPOOL", "ASTRAL_Q4_HOST_PARK"),
    ("ASTRAL_Q4_HOST_PARK", "ASTRAL_Q4_PARK"),
    ("ASTRAL_Q4_PREFIX_POOL", "ASTRAL_Q4_HOST_PARK"),
    ("ASTRAL_Q4_PREFIX_FIRST", "ASTRAL_Q4_PREFIX_POOL"),
    ("ASTRAL_Q4_REUSE_CK", "ASTRAL_Q4_REUSE"),
    ("ASTRAL_Q4_REUSE_TAIL", "ASTRAL_Q4_REUSE_CK"),
    ("ASTRAL_Q4_REUSE_END", "ASTRAL_Q4_REUSE_CK"),
    ("ASTRAL_Q4_REUSE_END_IN", "ASTRAL_Q4_REUSE_END"),
    ("ASTRAL_Q4_REUSE_END_IN_MIN", "ASTRAL_Q4_REUSE_END_IN"),
    ("ASTRAL_Q4_TOK_PAR_MIN", "ASTRAL_Q4_TOK_PAR"),
    ("ASTRAL_Q4_LOOKUP_MIN", "ASTRAL_Q4_LOOKUP"),
    ("ASTRAL_Q4_DENSE_LOW_MAX", "ASTRAL_Q4_DENSE_LOW"),
    ("ASTRAL_CODEX_CATALOG", "ASTRAL_RESPONSES"),
    ("ASTRAL_RESPONSES_MAX_OUTPUT", "ASTRAL_RESPONSES"),
    ("ASTRAL_REQUEST_LOG_MIB", "ASTRAL_REQUEST_LOG"),
    ("ASTRAL_REQUEST_LOG_ROUNDS", "ASTRAL_REQUEST_LOG"),
];

/// A measured configuration. The values of a published version never change; another set is another version.
#[derive(Debug, PartialEq)]
pub struct Preset {
    pub name: &'static str,
    pub version: u32,
    /// Concise summary of this version's behavior and output compatibility.
    pub summary: &'static str,
    /// Sorted by name.
    pub values: &'static [(&'static str, &'static str)],
    /// Paths that differ from machine to machine: the environment must give them.
    pub given: &'static [&'static str],
    /// What the server's --ctx and --tmax are when not given.
    pub ctx: u32,
    pub tmax: usize,
}

impl fmt::Display for Preset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.name, self.version)
    }
}

/// Version 1 of qwen4-rtx4090.
const RTX4090_1: [(&str, &str); 114] = [
    ("ASTRAL_CLAMP_MAX_TOKENS", "1"),
    ("ASTRAL_GDN_R8", "1"),
    ("ASTRAL_GDN_R8U", "5"),
    ("ASTRAL_GDN_R8V", "1"),
    ("ASTRAL_P1_PREFILL", "all"),
    ("ASTRAL_Q4_AHEAD", "16"),
    ("ASTRAL_Q4_AHEAD_UP", "1"),
    ("ASTRAL_Q4_AHEAD_V", "16"),
    ("ASTRAL_Q4_AHEAD_VMAX", "3"),
    ("ASTRAL_Q4_ARENA", "1"),
    ("ASTRAL_Q4_ATTN_FUSE", "1"),
    ("ASTRAL_Q4_ATTN_KV1", "1"),
    ("ASTRAL_Q4_ATTN_MMA", "1"),
    ("ASTRAL_Q4_ATTN_NS", "4"),
    ("ASTRAL_Q4_ATTN_VT", "3"),
    ("ASTRAL_Q4_BF16_L", "1"),
    ("ASTRAL_Q4_BF16_M", "1"),
    ("ASTRAL_Q4_BF16_MW", "1"),
    ("ASTRAL_Q4_BF16_TC_MIN", "2"),
    ("ASTRAL_Q4_CAND_AHEAD", "1"),
    ("ASTRAL_Q4_COMB_INJ", "1"),
    ("ASTRAL_Q4_DEFAULT_SAMPLING", "1"),
    ("ASTRAL_Q4_DENSE", "q8"),
    ("ASTRAL_Q4_DENSE_LOW", "gdn,qsa,shared,ple"),
    ("ASTRAL_Q4_DENSE_MMA", "f16"),
    ("ASTRAL_Q4_DENSE_Q6", "1"),
    ("ASTRAL_Q4_DENSE_S8", "1"),
    ("ASTRAL_Q4_DENSE_TC_MIN", "2"),
    ("ASTRAL_Q4_DFEED_LAST", "1"),
    ("ASTRAL_Q4_DFEED_TAIL", "1"),
    ("ASTRAL_Q4_DRAFT", "q6"),
    ("ASTRAL_Q4_DRAFT_ATTN2", "1"),
    ("ASTRAL_Q4_DRAFT_ATTN_TC", "1"),
    ("ASTRAL_Q4_DRAFT_FLOOR", "0.35"),
    ("ASTRAL_Q4_DRAFT_FUSE", "1"),
    ("ASTRAL_Q4_DRAFT_PAR", "1"),
    ("ASTRAL_Q4_DRAFT_TEMP", "0.7"),
    ("ASTRAL_Q4_DROP_LOAD_CACHE", "1"),
    ("ASTRAL_Q4_FAST_SMALL", "1"),
    ("ASTRAL_Q4_GDN_FUSE", "1"),
    ("ASTRAL_Q4_GEMM_L", "1"),
    ("ASTRAL_Q4_GPU_SAMPLE", "1"),
    ("ASTRAL_Q4_GRAPH", "2"),
    ("ASTRAL_Q4_HC_FUSE", "1"),
    ("ASTRAL_Q4_HC_IRMS", "1"),
    ("ASTRAL_Q4_HC_LAZY", "1"),
    ("ASTRAL_Q4_HC_MIX2", "1"),
    ("ASTRAL_Q4_HC_MIX64", "1"),
    ("ASTRAL_Q4_HC_MIX_TC", "2"),
    ("ASTRAL_Q4_HC_MMA", "1"),
    ("ASTRAL_Q4_HEAD", "hybrid"),
    ("ASTRAL_Q4_HOST_PARK", "30720"),
    ("ASTRAL_Q4_IDX_FUSE", "1"),
    ("ASTRAL_Q4_IDX_G", "1"),
    ("ASTRAL_Q4_IDX_MMA", "1"),
    ("ASTRAL_Q4_IQ_DQ", "1"),
    ("ASTRAL_Q4_IQ_DQ3", "1"),
    ("ASTRAL_Q4_IQ_LB", "1"),
    ("ASTRAL_Q4_IQ_MRX", "1"),
    ("ASTRAL_Q4_IQ_RAW", "1"),
    ("ASTRAL_Q4_IQ_S8", "1"),
    ("ASTRAL_Q4_IQ_SWQ", "1"),
    ("ASTRAL_Q4_IQ_T128", "1"),
    ("ASTRAL_Q4_IQ_W8", "1"),
    ("ASTRAL_Q4_KV", "fp8"),
    ("ASTRAL_Q4_KVPOOL", "5120"),
    ("ASTRAL_Q4_LAZY", "1"),
    ("ASTRAL_Q4_LAZY_DRAFT", "1"),
    ("ASTRAL_Q4_LOOKUP", "8"),
    ("ASTRAL_Q4_MERGE", "8"),
    ("ASTRAL_Q4_MIX_Q", "1"),
    ("ASTRAL_Q4_MOE_NOREP", "1"),
    ("ASTRAL_Q4_P1_ROUTER", "1"),
    ("ASTRAL_Q4_PAR", "1"),
    ("ASTRAL_Q4_PARK", "3400"),
    ("ASTRAL_Q4_PF_F16S", "1"),
    ("ASTRAL_Q4_PF_NL0", "1"),
    ("ASTRAL_Q4_PF_OVERLAP", "1"),
    ("ASTRAL_Q4_PLE_WARM", "1"),
    ("ASTRAL_Q4_PREFIX_FIRST", "1"),
    ("ASTRAL_Q4_PREFIX_POOL", "12"),
    ("ASTRAL_Q4_PREQ", "1"),
    ("ASTRAL_Q4_Q6MMA_PIPE", "1"),
    ("ASTRAL_Q4_QX_SHARE", "1"),
    ("ASTRAL_Q4_REC_DIRECT", "1"),
    ("ASTRAL_Q4_REUSE", "1"),
    ("ASTRAL_Q4_REUSE_CK", "8192"),
    ("ASTRAL_Q4_REUSE_END", "256"),
    ("ASTRAL_Q4_REUSE_END_IN", "1"),
    ("ASTRAL_Q4_REUSE_END_IN_MIN", "65536"),
    ("ASTRAL_Q4_REUSE_TAIL", "2"),
    ("ASTRAL_Q4_ROUTER_FUSE", "2"),
    ("ASTRAL_Q4_ROW_MAP", "1"),
    ("ASTRAL_Q4_S8_LW", "1"),
    ("ASTRAL_Q4_S8_SC", "1"),
    ("ASTRAL_Q4_SAMPLE_SEL", "1"),
    ("ASTRAL_Q4_SCRATCH_ALIAS", "1"),
    ("ASTRAL_Q4_SESSIONS", "4"),
    ("ASTRAL_Q4_SNAP_BATCH", "1"),
    ("ASTRAL_Q4_SPEC_SAMPLE", "1"),
    ("ASTRAL_Q4_SPEC_SAMPLE_LEAD", "0"),
    ("ASTRAL_Q4_SWQ8", "1"),
    ("ASTRAL_Q4_THINKING_BUDGET", "16384"),
    ("ASTRAL_Q4_TOK_CACHE", "1"),
    ("ASTRAL_Q4_TOK_PAR", "1"),
    ("ASTRAL_Q4_TOK_PAR_MIN", "16384"),
    ("ASTRAL_Q4_TOK_PREFIX", "1"),
    ("ASTRAL_Q4_TOPK2", "1"),
    ("ASTRAL_Q4_TOPK3", "1"),
    ("ASTRAL_Q4_TOPK5", "1"),
    ("ASTRAL_Q4_TOPK_SEG", "1"),
    ("ASTRAL_Q8_WARP_ROWS", "4"),
    ("ASTRAL_RESPONSES", "1"),
    ("ASTRAL_SCHED", "1"),
];

/// Version 2: the same outputs bit for bit; a decode round 1.7% and a cold 200K prefill 1.9% shorter.
const RTX4090_2: [(&str, &str); 118] = with(RTX4090_1, [("ASTRAL_Q4_ATTN_SHARE", "1"), ("ASTRAL_Q4_COMB_RMS", "1"), ("ASTRAL_Q4_IQ_NO_F16", "both"), ("ASTRAL_Q4_PF_LAST_STATE", "1")]);

/// Version 3: three conversations of about 150K tokens on the device at once: the index's keys in half the memory, a larger block pool, and more
/// of a conversation moved to or from the host beside a round. The index scores rounded keys, so outputs may differ from version 2's.
const RTX4090_3: [(&str, &str); 120] = changed(with(RTX4090_2, [("ASTRAL_Q4_IDX_K16", "1"), ("ASTRAL_Q4_SESSIONS_MOVE", "32")]), ("ASTRAL_Q4_KVPOOL", "5840"));

/// `old` with another value for one of its names.
const fn changed<'a, const N: usize>(mut old: [(&'a str, &'a str); N], new: (&'a str, &'a str)) -> [(&'a str, &'a str); N] {
    let (mut i, mut found) = (0, false);
    while i < N {
        if !before(old[i].0.as_bytes(), new.0.as_bytes()) && !before(new.0.as_bytes(), old[i].0.as_bytes()) {
            (old[i], found) = (new, true);
        }
        i += 1;
    }
    assert!(found);
    old
}

/// `old` and `new`, both sorted by name, as one sorted list.
const fn with<'a, const N: usize, const M: usize, const K: usize>(old: [(&'a str, &'a str); N], new: [(&'a str, &'a str); M]) -> [(&'a str, &'a str); K] {
    assert!(N + M == K);
    let mut out = [("", ""); K];
    let (mut i, mut j) = (0, 0);
    while i + j < K {
        if j == M || (i < N && before(old[i].0.as_bytes(), new[j].0.as_bytes())) {
            out[i + j] = old[i];
            i += 1;
        } else {
            out[i + j] = new[j];
            j += 1;
        }
    }
    out
}

const fn before(a: &[u8], b: &[u8]) -> bool {
    let mut i = 0;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    i < b.len() && (i == a.len() || a[i] < b[i])
}

pub const PRESETS: &[Preset] = &[
    rtx4090(1, "Initial RTX 4090 baseline (114 values, 206K context)", &RTX4090_1),
    rtx4090(2, "Bit-identical to @1; 1.7% faster decode rounds and 1.9% faster cold 200K prefill", &RTX4090_2),
    rtx4090(3, "Fits 3x ~150K sessions on GPU (f16 index keys, larger KV pool); outputs may differ from @2", &RTX4090_3),
];

const fn rtx4090(version: u32, summary: &'static str, values: &'static [(&'static str, &'static str)]) -> Preset {
    Preset { name: "qwen4-rtx4090", version, summary, given: &["ASTRAL_Q4_EXPERTS_GGUF", "ASTRAL_Q4_OVERLAY"], ctx: 206_848, tmax: 4096, values }
}

/// Whether `p` is the newest (default) version of its preset name.
pub fn is_default_preset(p: &Preset) -> bool {
    PRESETS.iter().filter(|other| other.name == p.name).map(|other| other.version).max() == Some(p.version)
}

static USED: OnceLock<&'static Preset> = OnceLock::new();

/// `name` (the newest version) or `name@version`.
pub fn preset(which: &str) -> Result<&'static Preset> {
    let (name, version) = which.split_once('@').map_or((which, None), |(n, v)| (n, Some(v)));
    let named = PRESETS.iter().filter(|p| p.name == name);
    let found = match version {
        None => named.max_by_key(|p| p.version),
        Some(v) => named.filter(|p| p.version.to_string() == v).max_by_key(|p| p.version),
    };
    found.ok_or_else(|| {
        let have: Vec<String> = PRESETS.iter().map(ToString::to_string).collect();
        AstralError::Invalid(format!("no preset {which} in this build (it has {})", have.join(", ")))
    })
}

/// `p`'s values for the variables the environment does not set, from here on. Once, before anything reads them.
pub fn use_preset(p: &'static Preset) -> Result<()> {
    if *USED.get_or_init(|| p) == p {
        return Ok(());
    }
    Err(AstralError::Invalid(format!("preset {p}: another one is in use")))
}

fn pick(own: Option<OsString>, name: &str, p: Option<&Preset>) -> Option<OsString> {
    match (own, p) {
        (own, None) => own,
        (Some(v), Some(_)) => Some(v).filter(|v| !v.is_empty()),
        (None, Some(p)) => p.values.binary_search_by_key(&name, |v| v.0).ok().map(|i| p.values[i].1.into()),
    }
}

/// As `std::env::var_os`, with the preset in use behind it.
pub fn var_os(name: &str) -> Option<OsString> {
    pick(std::env::var_os(name), name, USED.get().copied())
}

/// As `std::env::var`, with the preset in use behind it.
pub fn var(name: &str) -> std::result::Result<String, VarError> {
    var_os(name).ok_or(VarError::NotPresent)?.into_string().map_err(VarError::NotUnicode)
}

fn takes(kind: Kind, v: &str) -> std::result::Result<(), String> {
    let ok = match kind {
        Flag => matches!(v, "0" | "1"),
        Set => !matches!(v, "" | "0"),
        Num(lo, hi) => v.parse::<u64>().is_ok_and(|n| (lo..=hi).contains(&n)),
        Real(lo, hi) => v.parse::<f64>().is_ok_and(|x| (lo..=hi).contains(&x)),
        One(of) => of.contains(&v),
        File => std::path::Path::new(v).exists(),
        Text => true,
        Fixed(only) => v == only,
    };
    if ok {
        return Ok(());
    }
    Err(match kind {
        Flag => "0 or 1".into(),
        Set => "any value turns it on, 0 too: leave it out".into(),
        Num(lo, ANY) => format!("a whole number from {lo}"),
        Num(lo, hi) => format!("a whole number from {lo} to {hi}"),
        Real(lo, hi) => format!("a number from {lo} to {hi}"),
        One(of) => format!("one of {}", of.join(", ")),
        File => "no such file or directory".into(),
        Text => String::new(),
        Fixed(only) => format!("{only}, the only value left: leave it out"),
    })
}

/// The known name closest to `name`, when it is close.
fn nearest(name: &str) -> Option<&'static str> {
    let far = |a: &[u8], b: &[u8]| {
        let mut row: Vec<usize> = (0..=b.len()).collect();
        for (i, x) in a.iter().enumerate() {
            let mut left = std::mem::replace(&mut row[0], i + 1);
            for (j, y) in b.iter().enumerate() {
                let up = row[j + 1];
                row[j + 1] = (left + usize::from(x != y)).min(up + 1).min(row[j] + 1);
                left = up;
            }
        }
        row[b.len()]
    };
    SETTINGS.iter().map(|s| (far(name.as_bytes(), s.name.as_bytes()), s.name)).min().filter(|m| m.0 <= 3).map(|m| m.1)
}

/// What is wrong with the variables `own` of the environment, alone or over `p`: names nothing reads, values they do not take, variables that do
/// nothing without another one, paths the preset waits for.
fn problems(own: &[(String, OsString)], p: Option<&Preset>, redact: bool) -> Vec<String> {
    let mut bad = Vec::new();
    let known = |n: &str| SETTINGS.binary_search_by_key(&n, |s| s.name).ok().map(|i| SETTINGS[i].kind);
    let get = |n: &str| pick(own.iter().find(|o| o.0 == n).map(|o| o.1.clone()), n, p);
    for (n, _) in own {
        let Some(kind) = known(n) else {
            if redact {
                bad.push("unknown ASTRAL_* setting".into());
            } else {
                bad.push(format!("{n}: nothing reads it{}", nearest(n).map_or(String::new(), |k| format!(" (did you mean {k}?)"))));
            }
            continue;
        };
        // An empty one over a preset takes its value away; else its reader sees it.
        let v = match get(n) {
            Some(v) => v,
            None if matches!(kind, Fixed(_)) => OsString::new(),
            None => continue,
        };
        match v.to_str().map(|v| (v, takes(kind, v))) {
            Some((_, Ok(()))) => {}
            Some((_, Err(want))) if redact => bad.push(format!("{n}: {want}")),
            Some((v, Err(want))) => bad.push(format!("{n}={v}: {want}")),
            None => bad.push(format!("{n}: not UTF-8")),
        }
    }
    let on = |n: &str| get(n).is_some_and(|v| !v.is_empty() && v != "0");
    // One session, and no lead, are what there is without the variable.
    let asks = |n: &str| on(n) && !(n == "ASTRAL_Q4_SESSIONS" && get(n).is_some_and(|v| v == "1"));
    bad.extend(NEEDS.iter().filter(|(n, needed)| asks(n) && !asks(needed)).map(|(n, needed)| format!("{n} does nothing without {needed}")));
    if get("ASTRAL_Q4_HEAD").is_some_and(|v| v == "hybrid") && get("ASTRAL_Q4_DRAFT_VOCAB").is_none_or(|v| v.is_empty()) {
        bad.push("ASTRAL_Q4_HEAD=hybrid needs ASTRAL_Q4_DRAFT_VOCAB (build one with `astral build-draft-vocab`, or set ASTRAL_Q4_HEAD=nvfp4)".into());
    }
    if on("ASTRAL_Q4_HC_Q8") && on("ASTRAL_Q4_PF_F16S") {
        bad.push("ASTRAL_Q4_HC_Q8=1 requires ASTRAL_Q4_PF_F16S=0".into());
    }
    if let Some(p) = p {
        bad.extend(p.given.iter().filter(|n| !on(n)).map(|n| format!("{n}: preset {p} takes it from the environment")));
    }
    bad
}

/// The ASTRAL_* variables of the process's environment, sorted.
fn own() -> Vec<(String, OsString)> {
    let mut v: Vec<_> = std::env::vars_os().filter_map(|(n, v)| Some((n.into_string().ok()?, v))).filter(|(n, _)| n.starts_with("ASTRAL_")).collect();
    v.sort();
    v
}

/// Checks the environment over the preset in use, all of it at once. What to report at the start: the preset, and what the environment
/// changes in it.
pub fn check() -> Result<String> {
    checked_startup(&own(), USED.get().copied(), false)
}

fn checked_startup(own: &[(String, OsString)], p: Option<&Preset>, redact: bool) -> Result<String> {
    let bad = problems(own, p, redact);
    if !bad.is_empty() {
        return Err(AstralError::Invalid(format!("the environment's settings:\n  {}", bad.join("\n  "))));
    }
    let Some(p) = p else { return Ok(format!("no preset, {} settings from the environment", own.len())) };
    let changed: Vec<String> = own
        .iter()
        .filter(|(n, v)| !p.given.contains(&n.as_str()) && pick(None, n, Some(p)).as_ref() != Some(v))
        .map(|(n, v)| match SETTINGS.binary_search_by_key(&n.as_str(), |s| s.name).map(|i| SETTINGS[i].kind) {
            Ok(File | Text) => n.clone(),
            Ok(Set) if redact => n.clone(),
            _ => format!("{n}={}", v.to_string_lossy()),
        })
        .collect();
    Ok(format!("preset {p}{}", if changed.is_empty() { String::new() } else { format!(", from the environment: {}", changed.join(" ")) }))
}

/// Validated inputs to the settings readers, before model- and device-dependent defaults.
/// A removed preset value is null. Absent names have no value in either source.
pub struct CheckedSettings {
    pub startup: String,
    pub values: BTreeMap<&'static str, Option<String>>,
}

/// Use the same environment snapshot, preset and validation as [`check`]. Only closed
/// vocabularies and numbers may appear verbatim in an export or its diagnostics.
pub fn check_for_export() -> Result<CheckedSettings> {
    let (own, p) = (own(), USED.get().copied());
    let startup = checked_startup(&own, p, true)?;
    let mut values = BTreeMap::new();
    for setting in SETTINGS {
        let (name, kind) = (setting.name, setting.kind);
        let supplied = own.iter().find(|o| o.0 == name).map(|o| o.1.clone());
        let Some(v) = pick(supplied, name, p) else {
            if pick(None, name, p).is_some() {
                values.insert(name, None);
            }
            continue;
        };
        let v = v.to_str().expect("validated setting");
        let safe = match kind {
            Flag | Num(..) | Real(..) | One(_) | Fixed(_) => v,
            Set => "1",
            File => "<file>",
            Text if v.is_empty() => "<empty>",
            Text if matches!(name, "ASTRAL_Q4_DENSE_KEEP" | "ASTRAL_Q4_DENSE_LOW") && v.split(',').all(|s| matches!(s, "lm_head" | "gdn" | "qsa" | "shared" | "ple")) => v,
            Text if name == "ASTRAL_Q4_DRAFT_NB" && v.parse::<usize>().is_ok() => v,
            Text => "<redacted>",
        };
        values.insert(name, Some(safe.to_owned()));
    }
    Ok(CheckedSettings { startup, values })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::Path;

    fn env(v: &[(&str, &str)]) -> Vec<(String, OsString)> {
        v.iter().map(|(n, v)| (n.to_string(), OsString::from(v))).collect()
    }

    fn problems(own: &[(String, OsString)], p: Option<&Preset>) -> Vec<String> {
        super::problems(own, p, false)
    }

    fn sources(dir: &Path, f: &mut dyn FnMut(&Path, &str)) {
        for e in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
            if e.is_dir() {
                sources(&e, f);
            } else if e.extension().is_some_and(|x| x == "rs") {
                f(&e, &std::fs::read_to_string(&e).unwrap());
            }
        }
    }

    #[test]
    fn the_table_names_what_the_sources_read_and_nothing_else() {
        let mut read = BTreeSet::new();
        sources(&Path::new(env!("CARGO_MANIFEST_DIR")).join(".."), &mut |path, text| {
            if path.ends_with("core/src/settings.rs") {
                return;
            }
            let build = path.ends_with("build.rs");
            for l in text.lines().filter(|l| !l.trim_start().starts_with("//")) {
                assert!(build || !l.contains("env::var(\"ASTRAL_") && !l.contains("env::var_os(\"ASTRAL_"), "{}: {l}\nread it with astral_core::settings", path.display());
                for part in l.split("\"ASTRAL_").skip(1) {
                    let n = part.split('"').next().unwrap();
                    if n.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_') {
                        read.insert(format!("ASTRAL_{n}"));
                    }
                }
            }
        });
        let table: BTreeSet<String> = SETTINGS.iter().map(|s| s.name.to_string()).collect();
        let live: BTreeSet<String> = SETTINGS.iter().filter(|s| !matches!(s.kind, Fixed(_))).map(|s| s.name.to_string()).collect();
        assert_eq!(read.difference(&table).collect::<Vec<_>>(), Vec::<&String>::new(), "read, not in SETTINGS");
        assert_eq!(live.difference(&read).collect::<Vec<_>>(), Vec::<&String>::new(), "in SETTINGS, read nowhere");
        assert!(SETTINGS.is_sorted_by(|a, b| a.name < b.name));
    }

    #[test]
    fn presets_hold_together() {
        for p in PRESETS {
            assert!(p.values.is_sorted_by(|a, b| a.0 < b.0), "{p}");
            let mut all = p.values.to_vec();
            all.push(("ASTRAL_Q4_DRAFT_VOCAB", "Cargo.toml"));
            all.extend(p.given.iter().map(|&n| (n, "/")));
            assert_eq!(problems(&env(&all), None), Vec::<String>::new(), "{p}");
            assert_eq!(problems(&env(&all[p.values.len()..]), Some(p)), Vec::<String>::new(), "{p}");
            assert_eq!(problems(&[], Some(p)).len(), p.given.len() + 1);
        }
    }

    /// docs/configuration/qwen4_settings.md has one row for every ASTRAL_Q4_* variable, with the newest preset's value; a fixed one has the
    /// same value in every preset.
    #[test]
    fn the_page_of_qwen4_settings_matches_the_table() {
        let page = include_str!("../../../docs/configuration/qwen4_settings.md");
        let (mut role, mut rows) = ("", Vec::new());
        for l in page.lines() {
            if let Some(h) = l.strip_prefix("## ") {
                role = h;
            } else if let Some(r) = l.strip_prefix("| `") {
                let c: Vec<&str> = r.split('|').map(|c| c.trim().trim_matches('`')).collect();
                assert!(c.len() == 4 && !c[2].is_empty(), "{l}");
                rows.push((format!("ASTRAL_Q4_{}", c[0]), role, c[1]));
            }
        }
        rows.sort();
        let value = |p: &Preset, n: &str| p.values.iter().find(|v| v.0 == n).map_or("", |v| v.1);
        let table: Vec<&str> = SETTINGS.iter().map(|s| s.name).filter(|n| n.starts_with("ASTRAL_Q4_")).collect();
        assert_eq!(rows.iter().map(|r| r.0.as_str()).collect::<Vec<_>>(), table);
        for (n, role, v) in &rows {
            assert!(["Deploy", "Rollback", "Diagnose", "Fixed"].contains(role), "{n}: {role}");
            assert_eq!(*v, value(PRESETS.last().unwrap(), n), "{n}");
            let entry = SETTINGS.iter().find(|s| s.name == n).unwrap();
            assert_eq!(entry.role.name(), *role, "{n} role mismatch with docs/configuration/qwen4_settings.md");
            assert!(!matches!(entry.kind, Fixed(only) if *role != "Fixed" || only != *v), "{n}");
            assert!(*role != "Fixed" || PRESETS.iter().all(|p| value(p, n) == *v), "{n} is not fixed");
        }
    }

    #[test]
    fn kind_display_formats_all_variants_human_readably() {
        assert_eq!(Flag.to_string(), "0 or 1");
        assert_eq!(Set.to_string(), "any value enables");
        assert_eq!(Num(1, ANY).to_string(), "integer >= 1");
        assert_eq!(Num(0, 1024).to_string(), "integer 0..=1024");
        assert_eq!(Real(0.0, 1.0).to_string(), "float 0.0..=1.0");
        assert_eq!(Real(0.05, 2.0).to_string(), "float 0.05..=2.0");
        assert_eq!(One(&["0", "2", "4", "5"]).to_string(), "one of: 0, 2, 4, 5");
        assert_eq!(File.to_string(), "existing file or dir");
        assert_eq!(Text.to_string(), "text");
        assert_eq!(Fixed("1").to_string(), "fixed: 1");
    }

    #[test]
    fn settings_have_non_empty_descriptions_and_valid_roles() {
        for entry in SETTINGS {
            assert!(!entry.description.trim().is_empty(), "{} missing description", entry.name);
            assert!(!entry.description.contains('\n'), "{} description must be one line", entry.name);
            assert_eq!(Role::parse(entry.role.name()), Some(entry.role));
            assert_eq!(Role::parse(entry.role.slug()), Some(entry.role));
        }
        assert_eq!(Role::parse("DEPLOY"), Some(Role::Deploy));
        assert_eq!(Role::parse("unknown"), None);
    }

    #[test]
    fn presets_have_summaries_and_single_default_per_name() {
        for p in PRESETS {
            assert!(!p.summary.trim().is_empty(), "{p} missing summary");
            assert!(!p.summary.contains('\n'), "{p} summary must be one line");
        }
        let defaults: Vec<String> = PRESETS.iter().filter(|p| is_default_preset(p)).map(ToString::to_string).collect();
        assert_eq!(defaults, vec!["qwen4-rtx4090@3"]);
    }

    /// A published version's values are what was measured: change them in a new version.
    #[test]
    fn published_presets_do_not_change() {
        let sum = |p: &Preset| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in format!("{:?} {:?} {} {}", p.values, p.given, p.ctx, p.tmax).bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
            format!("{p} {h:016x}")
        };
        assert_eq!(PRESETS.iter().map(sum).collect::<Vec<_>>(), ["qwen4-rtx4090@1 50a3b0550c2c0487", "qwen4-rtx4090@2 283916180ec4ece3", "qwen4-rtx4090@3 eff28d959cdbe4ef"]);
    }

    #[test]
    fn the_environment_goes_before_the_preset_and_an_empty_variable_takes_it_away() {
        let p = Some(preset("qwen4-rtx4090@1").unwrap());
        let s = |v: Option<OsString>| v.map(|v| v.into_string().unwrap());
        assert_eq!(s(pick(None, "ASTRAL_Q4_SESSIONS", p)).as_deref(), Some("4"));
        assert_eq!(s(pick(Some("2".into()), "ASTRAL_Q4_SESSIONS", p)).as_deref(), Some("2"));
        assert_eq!(pick(Some("".into()), "ASTRAL_Q4_SESSIONS", p), None);
        assert_eq!(pick(None, "ASTRAL_Q4_HC_Q8", p), None);
        assert_eq!(s(pick(Some("".into()), "ASTRAL_Q4_SESSIONS", None)).as_deref(), Some(""), "without a preset as the process has it");
        assert!(preset("qwen4-rtx4090@99").is_err() && preset("h100").is_err());
    }

    #[test]
    fn pf_last_state_is_opt_in_and_requires_no_intermediate_logits() {
        let p = preset("qwen4-rtx4090@1").unwrap();
        assert_eq!(pick(None, "ASTRAL_Q4_PF_LAST_STATE", Some(p)), None);
        let enabled = ("ASTRAL_Q4_PF_LAST_STATE", "1");
        let bad = problems(&env(&[enabled]), None);
        assert_eq!(bad, ["ASTRAL_Q4_PF_LAST_STATE does nothing without ASTRAL_Q4_PF_NL0"]);
        assert!(problems(&env(&[enabled, ("ASTRAL_Q4_PF_NL0", "1")]), None).is_empty());
        assert!(problems(&env(&[("ASTRAL_Q4_PF_LAST_STATE", "0")]), None).is_empty());
    }

    #[test]
    fn head_and_stream_dependencies_follow_overrides() {
        let p = Some(preset("qwen4-rtx4090@1").unwrap());
        let mut vars = env(&[("ASTRAL_Q4_EXPERTS_GGUF", "/"), ("ASTRAL_Q4_OVERLAY", "/")]);
        let missing = problems(&vars, p);
        assert!(missing.iter().any(|e| e.contains("DRAFT_VOCAB") && e.contains("astral build-draft-vocab") && e.contains("ASTRAL_Q4_HEAD=nvfp4")));
        for head in ["dense", "nvfp4"] {
            vars.push(("ASTRAL_Q4_HEAD".into(), head.into()));
            assert!(problems(&vars, p).is_empty());
            vars.pop();
        }
        vars.push(("ASTRAL_Q4_DRAFT_VOCAB".into(), "Cargo.toml".into()));
        vars.push(("ASTRAL_Q4_HC_Q8".into(), "1".into()));
        assert!(problems(&vars, p).iter().any(|e| e.contains("PF_F16S")));
        vars.push(("ASTRAL_Q4_PF_F16S".into(), "0".into()));
        assert!(problems(&vars, p).is_empty());
    }

    #[test]
    fn a_fixed_variable_takes_its_value_and_no_other() {
        let p = preset("qwen4-rtx4090@1").unwrap();
        let own = |v| env(&[("ASTRAL_Q4_EXPERTS_GGUF", "/"), ("ASTRAL_Q4_HC_MMA", v), ("ASTRAL_Q4_HEAD", "nvfp4"), ("ASTRAL_Q4_OVERLAY", "/")]);
        assert_eq!(problems(&own("1"), Some(p)), Vec::<String>::new());
        for v in ["0", ""] {
            assert_eq!(problems(&own(v), Some(p)), [format!("ASTRAL_Q4_HC_MMA={v}: 1, the only value left: leave it out")]);
        }
    }

    #[test]
    fn wrong_names_values_and_combinations_are_all_reported() {
        let bad = problems(&env(&[("ASTRAL_Q4_SESSION", "4"), ("ASTRAL_Q4_PAR", "yes"), ("ASTRAL_NO_GRAPH", "0"), ("ASTRAL_Q4_MERGE", "8"), ("ASTRAL_Q4_OVERLAY", "/no/such/place")]), None);
        assert_eq!(bad.len(), 6, "{bad:?}");
        assert!(bad[0].contains("did you mean ASTRAL_Q4_SESSIONS?"), "{}", bad[0]);
        assert!(problems(&env(&[("ASTRAL_Q4_SESSIONS", "1"), ("ASTRAL_Q4_KV", "fp8"), ("ASTRAL_Q4_DRAFT_FLOOR", "0.35")]), None).is_empty());
        let p = preset("qwen4-rtx4090@1").unwrap();
        let own = env(&[("ASTRAL_Q4_LAZY", ""), ("ASTRAL_Q4_EXPERTS_GGUF", "/"), ("ASTRAL_Q4_OVERLAY", "/")]);
        assert!(problems(&own, Some(p)).iter().any(|b| b == "ASTRAL_Q4_MERGE does nothing without ASTRAL_Q4_LAZY"));
    }
}
