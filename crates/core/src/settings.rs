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

const ANY: u64 = u64::MAX;
/// Most MiB a size may ask for.
const MIB: u64 = 1 << 24;

/// Every variable the workspace reads, sorted (a test compares it with the sources).
pub const SETTINGS: &[(&str, Kind)] = &[
    ("ASTRAL_ALLOWED_HOSTS", Text),
    ("ASTRAL_ATTN_F16ACC", Flag),
    ("ASTRAL_ATTN_Q", Text),
    ("ASTRAL_ATTN_QK", Flag),
    ("ASTRAL_ATTN_ROWS", Text),
    ("ASTRAL_ATTN_SIMPLE", Set),
    ("ASTRAL_ATTN_SPLIT_PREFILL", Set),
    ("ASTRAL_ATT_SPLITS", Text),
    ("ASTRAL_BODIES_MIB", Num(1, MIB)),
    ("ASTRAL_CACHE_PER_CLIENT", Flag),
    ("ASTRAL_CARVEOUT", Text),
    ("ASTRAL_CLAMP_MAX_TOKENS", Flag),
    ("ASTRAL_CLIENT_READS", Num(1, ANY)),
    ("ASTRAL_CLIENT_REQUESTS", Num(1, ANY)),
    ("ASTRAL_CODEX_CATALOG", File),
    ("ASTRAL_CORS_ALLOWED_ORIGINS", Text),
    ("ASTRAL_CTX", Text),
    ("ASTRAL_CUDA_ARCHS", Text),
    ("ASTRAL_DECODE_DP4A", Set),
    ("ASTRAL_DECODE_LEGACY", Set),
    ("ASTRAL_DF2_C1K", Text),
    ("ASTRAL_DRAFT_HEAD_FP4", Set),
    ("ASTRAL_DRAFT_KV_F32", Set),
    ("ASTRAL_DRAFT_KV_FULL", Set),
    ("ASTRAL_DRAIN_FILE", Text),
    ("ASTRAL_DUMP_CONTEXT", Text),
    ("ASTRAL_DUMP_FIRST", Text),
    ("ASTRAL_DUMP_KINDS", Text),
    ("ASTRAL_DUMP_PREFILL", Set),
    ("ASTRAL_DUMP_VERIFY_ALL_ROWS", Set),
    ("ASTRAL_EAGER_DIAG", Text),
    ("ASTRAL_F16ACC", Set),
    ("ASTRAL_GDN_R8", Flag),
    ("ASTRAL_GDN_R8U", One(&["0", "2", "4", "5"])),
    ("ASTRAL_GDN_R8V", Flag),
    ("ASTRAL_GDN_RECUR", Set),
    ("ASTRAL_GEMM_F32", Flag),
    ("ASTRAL_GEMV_R", Text),
    ("ASTRAL_GEMV_V1", Set),
    ("ASTRAL_GPU_GREEDY", Flag),
    ("ASTRAL_HC_TILE", Flag),
    ("ASTRAL_HOST_MOE_GROUP", Set),
    ("ASTRAL_IGNORE_EOS", Flag),
    ("ASTRAL_INK_PREFIX", Num(0, 64)),
    ("ASTRAL_KV8", Set),
    ("ASTRAL_LM_HEAD_Q8", Set),
    ("ASTRAL_LS_DIAG", Set),
    ("ASTRAL_LS_GEN", Text),
    ("ASTRAL_MAX_BODY_MIB", Num(1, MIB)),
    ("ASTRAL_MAX_OUTPUT_TOKENS", Num(1, ANY)),
    ("ASTRAL_MAX_REQUEST_SECONDS", Num(1, ANY)),
    ("ASTRAL_MMA4", Set),
    ("ASTRAL_MMA_BLOCKS_PER_SM", Num(1, ANY)),
    ("ASTRAL_MMA_INT8", Set),
    ("ASTRAL_MMA_V1", Set),
    ("ASTRAL_MMA_V3", Set),
    ("ASTRAL_MMA_VARIANT", Text),
    ("ASTRAL_MOE_GROUP", Flag),
    ("ASTRAL_MOE_MMA4", Flag),
    ("ASTRAL_MOE_SITU_FUSE", Flag),
    ("ASTRAL_MOE_SORT", Flag),
    ("ASTRAL_MX_VIA_NVFP4", Set),
    ("ASTRAL_MX_WR", Text),
    ("ASTRAL_NO_ADD_RMS", Set),
    ("ASTRAL_NO_BATCH_CTRL", Set),
    ("ASTRAL_NO_FRAG", Set),
    ("ASTRAL_NO_FUSE_MIX", Set),
    ("ASTRAL_NO_FUSE_ROUTER", Set),
    ("ASTRAL_NO_GRAPH", Set),
    ("ASTRAL_NO_PREFILL", Set),
    ("ASTRAL_NO_SPLITK", Set),
    ("ASTRAL_NO_SWA_RING", Set),
    ("ASTRAL_NO_WGMMA", Set),
    ("ASTRAL_NVCC_DEFINES", Text),
    ("ASTRAL_NVFP4_ITEMS1", Flag),
    ("ASTRAL_P1_PREFILL", One(&["0", "dense", "moe", "all"])),
    ("ASTRAL_PASSES", Text),
    ("ASTRAL_PDL", Flag),
    ("ASTRAL_PREFILL_DP4A", Set),
    ("ASTRAL_PREFILL_EAGER", Set),
    ("ASTRAL_PREFILL_LOG", Set),
    ("ASTRAL_PREFILL_PDL", Set),
    ("ASTRAL_PREFILL_REUSE", Flag),
    ("ASTRAL_PROF_PHASES", Text),
    ("ASTRAL_PROF_ROUTE_IDS", Flag),
    ("ASTRAL_PROF_VERIFY", Text),
    ("ASTRAL_Q4_AHEAD", Num(0, 1024)),
    ("ASTRAL_Q4_AHEAD_MB", Num(1, 1024)),
    ("ASTRAL_Q4_AHEAD_UP", Flag),
    ("ASTRAL_Q4_AHEAD_V", Num(0, 1024)),
    ("ASTRAL_Q4_AHEAD_VMAX", Num(1, 16)),
    ("ASTRAL_Q4_ARENA", Flag),
    ("ASTRAL_Q4_ARGMAX_MB", Flag),
    ("ASTRAL_Q4_ATTN_FUSE", Fixed("1")),
    ("ASTRAL_Q4_ATTN_KV1", Flag),
    ("ASTRAL_Q4_ATTN_MMA", Flag),
    ("ASTRAL_Q4_ATTN_NS", Num(1, 64)),
    ("ASTRAL_Q4_ATTN_SHARE", Flag),
    ("ASTRAL_Q4_ATTN_VT", Num(0, 3)),
    ("ASTRAL_Q4_BF16_L", Flag),
    ("ASTRAL_Q4_BF16_M", Flag),
    ("ASTRAL_Q4_BF16_MW", Num(0, 4)),
    ("ASTRAL_Q4_BF16_TC_MIN", Num(1, 64)),
    ("ASTRAL_Q4_CAND_AHEAD", Fixed("1")),
    ("ASTRAL_Q4_COMB_INJ", Fixed("1")),
    ("ASTRAL_Q4_COMB_RMS", Flag),
    ("ASTRAL_Q4_DEFAULT_SAMPLING", Flag),
    ("ASTRAL_Q4_DENSE", One(&["bf16", "q8"])),
    ("ASTRAL_Q4_DENSE_KEEP", Text),
    ("ASTRAL_Q4_DENSE_LOW", Text),
    ("ASTRAL_Q4_DENSE_LOW_MAX", Num(1, 127)),
    ("ASTRAL_Q4_DENSE_MMA", One(&["tf32", "f16"])),
    ("ASTRAL_Q4_DENSE_Q6", Flag),
    ("ASTRAL_Q4_DENSE_S8", Flag),
    ("ASTRAL_Q4_DENSE_TC_MIN", Num(1, 64)),
    ("ASTRAL_Q4_DFEED_LAST", Flag),
    ("ASTRAL_Q4_DFEED_TAIL", Fixed("1")),
    ("ASTRAL_Q4_DRAFT", One(&["bf16", "q8", "q6"])),
    ("ASTRAL_Q4_DRAFT_ATTN2", Flag),
    ("ASTRAL_Q4_DRAFT_ATTN_TC", Fixed("1")),
    ("ASTRAL_Q4_DRAFT_FLOOR", Real(0.0, 1.0)),
    ("ASTRAL_Q4_DRAFT_FUSE", Fixed("1")),
    ("ASTRAL_Q4_DRAFT_NB", Text),
    ("ASTRAL_Q4_DRAFT_PAR", Fixed("1")),
    ("ASTRAL_Q4_DRAFT_TAIL", One(&["off", "one", "fb"])),
    ("ASTRAL_Q4_DRAFT_TEMP", Real(0.05, 2.0)),
    ("ASTRAL_Q4_DRAFT_VOCAB", File),
    ("ASTRAL_Q4_DROP_LOAD_CACHE", Flag),
    ("ASTRAL_Q4_EXPERTS_GGUF", File),
    ("ASTRAL_Q4_FAST_SMALL", Flag),
    ("ASTRAL_Q4_GDN_FUSE", Fixed("1")),
    ("ASTRAL_Q4_GEMM_L", Flag),
    ("ASTRAL_Q4_GPU_SAMPLE", Flag),
    ("ASTRAL_Q4_GRAPH", Num(0, 2)),
    ("ASTRAL_Q4_HC_FUSE", Fixed("1")),
    ("ASTRAL_Q4_HC_IRMS", Fixed("1")),
    ("ASTRAL_Q4_HC_LAZY", Fixed("1")),
    ("ASTRAL_Q4_HC_MIX2", Flag),
    ("ASTRAL_Q4_HC_MIX64", Flag),
    ("ASTRAL_Q4_HC_MIX_TC", Num(1, 64)),
    ("ASTRAL_Q4_HC_MMA", Fixed("1")),
    ("ASTRAL_Q4_HC_Q8", Flag),
    ("ASTRAL_Q4_HEAD", One(&["dense", "nvfp4", "hybrid"])),
    ("ASTRAL_Q4_HOST_PARK", Num(0, MIB)),
    ("ASTRAL_Q4_HOST_PARK_AHEAD", Num(0, 1)),
    ("ASTRAL_Q4_HOST_PARK_FLOOR", Num(0, MIB)),
    ("ASTRAL_Q4_HOST_PARK_IDLE", Num(0, ANY)),
    ("ASTRAL_Q4_HOST_PARK_TTL", Num(0, ANY)),
    ("ASTRAL_Q4_IDX_FUSE", Fixed("1")),
    ("ASTRAL_Q4_IDX_G", Flag),
    ("ASTRAL_Q4_IDX_K16", Flag),
    ("ASTRAL_Q4_IDX_MMA", Flag),
    ("ASTRAL_Q4_IDX_ROWS", Flag),
    ("ASTRAL_Q4_IQ_DQ", Flag),
    ("ASTRAL_Q4_IQ_DQ3", Flag),
    ("ASTRAL_Q4_IQ_LB", Flag),
    ("ASTRAL_Q4_IQ_MMA", Flag),
    ("ASTRAL_Q4_IQ_MRX", Flag),
    ("ASTRAL_Q4_IQ_NO_F16", One(&["off", "qa", "qx", "both"])),
    ("ASTRAL_Q4_IQ_RAW", Flag),
    ("ASTRAL_Q4_IQ_S8", Flag),
    ("ASTRAL_Q4_IQ_SWQ", Fixed("1")),
    ("ASTRAL_Q4_IQ_T128", Flag),
    ("ASTRAL_Q4_IQ_W8", Flag),
    ("ASTRAL_Q4_KV", One(&["f16", "fp8"])),
    ("ASTRAL_Q4_KVPOOL", Num(0, MIB)),
    ("ASTRAL_Q4_KVPOOL_STATES", Num(2, 8)),
    ("ASTRAL_Q4_KVPOOL_WARM", Num(0, 7)),
    ("ASTRAL_Q4_LAZY", Flag),
    ("ASTRAL_Q4_LAZY_DRAFT", Flag),
    ("ASTRAL_Q4_LOOKUP", Num(2, 64)),
    ("ASTRAL_Q4_LOOKUP_MIN", Num(1, 64)),
    ("ASTRAL_Q4_MERGE", Num(0, 8)),
    ("ASTRAL_Q4_MERGE_SIDE", Num(1, 3)),
    ("ASTRAL_Q4_MIX_Q", Fixed("1")),
    ("ASTRAL_Q4_MOE_NOREP", Flag),
    ("ASTRAL_Q4_OVERLAY", File),
    ("ASTRAL_Q4_P1_ROUTER", Fixed("1")),
    ("ASTRAL_Q4_PAR", Flag),
    ("ASTRAL_Q4_PARK", Num(0, MIB)),
    ("ASTRAL_Q4_PARK_MIN", Num(1, ANY)),
    ("ASTRAL_Q4_PF_F16S", Flag),
    ("ASTRAL_Q4_PF_LAST_STATE", Flag),
    ("ASTRAL_Q4_PF_NL0", Flag),
    ("ASTRAL_Q4_PF_OVERLAP", Fixed("1")),
    ("ASTRAL_Q4_PLE_READERS", Num(1, 64)),
    ("ASTRAL_Q4_PLE_WARM", Flag),
    ("ASTRAL_Q4_PREFIX_FIRST", Flag),
    ("ASTRAL_Q4_PREFIX_MIN", Num(1, ANY)),
    ("ASTRAL_Q4_PREFIX_POOL", Num(0, 1024)),
    ("ASTRAL_Q4_PREQ", Fixed("1")),
    ("ASTRAL_Q4_PROFILE", Text),
    ("ASTRAL_Q4_Q6MMA_PIPE", Flag),
    ("ASTRAL_Q4_QSA_KEEP_ALL", Flag),
    ("ASTRAL_Q4_QX_SHARE", Fixed("1")),
    ("ASTRAL_Q4_REC_DIRECT", Fixed("1")),
    ("ASTRAL_Q4_REUSE", Flag),
    ("ASTRAL_Q4_REUSE_CK", Num(0, ANY)),
    ("ASTRAL_Q4_REUSE_END", Num(0, ANY)),
    ("ASTRAL_Q4_REUSE_END_IN", Flag),
    ("ASTRAL_Q4_REUSE_END_IN_MIN", Num(0, ANY)),
    ("ASTRAL_Q4_REUSE_TAIL", Num(0, 8)),
    ("ASTRAL_Q4_ROUTER_FUSE", Num(0, 2)),
    ("ASTRAL_Q4_ROUTE_LOG", Flag),
    ("ASTRAL_Q4_ROW_MAP", Flag),
    ("ASTRAL_Q4_S8_LW", One(&["0", "1", "2", "4", "5", "6"])),
    ("ASTRAL_Q4_S8_SC", Flag),
    ("ASTRAL_Q4_SAMPLE_SEL", Fixed("1")),
    ("ASTRAL_Q4_SCRATCH_ALIAS", Flag),
    ("ASTRAL_Q4_SESSIONS", Num(1, 4)),
    ("ASTRAL_Q4_SESSIONS_MOVE", Num(1, 256)),
    ("ASTRAL_Q4_SESSIONS_SHARE", Num(50, 90)),
    ("ASTRAL_Q4_SKIP_UNUSED_TAPS", Flag),
    ("ASTRAL_Q4_SNAP_BATCH", Fixed("1")),
    ("ASTRAL_Q4_SPARSE_G", Flag),
    ("ASTRAL_Q4_SPEC_SAMPLE", Flag),
    ("ASTRAL_Q4_SPEC_SAMPLE_LEAD", Num(0, 64)),
    ("ASTRAL_Q4_SWQ8", Fixed("1")),
    ("ASTRAL_Q4_THINKING_BUDGET", Num(1, ANY)),
    ("ASTRAL_Q4_TMAX", Num(1, 8192)),
    ("ASTRAL_Q4_TOK_CACHE", Flag),
    ("ASTRAL_Q4_TOK_CACHE_BYTES", Num(0, ANY)),
    ("ASTRAL_Q4_TOK_PAR", Flag),
    ("ASTRAL_Q4_TOK_PAR_MIN", Num(0, ANY)),
    ("ASTRAL_Q4_TOK_PREFIX", Flag),
    ("ASTRAL_Q4_TOK_TEST_JSON", Text),
    ("ASTRAL_Q4_TOK_TEST_TEXT", Text),
    ("ASTRAL_Q4_TOPK2", Flag),
    ("ASTRAL_Q4_TOPK3", Flag),
    ("ASTRAL_Q4_TOPK5", Flag),
    ("ASTRAL_Q4_TOPK_SEG", Flag),
    ("ASTRAL_Q8_MMA4", Flag),
    ("ASTRAL_Q8_MMA4_MIN", Text),
    ("ASTRAL_Q8_WARP_ROWS", One(&["1", "2", "4"])),
    ("ASTRAL_Q8_WARP_ROWS_MIN_N", Num(0, ANY)),
    ("ASTRAL_RECAPTURE", Set),
    ("ASTRAL_REQUEST_LOG", Text),
    ("ASTRAL_REQUEST_LOG_MIB", Num(1, MIB)),
    ("ASTRAL_REQUEST_LOG_ROUNDS", Flag),
    ("ASTRAL_REQUEST_LOG_TOKENS", Flag),
    ("ASTRAL_RESPONSES", Flag),
    ("ASTRAL_RESPONSES_MAX_OUTPUT", Num(1, ANY)),
    ("ASTRAL_SAMPLE", Text),
    ("ASTRAL_SCHED", Flag),
    ("ASTRAL_SELFTEST_ONLY", Text),
    ("ASTRAL_SGEMM2", Flag),
    ("ASTRAL_SHARED_ROWS", Set),
    ("ASTRAL_SHUTDOWN_TIMEOUT_SECONDS", Num(1, ANY)),
    ("ASTRAL_SIDE_BF16", Set),
    ("ASTRAL_SIM_SEEDS", Num(1, ANY)),
    ("ASTRAL_SMALL_DP4A", Set),
    ("ASTRAL_SMALL_MMA", Set),
    ("ASTRAL_SMALL_TC", Set),
    ("ASTRAL_SPEC_CHANCE", Flag),
    ("ASTRAL_SPEC_CHANCE_FROM", Text),
    ("ASTRAL_SPEC_DECAY", Text),
    ("ASTRAL_SPEC_FIXED", Text),
    ("ASTRAL_SPEC_FORCE", Text),
    ("ASTRAL_SPEC_GROW", Text),
    ("ASTRAL_SPEC_HASH", Flag),
    ("ASTRAL_SPEC_KMIN", Text),
    ("ASTRAL_SPEC_LOG", Text),
    ("ASTRAL_SPEC_LOG_PROPOSALS", Set),
    ("ASTRAL_SPEC_NO_CHECK", Set),
    ("ASTRAL_SPEC_POLICY", Text),
    ("ASTRAL_SPEC_PROFILE", Set),
    ("ASTRAL_SPEC_REPS", Text),
    ("ASTRAL_SPEC_SCORE_ROWS", Set),
    ("ASTRAL_SPEC_SHRINK", Text),
    ("ASTRAL_SPEC_TAU", Text),
    ("ASTRAL_STATE_COMMIT", Flag),
    ("ASTRAL_STEP_TIMING", Set),
    ("ASTRAL_T45_TAP", Set),
    ("ASTRAL_TAP_LAYER", Text),
    ("ASTRAL_TEST_CKPT", Text),
    ("ASTRAL_TEST_GGUF", Text),
    ("ASTRAL_TEST_TOKENIZER", Text),
    ("ASTRAL_TMAX", Text),
    ("ASTRAL_TOKENIZERS", Num(1, 1024)),
    ("ASTRAL_TOUCH", Text),
    ("ASTRAL_TRACE_FLOATS", Text),
    ("ASTRAL_TRACE_LENS", Flag),
    ("ASTRAL_TRACE_PREFILL", Set),
    ("ASTRAL_TRACE_SPARSE", Set),
    ("ASTRAL_TRACE_VALIDATE", Text),
    ("ASTRAL_TRUST_AUTH_CLIENT_KEY", Flag),
    ("ASTRAL_WARM_PREFILL", Text),
    ("ASTRAL_WGMMA1", Set),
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

/// Version 4: version 3 without the 23 retired `Kind::Fixed` shims; runtime behavior is identical to version 3.
const RTX4090_4: [(&str, &str); 97] = without(
    RTX4090_3,
    [
        "ASTRAL_Q4_ATTN_FUSE",
        "ASTRAL_Q4_CAND_AHEAD",
        "ASTRAL_Q4_COMB_INJ",
        "ASTRAL_Q4_DFEED_TAIL",
        "ASTRAL_Q4_DRAFT_ATTN_TC",
        "ASTRAL_Q4_DRAFT_FUSE",
        "ASTRAL_Q4_DRAFT_PAR",
        "ASTRAL_Q4_GDN_FUSE",
        "ASTRAL_Q4_HC_FUSE",
        "ASTRAL_Q4_HC_IRMS",
        "ASTRAL_Q4_HC_LAZY",
        "ASTRAL_Q4_HC_MMA",
        "ASTRAL_Q4_IDX_FUSE",
        "ASTRAL_Q4_IQ_SWQ",
        "ASTRAL_Q4_MIX_Q",
        "ASTRAL_Q4_P1_ROUTER",
        "ASTRAL_Q4_PF_OVERLAP",
        "ASTRAL_Q4_PREQ",
        "ASTRAL_Q4_QX_SHARE",
        "ASTRAL_Q4_REC_DIRECT",
        "ASTRAL_Q4_SAMPLE_SEL",
        "ASTRAL_Q4_SNAP_BATCH",
        "ASTRAL_Q4_SWQ8",
    ],
);

/// `old` without the sorted `drop` names.
const fn without<'a, const N: usize, const M: usize, const K: usize>(old: [(&'a str, &'a str); N], drop: [&'a str; M]) -> [(&'a str, &'a str); K] {
    assert!(K + M == N);
    let mut out = [("", ""); K];
    let (mut i, mut j, mut k) = (0, 0, 0);
    while i < N {
        if j < M && !before(old[i].0.as_bytes(), drop[j].as_bytes()) && !before(drop[j].as_bytes(), old[i].0.as_bytes()) {
            j += 1;
        } else {
            assert!(k < K);
            out[k] = old[i];
            k += 1;
        }
        i += 1;
    }
    assert!(j == M && k == K);
    out
}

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

pub const PRESETS: &[Preset] = &[rtx4090(1, &RTX4090_1), rtx4090(2, &RTX4090_2), rtx4090(3, &RTX4090_3), rtx4090(4, &RTX4090_4)];

const fn rtx4090(version: u32, values: &'static [(&'static str, &'static str)]) -> Preset {
    Preset { name: "qwen4-rtx4090", version, given: &["ASTRAL_Q4_EXPERTS_GGUF", "ASTRAL_Q4_OVERLAY"], ctx: 206_848, tmax: 4096, values }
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
    SETTINGS.iter().map(|s| (far(name.as_bytes(), s.0.as_bytes()), s.0)).min().filter(|m| m.0 <= 3).map(|m| m.1)
}

/// What is wrong with the variables `own` of the environment, alone or over `p`: names nothing reads, values they do not take, variables that do
/// nothing without another one, paths the preset waits for.
fn problems(own: &[(String, OsString)], p: Option<&Preset>, redact: bool) -> Vec<String> {
    let mut bad = Vec::new();
    let known = |n: &str| SETTINGS.binary_search_by_key(&n, |s| s.0).ok().map(|i| SETTINGS[i].1);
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
        .map(|(n, v)| match SETTINGS.binary_search_by_key(&n.as_str(), |s| s.0).map(|i| SETTINGS[i].1) {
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
    for &(name, kind) in SETTINGS {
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
        let table: BTreeSet<String> = SETTINGS.iter().map(|s| s.0.to_string()).collect();
        let live: BTreeSet<String> = SETTINGS.iter().filter(|s| !matches!(s.1, Fixed(_))).map(|s| s.0.to_string()).collect();
        assert_eq!(read.difference(&table).collect::<Vec<_>>(), Vec::<&String>::new(), "read, not in SETTINGS");
        assert_eq!(live.difference(&read).collect::<Vec<_>>(), Vec::<&String>::new(), "in SETTINGS, read nowhere");
        assert!(SETTINGS.is_sorted_by(|a, b| a.0 < b.0));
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

    /// docs/configuration/qwen4_settings.md has one row for every ASTRAL_Q4_* variable, with the newest preset's value; retired `Kind::Fixed`
    /// entries are absent from the newest preset, and other fixed rows keep the same value in every preset.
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
        let table: Vec<&str> = SETTINGS.iter().map(|s| s.0).filter(|n| n.starts_with("ASTRAL_Q4_")).collect();
        assert_eq!(rows.iter().map(|r| r.0.as_str()).collect::<Vec<_>>(), table);
        let latest = PRESETS.last().unwrap();
        for (n, role, v) in &rows {
            assert!(["Deploy", "Rollback", "Diagnose", "Fixed"].contains(role), "{n}: {role}");
            assert_eq!(*v, value(latest, n), "{n}");
            let kind = SETTINGS.iter().find(|s| s.0 == n).unwrap().1;
            if let Fixed(_) = kind {
                assert_eq!(*role, "Fixed", "{n}");
                assert!(v.is_empty(), "{n} is retired and must be absent from {latest}");
            } else {
                assert!(*role != "Fixed" || PRESETS.iter().all(|p| value(p, n) == *v), "{n} is not fixed");
            }
        }
    }

    /// Onboarding docs and the RTX 4090 launcher stay synchronized with the newest preset.
    #[test]
    fn onboarding_docs_and_launcher_match_latest_preset() {
        let latest = PRESETS.last().unwrap();
        let latest_id = latest.to_string();
        let latest_count = latest.values.len().to_string();
        let kvpool_raw = latest.values.iter().find(|(k, _)| *k == "ASTRAL_Q4_KVPOOL").unwrap().1;
        let kvpool_commas = kvpool_raw.as_bytes().rchunks(3).rev().map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join(",");
        let kvpool_mib = format!("{kvpool_commas} MiB");

        let docs = [
            ("README.md", include_str!("../../../README.md")),
            ("README.zh-CN.md", include_str!("../../../README.zh-CN.md")),
            ("docs/getting_started/quickstart.md", include_str!("../../../docs/getting_started/quickstart.md")),
            ("docs/getting_started/quickstart.zh-CN.md", include_str!("../../../docs/getting_started/quickstart.zh-CN.md")),
            ("examples/qwen4_rtx4090_serve.sh", include_str!("../../../examples/qwen4_rtx4090_serve.sh")),
        ];

        for (path, text) in docs {
            assert!(text.contains(&latest_id), "{path} must reference latest preset {latest_id}");
            assert!(text.contains(&kvpool_mib), "{path} must reference latest KV pool {kvpool_mib}");
            assert!(text.contains(&latest_count), "{path} must reference latest preset setting count {latest_count}");
        }

        for (path, text) in [("README.md", docs[0].1), ("README.zh-CN.md", docs[1].1)] {
            let settings_line = text.lines().find(|l| l.contains("astral settings qwen4-rtx4090")).unwrap_or_else(|| panic!("{path} missing astral settings example"));
            assert!(settings_line.contains(&latest_count), "{path} astral settings line must mention {latest_count}: {settings_line}");
            assert!(settings_line.contains(&latest_id), "{path} astral settings line must mention {latest_id}: {settings_line}");
        }

        let launcher = docs[4].1;
        assert!(launcher.contains("PRESET=${PRESET:-qwen4-rtx4090}"), "launcher must default PRESET to unversioned qwen4-rtx4090");
        assert!(launcher.contains("--preset \"$PRESET\""), "launcher must forward PRESET to astral serve-qwen4");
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
        assert_eq!(
            PRESETS.iter().map(sum).collect::<Vec<_>>(),
            ["qwen4-rtx4090@1 50a3b0550c2c0487", "qwen4-rtx4090@2 283916180ec4ece3", "qwen4-rtx4090@3 eff28d959cdbe4ef", "qwen4-rtx4090@4 d8341ca5501e37e3"]
        );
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
        let own = |v| env(&[("ASTRAL_Q4_EXPERTS_GGUF", "/"), ("ASTRAL_Q4_HC_MMA", v), ("ASTRAL_Q4_HEAD", "nvfp4"), ("ASTRAL_Q4_OVERLAY", "/")]);
        for name in ["qwen4-rtx4090@1", "qwen4-rtx4090@4"] {
            let p = preset(name).unwrap();
            assert_eq!(problems(&own("1"), Some(p)), Vec::<String>::new(), "{name}");
            for v in ["0", ""] {
                assert_eq!(problems(&own(v), Some(p)), [format!("ASTRAL_Q4_HC_MMA={v}: 1, the only value left: leave it out")], "{name}");
            }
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
