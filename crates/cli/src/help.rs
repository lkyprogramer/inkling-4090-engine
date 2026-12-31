// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Declarative command metadata and zero-dependency help formatting for `astral`.

use std::fmt::Write as _;

/// Unique identifier for every dispatched subcommand in `main.rs`.
///
/// Exhaustive matching on `CommandId` in `main.rs` guarantees that the dispatch
/// table and the help registry stay synchronized at compile time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CommandId {
    // Core commands
    Serve,
    ServeQwen4,
    BuildDraftVocab,
    Settings,
    Hw,
    Selftest,
    Version,

    // Diagnostics & generation (Dev)
    GgufInfo,
    Generate,
    QwenGenerate,
    SpecGenerate,
    Score,
    XmScore,

    // Qwen4 research (Dev)
    Qwen4Inspect,
    Qwen4Ref,
    Qwen4Gpu,
    Qwen4DraftAb,
    Qwen4LoopRef,
    Qwen4Txn,
    Qwen4Prof,
    Qwen4Spec,
    Qwen4Turns,
    Qwen4Mtp,
    Qwen4MtpRef,

    // Verification & comparison (Dev)
    VerifyEmbd,
    VerifyModel,
    DumpLogits,
    DumpFinalLogits,
    DumpVerifyLogits,
    Trace,
    CmpPrefill,
    LsDiag,
    T45Diff,
    PrefixCheck,

    // Kernel benchmarks (Dev)
    Kbench,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    Core,
    Dev,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Serving,
    Diagnostics,
    Qwen4Research,
    Verification,
    KernelBenchmarks,
}

impl Group {
    pub const ALL: &'static [Group] = &[Group::Serving, Group::Diagnostics, Group::Qwen4Research, Group::Verification, Group::KernelBenchmarks];

    pub const fn title(self) -> &'static str {
        match self {
            Group::Serving => "Serving",
            Group::Diagnostics => "Diagnostics",
            Group::Qwen4Research => "Qwen4 research",
            Group::Verification => "Verification",
            Group::KernelBenchmarks => "Kernel benchmarks",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FlagSpec {
    pub flag: &'static str,
    pub description: &'static str,
    pub default: Option<&'static str>,
}

#[derive(Clone, Copy, Debug)]
pub struct SubmodeSpec {
    pub name: &'static str,
    pub usage: &'static str,
    pub summary: &'static str,
}

#[derive(Clone, Copy, Debug)]
pub struct CommandSpec {
    pub id: CommandId,
    pub name: &'static str,
    pub category: Category,
    pub group: Group,
    pub summary: &'static str,
    pub usage: &'static str,
    pub notes: &'static str,
    pub flags: &'static [FlagSpec],
    pub submodes: &'static [SubmodeSpec],
}

const HELP_FLAG: FlagSpec = FlagSpec { flag: "-h, --help", description: "Print help for this command", default: None };

const SERVE_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--checkpoint <dir>", description: "Checkpoint directory for tokenizer and default DSpark draft", default: Some("<model> if directory") },
    FlagSpec { flag: "--draft <dir>", description: "Override draft directory (auto-detects DSpark and DFlash2 checkpoints)", default: Some("checkpoint dir") },
    FlagSpec { flag: "--draft-alt <dir>", description: "Alternate draft directory for long contexts", default: Some("none") },
    FlagSpec { flag: "--alt-from <n>", description: "Context length threshold to switch to --draft-alt", default: Some("4096") },
    FlagSpec { flag: "--no-draft", description: "Disable speculative decoding draft", default: None },
    FlagSpec { flag: "--k <n>", description: "Speculative draft length", default: Some("6") },
    FlagSpec { flag: "--host <addr>", description: "Bind address (0.0.0.0: every interface; there is no authentication)", default: Some("127.0.0.1") },
    FlagSpec { flag: "--port <port>", description: "Bind port", default: Some("8000") },
    FlagSpec { flag: "--ctx <n>", description: "Maximum context length in tokens", default: Some("8192") },
    FlagSpec { flag: "--name <model>", description: "Advertised OpenAI model name", default: Some("inkling-2-mini") },
    FlagSpec { flag: "--queue <n>", description: "Maximum bounded request queue size", default: Some("64") },
    FlagSpec { flag: "--shutdown-timeout <secs>", description: "Graceful shutdown drain timeout in seconds (overrides ASTRAL_SHUTDOWN_TIMEOUT_SECONDS)", default: Some("30") },
    FlagSpec { flag: "--cors-allow-origin <origin>", description: "Browser origin that may read responses (repeatable; none by default)", default: None },
    FlagSpec { flag: "--allowed-host <name>", description: "Name clients may address this server by, beside addresses and localhost (repeatable; * for any)", default: None },
    HELP_FLAG,
];

const SERVE_QWEN4_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--draft <dir>", description: "DFlash2 draft directory (mutually exclusive with --no-draft)", default: None },
    FlagSpec { flag: "--no-draft", description: "Serve without a speculative draft (mutually exclusive with --draft)", default: None },
    FlagSpec { flag: "--preset <name[@version]>", description: "A measured configuration for every ASTRAL_* variable the environment does not set (see astral settings)", default: None },
    FlagSpec { flag: "--print-settings", description: "Print resolved, redacted settings as JSON and exit before loading the model or starting the server", default: None },
    FlagSpec { flag: "--settings-out <file>", description: "Create a new file with the same pre-device JSON, then start the server (exclusive with --print-settings)", default: None },
    FlagSpec { flag: "--ctx <n>", description: "Maximum context length in tokens", default: Some("8192, or the preset's") },
    FlagSpec { flag: "--tmax <n>", description: "Maximum tokens per prefill/verify launch (1..=8192)", default: Some("128, or the preset's") },
    FlagSpec { flag: "--host <addr>", description: "Bind address (0.0.0.0: every interface; there is no authentication)", default: Some("127.0.0.1") },
    FlagSpec { flag: "--port <port>", description: "Bind port", default: Some("8000") },
    FlagSpec { flag: "--name <model>", description: "Advertised OpenAI model name", default: Some("qwen4-35b-a3b") },
    FlagSpec { flag: "--queue <n>", description: "Maximum bounded request queue size", default: Some("64") },
    FlagSpec { flag: "--shutdown-timeout <secs>", description: "Graceful shutdown drain timeout in seconds (overrides ASTRAL_SHUTDOWN_TIMEOUT_SECONDS)", default: Some("30") },
    FlagSpec { flag: "--cors-allow-origin <origin>", description: "Browser origin that may read responses (repeatable; none by default)", default: None },
    FlagSpec { flag: "--allowed-host <name>", description: "Name clients may address this server by, beside addresses and localhost (repeatable; * for any)", default: None },
    FlagSpec { flag: "--loop <dir>", description: "Looped-Qwen4 checkpoint directory (requires --no-draft)", default: None },
    FlagSpec { flag: "--passes <T>", description: "Number of loop passes with --loop", default: Some("checkpoint num_passes") },
    HELP_FLAG,
];

const BUILD_DRAFT_VOCAB_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--input <file>", description: "UTF-8 corpus text file to tokenize (repeatable; omitted reads piped stdin, '-' forces stdin even on a terminal)", default: Some("piped stdin") },
    FlagSpec { flag: "--out <file>", description: "Output file for newline-separated token IDs ('-' or omitted writes stdout)", default: Some("stdout") },
    FlagSpec { flag: "--limit <n>", description: "Maximum number of distinct token IDs to emit (at least 16)", default: Some("65536") },
    HELP_FLAG,
];

const SETTINGS_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--all", description: "Show presets and all ASTRAL_* settings across every role", default: None },
    FlagSpec { flag: "--presets", description: "Show only versioned presets and their summaries", default: None },
    FlagSpec { flag: "--role <role>", description: "Filter settings by role (deploy, runtime, rollback, diagnose, fixed, speculative, build; repeatable)", default: None },
    FlagSpec { flag: "--filter <text>", description: "Case-insensitive substring filter across setting names, types, roles, and descriptions", default: None },
    FlagSpec { flag: "--json", description: "Emit structured JSON output instead of plain text", default: None },
    HELP_FLAG,
];

const HW_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--bench", description: "Measure GPU memory bandwidth (reuses cached result for this GPU/driver/clocks)", default: None },
    FlagSpec { flag: "--bench-fresh", description: "Re-measure GPU memory bandwidth, ignoring any cached result", default: None },
    HELP_FLAG,
];

const HELP_ONLY_FLAGS: &[FlagSpec] = &[HELP_FLAG];

const GGUF_INFO_FLAGS: &[FlagSpec] = &[FlagSpec { flag: "--tensors", description: "List every tensor with its type and dimensions", default: None }, HELP_FLAG];

const QWEN4_INSPECT_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--capacity <a,b,...>", description: "Comma-separated context capacities to plan", default: Some("8192,32768,131072,204800") },
    FlagSpec { flag: "--chunk <n>", description: "Prefill chunk size for memory planning (defaults to the selected IQ preset's tmax)", default: Some("1024") },
    FlagSpec { flag: "--verify <k>", description: "Verify width for memory planning", default: Some("16") },
    FlagSpec { flag: "--iq-planes <preset|env>", description: "Report trunk IQ scratch decisions from headers only, using a preset or the environment", default: None },
    HELP_FLAG,
];

const QWEN4_REF_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--no-ple", description: "Drop the PLE layer (negative control)", default: None },
    FlagSpec { flag: "--layer <l>", description: "Run only layer l (requires --input)", default: None },
    FlagSpec { flag: "--input <file>", description: "Input streams f32 file for single-layer mode", default: None },
    HELP_FLAG,
];

const QWEN4_GPU_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--capacity <n>", description: "Session KV cache capacity in tokens", default: Some("8192") },
    FlagSpec { flag: "--teacher <ref out>", description: "Compare against CPU reference output prefix", default: None },
    FlagSpec { flag: "--generate <n>", description: "Greedy decode n tokens after prompt", default: Some("0") },
    FlagSpec { flag: "--dump-layers <a,b>", description: "Comma-separated layer indices to dump", default: None },
    FlagSpec { flag: "--tmax <n>", description: "Max tokens per launch when dumping layers", default: Some("128") },
    FlagSpec { flag: "--kept-only", description: "Dump only QSA kept blocks", default: None },
    FlagSpec { flag: "--loop <dir>", description: "Looped-Qwen4 checkpoint directory", default: None },
    FlagSpec { flag: "--passes <T>", description: "Number of loop passes with --loop", default: Some("checkpoint num_passes") },
    FlagSpec { flag: "--loop-fault <f>", description: "Inject loop fault control (rem, unfolded, norm, nomix, shared)", default: None },
    FlagSpec { flag: "--router", description: "Dump per-visit router logits", default: None },
    HELP_FLAG,
];

const QWEN4_DRAFT_AB_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--first <p>", description: "First anchor position (required)", default: None },
    FlagSpec { flag: "--step <s>", description: "Step between anchors", default: Some("1") },
    HELP_FLAG,
];

const QWEN4_LOOP_REF_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--passes <T>", description: "Number of loop passes", default: Some("checkpoint num_passes") },
    FlagSpec { flag: "--anchor-only", description: "Ablation: anchor-only loop execution", default: None },
    FlagSpec { flag: "--s-hat <m>", description: "Override s-hat mode", default: None },
    FlagSpec { flag: "--router", description: "Write per-visit router logits to <out>.router.f64", default: None },
    HELP_FLAG,
];

const QWEN4_TXN_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--capacity <n>", description: "Session capacity in tokens", default: Some("auto") },
    FlagSpec { flag: "--kmax <K>", description: "Maximum draft width to test", default: Some("7") },
    FlagSpec { flag: "--tail <n>", description: "Tail token count", default: Some("8") },
    FlagSpec { flag: "--arms <list>", description: "Comma-separated arms (txn,gdn,ple,replay,pass,overrun,hist)", default: Some("txn,gdn,ple,replay") },
    FlagSpec { flag: "--loop <dir>", description: "Looped-Qwen4 checkpoint directory", default: None },
    FlagSpec { flag: "--passes <T>", description: "Number of loop passes with --loop", default: Some("checkpoint num_passes") },
    FlagSpec { flag: "--state-commit", description: "Commit state-only instead of replay", default: None },
    HELP_FLAG,
];

const QWEN4_PROF_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--capacity <n>", description: "Session capacity in tokens", default: Some("auto") },
    FlagSpec { flag: "--decode <n>", description: "Decode steps to profile", default: Some("32") },
    FlagSpec { flag: "--verify <k,...>", description: "Comma-separated verify widths", default: Some("1,2,4,8") },
    FlagSpec { flag: "--reps <r>", description: "Repetitions per phase", default: Some("8") },
    FlagSpec { flag: "--gap-ms <g>", description: "Gap in milliseconds between phases", default: Some("300") },
    FlagSpec { flag: "--loop <dir>", description: "Looped-Qwen4 checkpoint directory", default: None },
    FlagSpec { flag: "--passes <T>", description: "Number of loop passes with --loop", default: Some("checkpoint num_passes") },
    FlagSpec { flag: "--draft <dir>", description: "DFlash2 draft directory", default: None },
    HELP_FLAG,
];

const QWEN4_SPEC_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--capacity <n>", description: "Session capacity in tokens", default: Some("auto") },
    FlagSpec { flag: "--tmax <n>", description: "Max tokens per launch", default: Some("128") },
    FlagSpec { flag: "--n <N>", description: "Tokens to generate", default: Some("192") },
    FlagSpec { flag: "--sweep <first>", description: "Sweep proposals at every anchor from <first>", default: None },
    FlagSpec { flag: "--depth <a,b>", description: "Comma-separated MTP draft depths", default: Some("3") },
    FlagSpec { flag: "--hnorm <list>", description: "Comma-separated MTP hidden norm modes (global,stream)", default: Some("global") },
    FlagSpec { flag: "--rotate <r>", description: "Prompt rotation offset", default: Some("0") },
    FlagSpec { flag: "--fresh-check <i,j>", description: "Positions for fresh-session check", default: None },
    HELP_FLAG,
];

const QWEN4_TURNS_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--turns <a,b,...>", description: "Comma-separated turn prefix lengths (required)", default: None },
    FlagSpec { flag: "--chain", description: "Chain generated tokens across turns", default: None },
    FlagSpec { flag: "--score", description: "Score reused turn text against cold prefill controls", default: None },
    FlagSpec { flag: "--capacity <n>", description: "Session capacity in tokens", default: Some("auto") },
    FlagSpec { flag: "--tmax <n>", description: "Max tokens per launch", default: Some("128") },
    FlagSpec { flag: "--n <N>", description: "Tokens to generate per turn", default: Some("128") },
    HELP_FLAG,
];

const QWEN4_MTP_FLAGS: &[FlagSpec] = &[
    FlagSpec { flag: "--depth <k>", description: "Number of MTP draft steps", default: Some("3") },
    FlagSpec { flag: "--hnorm <mode>", description: "Hidden norm mode (global or stream)", default: Some("global") },
    HELP_FLAG,
];

const QWEN4_MTP_REF_FLAGS: &[FlagSpec] = &[FlagSpec { flag: "--experts <mode>", description: "MTP expert precision (nvfp4 or bf16)", default: Some("nvfp4") }, HELP_FLAG];

pub const KBENCH_MODES: &[SubmodeSpec] = &[
    SubmodeSpec { name: "mxfp4-gemv", usage: "astral kbench mxfp4-gemv <n> <k> <b> [iters]", summary: "Time MXFP4 GEMV kernel (defaults: 16384 8192 1 50)" },
    SubmodeSpec { name: "mxfp4-mma", usage: "astral kbench mxfp4-mma <n> <k> <b> [iters]", summary: "Time MXFP4 MMA kernel (defaults: 16384 8192 1 50)" },
    SubmodeSpec { name: "mxfp4-mma-f16", usage: "astral kbench mxfp4-mma-f16 <n> <k> <b> [iters]", summary: "Time MXFP4 MMA FP16-activation kernel (defaults: 16384 8192 1 50)" },
    SubmodeSpec {
        name: "nvfp4-items",
        usage: "astral kbench nvfp4-items <n> <k> <x_rows> [iters] [rounds]",
        summary: "K25 decode expert GEMM: baseline vs one-row kernel (defaults: 2304 2304 1 200 5)",
    },
    SubmodeSpec {
        name: "bf16-shared",
        usage: "astral kbench bf16-shared [n] [k] [slots] [rows] [iters] [rounds]",
        summary: "PW-04 BF16 GEMV: warp-per-row vs shared-matrix (defaults: 248320 2048 8 8 20 5)",
    },
];

pub const COMMANDS: &[CommandSpec] = &[
    // --- Core commands (5) ---
    CommandSpec {
        id: CommandId::Serve,
        name: "serve",
        category: Category::Core,
        group: Group::Serving,
        summary: "Start the OpenAI-compatible server (Inkling 2 Mini / GGUF)",
        usage: "astral serve <model> [options]",
        notes: "<model> is a .gguf file or a safetensors checkpoint directory. When <model> is a .gguf file, --checkpoint <dir> is required for the tokenizer and DSpark draft.",
        flags: SERVE_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::ServeQwen4,
        name: "serve-qwen4",
        category: Category::Core,
        group: Group::Serving,
        summary: "Start the OpenAI-compatible server for Qwen4-35B-A3B",
        usage: "astral serve-qwen4 <dir> (--draft <dir> | --no-draft) [options]",
        notes: "<dir> is a Qwen4 checkpoint directory containing tokenizer-compat/tokenizer.json. Pass exactly one of --draft <dir> or --no-draft.",
        flags: SERVE_QWEN4_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::BuildDraftVocab,
        name: "build-draft-vocab",
        category: Category::Core,
        group: Group::Serving,
        summary: "Build a frequency-ranked draft vocabulary file for Qwen4 hybrid LM head",
        usage: "astral build-draft-vocab <dir> [--input <file>]... [--out <file>] [--limit <n>]",
        notes: "<dir> is a Qwen4 checkpoint directory containing tokenizer-compat/tokenizer.json. Reads UTF-8 text from --input file(s) or piped stdin (pass --input - to read from an interactive terminal) and writes at least 16 and at most --limit distinct valid token IDs.",
        flags: BUILD_DRAFT_VOCAB_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Settings,
        name: "settings",
        category: Category::Core,
        group: Group::Diagnostics,
        summary: "Inspect ASTRAL_* settings, roles, and versioned presets",
        usage: "astral settings [options] [<preset>[@version]]",
        notes: "With no arguments: lists presets (marking the default version) and operator-facing Deploy and Runtime settings.\nWith <preset>[@version]: prints sorted NAME=value assignments and required environment path comments.",
        flags: SETTINGS_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Hw,
        name: "hw",
        category: Category::Core,
        group: Group::Diagnostics,
        summary: "Detect GPU hardware and optionally benchmark memory bandwidth",
        usage: "astral hw [--bench | --bench-fresh]",
        notes: "Prints detected CUDA device properties and optional memory bandwidth measurement as JSON.",
        flags: HW_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Selftest,
        name: "selftest",
        category: Category::Core,
        group: Group::Diagnostics,
        summary: "Run GPU kernel self-tests against CPU references",
        usage: "astral selftest",
        notes: "Runs every built GPU kernel against its CPU reference on CUDA device 0.",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Version,
        name: "version",
        category: Category::Core,
        group: Group::Diagnostics,
        summary: "Print version, built CUDA architectures, and nvcc info",
        usage: "astral version",
        notes: "Aliases: --version, -V.",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    // --- Diagnostics & generation (Dev, 6) ---
    CommandSpec {
        id: CommandId::GgufInfo,
        name: "gguf-info",
        category: Category::Dev,
        group: Group::Diagnostics,
        summary: "Summarise model weights (metadata, types, layout)",
        usage: "astral gguf-info <model> [--tensors]",
        notes: "<model> is a .gguf file or a safetensors checkpoint directory.",
        flags: GGUF_INFO_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Generate,
        name: "generate",
        category: Category::Dev,
        group: Group::Diagnostics,
        summary: "Greedy decode n tokens and report tok/s",
        usage: "astral generate <model> <n> <ids...|@file>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::QwenGenerate,
        name: "qwen-generate",
        category: Category::Dev,
        group: Group::Diagnostics,
        summary: "Greedy decode n tokens on a Qwen3.5/3.8 safetensors directory",
        usage: "astral qwen-generate <dir> <n> <ids...>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::SpecGenerate,
        name: "spec-generate",
        category: Category::Dev,
        group: Group::Diagnostics,
        summary: "Greedy generation with DSpark speculative decoding vs plain decode",
        usage: "astral spec-generate <model> <checkpoint dir> <k> <n> <ids...|@file>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Score,
        name: "score",
        category: Category::Dev,
        group: Group::Diagnostics,
        summary: "Teacher-forced greedy picks and top-2 logit margins per token",
        usage: "astral score <model> <ids...|@file>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::XmScore,
        name: "xm-score",
        category: Category::Dev,
        group: Group::Diagnostics,
        summary: "XM-01 byte-window loss and timing with run receipts",
        usage: "astral xm-score <model> <jobs.jsonl> <out.jsonl>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    // --- Qwen4 research (Dev, 11) ---
    CommandSpec {
        id: CommandId::Qwen4Inspect,
        name: "qwen4-inspect",
        category: Category::Dev,
        group: Group::Qwen4Research,
        summary: "Inspect Qwen4 spec, tensor catalog, and memory plans (headers only)",
        usage: "astral qwen4-inspect <dir> [--capacity a,b] [--chunk n] [--verify k] [--iq-planes <preset|env>]",
        notes: "",
        flags: QWEN4_INSPECT_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Qwen4Ref,
        name: "qwen4-ref",
        category: Category::Dev,
        group: Group::Qwen4Research,
        summary: "Qwen4 CPU reference logits (f64, slow)",
        usage: "astral qwen4-ref <dir> <out> [--no-ple] [--layer l --input f] <ids...|@file>",
        notes: "",
        flags: QWEN4_REF_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Qwen4Gpu,
        name: "qwen4-gpu",
        category: Category::Dev,
        group: Group::Qwen4Research,
        summary: "Qwen4 GPU session trace (Q4-08, looped trunk, fault controls)",
        usage: "astral qwen4-gpu <dir> <out> [options] <ids...|@file>",
        notes: "",
        flags: QWEN4_GPU_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Qwen4DraftAb,
        name: "qwen4-draft-ab",
        category: Category::Dev,
        group: Group::Qwen4Research,
        summary: "Q4-11 DFlash2 tap A/B (CPU draft reference)",
        usage: "astral qwen4-draft-ab <target dir> <draft dir> <dump prefix> <out.json> --first p [--step s] <ids...|@file>",
        notes: "",
        flags: QWEN4_DRAFT_AB_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Qwen4LoopRef,
        name: "qwen4-loop-ref",
        category: Category::Dev,
        group: Group::Qwen4Research,
        summary: "LQ-R00 looped-trunk CPU reference (f64, slow)",
        usage: "astral qwen4-loop-ref <dir> <loop dir> <out> [--passes T] [--anchor-only] [--s-hat m] [--router] <ids...|@file>",
        notes: "",
        flags: QWEN4_LOOP_REF_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Qwen4Txn,
        name: "qwen4-txn",
        category: Category::Dev,
        group: Group::Qwen4Research,
        summary: "Q4-12 device state transaction matrix and fault controls",
        usage: "astral qwen4-txn <dir> <out> [options] <ids...|@file>",
        notes: "",
        flags: QWEN4_TXN_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Qwen4Prof,
        name: "qwen4-prof",
        category: Category::Dev,
        group: Group::Qwen4Research,
        summary: "LQ-P00 phase profiler timeline for Qwen4",
        usage: "astral qwen4-prof <dir> <out> [options] <ids...|@file>",
        notes: "",
        flags: QWEN4_PROF_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Qwen4Spec,
        name: "qwen4-spec",
        category: Category::Dev,
        group: Group::Qwen4Research,
        summary: "Q4-13 DFlash2 / native MTP greedy speculative decoding on GPU",
        usage: "astral qwen4-spec <dir> <draft dir | mtp | none> <out> [options] <ids...|@file>",
        notes: "",
        flags: QWEN4_SPEC_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Qwen4Turns,
        name: "qwen4-turns",
        category: Category::Dev,
        group: Group::Qwen4Research,
        summary: "Multi-turn prefix-cache reuse verification and timing for Qwen4",
        usage: "astral qwen4-turns <dir> <draft dir | none> <out> --turns a,b,... [options] <ids...|@file>",
        notes: "",
        flags: QWEN4_TURNS_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Qwen4Mtp,
        name: "qwen4-mtp",
        category: Category::Dev,
        group: Group::Qwen4Research,
        summary: "Q4-13M native MTP GPU trunk streams and draft logits",
        usage: "astral qwen4-mtp <dir> <out> [--depth k] [--hnorm global|stream] <ids...|@file>",
        notes: "",
        flags: QWEN4_MTP_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Qwen4MtpRef,
        name: "qwen4-mtp-ref",
        category: Category::Dev,
        group: Group::Qwen4Research,
        summary: "Q4-13M MTP CPU reference (f64) against GPU draft logits",
        usage: "astral qwen4-mtp-ref <dir> <gpu out> [--experts nvfp4|bf16]",
        notes: "",
        flags: QWEN4_MTP_REF_FLAGS,
        submodes: &[],
    },
    // --- Verification & comparison (Dev, 9) ---
    CommandSpec {
        id: CommandId::VerifyEmbd,
        name: "verify-embd",
        category: Category::Dev,
        group: Group::Verification,
        summary: "Match token_embd rows against a llama.cpp dump",
        usage: "astral verify-embd <file> <eval_callback.log>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::VerifyModel,
        name: "verify-model",
        category: Category::Dev,
        group: Group::Verification,
        summary: "Run golden prompt tokens and compare every layer slot against llama.cpp",
        usage: "astral verify-model <file> <eval_callback.log>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::DumpLogits,
        name: "dump-logits",
        category: Category::Dev,
        group: Group::Verification,
        summary: "Write log-probs in llama.cpp --kl-divergence-base format",
        usage: "astral dump-logits <model> <llama kld base> <out>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::DumpFinalLogits,
        name: "dump-final-logits",
        category: Category::Dev,
        group: Group::Verification,
        summary: "Dump step, prefill, and decode final logits for a manifest",
        usage: "astral dump-final-logits <model> <manifest> <out dir>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::DumpVerifyLogits,
        name: "dump-verify-logits",
        category: Category::Dev,
        group: Group::Verification,
        summary: "Dump logits of DSpark verify passes (requires ASTRAL_SPEC_FIXED=1)",
        usage: "astral dump-verify-logits <model> <checkpoint dir> <k> <manifest> <out dir>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::Trace,
        name: "trace",
        category: Category::Dev,
        group: Group::Verification,
        summary: "Read-only per-layer probes of the looped forward pass",
        usage: "astral trace <model> <manifest> <out dir>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::CmpPrefill,
        name: "cmp-prefill",
        category: Category::Dev,
        group: Group::Verification,
        summary: "Compare batched prefill logits vs token-by-token decode logits",
        usage: "astral cmp-prefill <model> <ids...|@file>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::LsDiag,
        name: "ls-diag",
        category: Category::Dev,
        group: Group::Verification,
        summary: "Per-pass early-exit agreement diagnostics for looped models",
        usage: "astral ls-diag <model> <first> <ids...|@file>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::T45Diff,
        name: "t45-diff",
        category: Category::Dev,
        group: Group::Verification,
        summary: "T45 decode vs verify layer-by-layer diff at one position",
        usage: "astral t45-diff <model> <p> <k> <ids...|@file>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    CommandSpec {
        id: CommandId::PrefixCheck,
        name: "prefix-check",
        category: Category::Dev,
        group: Group::Verification,
        summary: "Inkling prefix reuse vs cold prefill, bit for bit, over a synthetic conversation",
        usage: "astral prefix-check <model> <draft dir> <k> <n> <ids...|@file>",
        notes: "",
        flags: HELP_ONLY_FLAGS,
        submodes: &[],
    },
    // --- Kernel benchmarks (Dev, 1 command with 5 sub-modes) ---
    CommandSpec {
        id: CommandId::Kbench,
        name: "kbench",
        category: Category::Dev,
        group: Group::KernelBenchmarks,
        summary: "Microbenchmark and verify individual CUDA kernels",
        usage: "astral kbench <mode> [args...]",
        notes: "Run one of the five kernel benchmark modes listed below.",
        flags: HELP_ONLY_FLAGS,
        submodes: KBENCH_MODES,
    },
];

pub fn find_command(name: &str) -> Option<&'static CommandSpec> {
    COMMANDS.iter().find(|c| c.name == name)
}

pub fn is_help_flag(arg: &str) -> bool {
    arg == "--help" || arg == "-h"
}

/// Concise root help showing only the core commands (under 25 lines).
pub fn render_root_help() -> String {
    let mut out = String::new();
    writeln!(out, "astral {} — fast, lean LLM inference and OpenAI-compatible server", env!("CARGO_PKG_VERSION")).unwrap();
    writeln!(out).unwrap();
    writeln!(out, "Usage:").unwrap();
    writeln!(out, "  astral <command> [options]").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "Core commands:").unwrap();
    let width = COMMANDS.iter().filter(|c| c.category == Category::Core).map(|c| c.name.len()).max().unwrap_or(0) + 2;
    for cmd in COMMANDS.iter().filter(|c| c.category == Category::Core) {
        writeln!(out, "  {:<width$}{}", cmd.name, cmd.summary).unwrap();
    }
    writeln!(out).unwrap();
    writeln!(out, "Options:").unwrap();
    writeln!(out, "  -h, --help     Print this help message").unwrap();
    writeln!(out, "  -V, --version  Print version information").unwrap();
    writeln!(out).unwrap();
    writeln!(out, "Run 'astral <command> --help' or 'astral help <command>' for command options.").unwrap();
    writeln!(out, "Run 'astral help --all' to list all {} commands (including internal dev tools).", COMMANDS.len()).unwrap();
    out
}

/// Full grouped command listing for `astral help --all`.
pub fn render_all_help() -> String {
    let mut out = String::new();
    writeln!(out, "astral {} — all commands", env!("CARGO_PKG_VERSION")).unwrap();
    writeln!(out).unwrap();
    writeln!(out, "Usage: astral <command> [options]").unwrap();
    let width = COMMANDS.iter().map(|c| c.name.len()).max().unwrap_or(0) + 2;
    for &group in Group::ALL {
        writeln!(out).unwrap();
        writeln!(out, "{}:", group.title()).unwrap();
        for cmd in COMMANDS.iter().filter(|c| c.group == group) {
            writeln!(out, "  {:<width$}{}", cmd.name, cmd.summary).unwrap();
            if !cmd.submodes.is_empty() {
                for mode in cmd.submodes {
                    writeln!(out, "    {:<width$}{}", mode.name, mode.summary).unwrap();
                }
            }
        }
    }
    writeln!(out).unwrap();
    writeln!(out, "Run 'astral <command> --help' or 'astral help <command>' for detailed flags.").unwrap();
    out
}

/// Detailed help for a single command.
pub fn render_command_help(spec: &CommandSpec) -> String {
    let mut out = String::new();
    writeln!(out, "astral {} — {}", spec.name, spec.summary).unwrap();
    writeln!(out).unwrap();
    writeln!(out, "Usage:").unwrap();
    writeln!(out, "  {}", spec.usage).unwrap();
    if !spec.notes.is_empty() {
        writeln!(out).unwrap();
        writeln!(out, "{}", spec.notes).unwrap();
    }
    if !spec.submodes.is_empty() {
        writeln!(out).unwrap();
        writeln!(out, "Modes:").unwrap();
        let mwidth = spec.submodes.iter().map(|m| m.name.len()).max().unwrap_or(0) + 2;
        for mode in spec.submodes {
            writeln!(out, "  {:<mwidth$}{}", mode.name, mode.summary).unwrap();
            writeln!(out, "  {:<mwidth$}Usage: {}", "", mode.usage).unwrap();
        }
    }
    if !spec.flags.is_empty() {
        writeln!(out).unwrap();
        writeln!(out, "Options:").unwrap();
        let fwidth = spec.flags.iter().map(|f| f.flag.len()).max().unwrap_or(0) + 2;
        for flag in spec.flags {
            match flag.default {
                Some(def) => writeln!(out, "  {:<fwidth$}{} [default: {}]", flag.flag, flag.description, def).unwrap(),
                None => writeln!(out, "  {:<fwidth$}{}", flag.flag, flag.description).unwrap(),
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Every `CommandId` variant in the enum, verified exhaustively by the compiler.
    const ALL_COMMAND_IDS: &[CommandId] = &[
        CommandId::Serve,
        CommandId::ServeQwen4,
        CommandId::BuildDraftVocab,
        CommandId::Hw,
        CommandId::Selftest,
        CommandId::Version,
        CommandId::GgufInfo,
        CommandId::Generate,
        CommandId::QwenGenerate,
        CommandId::SpecGenerate,
        CommandId::Score,
        CommandId::XmScore,
        CommandId::Qwen4Inspect,
        CommandId::Qwen4Ref,
        CommandId::Qwen4Gpu,
        CommandId::Qwen4DraftAb,
        CommandId::Qwen4LoopRef,
        CommandId::Qwen4Txn,
        CommandId::Qwen4Prof,
        CommandId::Qwen4Spec,
        CommandId::Qwen4Turns,
        CommandId::Qwen4Mtp,
        CommandId::Qwen4MtpRef,
        CommandId::VerifyEmbd,
        CommandId::VerifyModel,
        CommandId::DumpLogits,
        CommandId::DumpFinalLogits,
        CommandId::DumpVerifyLogits,
        CommandId::Trace,
        CommandId::CmpPrefill,
        CommandId::LsDiag,
        CommandId::T45Diff,
        CommandId::PrefixCheck,
        CommandId::Settings,
        CommandId::Kbench,
    ];

    #[test]
    fn registry_and_dispatch_ids_stay_synchronized() {
        assert_eq!(COMMANDS.len(), 35, "expected 35 dispatched commands");
        assert_eq!(ALL_COMMAND_IDS.len(), COMMANDS.len());

        let mut seen_ids = HashSet::new();
        let mut seen_names = HashSet::new();
        for cmd in COMMANDS {
            assert!(!cmd.name.is_empty());
            assert!(!cmd.summary.is_empty());
            assert!(!cmd.usage.is_empty());
            assert!(seen_ids.insert(cmd.id), "duplicate CommandId in COMMANDS: {:?}", cmd.id);
            assert!(seen_names.insert(cmd.name), "duplicate command name in COMMANDS: {}", cmd.name);
            assert!(find_command(cmd.name).is_some());
        }
        for &id in ALL_COMMAND_IDS {
            assert!(seen_ids.contains(&id), "CommandId::{id:?} missing from COMMANDS registry");
        }
    }

    #[test]
    fn core_and_dev_counts_match_spec() {
        let core: Vec<&str> = COMMANDS.iter().filter(|c| c.category == Category::Core).map(|c| c.name).collect();
        let dev_count = COMMANDS.iter().filter(|c| c.category == Category::Dev).count();
        assert_eq!(core, vec!["serve", "serve-qwen4", "build-draft-vocab", "settings", "hw", "selftest", "version"]);
        assert_eq!(dev_count, 28);
    }

    #[test]
    fn root_help_is_concise_and_core_only() {
        let out = render_root_help();
        let lines: Vec<&str> = out.lines().collect();
        assert!(lines.len() < 25, "root help must be under 25 lines, got {}:\n{out}", lines.len());
        for core in ["serve", "serve-qwen4", "build-draft-vocab", "settings", "hw", "selftest", "version"] {
            assert!(out.contains(core), "root help missing core command {core}");
        }
        assert!(out.contains("astral help --all"), "root help must hint astral help --all");
        for hidden in ["qwen4-gpu", "kbench", "t45-diff", "cmp-prefill", "xm-score"] {
            assert!(!out.contains(hidden), "root help should not list internal command {hidden}");
        }
    }

    #[test]
    fn settings_help_documents_all_flags() {
        let out = render_command_help(find_command("settings").unwrap());
        for expected in ["--all", "--presets", "--role <role>", "--filter <text>", "--json", "-h, --help"] {
            assert!(out.contains(expected), "settings help missing {expected}:\n{out}");
        }
    }

    #[test]
    fn all_help_lists_every_command_and_kbench_submode() {
        let out = render_all_help();
        for cmd in COMMANDS {
            assert!(out.contains(cmd.name), "help --all missing command {}", cmd.name);
        }
        for mode in ["mxfp4-gemv", "mxfp4-mma", "mxfp4-mma-f16", "nvfp4-items", "bf16-shared"] {
            assert!(out.contains(mode), "help --all missing kbench mode {mode}");
        }
    }

    #[test]
    fn serve_and_serve_qwen4_help_document_all_flags_and_defaults() {
        let serve = render_command_help(find_command("serve").unwrap());
        for expected in [
            "--checkpoint",
            "--draft",
            "--draft-alt",
            "--alt-from",
            "--no-draft",
            "--k",
            "--host",
            "--port",
            "--ctx",
            "--name",
            "--queue",
            "--cors-allow-origin",
            "--allowed-host",
            "127.0.0.1",
            "8000",
            "8192",
            "inkling-2-mini",
            "64",
        ] {
            assert!(serve.contains(expected), "serve help missing {expected}:\n{serve}");
        }

        let qwen4 = render_command_help(find_command("serve-qwen4").unwrap());
        for expected in [
            "--print-settings",
            "--settings-out",
            "--preset",
            "--draft",
            "--no-draft",
            "--ctx",
            "--tmax",
            "--host",
            "--port",
            "--name",
            "--queue",
            "--cors-allow-origin",
            "--allowed-host",
            "--loop",
            "--passes",
            "127.0.0.1",
            "8000",
            "8192",
            "128",
            "qwen4-35b-a3b",
            "64",
        ] {
            assert!(qwen4.contains(expected), "serve-qwen4 help missing {expected}:\n{qwen4}");
        }
    }

    #[test]
    fn serving_docs_cover_all_serve_and_serve_qwen4_flags() {
        let doc_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/serving/openai_compatible_server.md");
        let doc = std::fs::read_to_string(&doc_path).unwrap_or_else(|e| panic!("failed to read {}: {e}", doc_path.display()));
        let (serve_doc, qwen4_doc) = doc.split_once("## Qwen4-35B-A3B").expect("docs/serving/openai_compatible_server.md must have a '## Qwen4-35B-A3B' section");

        let flag_name = |spec: &FlagSpec| spec.flag.split_whitespace().next().unwrap();
        for flag in SERVE_FLAGS.iter().filter(|f| f.flag != HELP_FLAG.flag) {
            let name = flag_name(flag);
            assert!(serve_doc.contains(name), "docs/serving/openai_compatible_server.md (serve section) missing flag {name}");
        }
        for flag in SERVE_QWEN4_FLAGS.iter().filter(|f| f.flag != HELP_FLAG.flag) {
            let name = flag_name(flag);
            assert!(qwen4_doc.contains(name), "docs/serving/openai_compatible_server.md (Qwen4 section) missing flag {name}");
        }
    }
}
