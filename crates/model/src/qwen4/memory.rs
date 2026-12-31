// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Static memory plan of a Qwen4 session: weights from the catalog, state from the spec and the
//! token capacity, and a workspace estimate, per numerics profile.
//!
//! Profiles (Qwen4 review, v3.0.169 §4.3):
//! - `P0`: routed experts NVFP4 weight-only, every other trunk weight as released (BF16), the
//!   embedding table in host memory (rows gathered per token), QSA K/V 2 bytes per value (f16 in
//!   the session), indexer block keys F32 (as the session stores them), GDN state F32.
//! - `P1`: P0 with the dense 2-D trunk matrices (GDN, QSA, shared expert, PLE projections, lm_head)
//!   in Q8_0 (34 bytes per 32 values). As released stay the router, the shared-expert gate, the GDN
//!   `in_proj_a` / `in_proj_b` and every hyper-connection mixer: TandemEngine measured KL 0.0208
//!   -> 0.0777 and half the draft acceptance with int8 HC mixers (Qwen4 review §2.5); HC in Q8_0
//!   would save 304 MiB and is a separate variant that must pass a KL gate first.
//! - `P2Fp8` / `P2Nvfp4`: P1 with QSA K/V in FP8 (1 byte) or NVFP4 (E2M1 plus an E4M3 scale per 16
//!   values) and the indexer block keys in FP8.
//!
//! The QSA indexer also holds, per QSA layer, a ring of raw keys for one launch plus the c - 1
//! positions of the open block ([`indexer_ring_rows`]), and one score buffer of at most
//! [`INDEXER_SCORE_BYTES`] shared by the layers ([`indexer_score_rows`]); before v3.0.183 the
//! session kept the raw keys for the whole capacity and scored a whole launch at once, neither of
//! which this plan counted.
//!
//! State and weights are exact byte counts. The workspace is an estimate (named as such in the
//! output) until a GPU window measures the real peak; CUDA context and the free margin are fixed
//! reserves. The PLE n-gram table always lives in host memory.

use super::config::{LayerKind, Qwen4Spec};
use super::plan::ExecutionPlan;
use super::weights::{Catalog, ExpertFormat, Group};
use serde_json::{json, Value};

pub const MIB: u64 = 1 << 20;
/// RTX 4090 device memory as the driver reports it.
pub const RTX4090_BYTES: u64 = 24_564 * MIB;
/// CUDA context and module images (estimate; replace with the WQ-A measurement).
pub const CONTEXT_RESERVE: u64 = 512 * MIB;
/// Unallocated margin kept free (plan §7.6).
pub const FREE_MARGIN: u64 = 1024 * MIB;
/// Byte cap of the QSA indexer's score buffer (`[rows][capacity / c]` f32, shared by the layers):
/// a launch scores its queries in groups of [`indexer_score_rows`].
pub const INDEXER_SCORE_BYTES: u64 = 32 * MIB;

/// Rows of one QSA layer's raw indexer-key ring: a launch of up to `tmax` tokens plus the `c - 1`
/// positions of the block still open before it, at most the capacity (row = position % rows).
pub fn indexer_ring_rows(capacity: u64, tmax: u64, c: u64) -> u64 {
    (tmax + c - 1).min(capacity)
}

/// Queries per scoring group: as many score rows of `nbmax` f32 as fit in `cap` bytes, at least
/// one, at most `tmax`.
pub fn indexer_score_rows(tmax: u64, nbmax: u64, cap: u64) -> u64 {
    (cap / (4 * nbmax.max(1))).clamp(1, tmax.max(1))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    P0,
    P1,
    P2Fp8,
    P2Nvfp4,
}

impl Profile {
    pub const ALL: [Profile; 4] = [Profile::P0, Profile::P1, Profile::P2Fp8, Profile::P2Nvfp4];

    pub fn name(self) -> &'static str {
        match self {
            Profile::P0 => "P0 Q4-W4A16-REF",
            Profile::P1 => "P1 Q4-W4A16-Q8D",
            Profile::P2Fp8 => "P2 Q8D + FP8 KV",
            Profile::P2Nvfp4 => "P2 Q8D + NVFP4 KV",
        }
    }

    fn q8_dense(self) -> bool {
        self != Profile::P0
    }

    /// Bytes per KV value, as (numerator, denominator).
    fn kv_bytes(self) -> (u64, u64) {
        match self {
            Profile::P0 | Profile::P1 => (2, 1),
            Profile::P2Fp8 => (1, 1),
            Profile::P2Nvfp4 => (9, 16),
        }
    }

    fn index_key_bytes(self) -> u64 {
        match self {
            Profile::P0 | Profile::P1 => 4,
            Profile::P2Fp8 | Profile::P2Nvfp4 => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Item {
    pub name: &'static str,
    pub bytes: u64,
    pub estimate: bool,
}

#[derive(Debug, Clone)]
pub struct MemoryPlan {
    pub profile: Profile,
    pub capacity: u64,
    pub chunk: u64,
    pub states: StateCounts,
    pub device: Vec<Item>,
    pub host: Vec<Item>,
    pub device_bytes: u64,
}

impl MemoryPlan {
    pub fn device_total(&self) -> u64 {
        self.device.iter().map(|i| i.bytes).sum::<u64>() + CONTEXT_RESERVE
    }

    pub fn host_total(&self) -> u64 {
        self.host.iter().map(|i| i.bytes).sum()
    }

    /// Bytes left after everything planned, the context reserve and the free margin (negative: does not fit).
    pub fn headroom(&self) -> i64 {
        self.device_bytes as i64 - self.device_total() as i64 - FREE_MARGIN as i64
    }

    pub fn fits(&self) -> bool {
        self.headroom() >= 0
    }

    pub fn to_json(&self) -> Value {
        let items = |v: &[Item]| v.iter().map(|i| json!({"name": i.name, "bytes": i.bytes, "mib": i.bytes as f64 / MIB as f64, "estimate": i.estimate})).collect::<Vec<_>>();
        json!({
            "profile": self.profile.name(), "capacity": self.capacity, "prefill_chunk": self.chunk,
            "state_slots": {"gdn": self.states.gdn, "qsa": self.states.qsa, "ple": self.states.ple},
            "device": items(&self.device), "host": items(&self.host),
            "context_reserve": CONTEXT_RESERVE, "free_margin": FREE_MARGIN,
            "device_total_gib": self.device_total() as f64 / (1u64 << 30) as f64,
            "device_bytes": self.device_bytes, "headroom_mib": self.headroom() as f64 / MIB as f64, "fits": self.fits(),
            "host_total_gib": self.host_total() as f64 / (1u64 << 30) as f64,
        })
    }
}

fn q8_bytes(elems: u64) -> u64 {
    elems / 32 * 34
}

/// Q8_0 converts the eligible 2-D matrices of a group; the rest of the group keeps its bytes.
fn dense(c: &Catalog, g: Group, q8: bool) -> u64 {
    let Some(x) = c.groups.get(&g) else { return 0 };
    if q8 {
        x.bytes - x.matrix_bytes + q8_bytes(x.matrix_elems)
    } else {
        x.bytes
    }
}

/// How many states a session holds: one GDN or QSA state per state slot of its execution plan, one
/// PLE conv history per PLE visit (LQ-F03: a looped plan has more slots than the spec has layers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateCounts {
    pub gdn: u64,
    pub qsa: u64,
    pub ple: u64,
}

impl StateCounts {
    /// The trunk: one state per layer, one PLE visit.
    pub fn trunk(s: &Qwen4Spec) -> Self {
        Self { gdn: s.count(LayerKind::Gdn) as u64, qsa: s.count(LayerKind::Qsa) as u64, ple: 1 }
    }

    /// The states a session running `exec` allocates (checked as the session checks it).
    pub fn of_plan(s: &Qwen4Spec, exec: &ExecutionPlan) -> Result<Self, String> {
        let n = exec.check(s)?;
        Ok(Self { gdn: n.gdn as u64, qsa: n.qsa as u64, ple: n.ple as u64 })
    }
}

/// LQ-PW05: bytes a session in state-only commit mode records for a verify of up to `rows` rows: per GDN state the
/// qkvz and a / b rows, per PLE visit the conv input rows (the inputs of the in-place state updates).
pub fn record_bytes(s: &Qwen4Spec, n: StateCounts, rows: u64) -> u64 {
    let g = &s.gdn;
    let qkvz = g.conv_channels() + g.value_heads as u64 * g.value_dim as u64;
    let ple_width = s.hc.streams as u64 * s.ple.embed_dim as u64;
    rows * (n.gdn * (qkvz + 2 * g.value_heads as u64) + n.ple * ple_width) * 4
}

/// Q4-13M: device bytes the MTP draft holds besides its weights: its QSA state (f16 K/V for `capacity` positions,
/// the indexer's raw-key ring and block keys) and its launch buffers (a launch's trunk streams, the assembled input
/// rows, the carry and self-fed rows, the projected embedding rows, the ones and zero ids of the per-stream GEMV,
/// one embedding row).
pub fn mtp_state_bytes(s: &Qwen4Spec, capacity: u64, tmax: u64, idx_k16: bool) -> u64 {
    let q = &s.qsa;
    let (h, st) = (s.hidden as u64, s.hc.streams as u64);
    let sh = h * st;
    let c = u64::from(q.compress);
    let kv = 2 * capacity * u64::from(q.kv_heads) * u64::from(q.head_dim) * 2;
    let bkey_bytes = if idx_k16 { 2 } else { 4 };
    let idx = (indexer_ring_rows(capacity, tmax, c) * 4 + (capacity / c) * bkey_bytes) * u64::from(q.index_head_dim);
    let bufs = (2 * tmax * sh + 2 * sh + tmax * h + 2 * tmax * st) * 4 + h * 2;
    kv + idx + bufs
}

/// Bytes the speculative snapshot copies (Q4-12): every GDN state's recurrence and conv tail, every
/// PLE conv history.
pub fn snapshot_bytes(s: &Qwen4Spec, n: StateCounts) -> u64 {
    let g = &s.gdn;
    let st = match g.state_dtype {
        super::config::StateDtype::F32 => 4,
        super::config::StateDtype::Bf16 => 2,
    };
    let ple_width = s.hc.streams as u64 * s.ple.embed_dim as u64;
    n.gdn * (g.value_heads as u64 * g.key_dim as u64 * g.value_dim as u64 * st + g.conv_channels() * (g.conv_kernel as u64 - 1) * 4) + n.ple * s.ple.history_rows() as u64 * ple_width * 4
}

/// State bytes of one trunk session at `capacity` tokens. `verify_rows`: extra rows a speculative
/// step may write past the capacity (0 for plain decoding); with `verify_rows > 0` the speculative
/// snapshot is counted too.
pub fn state_items(s: &Qwen4Spec, p: Profile, capacity: u64, verify_rows: u64) -> Vec<Item> {
    state_items_for(s, StateCounts::trunk(s), p, capacity, verify_rows)
}

/// [`state_items`] for the states of any plan ([`StateCounts::of_plan`]). The PLE conv history is
/// a shift buffer of `history_rows` rows (a rejected step restores it from the snapshot, Q4-12).
pub fn state_items_for(s: &Qwen4Spec, n: StateCounts, p: Profile, capacity: u64, verify_rows: u64) -> Vec<Item> {
    let q = &s.qsa;
    let rows = capacity + verify_rows;
    let (num, den) = p.kv_bytes();
    let kv_vals = n.qsa * rows * 2 * q.kv_heads as u64 * q.head_dim as u64;
    let blocks = rows.div_ceil(q.compress as u64);
    let g = &s.gdn;
    let st = match g.state_dtype {
        super::config::StateDtype::F32 => 4,
        super::config::StateDtype::Bf16 => 2,
    };
    let ple_width = s.hc.streams as u64 * s.ple.embed_dim as u64;
    let mut v = vec![
        Item { name: "qsa_kv", bytes: (kv_vals * num).div_ceil(den), estimate: false },
        Item { name: "indexer_block_keys", bytes: n.qsa * blocks * q.index_kv_heads as u64 * q.index_head_dim as u64 * p.index_key_bytes(), estimate: false },
        Item { name: "gdn_state", bytes: n.gdn * g.value_heads as u64 * g.key_dim as u64 * g.value_dim as u64 * st, estimate: false },
        Item { name: "gdn_conv_tail", bytes: n.gdn * g.conv_channels() * (g.conv_kernel as u64 - 1) * 4, estimate: false },
        Item { name: "ple_history", bytes: n.ple * s.ple.history_rows() as u64 * ple_width * 4, estimate: false },
    ];
    if verify_rows > 0 {
        v.push(Item { name: "txn_snapshot", bytes: snapshot_bytes(s, n), estimate: false });
    }
    v
}

/// Device workspace of a prefill chunk of `chunk` tokens (F32 activations), plus last-token logits.
/// An estimate: the real figure depends on kernel choices and is measured in the first GPU window.
pub fn workspace_estimate(s: &Qwen4Spec, chunk: u64) -> u64 {
    let h = s.hidden as u64;
    let streams = s.hc.streams as u64 * chunk * h * 4 * 3;
    let g = &s.gdn;
    let gdn = chunk * (g.conv_channels() + g.value_heads as u64 * g.value_dim as u64 * 2 + 2 * g.value_heads as u64) * 4;
    let q = &s.qsa;
    let qsa = chunk * (3 * q.heads as u64 * q.head_dim as u64 + 2 * q.kv_heads as u64 * q.head_dim as u64) * 4;
    let moe = chunk * s.moe.top_k as u64 * (2 * s.moe.inter as u64 + h) * 4;
    let logits = s.vocab as u64 * 4;
    streams + gdn.max(qsa) + moe + logits
}

pub fn plan(s: &Qwen4Spec, c: &Catalog, p: Profile, capacity: u64, chunk: u64, verify_rows: u64, device_bytes: u64) -> MemoryPlan {
    plan_with(s, c, StateCounts::trunk(s), p, capacity, chunk, verify_rows, device_bytes)
}

/// The indexer's raw-key ring (one launch of `chunk` rows plus c - 1 per QSA state) and score
/// buffer (capped at `score_bytes`) for `rows` positions.
fn indexer_items(s: &Qwen4Spec, n: StateCounts, rows: u64, chunk: u64, score_bytes: u64) -> [Item; 2] {
    let q = &s.qsa;
    let cmp = q.compress as u64;
    let nbmax = rows.div_ceil(cmp);
    let key_row = q.index_kv_heads as u64 * q.index_head_dim as u64 * 4;
    [
        Item { name: "indexer_raw_ring", bytes: n.qsa * indexer_ring_rows(rows, chunk, cmp) * key_row, estimate: false },
        Item { name: "indexer_scores", bytes: indexer_score_rows(chunk, nbmax, score_bytes) * nbmax * 4, estimate: false },
    ]
}

/// What a P0 session ([`super::session::Session`]) holds outside weights and activation scratch, at
/// `capacity` positions (a multiple of the compression) with launches of up to `tmax` tokens and
/// the indexer scores capped at `score_bytes`: the state items, the indexer ring and scores, and
/// the speculative snapshot once a verify has allocated it. LQ-F03: the session reports its buffers
/// against these items byte for byte ([`super::session::Session::state_ledger`]).
/// Q4-17b: QSA K / V bytes for `rows` positions in FP8 E4M3, with one f32 scale per (position, kv head) of K and of V.
pub fn qsa_kv8_bytes(s: &Qwen4Spec, n: StateCounts, rows: u64) -> u64 {
    let q = &s.qsa;
    n.qsa * rows * 2 * q.kv_heads as u64 * (q.head_dim as u64 + 4)
}

#[allow(clippy::too_many_arguments)]
pub fn session_state(s: &Qwen4Spec, n: StateCounts, capacity: u64, tmax: u64, score_bytes: u64, snapshot: bool, kv8: bool, idx_k16: bool) -> Vec<Item> {
    let mut v = state_items_for(s, n, Profile::P0, capacity, 0);
    if kv8 {
        for it in v.iter_mut().filter(|i| i.name == "qsa_kv") {
            it.bytes = qsa_kv8_bytes(s, n, capacity);
        }
    }
    if idx_k16 {
        for it in v.iter_mut().filter(|i| i.name == "indexer_block_keys") {
            it.bytes /= 2;
        }
    }
    v.extend(indexer_items(s, n, capacity, tmax, score_bytes));
    if snapshot {
        v.push(Item { name: "txn_snapshot", bytes: snapshot_bytes(s, n), estimate: false });
    }
    v
}

/// [`plan`] for a session running `exec` (a looped plan holds a state per visit slot).
#[allow(clippy::too_many_arguments)]
pub fn plan_for(s: &Qwen4Spec, c: &Catalog, exec: &ExecutionPlan, p: Profile, capacity: u64, chunk: u64, verify_rows: u64, device_bytes: u64) -> Result<MemoryPlan, String> {
    Ok(plan_with(s, c, StateCounts::of_plan(s, exec)?, p, capacity, chunk, verify_rows, device_bytes))
}

#[allow(clippy::too_many_arguments)]
fn plan_with(s: &Qwen4Spec, c: &Catalog, n: StateCounts, p: Profile, capacity: u64, chunk: u64, verify_rows: u64, device_bytes: u64) -> MemoryPlan {
    let q8 = p.q8_dense();
    let mut device = vec![Item {
        name: "routed_experts_nvfp4",
        bytes: if c.expert_format == ExpertFormat::Nvfp4PerExpert { c.bytes(Group::Experts) } else { c.bytes(Group::Experts) / 32 * 9 },
        estimate: c.expert_format != ExpertFormat::Nvfp4PerExpert,
    }];
    for (name, g) in [("gdn", Group::Gdn), ("qsa", Group::Qsa), ("hc", Group::Hc), ("shared_expert", Group::SharedExpert), ("ple_proj", Group::PleProj), ("lm_head", Group::LmHead)] {
        device.push(Item { name, bytes: dense(c, g, q8 && g != Group::Hc), estimate: false });
    }
    device.push(Item { name: "router", bytes: c.bytes(Group::Router), estimate: false });
    device.extend(state_items_for(s, n, p, capacity, verify_rows));
    device.extend(indexer_items(s, n, capacity + verify_rows, chunk, INDEXER_SCORE_BYTES));
    device.push(Item { name: "workspace", bytes: workspace_estimate(s, chunk), estimate: true });
    let host = vec![Item { name: "ple_ngram_table", bytes: c.bytes(Group::PleTable), estimate: false }, Item { name: "embed_tokens", bytes: c.bytes(Group::Embed), estimate: false }];
    MemoryPlan { profile: p, capacity, chunk, states: n, device, host, device_bytes }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::config::tests::release;
    use crate::qwen4::weights::{build, tests::release_tensors};

    #[test]
    fn release_plans() {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let c = build(&s, &release_tensors(&s)).unwrap();
        let st = |p, cap| state_items(&s, p, cap, 0).iter().find(|i| i.name == "qsa_kv").unwrap().bytes;
        // 10 layers x 2 (K, V) x 2 heads x 256 values = 10,240 values per token.
        assert_eq!(st(Profile::P0, 8192), 10_240 * 2 * 8192);
        assert_eq!(st(Profile::P2Fp8, 204_800), 10_240 * 204_800);
        assert_eq!(st(Profile::P2Nvfp4, 204_800), 10_240 * 204_800 * 9 / 16);
        let gdn = state_items(&s, Profile::P0, 8192, 0).iter().find(|i| i.name == "gdn_state").unwrap().bytes;
        assert_eq!(gdn, 60 * MIB);
        let p0 = plan(&s, &c, Profile::P0, 8192, 1024, 0, RTX4090_BYTES);
        let p1 = plan(&s, &c, Profile::P1, 8192, 1024, 0, RTX4090_BYTES);
        // Q8_0 of the dense matrices saves about 1.7 GiB; HC and the GDN a / b stay BF16 (v3.0.190).
        let saved = p0.device_total() - p1.device_total();
        assert!(saved > 1650 * MIB && saved < 1850 * MIB, "{saved}");
        let item = |pl: &MemoryPlan, n: &str| pl.device.iter().find(|i| i.name == n).unwrap().bytes;
        assert_eq!(item(&p1, "hc"), c.bytes(Group::Hc));
        assert_eq!(p0.host_total(), c.bytes(Group::PleTable) + c.bytes(Group::Embed));
        // P2 with NVFP4 KV fits 200K tokens with the reserves; P0 does not.
        assert!(plan(&s, &c, Profile::P2Nvfp4, 204_800, 1024, 16, RTX4090_BYTES).fits());
        assert!(!plan(&s, &c, Profile::P0, 204_800, 1024, 16, RTX4090_BYTES).fits());
        // Indexer (v3.0.183): raw keys in a ring of one launch plus c - 1 rows, scores in groups
        // under the byte cap, P0 block keys f32 as stored.
        assert_eq!(indexer_ring_rows(204_800, 1024, 4), 1027);
        assert_eq!(indexer_ring_rows(8, 128, 4), 8);
        assert_eq!(indexer_score_rows(1024, 51_200, INDEXER_SCORE_BYTES), 163);
        assert_eq!(indexer_score_rows(128, 4096, INDEXER_SCORE_BYTES), 128);
        assert_eq!(indexer_score_rows(16, 1 << 30, INDEXER_SCORE_BYTES), 1);
        let long = plan(&s, &c, Profile::P0, 204_800, 1024, 0, RTX4090_BYTES);
        assert_eq!(item(&long, "indexer_raw_ring"), 10 * 1027 * 128 * 4);
        assert_eq!(item(&long, "indexer_scores"), 163 * 51_200 * 4);
        assert!(item(&long, "indexer_scores") <= INDEXER_SCORE_BYTES);
        assert_eq!(item(&long, "indexer_block_keys"), 250 * MIB);
    }

    #[test]
    fn plan_states_and_snapshot() {
        use crate::qwen4::plan::ExecutionPlan;
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let c = build(&s, &release_tensors(&s)).unwrap();
        // The trunk plan holds what the spec counts say.
        let trunk = ExecutionPlan::trunk(&s, None).unwrap();
        assert_eq!(StateCounts::of_plan(&s, &trunk).unwrap(), StateCounts::trunk(&s));
        assert_eq!(StateCounts::trunk(&s), StateCounts { gdn: 30, qsa: 10, ple: 1 });
        // Q4-12 measured the session's snapshot at 66,158,592 bytes: GDN 30 x (2 MiB + 96 KiB), PLE 9 x 8192 x 4.
        assert_eq!(snapshot_bytes(&s, StateCounts::trunk(&s)), 66_158_592);
        let sum = |v: &[Item]| v.iter().map(|i| i.bytes).sum::<u64>();
        let plain = state_items(&s, Profile::P0, 8192, 0);
        let spec = state_items(&s, Profile::P0, 8192, 8);
        assert!(plain.iter().all(|i| i.name != "txn_snapshot"));
        assert_eq!(spec.iter().find(|i| i.name == "txn_snapshot").unwrap().bytes, 66_158_592);
        // The PLE history no longer grows with the step (a shift buffer restored from the snapshot).
        let ple = |v: &[Item]| v.iter().find(|i| i.name == "ple_history").unwrap().bytes;
        assert_eq!((ple(&plain), ple(&spec)), (294_912, 294_912));
        // A looped T3 plan over core 12..28 adds 2 x 16 visits: 24 GDN and 8 QSA states.
        let t3 = ExecutionPlan::looped(&s, 12..28, 3).unwrap();
        let n3 = StateCounts::of_plan(&s, &t3).unwrap();
        assert_eq!(n3, StateCounts { gdn: 54, qsa: 18, ple: 1 });
        for cap in [8192u64, 16_384, 32_768] {
            let extra = sum(&state_items_for(&s, n3, Profile::P0, cap, 0)) - sum(&state_items(&s, Profile::P0, cap, 0));
            // 8 QSA x (K/V f16 2,048 B + block keys 128 B per token) + 24 GDN x (2 MiB + 96 KiB).
            assert_eq!(extra, 8 * cap * 2048 + 8 * cap / 4 * 128 * 4 + 24 * (2 * MIB + 98_304), "{cap}");
        }
        let p3 = plan_for(&s, &c, &t3, Profile::P0, 8192, 1024, 0, RTX4090_BYTES).unwrap();
        let p1 = plan(&s, &c, Profile::P0, 8192, 1024, 0, RTX4090_BYTES);
        let item = |pl: &MemoryPlan, n: &str| pl.device.iter().find(|i| i.name == n).unwrap().bytes;
        assert_eq!(p3.states, n3);
        assert!(p3.device_total() > p1.device_total());
        // The session ledger is the plan's state and indexer items at the session's own sizes.
        let ss = session_state(&s, n3, 8192, 1024, INDEXER_SCORE_BYTES, false, false, false);
        for it in &ss {
            assert_eq!(it.bytes, item(&p3, it.name), "{}", it.name);
        }
        assert_eq!(ss.len(), 7);
        let snap = session_state(&s, StateCounts::trunk(&s), 8192, 128, INDEXER_SCORE_BYTES, true, false, false);
        assert_eq!(snap.last().map(|i| (i.name, i.bytes)), Some(("txn_snapshot", 66_158_592)));
        // Q4-17b: FP8 K / V are one byte per value plus a K and a V scale per (position, kv head); only qsa_kv changes.
        let kv8 = session_state(&s, StateCounts::trunk(&s), 8192, 128, INDEXER_SCORE_BYTES, true, true, false);
        let f16 = &snap;
        let by = |v: &[Item], name: &str| v.iter().find(|i| i.name == name).unwrap().bytes;
        let q = &s.qsa;
        let n = StateCounts::trunk(&s);
        assert_eq!(by(f16, "qsa_kv"), n.qsa * 8192 * 2 * q.kv_heads as u64 * q.head_dim as u64 * 2);
        assert_eq!(by(&kv8, "qsa_kv"), n.qsa * 8192 * 2 * q.kv_heads as u64 * (q.head_dim as u64 + 4));
        assert_eq!(kv8.len(), f16.len());
        for (a, b) in kv8.iter().zip(f16.iter()).filter(|(a, _)| a.name != "qsa_kv") {
            assert_eq!((a.name, a.bytes), (b.name, b.bytes));
        }
        // ASTRAL_Q4_IDX_K16=1: block keys are 2 bytes per value while indexer_raw_ring stays 4 bytes per value.
        for (cap, tmax) in [(8192u64, 128u64), (206_848u64, 4096u64)] {
            let blocks = cap / u64::from(q.compress);
            let bkeys_f32 = n.qsa * blocks * u64::from(q.index_kv_heads) * u64::from(q.index_head_dim) * 4;
            let bkeys_f16 = n.qsa * blocks * u64::from(q.index_kv_heads) * u64::from(q.index_head_dim) * 2;
            let raw_ring = n.qsa * indexer_ring_rows(cap, tmax, u64::from(q.compress)) * u64::from(q.index_kv_heads) * u64::from(q.index_head_dim) * 4;
            let s_f32 = session_state(&s, n, cap, tmax, INDEXER_SCORE_BYTES, true, false, false);
            let s_k16 = session_state(&s, n, cap, tmax, INDEXER_SCORE_BYTES, true, false, true);
            let s_both = session_state(&s, n, cap, tmax, INDEXER_SCORE_BYTES, true, true, true);
            assert_eq!(by(&s_f32, "indexer_block_keys"), bkeys_f32, "{cap}");
            assert_eq!(by(&s_k16, "indexer_block_keys"), bkeys_f16, "{cap}");
            assert_eq!(by(&s_k16, "indexer_raw_ring"), raw_ring, "{cap}");
            assert_eq!(by(&s_both, "indexer_block_keys"), bkeys_f16, "{cap}");
            assert_eq!(by(&s_both, "indexer_raw_ring"), raw_ring, "{cap}");
            assert_eq!(by(&s_both, "qsa_kv"), qsa_kv8_bytes(&s, n, cap), "{cap}");
            for (a, b) in s_k16.iter().zip(s_f32.iter()).filter(|(a, _)| a.name != "indexer_block_keys") {
                assert_eq!((a.name, a.bytes), (b.name, b.bytes), "{cap}");
            }
            for (a, b) in s_both.iter().zip(s_f32.iter()).filter(|(a, _)| a.name != "qsa_kv" && a.name != "indexer_block_keys") {
                assert_eq!((a.name, a.bytes), (b.name, b.bytes), "{cap}");
            }
            // MTP state halves only its capacity / c block-key term; its raw-key ring stays 4 bytes per value.
            let mtp_f32 = mtp_state_bytes(&s, cap, tmax, false);
            let mtp_k16 = mtp_state_bytes(&s, cap, tmax, true);
            assert_eq!(mtp_f32 - mtp_k16, blocks * u64::from(q.index_head_dim) * 2, "{cap}");
        }
        // A plan the session would refuse is refused here too.
        // (visit 1 is the second GDN layer; slot 0 already belongs to visit 0)
        let mut bad = trunk.clone();
        bad.visits[1].state_slot = 0;
        assert!(plan_for(&s, &c, &bad, Profile::P0, 8192, 1024, 0, RTX4090_BYTES).is_err());
    }
}
