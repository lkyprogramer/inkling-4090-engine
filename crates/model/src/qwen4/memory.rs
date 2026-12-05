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

/// State bytes of one session at `capacity` tokens. `verify_rows`: extra rows a speculative step
/// writes before commit (0 for plain decoding).
pub fn state_items(s: &Qwen4Spec, p: Profile, capacity: u64, verify_rows: u64) -> Vec<Item> {
    let n_qsa = s.count(LayerKind::Qsa) as u64;
    let n_gdn = s.count(LayerKind::Gdn) as u64;
    let q = &s.qsa;
    let rows = capacity + verify_rows;
    let (num, den) = p.kv_bytes();
    let kv_vals = n_qsa * rows * 2 * q.kv_heads as u64 * q.head_dim as u64;
    let blocks = rows.div_ceil(q.compress as u64);
    let g = &s.gdn;
    let st = match g.state_dtype {
        super::config::StateDtype::F32 => 4,
        super::config::StateDtype::Bf16 => 2,
    };
    let ple_width = s.hc.streams as u64 * s.ple.embed_dim as u64;
    vec![
        Item { name: "qsa_kv", bytes: (kv_vals * num).div_ceil(den), estimate: false },
        Item { name: "indexer_block_keys", bytes: n_qsa * blocks * q.index_kv_heads as u64 * q.index_head_dim as u64 * p.index_key_bytes(), estimate: false },
        Item { name: "gdn_state", bytes: n_gdn * g.value_heads as u64 * g.key_dim as u64 * g.value_dim as u64 * st, estimate: false },
        Item { name: "gdn_conv_tail", bytes: n_gdn * g.conv_channels() * (g.conv_kernel as u64 - 1) * 4, estimate: false },
        Item { name: "ple_history", bytes: (s.ple.history_rows() as u64 + verify_rows) * ple_width * 4, estimate: false },
    ]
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
    device.extend(state_items(s, p, capacity, verify_rows));
    let q = &s.qsa;
    let (cmp, rows) = (q.compress as u64, capacity + verify_rows);
    let nbmax = rows.div_ceil(cmp);
    let key_row = q.index_kv_heads as u64 * q.index_head_dim as u64 * 4;
    device.push(Item { name: "indexer_raw_ring", bytes: s.count(LayerKind::Qsa) as u64 * indexer_ring_rows(rows, chunk, cmp) * key_row, estimate: false });
    device.push(Item { name: "indexer_scores", bytes: indexer_score_rows(chunk, nbmax, INDEXER_SCORE_BYTES) * nbmax * 4, estimate: false });
    device.push(Item { name: "workspace", bytes: workspace_estimate(s, chunk), estimate: true });
    let host = vec![Item { name: "ple_ngram_table", bytes: c.bytes(Group::PleTable), estimate: false }, Item { name: "embed_tokens", bytes: c.bytes(Group::Embed), estimate: false }];
    MemoryPlan { profile: p, capacity, chunk, device, host, device_bytes }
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
}
