// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! `astral-obs`: run receipts shared by every model backend.
//!
//! A [`RunReceipt`] records who ran (engine, binary, model assets, numerics profile, tokenizer,
//! sampling), on what (suite, case, prompt bytes and tokens) and what was measured (phase times,
//! memory, speculative acceptance, teacher-forced loss). Both the Inkling and the Qwen4 backends
//! write the same schema, so a comparison table is built from like-for-like records. A receipt
//! whose identity is incomplete is rejected before it is written: results cannot enter a
//! comparison anonymously. Loss is kept in nats with the scored UTF-8 bytes, so bits per byte is
//! comparable across tokenizers.

#![forbid(unsafe_code)]

use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

pub const SCHEMA: &str = "astral.run_receipt.v1";

#[derive(Debug, Clone, Default)]
pub struct Identity {
    pub engine_commit: String,
    pub binary_sha256: String,
    pub model_id: String,
    pub asset_manifest_sha256: String,
    pub numerics_profile: String,
    pub tokenizer_sha256: String,
    pub template_sha256: Option<String>,
    pub sampling: String,
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Workload {
    pub suite: String,
    pub case_id: String,
    pub prompt_bytes: u64,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Memory {
    /// Planned or allocated bytes by category.
    pub ledger: Vec<(String, u64)>,
    pub device_peak_bytes: Option<u64>,
    pub host_rss_bytes: Option<u64>,
}

/// Speculative decoding: drafts proposed per round and drafts accepted per round (the bonus token not included).
#[derive(Debug, Clone, Default)]
pub struct Spec {
    pub drafts: Vec<u32>,
    pub accepted: Vec<u32>,
}

impl Spec {
    /// Mean tokens committed per target step, the bonus token included (DFlash / DFlash2 convention).
    pub fn tau(&self) -> Option<f64> {
        if self.accepted.is_empty() {
            return None;
        }
        Some(self.accepted.iter().map(|&a| a as f64 + 1.0).sum::<f64>() / self.accepted.len() as f64)
    }
}

/// Teacher-forced loss over a text: natural-log loss summed over the scored tokens, and the UTF-8
/// bytes those tokens cover.
#[derive(Debug, Clone, Default)]
pub struct Quality {
    pub nll_nats: f64,
    pub scored_tokens: u64,
    pub scored_bytes: u64,
}

impl Quality {
    pub fn bits_per_byte(&self) -> Option<f64> {
        (self.scored_bytes > 0).then(|| self.nll_nats / std::f64::consts::LN_2 / self.scored_bytes as f64)
    }
}

#[derive(Debug, Clone, Default)]
pub struct RunReceipt {
    pub identity: Identity,
    pub workload: Workload,
    /// (phase, milliseconds), in order.
    pub phases: Vec<(String, f64)>,
    pub memory: Memory,
    pub spec: Option<Spec>,
    pub quality: Option<Quality>,
}

fn hex(s: &str, min: usize, max: usize) -> bool {
    (min..=max).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

impl RunReceipt {
    /// Every problem that keeps this receipt out of a comparison.
    pub fn problems(&self) -> Vec<String> {
        let i = &self.identity;
        let mut p = Vec::new();
        if !hex(&i.engine_commit, 7, 40) {
            p.push("identity.engine_commit: not a 7-40 digit lowercase hex commit".into());
        }
        for (k, v) in [("binary_sha256", &i.binary_sha256), ("asset_manifest_sha256", &i.asset_manifest_sha256), ("tokenizer_sha256", &i.tokenizer_sha256)] {
            if !hex(v, 64, 64) {
                p.push(format!("identity.{k}: not a sha256"));
            }
        }
        if let Some(t) = &i.template_sha256
            && !hex(t, 64, 64)
        {
            p.push("identity.template_sha256: not a sha256".into());
        }
        for (k, v) in
            [("model_id", &i.model_id), ("numerics_profile", &i.numerics_profile), ("sampling", &i.sampling), ("workload.suite", &self.workload.suite), ("workload.case_id", &self.workload.case_id)]
        {
            if v.trim().is_empty() {
                p.push(format!("{k}: empty"));
            }
        }
        for (k, ms) in &self.phases {
            if !ms.is_finite() || *ms < 0.0 {
                p.push(format!("phase {k}: {ms} ms"));
            }
        }
        if let Some(s) = &self.spec {
            if s.drafts.len() != s.accepted.len() {
                p.push("spec: drafts and accepted differ in length".into());
            }
            if s.drafts.iter().zip(&s.accepted).any(|(d, a)| a > d) {
                p.push("spec: a round accepted more than it drafted".into());
            }
        }
        if let Some(q) = &self.quality
            && (!q.nll_nats.is_finite() || q.nll_nats < 0.0 || q.scored_tokens == 0 || q.scored_bytes == 0)
        {
            p.push("quality: needs a finite non-negative loss over at least one token and byte".into());
        }
        p
    }

    pub fn to_json(&self) -> Value {
        let i = &self.identity;
        let w = &self.workload;
        json!({
            "schema": SCHEMA,
            "identity": {"engine_commit": i.engine_commit, "binary_sha256": i.binary_sha256, "model_id": i.model_id,
                "asset_manifest_sha256": i.asset_manifest_sha256, "numerics_profile": i.numerics_profile, "tokenizer_sha256": i.tokenizer_sha256,
                "template_sha256": i.template_sha256, "sampling": i.sampling, "effort": i.effort},
            "workload": {"suite": w.suite, "case_id": w.case_id, "prompt_bytes": w.prompt_bytes, "prompt_tokens": w.prompt_tokens, "output_tokens": w.output_tokens},
            "phases": self.phases.iter().map(|(k, ms)| json!({"phase": k, "ms": ms})).collect::<Vec<_>>(),
            "memory": {"ledger": self.memory.ledger.iter().map(|(k, b)| json!({"name": k, "bytes": b})).collect::<Vec<_>>(),
                "device_peak_bytes": self.memory.device_peak_bytes, "host_rss_bytes": self.memory.host_rss_bytes},
            "spec": self.spec.as_ref().map(|s| json!({"drafts": s.drafts, "accepted": s.accepted, "tau": s.tau()})),
            "quality": self.quality.as_ref().map(|q| json!({"nll_nats": q.nll_nats, "scored_tokens": q.scored_tokens, "scored_bytes": q.scored_bytes, "bits_per_byte": q.bits_per_byte()})),
        })
    }

    /// Appends the receipt as one JSON line, or returns its problems without writing.
    pub fn append_to(&self, path: &Path) -> Result<(), String> {
        let p = self.problems();
        if !p.is_empty() {
            return Err(p.join("; "));
        }
        let mut f = OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        writeln!(f, "{}", self.to_json()).map_err(|e| format!("{}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn good() -> RunReceipt {
        RunReceipt {
            identity: Identity {
                engine_commit: "4a2d128e".into(),
                binary_sha256: "a".repeat(64),
                model_id: "qwen4-35b-a3b".into(),
                asset_manifest_sha256: "b".repeat(64),
                numerics_profile: "P0".into(),
                tokenizer_sha256: "c".repeat(64),
                template_sha256: None,
                sampling: "greedy".into(),
                effort: Some("high".into()),
            },
            workload: Workload { suite: "xm-e1".into(), case_id: "doc-001".into(), prompt_bytes: 4096, prompt_tokens: 1000, output_tokens: 0 },
            phases: vec![("prefill".into(), 12.5)],
            memory: Memory::default(),
            spec: Some(Spec { drafts: vec![7, 7, 7], accepted: vec![7, 0, 3] }),
            quality: Some(Quality { nll_nats: 4096.0 * std::f64::consts::LN_2, scored_tokens: 1000, scored_bytes: 4096 }),
        }
    }

    #[test]
    fn metrics() {
        let r = good();
        assert!(r.problems().is_empty(), "{:?}", r.problems());
        assert_eq!(r.spec.as_ref().unwrap().tau(), Some((8.0 + 1.0 + 4.0) / 3.0));
        assert!((r.quality.as_ref().unwrap().bits_per_byte().unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(r.to_json()["schema"], SCHEMA);
    }

    #[test]
    fn incomplete_identity_is_rejected() {
        let mut r = good();
        r.identity.binary_sha256 = "".into();
        r.identity.numerics_profile = " ".into();
        r.identity.engine_commit = "XYZ".into();
        let p = r.problems();
        assert_eq!(p.len(), 3, "{p:?}");
        let path = std::env::temp_dir().join(format!("astral-obs-{}.jsonl", std::process::id()));
        assert!(r.append_to(&path).is_err());
        assert!(!path.exists());
        let mut r = good();
        r.spec = Some(Spec { drafts: vec![3], accepted: vec![4] });
        r.quality = Some(Quality { nll_nats: f64::NAN, scored_tokens: 1, scored_bytes: 1 });
        assert_eq!(r.problems().len(), 2);
        let g = good();
        g.append_to(&path).unwrap();
        g.append_to(&path).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 2);
        let _ = std::fs::remove_file(&path);
    }
}
