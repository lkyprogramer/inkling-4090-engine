// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! `astral-kvcache`: typed descriptions of per-session state and the speculative-decoding
//! transaction over it.
//!
//! [`StateLayout`] lists every state component of a session (KV rows, recurrent state, conv and
//! token histories, draft KV) with its bytes and how it is restored when a speculative step is
//! rejected. [`StateTxn`] is the single anchor / consumed-boundary contract: `committed` tokens are
//! final; a step processes the anchor (the last sampled, not yet consumed token) plus `k` drafts
//! provisionally; accepting `j` drafts consumes the anchor and those `j` tokens, so the boundary
//! moves to `start + j + 1` and the bonus token becomes the next anchor. Nothing in this crate
//! touches device memory; backends map the rows it hands out onto their own buffers.

#![forbid(unsafe_code)]

use std::fmt;

/// How a component returns to the committed boundary after a rejected speculative step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rollback {
    /// Position-indexed rows (attention KV): rows past the boundary become invisible.
    Truncate,
    /// Overwritten in place (recurrent state): restored from a snapshot taken at `begin`, then the
    /// accepted tokens are replayed.
    SnapshotReplay,
    /// A ring of the last `rows` inputs (conv or token history): the read pointer moves back.
    Ring { rows: u64 },
    /// Derived from other state (pooled index keys): recomputed for the rows past the boundary.
    Recompute,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Component {
    pub name: String,
    pub bytes: u64,
    pub rollback: Rollback,
}

#[derive(Debug, Clone, Default)]
pub struct StateLayout {
    components: Vec<Component>,
}

impl StateLayout {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, name: impl Into<String>, bytes: u64, rollback: Rollback) -> Result<(), TxnError> {
        let name = name.into();
        if self.components.iter().any(|c| c.name == name) {
            return Err(TxnError::DuplicateComponent(name));
        }
        if let Rollback::Ring { rows: 0 } = rollback {
            return Err(TxnError::EmptyRing(name));
        }
        self.components.push(Component { name, bytes, rollback });
        Ok(())
    }

    pub fn components(&self) -> &[Component] {
        &self.components
    }

    pub fn total_bytes(&self) -> u64 {
        self.components.iter().map(|c| c.bytes).sum()
    }

    /// Bytes a snapshot at `begin` must copy (the `SnapshotReplay` components).
    pub fn snapshot_bytes(&self) -> u64 {
        self.components.iter().filter(|c| c.rollback == Rollback::SnapshotReplay).map(|c| c.bytes).sum()
    }

    /// A ring must hold its history plus every provisional row of a step of `k` drafts.
    pub fn check_rings(&self, history: u64, k_max: u64) -> Result<(), TxnError> {
        for c in &self.components {
            if let Rollback::Ring { rows } = c.rollback
                && rows < history + k_max + 1
            {
                return Err(TxnError::RingTooSmall { name: c.name.clone(), rows, need: history + k_max + 1 });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TxnError {
    AlreadyOpen,
    NotOpen,
    AcceptTooMany { accepted: u64, drafts: u64 },
    Capacity { need: u64, capacity: u64 },
    DuplicateComponent(String),
    EmptyRing(String),
    RingTooSmall { name: String, rows: u64, need: u64 },
}

impl fmt::Display for TxnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TxnError::AlreadyOpen => write!(f, "a step is already open"),
            TxnError::NotOpen => write!(f, "no open step"),
            TxnError::AcceptTooMany { accepted, drafts } => write!(f, "accepted {accepted} of {drafts} drafts"),
            TxnError::Capacity { need, capacity } => write!(f, "step needs rows up to {need}, capacity is {capacity}"),
            TxnError::DuplicateComponent(n) => write!(f, "state component {n} listed twice"),
            TxnError::EmptyRing(n) => write!(f, "state component {n}: ring of 0 rows"),
            TxnError::RingTooSmall { name, rows, need } => write!(f, "state component {name}: ring of {rows} rows, a step needs {need}"),
        }
    }
}

impl std::error::Error for TxnError {}

/// Rows of one open step: `start` is the anchor's position, `rows` = 1 + drafts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    pub start: u64,
    pub rows: u64,
}

/// What a commit decided: positions `[committed_before, committed)` became final, `[committed, discard_end)` are dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Commit {
    pub committed_before: u64,
    pub committed: u64,
    pub discard_end: u64,
}

#[derive(Debug, Clone)]
pub struct StateTxn {
    committed: u64,
    capacity: u64,
    open: Option<Step>,
}

impl StateTxn {
    pub fn new(capacity: u64) -> Self {
        Self { committed: 0, capacity, open: None }
    }

    pub fn committed(&self) -> u64 {
        self.committed
    }

    pub fn open_step(&self) -> Option<Step> {
        self.open
    }

    /// Opens a step over the anchor at `committed` and `drafts` provisional tokens after it.
    pub fn begin(&mut self, drafts: u64) -> Result<Step, TxnError> {
        if self.open.is_some() {
            return Err(TxnError::AlreadyOpen);
        }
        let end = self.committed.checked_add(drafts).and_then(|e| e.checked_add(1));
        let end = end.filter(|&e| e <= self.capacity).ok_or(TxnError::Capacity { need: self.committed.saturating_add(drafts).saturating_add(1), capacity: self.capacity })?;
        let s = Step { start: self.committed, rows: end - self.committed };
        self.open = Some(s);
        Ok(s)
    }

    /// Row `pos` may be read: committed, or provisional within the open step.
    pub fn visible(&self, pos: u64) -> bool {
        pos < self.committed || self.open.is_some_and(|s| pos < s.start + s.rows)
    }

    /// Accepts `accepted` of the step's drafts: the anchor and those drafts are consumed.
    pub fn commit(&mut self, accepted: u64) -> Result<Commit, TxnError> {
        let s = self.open.ok_or(TxnError::NotOpen)?;
        if accepted >= s.rows {
            return Err(TxnError::AcceptTooMany { accepted, drafts: s.rows - 1 });
        }
        self.open = None;
        let before = self.committed;
        self.committed = s.start + accepted + 1;
        Ok(Commit { committed_before: before, committed: self.committed, discard_end: s.start + s.rows })
    }

    /// Consumes `n` tokens outside any step (a prompt, a plain decode step): the boundary moves to
    /// `committed + n`. Refused while a step is open.
    pub fn advance(&mut self, n: u64) -> Result<u64, TxnError> {
        if self.open.is_some() {
            return Err(TxnError::AlreadyOpen);
        }
        let end = self.committed.checked_add(n).filter(|&e| e <= self.capacity);
        self.committed = end.ok_or(TxnError::Capacity { need: self.committed.saturating_add(n), capacity: self.capacity })?;
        Ok(self.committed)
    }

    /// Drops every provisional row; the boundary is unchanged.
    pub fn rollback(&mut self) -> Result<Step, TxnError> {
        self.open.take().ok_or(TxnError::NotOpen)
    }

    /// Starts over at position 0 (a new request on a reset session).
    pub fn reset(&mut self) {
        self.committed = 0;
        self.open = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic recurrent model: the state is a fold over consumed tokens, overwritten in place.
    fn step(s: u64, t: u64) -> u64 {
        s.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(17) ^ t
    }

    /// The oracle: the state after consuming `toks` one by one.
    fn fold(toks: &[u64]) -> u64 {
        toks.iter().fold(0u64, |s, &t| step(s, t))
    }

    /// A speculative round with snapshot + replay. `bug` selects a deliberately wrong commit.
    fn round(txn: &mut StateTxn, state: &mut u64, consumed: &mut Vec<u64>, anchor: u64, drafts: &[u64], accept: u64, bug: u8) {
        let s = txn.begin(drafts.len() as u64).unwrap();
        assert_eq!(s.start, consumed.len() as u64);
        let snap = *state;
        // Provisional processing overwrites the state in place.
        *state = step(*state, anchor);
        for &d in drafts {
            *state = step(*state, d);
        }
        let c = txn.commit(accept).unwrap();
        // Restore and replay what the commit made final.
        *state = snap;
        let mut final_toks = vec![anchor];
        final_toks.extend_from_slice(&drafts[..accept as usize]);
        match bug {
            1 => {
                final_toks.remove(0);
            }
            2 => final_toks = std::iter::once(anchor).chain(drafts.iter().copied()).collect(),
            _ => {}
        }
        for &t in &final_toks {
            *state = step(*state, t);
        }
        consumed.extend_from_slice(&[anchor]);
        consumed.extend_from_slice(&drafts[..accept as usize]);
        assert_eq!(c.committed, consumed.len() as u64);
        assert_eq!(c.discard_end, s.start + drafts.len() as u64 + 1);
    }

    #[test]
    fn every_draft_count_and_acceptance_matches_sequential_decoding() {
        for k in 1..=7u64 {
            for j in 0..=k {
                let (mut txn, mut state, mut consumed) = (StateTxn::new(64), 0u64, Vec::new());
                // Two rounds so the second starts from a non-zero boundary.
                for r in 0..2u64 {
                    let drafts: Vec<u64> = (0..k).map(|i| 100 * (r + 1) + i).collect();
                    round(&mut txn, &mut state, &mut consumed, 7 + r, &drafts, j, 0);
                    assert_eq!(state, fold(&consumed), "k {k} j {j} round {r}");
                    assert_eq!(txn.committed(), consumed.len() as u64);
                }
            }
        }
    }

    #[test]
    fn oracle_catches_dropped_anchor_and_full_commit() {
        for bug in [1u8, 2] {
            let (mut txn, mut state, mut consumed) = (StateTxn::new(64), 0u64, Vec::new());
            round(&mut txn, &mut state, &mut consumed, 7, &[1, 2, 3], 1, bug);
            assert_ne!(state, fold(&consumed), "bug {bug} went unnoticed");
        }
    }

    #[test]
    fn visibility_and_errors() {
        let mut t = StateTxn::new(10);
        assert_eq!(t.commit(0), Err(TxnError::NotOpen));
        let s = t.begin(3).unwrap();
        assert_eq!(s, Step { start: 0, rows: 4 });
        assert!(t.visible(3) && !t.visible(4));
        assert_eq!(t.begin(1), Err(TxnError::AlreadyOpen));
        assert_eq!(t.commit(4), Err(TxnError::AcceptTooMany { accepted: 4, drafts: 3 }));
        assert_eq!(t.commit(2).unwrap(), Commit { committed_before: 0, committed: 3, discard_end: 4 });
        assert!(t.visible(2) && !t.visible(3));
        t.begin(2).unwrap();
        assert_eq!(t.rollback().unwrap(), Step { start: 3, rows: 3 });
        assert_eq!(t.committed(), 3);
        assert_eq!(t.begin(7), Err(TxnError::Capacity { need: 11, capacity: 10 }));
        t.reset();
        assert_eq!(t.committed(), 0);
    }

    #[test]
    fn plain_advance_and_checked_arithmetic() {
        let mut t = StateTxn::new(10);
        assert_eq!(t.advance(6), Ok(6));
        assert_eq!(t.advance(5), Err(TxnError::Capacity { need: 11, capacity: 10 }));
        assert_eq!(t.committed(), 6);
        t.begin(1).unwrap();
        assert_eq!(t.advance(1), Err(TxnError::AlreadyOpen));
        assert_eq!(t.commit(u64::MAX), Err(TxnError::AcceptTooMany { accepted: u64::MAX, drafts: 1 }));
        assert_eq!(t.commit(1).unwrap().committed, 8);
        // Sums that would wrap are refused, not wrapped.
        assert_eq!(t.begin(u64::MAX), Err(TxnError::Capacity { need: u64::MAX, capacity: 10 }));
        assert_eq!(t.advance(u64::MAX), Err(TxnError::Capacity { need: u64::MAX, capacity: 10 }));
        assert_eq!(t.open_step(), None);
        assert_eq!(t.advance(2), Ok(10));
        assert_eq!(t.begin(0), Err(TxnError::Capacity { need: 11, capacity: 10 }));
    }

    #[test]
    fn layout_checks() {
        let mut l = StateLayout::new();
        l.push("qsa_kv", 1000, Rollback::Truncate).unwrap();
        l.push("gdn_state", 60, Rollback::SnapshotReplay).unwrap();
        l.push("ple_history", 17, Rollback::Ring { rows: 17 }).unwrap();
        assert_eq!(l.push("qsa_kv", 1, Rollback::Truncate), Err(TxnError::DuplicateComponent("qsa_kv".into())));
        assert!(l.push("x", 1, Rollback::Ring { rows: 0 }).is_err());
        assert_eq!((l.total_bytes(), l.snapshot_bytes()), (1077, 60));
        // PLE: 9 history rows plus a step of 7 drafts (8 provisional rows) needs 17.
        assert!(l.check_rings(9, 7).is_ok());
        assert!(l.check_rings(9, 8).is_err());
    }
}
