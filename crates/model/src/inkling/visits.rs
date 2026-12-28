// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 inkling-4090-engine contributors
//! Inkling target traversal and speculative feature writes, inspectable without a device.

use super::{bad, Config};
use astral_core::Result;

pub(super) const FINAL_NORM_PLANE: usize = 3;

/// One target layer execution. All indices are zero-based. The KV cache, four short
/// convolutions and their verify histories share this visit's slot, never its weight index.
#[derive(Clone, Copy, Debug)]
pub struct Visit {
    pub visit: usize,
    pub layer: usize,
    /// None in the prelude and coda. Only passes after zero use a loop controller.
    pub core_pass: Option<usize>,
    pub slot: usize,
    /// Plane of the residual stream copied before running this layer, if requested.
    pub input_plane: Option<usize>,
}

#[derive(Debug)]
pub struct VisitPlan {
    pub visits: Vec<Visit>,
    /// A separate write after the output norm. It has no layer or recurrent state.
    pub final_norm_plane: Option<usize>,
}

impl Visit {
    fn new(visit: usize, layer: usize, core_pass: Option<usize>, slot: usize, taps: Option<&[usize]>) -> Self {
        let input_plane = taps.and_then(|ids| ids.iter().take(FINAL_NORM_PLANE).position(|&id| id == visit));
        Self { visit, layer, core_pass, slot, input_plane }
    }
}

impl Config {
    // Forward consumes these iterators directly, including for CUDA graph capture.
    pub(super) fn prelude(&self, taps: Option<&[usize]>) -> impl Iterator<Item = Visit> {
        (0..self.core_start).map(move |i| Visit::new(i, i, None, i, taps))
    }

    pub(super) fn core_visits(&self, pass: usize, taps: Option<&[usize]>) -> impl Iterator<Item = Visit> {
        let core = self.core_end - self.core_start;
        (self.core_start..self.core_end).map(move |layer| {
            let slot = if pass == 0 { layer } else { self.n_layer + (pass - 1) * core + (layer - self.core_start) };
            Visit::new(layer + pass * core, layer, Some(pass), slot, taps)
        })
    }

    pub(super) fn coda(&self, taps: Option<&[usize]>) -> impl Iterator<Item = Visit> {
        let extra = (self.passes - 1) * (self.core_end - self.core_start);
        (self.core_end..self.n_layer).map(move |layer| Visit::new(layer + extra, layer, None, layer, taps))
    }

    fn target_visits(&self, taps: Option<&[usize]>) -> impl Iterator<Item = Visit> {
        let passes = (0..self.passes).flat_map(move |pass| self.core_visits(pass, taps));
        self.prelude(taps).chain(passes).chain(self.coda(taps))
    }

    /// Partial prefill skips slots by physical allocation order. A draft must never
    /// ingest a feature left over from an earlier block.
    pub(super) fn check_diagnostic_taps(&self, taps: &[usize], limit: usize) -> Result<()> {
        for v in self.target_visits(Some(taps)) {
            if v.slot >= limit
                && let Some(plane) = v.input_plane
            {
                return Err(bad(format!("ASTRAL_EAGER_DIAG={limit} skips visit {} slot {} required by draft plane {plane}", v.visit, v.slot)));
            }
        }
        Ok(())
    }

    /// Export and check the forward order against the session's cache layout. Pass the
    /// already parsed DSpark or DFlash2 target_layer_ids, or None for target-only work.
    pub fn visit_plan(&self, taps: Option<&[usize]>) -> Result<VisitPlan> {
        let visits = self.target_visits(taps).collect();
        let plan = VisitPlan { visits, final_norm_plane: taps.map(|_| FINAL_NORM_PLANE) };
        plan.check(self, taps)?;
        Ok(plan)
    }
}

impl VisitPlan {
    /// Stop at the first incorrect visit. Check feature ownership by plane, independently
    /// of the forward pass's first-match lookup, so a missing or redirected write fails.
    pub fn check(&self, cfg: &Config, taps: Option<&[usize]>) -> Result<()> {
        let n = cfg.n_slots();
        let inputs = match taps {
            Some(ids) if ids.len() == 4 => &ids[..3],
            Some(ids) => return Err(bad(format!("expected four target feature planes, got {}", ids.len()))),
            None => &[],
        };
        let mut owners = vec![None; n];
        for i in 0..n {
            let v = self.visits.get(i).ok_or_else(|| bad(format!("missing visit {i} of {n}")))?;
            let (slot, pass) = cfg.visit_slot(i);
            let layer = cfg.slot_layer(slot);
            let owner = owners.get_mut(v.slot).ok_or_else(|| bad(format!("visit {i}: slot {} outside 0..{n}", v.slot)))?;
            if let Some(prev) = owner.replace(i) {
                let pass = pass.map_or_else(|| "none".into(), |p| p.to_string());
                return Err(bad(format!("visit {i}: layer {layer} pass {pass} reuses slot {} owned by visit {prev}", v.slot)));
            }
            if (v.visit, v.layer, v.core_pass, v.slot) != (i, layer, pass, slot) {
                return Err(bad(format!("visit {i}: expected layer {layer} pass {pass:?} slot {slot}, got {v:?}")));
            }
            for (plane, &source) in inputs.iter().enumerate() {
                if source == i && v.input_plane != Some(plane) {
                    return Err(bad(format!("visit {i}: expected input plane {plane}, got {:?}", v.input_plane)));
                }
            }
            if let Some(plane) = v.input_plane
                && inputs.get(plane) != Some(&i)
            {
                return Err(bad(format!("visit {i}: unexpected write to input plane {plane}")));
            }
        }
        if self.visits.len() > n {
            return Err(bad(format!("unexpected visit {n} before final norm")));
        }
        for (plane, &source) in inputs.iter().enumerate() {
            if source >= n {
                return Err(bad(format!("input plane {plane}: visit {source} outside 0..{n}")));
            }
        }
        if let Some(ids) = taps
            && ids[3] != n
        {
            return Err(bad(format!("plane 3: final norm follows {n} visits, draft expects {}", ids[3])));
        }
        if self.final_norm_plane != taps.map(|_| 3) {
            let expected = if taps.is_some() { "final norm plane 3" } else { "no final norm write" };
            return Err(bad(format!("after {n} visits: expected {expected}, got {:?}", self.final_norm_plane)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mini(passes: usize) -> Config {
        Config {
            n_layer: 24,
            dim: 2048,
            heads: 16,
            kv_heads: 8,
            head_dim: 128,
            n_expert: 32,
            n_expert_used: 4,
            n_ff_exp: 512,
            vocab_padded: 64,
            vocab: 64,
            core_start: 6,
            core_end: 18,
            passes,
            swa: (0..24).map(|i| i % 6 != 5).collect(),
            n_swa: 1024,
            n_rel: 16,
            rel_extent: 1024,
            rms_eps: 1e-5,
            qk_clip: 22.0,
            rel_clip: 8.0,
            log_floor: 8192.0,
            log_alpha: 0.1,
            situ_beta: 4.0,
            situ_lb: 25.0,
            expert_scale: 1.0,
            softcap: 30.0,
            attn_res_block: 1,
            varying: true,
        }
    }

    #[test]
    fn mini_visits_share_weights_but_keep_the_coda_and_every_pass_in_distinct_slots() -> Result<()> {
        for (passes, count, global) in [(3, 48, 8), (2, 36, 6), (1, 24, 4)] {
            let c = mini(passes);
            let plan = c.visit_plan(None)?;
            let v = &plan.visits;
            assert_eq!(v.len(), count);
            assert_eq!(v.iter().filter(|x| !c.swa[x.layer]).count(), global);
            assert!(v.iter().all(|x| x.input_plane.is_none()) && plan.final_norm_plane.is_none());
            for (i, x) in v.iter().enumerate() {
                let (layer, pass, slot) = match i {
                    0..6 => (i, None, i),
                    _ if i >= count - 6 => (24 + i - count, None, 24 + i - count),
                    _ => (6 + (i - 6) % 12, Some((i - 6) / 12), if i < 18 { i } else { i + 6 }),
                };
                assert_eq!((x.visit, x.layer, x.core_pass, x.slot), (i, layer, pass, slot));
            }
        }
        Ok(())
    }

    #[test]
    fn first_bad_visit_identifies_the_shared_state_and_its_owner() -> Result<()> {
        let c = mini(3);
        let mut plan = c.visit_plan(None)?;
        plan.visits[18].slot = 6;
        plan.visits[30].slot = 6;
        let err = plan.check(&c, None).unwrap_err().to_string();
        for key in ["visit 18", "layer 6", "pass 1", "slot 6", "visit 6"] {
            assert!(err.contains(key), "{err}");
        }
        Ok(())
    }

    #[test]
    fn wrong_layer_pass_slot_order_and_missing_coda_are_rejected() {
        let c = mini(3);
        let check = |change: fn(&mut VisitPlan), want: &str| {
            let mut plan = c.visit_plan(None).unwrap();
            change(&mut plan);
            let err = plan.check(&c, None).unwrap_err().to_string();
            assert!(err.contains(want), "{err}");
        };
        check(|p| p.visits[7].layer = 8, "visit 7");
        check(|p| p.visits[30].core_pass = Some(1), "visit 30");
        check(|p| p.visits[18].slot = 36, "visit 18");
        check(|p| p.visits.swap(12, 13), "visit 12");
        check(|p| p.visits.truncate(42), "visit 42");
        check(|p| p.visits[42].input_plane = Some(0), "visit 42");
    }

    #[test]
    fn diagnostic_limit_is_on_slots_and_cannot_silently_skip_a_draft_write() -> Result<()> {
        let c = mini(3);
        // Visit 42 is coda slot 18. Visit 30 is the first slot of pass 2 (slot 36).
        let taps = [42, 30, 5, 48];
        c.check_diagnostic_taps(&taps, 37)?;
        let err = c.check_diagnostic_taps(&taps, 36).unwrap_err().to_string();
        assert!(err.contains("visit 30") && err.contains("slot 36") && err.contains("plane 1"), "{err}");
        Ok(())
    }

    #[test]
    fn input_order_is_checkpoint_order_even_for_the_same_weight_in_three_passes() -> Result<()> {
        for (passes, taps) in [(3, [5, 23, 41, 48]), (3, [30, 6, 18, 48]), (2, [35, 0, 18, 36])] {
            let plan = mini(passes).visit_plan(Some(&taps))?;
            for (plane, &visit) in taps[..3].iter().enumerate() {
                assert_eq!(plan.visits[visit].input_plane, Some(plane));
            }
            assert_eq!(plan.visits.iter().filter(|v| v.input_plane.is_some()).count(), 3);
            assert_eq!(plan.final_norm_plane, Some(3));
        }
        Ok(())
    }

    #[test]
    fn stale_depth_and_missing_or_redirected_writes_name_the_first_conflict() -> Result<()> {
        let c = mini(2);
        for (taps, want) in [([5, 23, 41, 48], "plane 2"), ([5, 23, 31, 48], "plane 3"), ([5, 5, 31, 36], "plane 1")] {
            let err = c.visit_plan(Some(&taps)).unwrap_err().to_string();
            assert!(err.contains(want), "{err}");
        }
        let taps = [35, 0, 18, 36];
        let mut p = c.visit_plan(Some(&taps))?;
        p.final_norm_plane = None;
        let err = p.check(&c, Some(&taps)).unwrap_err().to_string();
        assert!(err.contains("plane 3") && err.contains("final norm"), "{err}");
        p.visits[18].input_plane = None;
        let err = p.check(&c, Some(&taps)).unwrap_err().to_string();
        assert!(err.contains("visit 18") && err.contains("plane 2"), "{err}");
        p.visits[0].input_plane = Some(0);
        let err = p.check(&c, Some(&taps)).unwrap_err().to_string();
        assert!(err.contains("visit 0") && err.contains("plane 1"), "{err}");
        Ok(())
    }
}
