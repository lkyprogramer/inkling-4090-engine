// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! CPU-only sizing of simultaneous trunk states. No device, weights or scheduler are needed.

use super::*;
use crate::qwen4::draft::draft_ring;
use crate::qwen4::draft_ref::DraftSpec;
use serde_json::{json, Value};

/// Sizes in bytes and token positions. The first prompt is the main slot, then the side slots.
/// `capacity` is the session's allocated capacity, after any API-level rounding.
pub struct PoolInput {
    pub capacity: u32,
    pub tmax: usize,
    pub page_bytes: usize,
    pub pool_bytes: usize,
    pub fp8: bool,
    pub ahead: usize,
    pub rows: Vec<usize>,
    /// Previous committed boundaries for a host restore, one per slot (zero for a cold start).
    pub old_rows: Option<Vec<usize>>,
}

/// Reconstruct the allocation from the same config, checked trunk plan and buffer dimensions as
/// `Session::build`, `Session::attach_draft_with` and `Session::enable_pool`. The result accounts
/// for pool pages only. A positive balance does not establish GPU or scheduler admission.
pub fn inspect_pool(s: &Qwen4Spec, draft: Option<&DraftSpec>, input: &PoolInput) -> Result<Value> {
    Weights::validate_shapes(s)?;
    let cap = input.capacity as usize;
    if cap == 0 || !input.capacity.is_multiple_of(s.qsa.compress) || input.tmax == 0 {
        return Err(bad(format!("capacity {} must be a positive multiple of {}; tmax must be positive", input.capacity, s.qsa.compress)));
    }
    if input.rows.is_empty() || input.old_rows.as_ref().is_some_and(|old| old.len() != input.rows.len()) {
        return Err(bad("supply at least one prompt and, for a restore, one old position per prompt".into()));
    }
    if input.rows.iter().chain(input.old_rows.iter().flatten()).any(|&n| n > cap) {
        return Err(bad(format!("prompt or old position exceeds capacity {cap}")));
    }
    let (taps, ring, draft_rows) = match draft {
        None => (None, (0, 0), 0),
        Some(d) => {
            if d.block > input.tmax || d.target_layer_ids.iter().any(|&id| id >= s.layers.len().saturating_sub(1)) {
                return Err(bad("draft block exceeds tmax or tap does not have a next target layer".into()));
            }
            let (rows, elems) = draft_ring(d, s.hidden as usize, s.vocab as usize, input.tmax)?;
            (Some(d.taps(TapStyle::NextAttnInput)), (d.layers.checked_mul(2).ok_or_else(pool_overflow)?, elems), rows)
        }
    };
    let plan = ExecutionPlan::trunk(s, taps.as_ref()).map_err(bad)?;
    let slots = plan.check(s).map_err(bad)?;
    let sizes = StateSizes::new(s, input.capacity, input.tmax)?;
    let QsaLengths { kv, row, scales, tail } = QsaLengths::new(&s.qsa, cap, input.fp8)?;
    let shape =
        SlotShape { row, layers: slots.qsa, fp8: input.fp8, kv, scales, raw: sizes.raw, bkeys: sizes.bkeys, gdn: vec![(sizes.conv, sizes.ssm); slots.gdn], ple: vec![sizes.ple; slots.ple], ring };
    let layout = PoolLayout::new(shape, cap, input.page_bytes, tail)?;
    let page = layout.granule;
    let usable = input.pool_bytes / page * page;
    let startup = layout.startup_blocks * page;
    let rows_ahead = |rows: usize| rows.checked_add(input.ahead).map(|n| n.min(cap)).ok_or_else(pool_overflow);
    let mut slots_json = Vec::new();
    let mut totals = [0usize; 3];
    for (id, &prompt) in input.rows.iter().enumerate() {
        let old = input.old_rows.as_ref().map_or(0, |v| v[id]);
        let rows = [prompt, rows_ahead(prompt)?, rows_ahead(prompt.max(old))?];
        for (total, n) in totals.iter_mut().zip(rows) {
            *total = total.checked_add(layout.need(n)).ok_or_else(pool_overflow)?;
        }
        slots_json.push(json!({
            "slot": id, "prompt_rows": prompt, "old_rows": old,
            "prompt": layout.mapping(rows[0]), "start": layout.mapping(rows[1]), "restore": layout.mapping(rows[2]),
            "prompt_scale_bytes": if input.fp8 { prompt * s.qsa.kv_heads as usize * 2 * slots.qsa * 4 } else { 0 },
            "prompt_block_key_bytes": prompt.div_ceil(s.qsa.compress as usize) * idx_key_len(s.qsa.index_head_dim as usize)? * slots.qsa * 4,
        }));
    }
    let mut fixed = layout.carving(&layout.shape.fixed(), layout.fixed_blocks)?;
    let mut checkpoint = layout.carving(&layout.checkpoint_lens, layout.checkpoint_blocks)?;
    let common = json!({
        "gdn_conv": sizes.conv * slots.gdn * 4, "gdn_state": sizes.ssm * slots.gdn * 4,
        "ple_history": sizes.ple * slots.ple * 4, "draft_ring": ring.0 * ring.1 * 4,
    });
    fixed["buffer_bytes"] = common.clone();
    fixed["buffer_bytes"]["indexer_raw_ring"] = json!(sizes.raw * slots.qsa * 4);
    fixed["buffer_bytes"]["indexer_block_keys"] = json!(sizes.bkeys * slots.qsa * 4);
    fixed["buffer_bytes"]["kv_scales"] = json!(if input.fp8 { scales * 2 * slots.qsa * 4 } else { 0 });
    checkpoint["buffer_bytes"] = common;
    checkpoint["buffer_bytes"]["indexer_raw_tail"] = json!(tail * slots.qsa * 4);
    let [prompt, start, restore] = totals;
    Ok(json!({
        "scope": "CPU pool pages only; each slot holds one pooled prompt-end checkpoint; no sharing or eviction",
        "excluded": ["scheduler growth reserves and reclaimable lanes", "state-count limits and in-flight copies", "standalone checkpoints, graphs, weights and workspace", "host and device free memory"],
        "plan": {"fingerprint": format!("{:016x}", plan.fingerprint()), "qsa": slots.qsa, "gdn": slots.gdn, "ple": slots.ple,
                 "draft_layers": ring.0 / 2, "draft_ring_rows": draft_rows},
        "capacity": cap, "tmax": input.tmax, "ahead": input.ahead,
        "kv": {"format": if input.fp8 { "fp8" } else { "f16" }, "regions": slots.qsa * 2, "row_bytes_per_region": row, "capacity_pages_per_region": layout.region},
        "fixed": fixed, "checkpoint": checkpoint,
        "pool": {"requested_bytes": input.pool_bytes, "page_bytes": page, "pages": usable / page, "usable_bytes": usable, "unusable_tail_bytes": input.pool_bytes - usable},
        "startup": {"full_slot_plus_second_checkpoint_bytes": startup, "fits": layout.check_size(input.pool_bytes).is_ok()},
        "slots": slots_json,
        "prompt": balance(prompt, usable, page)?, "start": balance(start, usable, page)?, "restore": balance(restore, usable, page)?,
    }))
}

fn balance(need: usize, usable: usize, page: usize) -> Result<Value> {
    let left = i64::try_from(usable as i128 - need as i128).map_err(|_| pool_overflow())?;
    Ok(json!({"pages": need / page, "mapped_bytes": need, "mapped_mib": need as f64 / 1048576.0,
              "balance_bytes": left, "balance_mib": left as f64 / 1048576.0, "fits_pool": need <= usable}))
}

impl PoolLayout {
    fn mapping(&self, rows: usize) -> Value {
        let pages = self.blocks(rows);
        let kv = self.need(rows) - self.need(0);
        let payload = rows * self.shape.row * 2 * self.shape.layers;
        json!({
            "rows": rows, "mapped_rows": self.mapped_rows(pages), "pages_per_region": pages,
            "kv_payload_bytes": payload, "kv_mapped_bytes": kv, "kv_page_padding_bytes": kv - payload,
            "slot_pages": self.need(rows) / self.granule, "slot_bytes": self.need(rows),
        })
    }

    fn carving(&self, lens: &[usize], pages: usize) -> Result<Value> {
        let carved = carved_bytes(lens)?;
        let payload = lens.iter().sum::<usize>() * 4;
        let mapped = pages * self.granule;
        Ok(json!({
            "buffers": lens.len(), "payload_bytes": payload, "carved_bytes": carved, "alignment_padding_bytes": carved - payload,
            "pages": pages, "mapped_bytes": mapped, "page_padding_bytes": mapped - carved,
        }))
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;
    use crate::qwen4::{config::tests::release, draft_ref::tests::release_config};

    const MIB: usize = 1 << 20;

    fn example() -> (Qwen4Spec, DraftSpec, PoolInput) {
        let s = Qwen4Spec::from_value(&release()).unwrap();
        let draft = DraftSpec::from_value(&release_config()).unwrap();
        let input = PoolInput { capacity: 206848, tmax: 4096, page_bytes: 2 * MIB, pool_bytes: 5120 * MIB, fp8: true, ahead: 4096, rows: vec![204800, 8192, 32768], old_rows: None };
        (s, draft, input)
    }

    #[test]
    fn release_configs_reproduce_the_three_historical_layouts() {
        let (s, d, mut input) = example();
        for (side, prompt, start, left) in [(8192, 3696, 3816, 1304), (32768, 4176, 4296, 824), (92160, 5376, 5496, -376)] {
            input.rows = vec![204800, side, side];
            let v = inspect_pool(&s, Some(&d), &input).unwrap();
            assert_eq!(v["fixed"]["mapped_bytes"], 408 * MIB);
            assert_eq!(v["fixed"]["buffer_bytes"]["indexer_block_keys"], 505 * MIB / 2);
            assert_eq!(v["fixed"]["buffer_bytes"]["draft_ring"], 40 * MIB);
            assert_eq!(v["checkpoint"]["mapped_bytes"], 104 * MIB);
            assert_eq!(v["checkpoint"]["buffer_bytes"]["indexer_raw_tail"], 10 * 3 * 128 * 4);
            assert_eq!(v["slots"][0]["start"]["rows"], input.capacity);
            assert_eq!(v["prompt"]["mapped_bytes"], prompt * MIB);
            assert_eq!(v["start"]["mapped_bytes"], start * MIB);
            assert_eq!(v["start"]["balance_bytes"], left * MIB as i64);
            assert_eq!(v["start"]["fits_pool"], left >= 0);
            assert_eq!(v["start"], v["restore"]);
        }
    }

    #[test]
    fn one_page_short_and_long_history_are_distinct_from_startup() {
        let (s, d, mut input) = example();
        input.old_rows = Some(vec![0, 92160, 8192]);
        input.pool_bytes = 4056 * MIB;
        let v = inspect_pool(&s, Some(&d), &input).unwrap();
        assert_eq!(v["start"]["balance_bytes"], 0);
        assert_eq!(v["start"]["fits_pool"], true);
        assert_eq!(v["restore"]["mapped_bytes"], 4896 * MIB);
        assert_eq!(v["restore"]["fits_pool"], false);
        assert_eq!(v["slots"][1]["restore"]["pages_per_region"], 24);
        assert_eq!(v["slots"][2]["restore"]["pages_per_region"], 9);
        input.pool_bytes -= 1;
        let v = inspect_pool(&s, Some(&d), &input).unwrap();
        assert_eq!(v["pool"]["unusable_tail_bytes"], input.page_bytes - 1);
        assert_eq!(v["start"]["balance_bytes"], -(input.page_bytes as i64));
        assert_eq!(v["start"]["fits_pool"], false);
        assert_eq!(v["startup"]["fits"], true);
        input.rows = vec![1];
        input.old_rows = None;
        input.pool_bytes = 2656 * MIB - input.page_bytes;
        let v = inspect_pool(&s, Some(&d), &input).unwrap();
        assert_eq!(v["startup"]["fits"], false);
        assert_eq!(v["start"]["fits_pool"], true);
    }

    #[test]
    fn per_region_boundaries_precision_and_draft_window() {
        let (s, d, mut input) = example();
        input.rows = vec![4095, 4096, 4097];
        input.ahead = 0;
        let v = inspect_pool(&s, None, &input).unwrap();
        assert_eq!(v["fixed"]["buffer_bytes"]["draft_ring"], 0);
        assert_eq!(v["fixed"]["buffer_bytes"]["kv_scales"], 206848 * 2 * 2 * 10 * 4);
        for (i, pages) in [1, 1, 2].into_iter().enumerate() {
            assert_eq!(v["slots"][i]["start"]["pages_per_region"], pages);
        }
        input.fp8 = false;
        input.tmax = 1024;
        let v = inspect_pool(&s, Some(&d), &input).unwrap();
        assert_eq!(v["plan"]["draft_ring_rows"], 2056);
        assert_eq!(v["fixed"]["buffer_bytes"]["kv_scales"], 0);
        assert_eq!(v["fixed"]["buffer_bytes"]["indexer_raw_ring"], 1027 * 128 * 10 * 4);
        assert_eq!(v["kv"]["row_bytes_per_region"], 1024);
        assert_eq!(v["slots"][2]["start"]["kv_mapped_bytes"], 120 * MIB);
    }

    #[test]
    fn malformed_or_overflowing_sizes_are_rejected_before_reporting() {
        let (s, mut d, mut input) = example();
        for page in [0, 1usize << (usize::BITS - 1)] {
            input.page_bytes = page;
            assert!(inspect_pool(&s, None, &input).is_err());
        }
        input.page_bytes = 2 * MIB;
        input.old_rows = Some(vec![0, 0, input.capacity as usize + 1]);
        assert!(inspect_pool(&s, None, &input).is_err());
        input.old_rows = Some(vec![0]);
        assert!(inspect_pool(&s, None, &input).is_err());
        input.old_rows = None;
        input.ahead = usize::MAX;
        assert!(inspect_pool(&s, None, &input).is_err());
        input.ahead = 0;
        d.window = usize::MAX;
        assert!(inspect_pool(&s, Some(&d), &input).is_err());
        d.window = 2048;
        d.vocab += 1;
        assert!(inspect_pool(&s, Some(&d), &input).is_err());
        input.capacity -= 1;
        assert!(inspect_pool(&s, None, &input).is_err());
        assert!(carved_bytes(&[usize::MAX / 4]).is_err());
    }
}
