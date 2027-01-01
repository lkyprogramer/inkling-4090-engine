// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD

use super::{bf16_rows_q8_0, row_positions, SPARSE_ROWS};

mod assets;

fn bf16(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
}

#[test]
fn bf16_rows_q8_0_quantises_each_row_and_appends() {
    let rows: Vec<Vec<f32>> = (0..3).map(|r| (0..64).map(|i| ((i * 7 + r * 13) % 29) as f32 * 0.25 - 3.0).collect()).collect();
    let raw: Vec<u8> = rows.iter().flat_map(|r| bf16(r)).collect();
    let mut got = vec![9u8; 5];
    bf16_rows_q8_0(&raw, 64, &mut got).unwrap();
    assert_eq!(got.len(), 5 + 3 * 2 * 34);
    assert_eq!(&got[..5], &[9u8; 5]);
    for (r, row) in rows.iter().enumerate() {
        let exact: Vec<f32> = bf16(row).as_chunks::<2>().0.iter().map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)).collect();
        let mut want = vec![0u8; 2 * 34];
        astral_quant::quantize_q8_0_into(&exact, &mut want).unwrap();
        assert_eq!(&got[5 + r * 68..5 + (r + 1) * 68], &want[..], "row {r}");
    }
}

#[test]
fn row_positions_start_each_sparse_block() {
    assert_eq!(row_positions(5, 1), vec![5]);
    assert_eq!(row_positions(5, 128), vec![5]);
    assert_eq!(row_positions(5, 129), vec![5, 133]);
    let p = row_positions(1000, 1024);
    assert_eq!(p.len(), 8);
    assert_eq!(p[7], 1000 + 7 * SPARSE_ROWS as i32);
}

#[test]
fn bf16_rows_q8_0_max_limits_values_and_matches_at_127() {
    let rows: Vec<Vec<f32>> = (0..2).map(|r| (0..96).map(|i| ((i * 11 + r * 5) % 37) as f32 * 0.37 - 6.5).collect()).collect();
    let raw: Vec<u8> = rows.iter().flat_map(|r| bf16(r)).collect();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    bf16_rows_q8_0(&raw, 96, &mut a).unwrap();
    super::bf16_rows_q8_0_max(&raw, 96, 127, &mut b).unwrap();
    assert_eq!(a, b);
    for max in [31u8, 15] {
        let mut got = vec![7u8; 3];
        super::bf16_rows_q8_0_max(&raw, 96, max, &mut got).unwrap();
        assert_eq!(got.len(), 3 + 2 * 3 * 34);
        for blk in got[3..].chunks(34) {
            let q: Vec<i8> = blk[2..].iter().map(|&v| v as i8).collect();
            assert!(q.iter().all(|&v| i32::from(v).abs() <= i32::from(max)), "max {max}");
            assert!(q.iter().any(|&v| i32::from(v).abs() == i32::from(max)), "max {max}");
        }
    }
    assert!(super::bf16_rows_q8_0_max(&raw, 96, 0, &mut b).is_err());
    assert!(super::bf16_rows_q8_0_max(&raw, 96, 128, &mut b).is_err());
}

#[test]
fn bf16_rows_q8_0_rejects_bad_widths() {
    let mut out = Vec::new();
    assert!(bf16_rows_q8_0(&[0u8; 96], 48, &mut out).is_err());
    assert!(bf16_rows_q8_0(&[0u8; 130], 64, &mut out).is_err());
    assert!(bf16_rows_q8_0(&[], 0, &mut out).is_err());
    assert!(out.is_empty());
}

#[test]
fn parallel_split_plane_q8_0_matches_reference_across_modes_and_threads() {
    let (n, k) = (19usize, 96usize);
    let raw: Vec<u8> = (0..n)
        .flat_map(|r| {
            let row: Vec<f32> = (0..k).map(|c| if r == 7 && c < 32 { 0.0 } else { ((c * 13 + r * 29) % 53) as f32 * 0.27 - 6.9 }).collect();
            bf16(&row)
        })
        .collect();

    // Standard Q8_0 (max = 127) vs bf16_rows_q8_0 + repack_q8_0.
    let mut ref_blocks = Vec::new();
    bf16_rows_q8_0(&raw, k, &mut ref_blocks).unwrap();
    let (want_qs, want_sc) = astral_quant::repack_q8_0(&ref_blocks).unwrap();
    for threads in [1usize, 4, 7] {
        let (qs, sc) = astral_quant::quantize_bf16_q8_0_planes(&raw, k, 127, threads).unwrap();
        assert_eq!((qs, sc), (want_qs.clone(), want_sc.clone()), "q8 threads={threads}");
    }

    // Clamped modes (max = 31, max = 15) vs bf16_rows_q8_0_max + repack_q8_0, plus packed q6 parity.
    for max in [31u8, 15] {
        let mut ref_blocks = Vec::new();
        super::bf16_rows_q8_0_max(&raw, k, max, &mut ref_blocks).unwrap();
        let (want_qs, want_sc) = astral_quant::repack_q8_0(&ref_blocks).unwrap();
        let want_q6 = astral_quant::pack_q6_rows_parallel(&want_qs, n, k, 1).unwrap();
        for threads in [1usize, 4, 7] {
            let (qs, sc) = astral_quant::quantize_bf16_q8_0_planes(&raw, k, max, threads).unwrap();
            assert_eq!((&qs, &sc), (&want_qs, &want_sc), "max={max} threads={threads}");
            let got_q6 = astral_quant::pack_q6_rows_parallel(&qs, n, k, threads).unwrap();
            assert_eq!(got_q6, want_q6, "q6 max={max} threads={threads}");
        }
    }

    // Stacked multi-tensor append via quantize_bf16_q8_0_planes_into matches Load::q8 stacking.
    let split_row = 7usize;
    let (part_a, part_b) = raw.split_at(split_row * k * 2);
    let (mut qs, mut sc) = (vec![0u8; split_row * k], vec![0u8; split_row * (k / 16)]);
    astral_quant::quantize_bf16_q8_0_planes_into(part_a, k, 127, 4, &mut qs, &mut sc).unwrap();
    let (q0, s0) = (qs.len(), sc.len());
    qs.resize(q0 + (n - split_row) * k, 0);
    sc.resize(s0 + (n - split_row) * (k / 16), 0);
    astral_quant::quantize_bf16_q8_0_planes_into(part_b, k, 127, 7, &mut qs[q0..], &mut sc[s0..]).unwrap();
    assert_eq!((qs, sc), (want_qs, want_sc));
}

struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> TempDir {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!("astral-q4-experts-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir(&p).unwrap();
    TempDir(p)
}

fn write_safetensors(dir: &std::path::Path, tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) {
    use std::io::Write;
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for (name, dtype, shape, data) in tensors {
        header.insert((*name).into(), serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [off, off + data.len()] }));
        off += data.len();
    }
    let hb = serde_json::to_vec(&header).unwrap();
    let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    for (_, _, _, data) in tensors {
        f.write_all(data).unwrap();
    }
}

fn make_expert_tensors(base: &str, experts: usize, inter: usize, hidden: usize, seed: u64) -> Vec<(String, &'static str, Vec<u64>, Vec<u8>)> {
    let mut s = seed;
    let mut next = || -> u64 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        s >> 33
    };
    let mut out = Vec::with_capacity(experts * 9);
    for e in 0..experts {
        let gu_s2 = 1e-3f32 * (1.0 + (e % 7) as f32 * 0.25);
        let d_s2 = 2e-3f32 * (1.0 + (e % 5) as f32 * 0.5);
        for (proj, n, k, s2) in [("gate_proj", inter, hidden, gu_s2), ("up_proj", inter, hidden, gu_s2), ("down_proj", hidden, inter, d_s2)] {
            let p = format!("{}{base}.{e}.{proj}", super::PREFIX);
            let w: Vec<u8> = (0..n * k / 2).map(|_| next() as u8).collect();
            let sc: Vec<u8> = (0..n * k / 16).map(|_| (next() % 0x7f) as u8).collect();
            out.push((format!("{p}.weight"), "U8", vec![n as u64, (k / 2) as u64], w));
            out.push((format!("{p}.weight_scale"), "F8_E4M3", vec![n as u64, (k / 16) as u64], sc));
            out.push((format!("{p}.weight_scale_2"), "F32", vec![], s2.to_le_bytes().to_vec()));
        }
    }
    out
}

fn serial_reference_experts(
    set: &super::SafetensorsSet,
    overlay: Option<&super::SafetensorsSet>,
    overlaid: &std::sync::Mutex<std::collections::BTreeSet<String>>,
    base: &str,
    experts: usize,
    inter: usize,
    hidden: usize,
) -> super::Result<super::ExpertPlanes> {
    let read = |name: &str| -> super::Result<Vec<u8>> {
        let full = super::Load::full(name);
        let t = set.tensor(&full).ok_or_else(|| super::bad(format!("missing tensor {full}")))?;
        if let Some(o) = overlay
            && let Some(v) = o.tensor(&full)
        {
            if v.dtype != t.dtype || v.shape != t.shape {
                return Err(super::bad(format!("overlay {full}: {} {:?} where the checkpoint has {} {:?}", v.dtype, v.shape, t.dtype, t.shape)));
            }
            overlaid.lock().unwrap().insert(full.clone());
            return o.read(&full, 4 << 30);
        }
        set.read(&full, 4 << 30)
    };
    let planes = |name: &str, n: usize, k: usize| -> super::Result<astral_quant::Nvfp4Planes> {
        let w = read(&format!("{name}.weight"))?;
        let s = read(&format!("{name}.weight_scale"))?;
        let s2 = read(&format!("{name}.weight_scale_2"))?;
        let [a, b, c, d] = s2.as_slice() else { return Err(super::bad(format!("{name}.weight_scale_2: {} bytes", s2.len()))) };
        astral_quant::modelopt_nvfp4_to_planes(&w, &s, f32::from_le_bytes([*a, *b, *c, *d]), n, k)
    };
    let (mut gq, mut ga, mut gs) = (Vec::with_capacity(experts * inter * hidden), Vec::new(), Vec::with_capacity(experts));
    let (mut dq, mut da, mut ds) = (Vec::with_capacity(experts * inter * hidden / 2), Vec::new(), Vec::with_capacity(experts));
    for e in 0..experts {
        let b = format!("{base}.{e}");
        let g = planes(&format!("{b}.gate_proj"), inter, hidden)?;
        let u = planes(&format!("{b}.up_proj"), inter, hidden)?;
        let gu = astral_quant::stack_nvfp4_rows(&[&g, &u])?;
        gq.extend_from_slice(&gu.qs);
        ga.extend_from_slice(&gu.aux);
        gs.push(gu.mat_scale);
        let d = planes(&format!("{b}.down_proj"), hidden, inter)?;
        dq.extend_from_slice(&d.qs);
        da.extend_from_slice(&d.aux);
        ds.push(d.mat_scale);
    }
    Ok(super::ExpertPlanes { gq, ga, gs, dq, da, ds })
}

#[test]
fn parallel_experts_match_serial_and_reserve_exact_capacities() {
    let (experts, inter, hidden) = (13usize, 32usize, 64usize);
    let base = "layers.0.mlp.experts";
    let d = temp_dir("parity");
    let owned = make_expert_tensors(base, experts, inter, hidden, 42);
    let refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
    write_safetensors(&d.0, &refs);
    let set = super::SafetensorsSet::open(&d.0).unwrap();

    let ref_ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let want = serial_reference_experts(&set, None, &ref_ov, base, experts, inter, hidden).unwrap();

    for threads in [1usize, 2, 4] {
        let ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let got = super::load_experts_planes(&set, None, &ov, base, experts, inter, hidden, threads).unwrap();
        assert_eq!(got.gq, want.gq, "gq threads={threads}");
        assert_eq!(got.ga, want.ga, "ga threads={threads}");
        assert_eq!(got.gs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.gs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "gs threads={threads}");
        assert_eq!(got.dq, want.dq, "dq threads={threads}");
        assert_eq!(got.da, want.da, "da threads={threads}");
        assert_eq!(got.ds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.ds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "ds threads={threads}");
        assert_eq!(got.gq.capacity(), experts * inter * hidden);
        assert_eq!(got.ga.capacity(), experts * inter * hidden / 8);
        assert_eq!(got.gs.capacity(), experts);
        assert_eq!(got.dq.capacity(), experts * inter * hidden / 2);
        assert_eq!(got.da.capacity(), experts * inter * hidden / 16);
        assert_eq!(got.ds.capacity(), experts);
        assert!(ov.into_inner().unwrap().is_empty());
    }
}

#[test]
fn parallel_experts_overlay_and_error_cases() {
    let (experts, inter, hidden) = (8usize, 16usize, 32usize);
    let base = "layers.3.mlp.experts";
    let d_base = temp_dir("ov-base");
    let owned = make_expert_tensors(base, experts, inter, hidden, 7);
    let refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
    write_safetensors(&d_base.0, &refs);
    let set = super::SafetensorsSet::open(&d_base.0).unwrap();

    // Valid overlay replacing expert 2's gate_proj weight and expert 5's down_proj weight_scale.
    let d_ov = temp_dir("ov-good");
    let ov_gate_name = format!("{}{base}.2.gate_proj.weight", super::PREFIX);
    let ov_down_sc_name = format!("{}{base}.5.down_proj.weight_scale", super::PREFIX);
    let ov_tensors = vec![
        (ov_gate_name.as_str(), "U8", vec![inter as u64, (hidden / 2) as u64], vec![0x5a; inter * hidden / 2]),
        (ov_down_sc_name.as_str(), "F8_E4M3", vec![hidden as u64, (inter / 16) as u64], vec![0x38; hidden * inter / 16]),
    ];
    write_safetensors(&d_ov.0, &ov_tensors);
    let ov_set = super::SafetensorsSet::open(&d_ov.0).unwrap();

    let ref_ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let want = serial_reference_experts(&set, Some(&ov_set), &ref_ov, base, experts, inter, hidden).unwrap();
    let par_ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let got = super::load_experts_planes(&set, Some(&ov_set), &par_ov, base, experts, inter, hidden, 4).unwrap();
    assert_eq!((got.gq, got.ga, got.dq, got.da), (want.gq, want.ga, want.dq, want.da));
    assert_eq!(par_ov.into_inner().unwrap(), ref_ov.into_inner().unwrap());

    // Mismatched overlay dtype/shape is rejected with the same error message.
    let d_bad_ov = temp_dir("ov-bad");
    write_safetensors(&d_bad_ov.0, &[(ov_gate_name.as_str(), "I8", vec![inter as u64, (hidden / 2) as u64], vec![0; inter * hidden / 2])]);
    let bad_ov_set = super::SafetensorsSet::open(&d_bad_ov.0).unwrap();
    let err = super::load_experts_planes(&set, Some(&bad_ov_set), &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 4).err().unwrap().to_string();
    assert!(err.contains(&format!("overlay {ov_gate_name}: I8")), "{err}");

    // Mismatched gate_proj / up_proj weight_scale_2 is rejected.
    let d_mismatch = temp_dir("scale-mismatch");
    let mut bad_owned = owned.clone();
    let up_s2_name = format!("{}{base}.4.up_proj.weight_scale_2", super::PREFIX);
    for (n, _, _, b) in &mut bad_owned {
        if n == &up_s2_name {
            *b = 9.5e-2f32.to_le_bytes().to_vec();
        }
    }
    let bad_refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = bad_owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
    write_safetensors(&d_mismatch.0, &bad_refs);
    let mismatch_set = super::SafetensorsSet::open(&d_mismatch.0).unwrap();
    let err = super::load_experts_planes(&mismatch_set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 4).err().unwrap().to_string();
    assert!(err.contains("stack nvfp4: mat_scale") && err.contains("differ"), "{err}");
}

#[test]
fn per_projection_expert_loaders_skip_unused_tensors_and_match_serial() {
    let (experts, inter, hidden) = (13usize, 32usize, 64usize);
    let base = "layers.1.mlp.experts";
    let owned = make_expert_tensors(base, experts, inter, hidden, 99);

    let d_full = temp_dir("part-full");
    let full_refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
    write_safetensors(&d_full.0, &full_refs);
    let full_set = super::SafetensorsSet::open(&d_full.0).unwrap();
    let ref_ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let want = serial_reference_experts(&full_set, None, &ref_ov, base, experts, inter, hidden).unwrap();

    // Safetensors set omitting gate_proj and up_proj: down-only loader must succeed without touching them.
    let d_down = temp_dir("part-down-only");
    let down_refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned.iter().filter(|(n, _, _, _)| n.contains(".down_proj.")).map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
    write_safetensors(&d_down.0, &down_refs);
    let down_set = super::SafetensorsSet::open(&d_down.0).unwrap();
    assert!(super::load_expert_gate_up_planes(&down_set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 1).is_err());

    // Safetensors set omitting down_proj: gate_up-only loader must succeed without touching it.
    let d_gu = temp_dir("part-gu-only");
    let gu_refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned.iter().filter(|(n, _, _, _)| !n.contains(".down_proj.")).map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
    write_safetensors(&d_gu.0, &gu_refs);
    let gu_set = super::SafetensorsSet::open(&d_gu.0).unwrap();
    assert!(super::load_expert_down_planes(&gu_set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 1).is_err());

    for threads in [1usize, 2, 4] {
        let ov_d = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let got_d = super::load_expert_down_planes(&down_set, None, &ov_d, base, experts, inter, hidden, threads).unwrap();
        assert_eq!(got_d.q, want.dq, "down q threads={threads}");
        assert_eq!(got_d.a, want.da, "down a threads={threads}");
        assert_eq!(got_d.s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.ds.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "down s threads={threads}");
        assert_eq!(got_d.q.capacity(), experts * inter * hidden / 2);
        assert_eq!(got_d.a.capacity(), experts * inter * hidden / 16);
        assert_eq!(got_d.s.capacity(), experts);
        assert!(ov_d.into_inner().unwrap().is_empty());

        let ov_gu = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let got_gu = super::load_expert_gate_up_planes(&gu_set, None, &ov_gu, base, experts, inter, hidden, threads).unwrap();
        assert_eq!(got_gu.q, want.gq, "gu q threads={threads}");
        assert_eq!(got_gu.a, want.ga, "gu a threads={threads}");
        assert_eq!(got_gu.s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.gs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "gu s threads={threads}");
        assert_eq!(got_gu.q.capacity(), experts * inter * hidden);
        assert_eq!(got_gu.a.capacity(), experts * inter * hidden / 8);
        assert_eq!(got_gu.s.capacity(), experts);
        assert!(ov_gu.into_inner().unwrap().is_empty());
    }
}

#[test]
fn per_projection_expert_loaders_overlay_validation_and_edge_cases() {
    let (experts, inter, hidden) = (8usize, 16usize, 32usize);
    let base = "layers.4.mlp.experts";
    let d_base = temp_dir("part-ov-base");
    let owned = make_expert_tensors(base, experts, inter, hidden, 17);
    let refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
    write_safetensors(&d_base.0, &refs);
    let set = super::SafetensorsSet::open(&d_base.0).unwrap();

    // Valid overlay covering one gate_proj tensor and one down_proj tensor: each loader records only its own.
    let d_ov = temp_dir("part-ov-good");
    let ov_gate_name = format!("{}{base}.2.gate_proj.weight", super::PREFIX);
    let ov_down_sc_name = format!("{}{base}.5.down_proj.weight_scale", super::PREFIX);
    let ov_tensors = vec![
        (ov_gate_name.as_str(), "U8", vec![inter as u64, (hidden / 2) as u64], vec![0x5a; inter * hidden / 2]),
        (ov_down_sc_name.as_str(), "F8_E4M3", vec![hidden as u64, (inter / 16) as u64], vec![0x38; hidden * inter / 16]),
    ];
    write_safetensors(&d_ov.0, &ov_tensors);
    let ov_set = super::SafetensorsSet::open(&d_ov.0).unwrap();

    let ref_ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let want = serial_reference_experts(&set, Some(&ov_set), &ref_ov, base, experts, inter, hidden).unwrap();

    let gu_ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let got_gu = super::load_expert_gate_up_planes(&set, Some(&ov_set), &gu_ov, base, experts, inter, hidden, 4).unwrap();
    assert_eq!((got_gu.q, got_gu.a), (want.gq, want.ga));
    assert_eq!(gu_ov.into_inner().unwrap(), std::collections::BTreeSet::from([ov_gate_name.clone()]));

    let d_ov_used = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let got_d = super::load_expert_down_planes(&set, Some(&ov_set), &d_ov_used, base, experts, inter, hidden, 4).unwrap();
    assert_eq!((got_d.q, got_d.a), (want.dq, want.da));
    assert_eq!(d_ov_used.into_inner().unwrap(), std::collections::BTreeSet::from([ov_down_sc_name.clone()]));

    // Mismatched dtype/shape overlay on active projection is rejected; on skipped projection it is not read.
    let d_bad_gate = temp_dir("part-ov-bad-gate");
    write_safetensors(&d_bad_gate.0, &[(ov_gate_name.as_str(), "I8", vec![inter as u64, (hidden / 2) as u64], vec![0; inter * hidden / 2])]);
    let bad_gate_set = super::SafetensorsSet::open(&d_bad_gate.0).unwrap();
    let err = super::load_expert_gate_up_planes(&set, Some(&bad_gate_set), &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 4).err().unwrap().to_string();
    assert!(err.contains(&format!("overlay {ov_gate_name}: I8")), "{err}");
    let skipped_ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
    super::load_expert_down_planes(&set, Some(&bad_gate_set), &skipped_ov, base, experts, inter, hidden, 4).unwrap();
    assert!(skipped_ov.into_inner().unwrap().is_empty());

    let d_bad_down = temp_dir("part-ov-bad-down");
    write_safetensors(&d_bad_down.0, &[(ov_down_sc_name.as_str(), "U8", vec![hidden as u64, (inter / 16) as u64], vec![0; hidden * inter / 16])]);
    let bad_down_set = super::SafetensorsSet::open(&d_bad_down.0).unwrap();
    let err = super::load_expert_down_planes(&set, Some(&bad_down_set), &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 4).err().unwrap().to_string();
    assert!(err.contains(&format!("overlay {ov_down_sc_name}: U8")), "{err}");
    let skipped_ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
    super::load_expert_gate_up_planes(&set, Some(&bad_down_set), &skipped_ov, base, experts, inter, hidden, 4).unwrap();
    assert!(skipped_ov.into_inner().unwrap().is_empty());

    // Zero experts returns empty buffers without spawning threads; non-multiple-of-16 dims are rejected.
    let empty_gu = super::load_expert_gate_up_planes(&set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, 0, inter, hidden, 4).unwrap();
    assert!(empty_gu.q.is_empty() && empty_gu.a.is_empty() && empty_gu.s.is_empty());
    let empty_d = super::load_expert_down_planes(&set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, 0, inter, hidden, 4).unwrap();
    assert!(empty_d.q.is_empty() && empty_d.a.is_empty() && empty_d.s.is_empty());

    let err_gu = super::load_expert_gate_up_planes(&set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, 24, hidden, 2).err().unwrap().to_string();
    assert!(err_gu.contains("multiples of 16"), "{err_gu}");
    let err_d = super::load_expert_down_planes(&set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, 24, 2).err().unwrap().to_string();
    assert!(err_d.contains("multiples of 16"), "{err_d}");
}

#[test]
#[ignore]
fn bench_qwen4_1layer_hybrid_experts() {
    use std::time::Instant;
    let (experts, inter, hidden) = (256usize, 512usize, 2048usize);
    let base = "layers.0.mlp.experts";
    let d = temp_dir("bench-hybrid");
    let owned = make_expert_tensors(base, experts, inter, hidden, 12345);
    let refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
    write_safetensors(&d.0, &refs);
    drop(refs);
    drop(owned);
    let set = super::SafetensorsSet::open(&d.0).unwrap();

    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };

    // Warmup
    let _ = super::load_experts_planes(&set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 4).unwrap();

    let iters = 5;
    let (mut all_ms, mut gu_ms, mut down_ms) = (Vec::with_capacity(iters), Vec::with_capacity(iters), Vec::with_capacity(iters));
    let (mut all_bytes, mut gu_bytes, mut down_bytes) = (0usize, 0usize, 0usize);
    for _ in 0..iters {
        let t0 = Instant::now();
        let p = super::load_experts_planes(&set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 4).unwrap();
        all_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        all_bytes = p.gq.capacity() + p.ga.capacity() + p.gs.capacity() * 4 + p.dq.capacity() + p.da.capacity() + p.ds.capacity() * 4;
        std::hint::black_box(p);

        let t0 = Instant::now();
        let p = super::load_expert_gate_up_planes(&set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 4).unwrap();
        gu_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        gu_bytes = p.q.capacity() + p.a.capacity() + p.s.capacity() * 4;
        std::hint::black_box(p);

        let t0 = Instant::now();
        let p = super::load_expert_down_planes(&set, None, &std::sync::Mutex::new(std::collections::BTreeSet::new()), base, experts, inter, hidden, 4).unwrap();
        down_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        down_bytes = p.q.capacity() + p.a.capacity() + p.s.capacity() * 4;
        std::hint::black_box(p);
    }

    let a_med = median(all_ms.clone());
    let g_med = median(gu_ms.clone());
    let d_med = median(down_ms.clone());
    eprintln!("=== Qwen4-35B-A3B 1-layer hybrid partial-load benchmark (256 experts, inter=512, hidden=2048, 4 threads) ===");
    eprintln!("All 3 projections : {a_med:.2} ms (host {:.2} MiB, runs: {all_ms:.1?})", all_bytes as f64 / (1024.0 * 1024.0));
    eprintln!("gate_up only      : {g_med:.2} ms (host {:.2} MiB, speedup: {:.2}x, runs: {gu_ms:.1?})", gu_bytes as f64 / (1024.0 * 1024.0), a_med / g_med);
    eprintln!("down only         : {d_med:.2} ms (host {:.2} MiB, speedup: {:.2}x, runs: {down_ms:.1?})", down_bytes as f64 / (1024.0 * 1024.0), a_med / d_med);
}

#[test]
#[ignore]
fn bench_qwen4_1layer_experts() {
    use std::time::Instant;
    let (experts, inter, hidden) = (256usize, 512usize, 2048usize);
    let base = "layers.0.mlp.experts";
    let d = temp_dir("bench");
    let owned = make_expert_tensors(base, experts, inter, hidden, 12345);
    let refs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = owned.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone())).collect();
    write_safetensors(&d.0, &refs);
    drop(refs);
    drop(owned);
    let set = super::SafetensorsSet::open(&d.0).unwrap();

    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };

    // Warmup + bit-exact check
    let ov0 = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let serial_ref = serial_reference_experts(&set, None, &ov0, base, experts, inter, hidden).unwrap();
    let ov1 = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let par_ref = super::load_experts_planes(&set, None, &ov1, base, experts, inter, hidden, 4).unwrap();
    assert_eq!(par_ref.gq, serial_ref.gq);
    assert_eq!(par_ref.ga, serial_ref.ga);
    assert_eq!(par_ref.gs, serial_ref.gs);
    assert_eq!(par_ref.dq, serial_ref.dq);
    assert_eq!(par_ref.da, serial_ref.da);
    assert_eq!(par_ref.ds, serial_ref.ds);
    drop(serial_ref);
    drop(par_ref);

    let iters = 5;
    let mut serial_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let t0 = Instant::now();
        let p = serial_reference_experts(&set, None, &ov, base, experts, inter, hidden).unwrap();
        serial_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(p);
    }

    let mut par1_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let t0 = Instant::now();
        let p = super::load_experts_planes(&set, None, &ov, base, experts, inter, hidden, 1).unwrap();
        par1_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(p);
    }

    let mut par4_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let ov = std::sync::Mutex::new(std::collections::BTreeSet::new());
        let t0 = Instant::now();
        let p = super::load_experts_planes(&set, None, &ov, base, experts, inter, hidden, 4).unwrap();
        par4_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(p);
    }

    // Pure CPU repack benchmark (serial old vs 4-thread new modelopt_nvfp4_to_planes_into)
    let proj_q = inter * hidden / 2;
    let proj_a = inter * hidden / 16;
    let raw_w = vec![0x5au8; proj_q];
    let raw_s = vec![0x38u8; proj_a];
    let mut repack_serial_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let (mut gq, mut ga, mut dq, mut da) = (Vec::with_capacity(experts * 2 * proj_q), Vec::new(), Vec::with_capacity(experts * proj_q), Vec::new());
        for _ in 0..experts {
            let g = astral_quant::modelopt_nvfp4_to_planes(&raw_w, &raw_s, 1e-3, inter, hidden).unwrap();
            let u = astral_quant::modelopt_nvfp4_to_planes(&raw_w, &raw_s, 1e-3, inter, hidden).unwrap();
            let gu = astral_quant::stack_nvfp4_rows(&[&g, &u]).unwrap();
            gq.extend_from_slice(&gu.qs);
            ga.extend_from_slice(&gu.aux);
            let d = astral_quant::modelopt_nvfp4_to_planes(&raw_w, &raw_s, 1e-3, hidden, inter).unwrap();
            dq.extend_from_slice(&d.qs);
            da.extend_from_slice(&d.aux);
        }
        repack_serial_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box((gq, ga, dq, da));
    }

    let mut repack_par4_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let mut gq = vec![0u8; experts * 2 * proj_q];
        let mut ga = vec![0u8; experts * 2 * proj_a];
        let mut dq = vec![0u8; experts * proj_q];
        let mut da = vec![0u8; experts * proj_a];
        let chunk = experts.div_ceil(4);
        std::thread::scope(|s| {
            let mut gq_r = gq.as_mut_slice();
            let mut ga_r = ga.as_mut_slice();
            let mut dq_r = dq.as_mut_slice();
            let mut da_r = da.as_mut_slice();
            for e0 in (0..experts).step_by(chunk) {
                let count = (experts - e0).min(chunk);
                let (gq_c, r) = gq_r.split_at_mut(count * 2 * proj_q);
                gq_r = r;
                let (ga_c, r) = ga_r.split_at_mut(count * 2 * proj_a);
                ga_r = r;
                let (dq_c, r) = dq_r.split_at_mut(count * proj_q);
                dq_r = r;
                let (da_c, r) = da_r.split_at_mut(count * proj_a);
                da_r = r;
                let rw = &raw_w;
                let rs = &raw_s;
                s.spawn(move || {
                    for i in 0..count {
                        let (gq0, uq0) = gq_c[i * 2 * proj_q..(i + 1) * 2 * proj_q].split_at_mut(proj_q);
                        let (ga0, ua0) = ga_c[i * 2 * proj_a..(i + 1) * 2 * proj_a].split_at_mut(proj_a);
                        astral_quant::modelopt_nvfp4_to_planes_into(rw, rs, 1e-3, inter, hidden, gq0, ga0).unwrap();
                        astral_quant::modelopt_nvfp4_to_planes_into(rw, rs, 1e-3, inter, hidden, uq0, ua0).unwrap();
                        astral_quant::modelopt_nvfp4_to_planes_into(rw, rs, 1e-3, hidden, inter, &mut dq_c[i * proj_q..(i + 1) * proj_q], &mut da_c[i * proj_a..(i + 1) * proj_a]).unwrap();
                    }
                });
            }
        });
        repack_par4_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box((gq, ga, dq, da));
    }

    let s_med = median(serial_ms.clone());
    let p1_med = median(par1_ms.clone());
    let p4_med = median(par4_ms.clone());
    let rs_med = median(repack_serial_ms.clone());
    let rp4_med = median(repack_par4_ms.clone());
    eprintln!("=== Qwen4-35B-A3B 1-layer benchmark (256 experts, inter=512, hidden=2048) ===");
    eprintln!("End-to-end serial baseline : {s_med:.1} ms (runs: {serial_ms:.1?})");
    eprintln!("End-to-end new (1 thread)  : {p1_med:.1} ms (runs: {par1_ms:.1?}, speedup: {:.2}x)", s_med / p1_med);
    eprintln!("End-to-end new (4 threads) : {p4_med:.1} ms (runs: {par4_ms:.1?}, speedup: {:.2}x)", s_med / p4_med);
    eprintln!("CPU repack serial baseline : {rs_med:.1} ms (runs: {repack_serial_ms:.1?})");
    eprintln!("CPU repack new (4 threads) : {rp4_med:.1} ms (runs: {repack_par4_ms:.1?}, speedup: {:.2}x)", rs_med / rp4_med);
}

#[test]
fn prefill_run_done_tracks_exact_tokens_across_unaligned_marks() {
    // An unaligned trailing mark splits launches at that mark; done() before each launch must reflect exact completed tokens.
    let tokens = vec![1u32; 10_800];
    let mut run = super::PrefillRun::plan(&tokens, &[8_192, 10_544], 4_096, 3_200).unwrap();
    let mut seen_done = Vec::new();
    let mut seen_marks = Vec::new();
    while !run.is_done() {
        seen_done.push(run.done());
        if let Some(m) = run.advance().unwrap() {
            seen_marks.push(m);
        }
    }
    assert_eq!(seen_done, vec![0, 4_096, 8_192, 10_544]);
    assert_eq!(run.done(), 10_800);
    assert_eq!(seen_marks, vec![8_192, 10_544]);
}

#[test]
fn same_shape_lens_validates_counts_and_lengths() {
    use super::{same_shape_lens, Extent, HostCk, HostPart};

    let make_ck = |lens: &[usize]| HostCk {
        pos: 11,
        run: super::RunId::of(1),
        ple_history: vec![1, 2],
        parts: lens.iter().enumerate().map(|(i, &elems)| HostPart { e: Extent { chunk: 0, serial: 1, off: i * 4096, len: (elems * 4).max(4096) }, elems }).collect(),
    };

    // GDN (conv, ssm) + QSA raw_tail + PLE conv, without draft
    let no_draft = vec![24576, 524288, 384, 73728];
    let ck = make_ck(&no_draft);
    assert!(same_shape_lens(&ck, &no_draft));
    assert!(!same_shape_lens(&ck, &[24576, 524288, 384])); // missing part
    assert!(!same_shape_lens(&ck, &[24576, 524288, 384, 73728, 526336])); // extra part
    assert!(!same_shape_lens(&ck, &[24576, 524288, 256, 73728])); // mismatched QSA raw_tail len

    // With DFlash2 draft ring (kc + vc buffers)
    let with_draft = vec![24576, 524288, 384, 73728, 526336, 526336];
    let ck_draft = make_ck(&with_draft);
    assert!(same_shape_lens(&ck_draft, &with_draft));
    assert!(!same_shape_lens(&ck_draft, &no_draft));
    assert!(!same_shape_lens(&ck_draft, &[24576, 524288, 384, 73728, 526336, 526335]));
}

#[test]
fn a_request_parked_in_its_prefill_takes_no_earlier_checkpoint_along() {
    // A ran to its end (prompt [1, 2, 3]); B starts cold, gives way after 2 tokens and is parked. A's next prompt must not
    // find A's checkpoint on B's state.
    let mut pc = super::PrefixCache::default();
    (pc.hist, pc.ck_prompt, pc.kv) = (Some(vec![1, 2, 3, 4]), vec![1, 2, 3], vec![1, 2, 3, 4]);
    pc.start_over();
    (pc.hist, pc.kv) = (Some(vec![8, 9]), vec![8, 9]);
    let b = pc.take_chain().unwrap();
    assert_eq!(b.hit_with(&[1, 2, 3, 5], 0, true), 0);
    assert_eq!(b.hit_with(&[8, 9, 10], 0, true), 2);
    // Another salt's request finds nothing of it.
    assert_eq!(b.hit_with(&[8, 9, 10], 1, true), 0);
}

#[test]
fn a_host_checkpoint_of_another_run_is_not_the_parked_conversations() {
    use super::{HostCk, HostParked, RunId};
    let ck = |pos: u32, run: u64| HostCk { pos, run: RunId::of(run), ple_history: Vec::new(), parts: Vec::new() };
    let parked = |chain: Option<HostCk>| HostParked { ck: ck(20, 7), kv: Vec::new(), bkeys: Vec::new(), chain };
    assert!(parked(Some(ck(11, 7))).has_chain_checkpoint());
    assert!(!parked(Some(ck(11, 6))).has_chain_checkpoint());
    assert!(!parked(None).has_chain_checkpoint());
}

#[test]
fn raw_tail_scatter_ops_round_trips_with_wrap_and_open_zero() {
    use super::raw_tail_scatter_ops;

    let compress = 4usize;
    let idim = 8usize;
    let ring = 6usize;
    let part_off = 4096usize;

    // pos % compress == 0 -> no active tail rows
    assert!(raw_tail_scatter_ops(12, compress, idim, ring, part_off).next().is_none());

    // pos = 11 -> open = 3 rows at positions 8, 9, 10 -> ring slots 2, 3, 4
    let ops: Vec<_> = raw_tail_scatter_ops(11, compress, idim, ring, part_off).collect();
    assert_eq!(ops, vec![(2 * idim, part_off, idim), (3 * idim, part_off + idim * size_of::<f32>(), idim), (4 * idim, part_off + 2 * idim * size_of::<f32>(), idim),]);

    // Simulate park gather -> direct host scatter round-trip with ring wrap-around (pos = 14 -> positions 12, 13 -> ring slots 0, 1)
    let pos = 14u32;
    let open = pos as usize % compress;
    let mut src_ring = vec![0f32; ring * idim];
    for r in 0..ring {
        for c in 0..idim {
            src_ring[r * idim + c] = (r * 100 + c + 1) as f32;
        }
    }
    let mut host_mem = vec![0u8; part_off + (compress - 1) * idim * size_of::<f32>()];
    for j in 0..open {
        let p = pos as usize - open + j;
        let src_slice = &src_ring[(p % ring) * idim..(p % ring) * idim + idim];
        let dst_off = part_off + j * idim * size_of::<f32>();
        for (k, &v) in src_slice.iter().enumerate() {
            host_mem[dst_off + k * 4..dst_off + (k + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    let mut dst_ring = vec![-1f32; ring * idim];
    for (dst_off, src_off, elems) in raw_tail_scatter_ops(pos, compress, idim, ring, part_off) {
        for k in 0..elems {
            let bytes: [u8; 4] = host_mem[src_off + k * 4..src_off + (k + 1) * 4].try_into().unwrap();
            dst_ring[dst_off + k] = f32::from_le_bytes(bytes);
        }
    }
    for j in 0..open {
        let slot = (pos as usize - open + j) % ring;
        assert_eq!(&dst_ring[slot * idim..(slot + 1) * idim], &src_ring[slot * idim..(slot + 1) * idim]);
    }
}

#[test]
fn unpark_host_copies_does_not_call_checkpoint_or_load_checkpoint() {
    let src = include_str!("state.rs");
    let start = src.find("fn unpark_host_copies(").expect("unpark_host_copies missing");
    let rest = &src[start..];
    let body_start = rest.find('{').expect("unpark_host_copies body start missing");
    let mut depth = 0usize;
    let mut body_end = None;
    for (idx, ch) in rest[body_start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    body_end = Some(body_start + idx + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    let body = &rest[body_start..body_end.expect("unpark_host_copies body end missing")];
    assert!(!body.contains(".checkpoint("), "unpark_host_copies must not call Session::checkpoint");
    assert!(!body.contains(".load_checkpoint("), "unpark_host_copies must not call Session::load_checkpoint");
    assert!(!body.contains(".synchronize("), "unpark_host_copies must not run extra stream synchronizations");
}

fn serial_read_range_embed_rows(tokens: &[u32], vocab: u32, h: usize, set: &super::SafetensorsSet, emb_name: &str) -> super::Result<Vec<u16>> {
    let mut rows = vec![0u16; tokens.len() * h];
    let mut b = vec![0u8; 2 * h];
    for (i, &t) in tokens.iter().enumerate() {
        if t >= vocab {
            return Err(super::bad(format!("token {t} outside the vocabulary")));
        }
        set.read_range(emb_name, u64::from(t) * 2 * h as u64, &mut b)?;
        for (d, c) in rows[i * h..(i + 1) * h].iter_mut().zip(b.as_chunks::<2>().0) {
            *d = u16::from_le_bytes(*c);
        }
    }
    Ok(rows)
}

#[test]
fn gather_embed_rows_matches_serial_read_range_across_modes() {
    let vocab = 1024u32;
    let h = 64usize;
    let emb_name = format!("{}embed_tokens.weight", super::PREFIX);
    let mut raw = Vec::with_capacity(vocab as usize * 2 * h);
    let mut s = 0x1234_5678_9abc_def0u64;
    for _ in 0..(vocab as usize * h) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        raw.extend_from_slice(&((s >> 48) as u16).to_le_bytes());
    }
    let dir = temp_dir("embed-gather");
    write_safetensors(&dir.0, &[(&emb_name, "BF16", vec![u64::from(vocab), h as u64], raw)]);
    let set = super::SafetensorsSet::open(&dir.0).unwrap();
    let emb_loc = set.locate(&emb_name).unwrap();
    let maps = super::RowMaps::from_locs(&set, &emb_loc, &[]).unwrap();

    // Cover empty, single-threaded (<= EMB_ROWS_PER_READER), and multi-threaded (> EMB_ROWS_PER_READER) lengths.
    for len in [0usize, 1, 17, 256, 257, 1500] {
        let tokens: Vec<u32> = (0..len).map(|i| ((i * 7919 + 13) % vocab as usize) as u32).collect();
        let want = serial_read_range_embed_rows(&tokens, vocab, h, &set, &emb_name).unwrap();
        let loc_1t = super::launch::gather_embed_rows(&tokens, vocab, h, &set, &emb_loc, None, 1).unwrap();
        let loc_8t = super::launch::gather_embed_rows(&tokens, vocab, h, &set, &emb_loc, None, 8).unwrap();
        let map_1t = super::launch::gather_embed_rows(&tokens, vocab, h, &set, &emb_loc, Some(&maps), 1).unwrap();
        let map_8t = super::launch::gather_embed_rows(&tokens, vocab, h, &set, &emb_loc, Some(&maps), 8).unwrap();
        assert_eq!(loc_1t, want, "located 1t mismatch at len {len}");
        assert_eq!(loc_8t, want, "located 8t mismatch at len {len}");
        assert_eq!(map_1t, want, "mapped 1t mismatch at len {len}");
        assert_eq!(map_8t, want, "mapped 8t mismatch at len {len}");

        // Verify BF16 -> f32 widening equivalence for the first token when non-empty.
        if let Some(&tok) = tokens.first() {
            let row = maps.row(maps.emb, tok as usize * 2 * h, 2 * h).unwrap();
            let wide_map: Vec<u32> = row.as_chunks::<2>().0.iter().map(|c| u32::from(u16::from_le_bytes(*c)) << 16).collect();
            let wide_want: Vec<u32> = want[..h].iter().map(|&u| u32::from(u) << 16).collect();
            assert_eq!(wide_map, wide_want, "widened f32 mismatch at len {len}");
        }
    }
}

#[test]
fn gather_embed_rows_rejects_out_of_vocab_tokens() {
    let vocab = 64u32;
    let h = 16usize;
    let emb_name = format!("{}embed_tokens.weight", super::PREFIX);
    let raw = vec![0u8; vocab as usize * 2 * h];
    let dir = temp_dir("embed-oob");
    write_safetensors(&dir.0, &[(&emb_name, "BF16", vec![u64::from(vocab), h as u64], raw)]);
    let set = super::SafetensorsSet::open(&dir.0).unwrap();
    let emb_loc = set.locate(&emb_name).unwrap();
    let maps = super::RowMaps::from_locs(&set, &emb_loc, &[]).unwrap();

    // Small slice (1 thread) and large slice (multi-thread threshold) with out-of-vocab token near the end.
    for mut tokens in [vec![0, 5, vocab, 1], vec![1; 600]] {
        if tokens.len() == 600 {
            tokens[550] = vocab + 7;
            tokens[590] = vocab + 99;
        }
        let want_err = serial_read_range_embed_rows(&tokens, vocab, h, &set, &emb_name).unwrap_err().to_string();
        for (m, readers) in [(None, 1), (None, 8), (Some(&maps), 1), (Some(&maps), 8)] {
            let err = super::launch::gather_embed_rows(&tokens, vocab, h, &set, &emb_loc, m, readers).unwrap_err().to_string();
            assert_eq!(err, want_err);
        }
    }
}

#[test]
#[ignore = "creates a ~1 GiB temporary safetensors file to measure 32,768-token warm-cache speedup"]
fn bench_prefill_embed_gather_32k() {
    use std::io::Write;
    let vocab = 248_320u32;
    let h = 2_048usize;
    let n_tokens = 32_768usize;
    let emb_name = format!("{}embed_tokens.weight", super::PREFIX);
    let total_bytes = vocab as usize * 2 * h;
    let dir = temp_dir("embed-bench-32k");
    let path = dir.0.join("model.safetensors");
    {
        let header = serde_json::json!({
            emb_name.as_str(): { "dtype": "BF16", "shape": [vocab, h], "data_offsets": [0, total_bytes] }
        });
        let hb = serde_json::to_vec(&header).unwrap();
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hb).unwrap();
        let chunk = vec![0x3cu8; 4 << 20];
        let mut left = total_bytes;
        while left > 0 {
            let n = left.min(chunk.len());
            f.write_all(&chunk[..n]).unwrap();
            left -= n;
        }
        f.flush().unwrap();
    }
    let set = super::SafetensorsSet::open(&dir.0).unwrap();
    let emb_loc = set.locate(&emb_name).unwrap();
    let maps = super::RowMaps::from_locs(&set, &emb_loc, &[]).unwrap();
    let _ = maps.maps[maps.emb.0].populate(maps.emb.1, maps.emb.2);

    let tokens: Vec<u32> = (0..n_tokens).map(|i| ((i.wrapping_mul(1_103_515_245).wrapping_add(12_345)) % vocab as usize) as u32).collect();
    // Warm up once and verify bitwise equivalence.
    let ref_rows = serial_read_range_embed_rows(&tokens, vocab, h, &set, &emb_name).unwrap();
    let loc_rows = super::launch::gather_embed_rows(&tokens, vocab, h, &set, &emb_loc, None, 8).unwrap();
    let map_rows = super::launch::gather_embed_rows(&tokens, vocab, h, &set, &emb_loc, Some(&maps), 8).unwrap();
    assert_eq!(loc_rows, ref_rows);
    assert_eq!(map_rows, ref_rows);

    let iters = 5usize;
    let _ = super::take_host_rows();
    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        let _ = std::hint::black_box(serial_read_range_embed_rows(&tokens, vocab, h, &set, &emb_name).unwrap());
        super::record_host_rows(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    let (n_ser, total_ser, max_ser) = super::take_host_rows();

    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        let _ = std::hint::black_box(super::launch::gather_embed_rows(&tokens, vocab, h, &set, &emb_loc, None, 8).unwrap());
        super::record_host_rows(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    let (n_loc, total_loc, max_loc) = super::take_host_rows();

    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        let _ = std::hint::black_box(super::launch::gather_embed_rows(&tokens, vocab, h, &set, &emb_loc, Some(&maps), 8).unwrap());
        super::record_host_rows(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    let (n_map, total_map, max_map) = super::take_host_rows();

    let avg_ser = total_ser / n_ser as f64;
    let avg_loc = total_loc / n_loc as f64;
    let avg_map = total_map / n_map as f64;
    println!("32,768-token embed gather ({iters} iters, {vocab}x{h} BF16):");
    println!("  serial read_range:      avg {avg_ser:.2} ms (max {max_ser:.2} ms)");
    println!("  parallel read_located:  avg {avg_loc:.2} ms (max {max_loc:.2} ms, {:.2}x)", avg_ser / avg_loc);
    println!("  parallel RowMaps mmap:  avg {avg_map:.2} ms (max {max_map:.2} ms, {:.2}x)", avg_ser / avg_map);
}

#[test]
fn a_prefix_cache_hits_what_a_continue_or_a_rewind_would_skip() {
    let ck = || super::Checkpoint { pos: 3, run: super::RunId::of(1), gdn: Vec::new(), raw_tail: Vec::new(), ple_conv: Vec::new(), ple_history: Vec::new(), draft: Vec::new() };
    let mut pc = super::PrefixCache::default();
    (pc.salt, pc.hist, pc.ck_prompt, pc.ck) = (42, Some(vec![1, 2, 3, 4]), vec![1, 2, 3], Some(ck()));
    assert_eq!(pc.hit(&[1, 2, 3, 4, 9], 42), 4, "continue");
    assert_eq!(pc.hit(&[1, 2, 3, 4, 9], 41), 0, "another salt");
    assert_eq!(pc.hit(&[1, 2, 3, 9], 42), 3, "rewind");
    assert_eq!(pc.hit(&[1, 2, 3, 4], 42), 3, "the whole history leaves nothing to run");
    assert_eq!((pc.hit(&[1, 2, 3], 42), pc.hit(&[], 42)), (0, 0));
    pc.hist = Some(vec![1, 2]);
    assert_eq!(pc.hit(&[1, 2, 3, 9], 42), 2, "the history goes first");
    (pc.hist, pc.ck) = (None, None);
    assert_eq!(pc.hit(&[1, 2, 3, 9], 42), 0, "no checkpoint, no rewind");
}
