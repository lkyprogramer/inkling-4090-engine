// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Kernels alone on the clock.

use super::*;

pub(super) fn cmd_kbench_mxfp4(a: &[String], mma: bool) -> Result<bool> {
    let p = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n, k, b, iters) = (p(0, 16384), p(1, 8192), p(2, 1), p(3, 50));
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let (name, r) =
        if mma { ("mxfp4 mma", astral_testing::kbench::gemm_mxfp4_mma(&ctx, n, k, b, iters as u32, false)?) } else { ("mxfp4 gemv", astral_testing::kbench::gemv_mxfp4(&ctx, n, k, b, iters as u32)?) };
    println!("{name} n{n} k{k} b{b}: {:.1} us/call, {:.0} GB/s of weights", r.us_per_call, r.weight_gbps);
    Ok(true)
}

/// K25 kernel check: exit status 0 only if the candidate equals the baseline bit for bit, the
/// baseline matches the f64 reference (normalised error <= 1e-5) and the wrong-layout control
/// misses it (> 1e-2). Timing is reported, not gated here.
pub(super) fn cmd_kbench_nvfp4_items(a: &[String]) -> Result<bool> {
    let p = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n, k, x_rows, iters, rounds) = (p(0, 2304), p(1, 2304), p(2, 1), p(3, 200), p(4, 5));
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let r = astral_testing::kbench::nvfp4_items(&ctx, n, k, x_rows, iters as u32, rounds as u32)?;
    let med = |v: &[f64]| {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        s[s.len() / 2]
    };
    let (b, c) = (med(&r.base_us), med(&r.cand_us));
    let gb = |us: f64| r.call_bytes / (us * 1e-6) / 1e9;
    let ok = r.bitwise_equal && r.err_base <= 1e-5 && r.err_wrong > 1e-2;
    println!(
        "nvfp4 items n{n} k{k} x_rows{x_rows}: bitwise {} | ref err {:.2e} (<= 1e-5) | wrong-layout err {:.2e} (> 1e-2) | {}",
        r.bitwise_equal,
        r.err_base,
        r.err_wrong,
        if ok { "CHECKS PASS" } else { "CHECKS FAIL" }
    );
    println!("  base  {b:.2} us ({:.0} GB/s), rounds {:?}", gb(b), r.base_us.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>());
    println!("  items1 {c:.2} us ({:.0} GB/s), rounds {:?}  change {:+.1}%", gb(c), r.cand_us.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>(), 100.0 * (c / b - 1.0));
    Ok(ok)
}

pub(super) fn cmd_kbench_bf16_shared(a: &[String]) -> Result<bool> {
    let p = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n, k, slots, rows, iters, rounds) = (p(0, 248320), p(1, 2048), p(2, 8), p(3, 8), p(4, 20), p(5, 5));
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let r = astral_testing::kbench::bf16_shared(&ctx, n, k, slots, rows as u32, iters as u32, rounds as u32)?;
    let med = |v: &[f64]| {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        s[s.len() / 2]
    };
    let (b, c) = (med(&r.base_us), med(&r.cand_us));
    let gb = |us: f64| r.weight_bytes / (us * 1e-6) / 1e9;
    let ok = r.bitwise_equal && r.nonzero > slots * n / 2;
    println!("bf16 shared n{n} k{k} slots{slots} B{rows}: bitwise {} | nonzero {} of {} | {}", r.bitwise_equal, r.nonzero, slots * n, if ok { "CHECKS PASS" } else { "CHECKS FAIL" });
    println!("  base   {b:.1} us ({:.0} GB/s of weights), rounds {:?}", gb(b), r.base_us.iter().map(|v| v.round()).collect::<Vec<_>>());
    println!("  shared {c:.1} us ({:.0} GB/s of weights), rounds {:?}  change {:+.1}%", gb(c), r.cand_us.iter().map(|v| v.round()).collect::<Vec<_>>(), 100.0 * (c / b - 1.0));
    Ok(ok)
}

pub(super) fn cmd_kbench_mxfp4_f16(a: &[String]) -> Result<bool> {
    let p = |i: usize, d: usize| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (n, k, b, iters) = (p(0, 16384), p(1, 8192), p(2, 1), p(3, 50));
    let ctx = astral_gpu::Context::new(astral_gpu::Device::get(0)?)?;
    let r = astral_testing::kbench::gemm_mxfp4_mma(&ctx, n, k, b, iters as u32, true)?;
    println!("mxfp4 mma f16x n{n} k{k} b{b}: {:.1} us/call, {:.0} GB/s of weights", r.us_per_call, r.weight_gbps);
    Ok(true)
}
