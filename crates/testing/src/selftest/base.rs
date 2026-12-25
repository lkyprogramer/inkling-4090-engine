// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The runtime below the kernels: memory, copies, graphs.

use super::*;

pub(super) fn rmsnorm_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let stream = Stream::new(ctx)?;
    let rms = RmsNormF32::new(&reg)?;
    let mut rng = Rng::new(0xA57A1);
    // Shapes include Inkling's hidden size (2304), non-multiples of the block, and 1x1.
    let shapes: &[(usize, usize)] = &[(1, 2304), (7, 2304), (64, 2304), (3, 1000), (1, 1), (5, 4097), (2, 128)];
    for &(rows, cols) in shapes {
        for weighted in [false, true] {
            let x = rng.vec_f32(rows * cols, 4.0);
            let w = rng.vec_f32(cols, 1.5);
            let want = reference::rmsnorm_f32(&x, weighted.then_some(w.as_slice()), rows, cols, 1e-6);
            let dx = DeviceBuffer::from_slice(ctx, &x)?;
            let dw = DeviceBuffer::from_slice(ctx, &w)?;
            let mut dy = DeviceBuffer::<f32>::zeroed(ctx, rows * cols)?;
            rms.launch(&stream, &dx, weighted.then_some(&dw as &dyn astral_gpu::Dev<f32>), &mut dy, rows as u32, cols as u32, 1e-6)?;
            stream.synchronize()?;
            let error = compare(&dy.to_vec()?, &want);
            out.push(CaseResult {
                kernel: "astral_rmsnorm_f32",
                case: format!("{rows}x{cols}{}", if weighted { " weighted" } else { " weightless" }),
                error,
                tolerance: RMSNORM_TOL,
                pass: error.max_scaled <= RMSNORM_TOL,
                info: None,
            });
        }
    }
    Ok(())
}

/// Same backend-generic code on CPU (mock) and CUDA: 48 chained norms, like 48 slots.
pub(super) fn backend_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let cuda = CudaBackend::new(ctx)?;
    let mut rng = Rng::new(0xBACC);
    let (rows, cols) = (16, 2304);
    let x = rng.vec_f32(rows * cols, 3.0);
    let w = rng.vec_f32(cols, 1.2);
    let cpu_y = rmsnorm_chain(&CpuBackend, &x, &w, rows, cols, 48)?;
    let gpu_y = rmsnorm_chain(&cuda, &x, &w, rows, cols, 48)?;
    let error = compare(&gpu_y, &cpu_y);
    out.push(CaseResult { kernel: "backend: cpu vs cuda", case: format!("{rows}x{cols} x48 chain"), error, tolerance: CHAIN_TOL, pass: error.max_scaled <= CHAIN_TOL, info: None });
    Ok(())
}

/// VMM arena: two pools with different block sizes, unique byte patterns, reuse after free.
pub(super) fn arena_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let mut arena = GpuArena::new(ctx, 256 << 20)?;
    let g = arena.granule();
    let pa = arena.arbiter.register("global_kv", 0)?;
    let pb = arena.arbiter.register("conv_state", 8 << 20)?;
    let mut kv = SlabPool::new(pa, 64 << 10, g);
    let mut st = SlabPool::new(pb, 3 << 20, g); // 3 MiB: not a granule multiple
    let mut blocks = Vec::new();
    for _ in 0..40 {
        blocks.push((0usize, kv.alloc(&mut arena.arbiter).expect("kv block")));
    }
    for _ in 0..4 {
        blocks.push((1usize, st.alloc(&mut arena.arbiter).expect("state block")));
    }
    arena.sync_mapping()?;
    let pattern = |i: usize, n: usize| -> Vec<u8> { (0..n).map(|j| ((i * 131 + j * 7) % 251) as u8).collect() };
    let pools = [&kv, &st];
    for (i, &(p, id)) in blocks.iter().enumerate() {
        let off = pools[p].offset(id).unwrap();
        arena.range().write(off, &pattern(i, pools[p].block_bytes()))?;
    }
    let mut ok = true;
    for (i, &(p, id)) in blocks.iter().enumerate() {
        let off = pools[p].offset(id).unwrap();
        let mut back = vec![0u8; pools[p].block_bytes()];
        arena.range().read(off, &mut back)?;
        ok &= back == pattern(i, back.len());
    }
    // Free every other kv block and reallocate: must reuse addresses, not grow.
    let hw = arena.arbiter.high_water();
    let freed: Vec<_> = blocks.iter().filter(|(p, _)| *p == 0).step_by(2).map(|&(_, id)| id).collect();
    let mut freed_offsets: Vec<usize> = freed.iter().map(|&id| kv.offset(id).unwrap()).collect();
    for id in &freed {
        kv.free(*id)?;
    }
    let mut again: Vec<usize> = (0..freed.len()).map(|_| kv.alloc(&mut arena.arbiter).and_then(|id| kv.offset(id)).unwrap()).collect();
    freed_offsets.sort();
    again.sort();
    ok &= freed_offsets == again && arena.arbiter.high_water() == hw;
    let info = format!("granule {} KiB, mapped {} MiB, kv {} blocks/chunk, state {} B chunk", g >> 10, arena.mapped_bytes() >> 20, kv.blocks_per_chunk(), st.chunk_bytes());
    out.push(exact("mem: VMM arena + slab pools", "write/read/reuse".into(), ok, Some(info)));
    Ok(())
}

/// Q4-17e: the weight arena (`Context::bump_scope`). Carved buffers are 256-byte aligned, in order and disjoint, keep
/// their bytes, and share granules (mapped = carved rounded up to one granule); one scope at a time; after the scope
/// allocations are ordinary again and a new scope can open.
pub(super) fn bump_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let lens = [1000usize, 3, 300_000, 17, 65_536];
    let scope = ctx.bump_scope(64 << 20)?;
    let mut bufs: Vec<DeviceBuffer<u8>> = lens.iter().map(|&n| DeviceBuffer::zeroed(ctx, n)).collect::<Result<_>>()?;
    let nested_refused = ctx.bump_scope(1 << 20).is_err();
    let (carved, mapped) = scope.finish()?;
    let g = VirtualRange::granularity(ctx)?;
    let pattern = |i: usize, n: usize| -> Vec<u8> { (0..n).map(|j| ((i * 131 + j * 7) % 251) as u8).collect() };
    for (i, b) in bufs.iter_mut().enumerate() {
        b.copy_from_slice(&pattern(i, b.len()))?;
    }
    let mut ok = nested_refused;
    let (first, mut end) = (bufs[0].device_ptr(), 0u64);
    for (i, b) in bufs.iter().enumerate() {
        let p = b.device_ptr();
        ok &= p.is_multiple_of(256) && p >= end && b.to_vec()? == pattern(i, b.len());
        end = p + b.len() as u64;
    }
    let want = lens.iter().fold(0usize, |o, &n| o.div_ceil(256) * 256 + n);
    ok &= carved == want && mapped == want.div_ceil(g) * g;
    let plain = DeviceBuffer::<u8>::zeroed(ctx, 4096)?;
    ok &= !(first..end).contains(&plain.device_ptr());
    ok &= ctx.bump_scope(1 << 20).and_then(|s| s.finish()).is_ok_and(|u| u == (0, 0));
    let info = format!("carved {carved} B, mapped {} KiB, granule {} KiB", mapped >> 10, g >> 10);
    out.push(exact("gpu: bump scope (Q4-17e weight arena)", "align/order/bytes/granules/scope".into(), ok, Some(info)));
    Ok(())
}

/// KV-1: the block pool ([`BlockPool`]) and its ranges. A range takes and returns blocks; short of blocks a map changes nothing;
/// copies (host, device, page-locked) cross block borders; a block that held other bytes reads as zeros when mapped again; the
/// blocks beside an unmapped one keep their bytes; a buffer keeps its range alive, and a dropped range returns its blocks. Times
/// a map and an unmap of 20 blocks.
pub(super) fn block_pool_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let g = VirtualRange::granularity(ctx)?;
    let pool = BlockPool::new(ctx, 24 * g)?;
    let (a, b) = (pool.range(32 * g)?, pool.range(3 * g)?);
    let mut ok = pool.total() == 24 && pool.available() == 24 && a.mapped() == 0;
    ok &= a.map(0, 3)? && a.map(1, 3)? && a.mapped() == 4 && pool.available() == 20;
    ok &= b.map(0, 3)? && pool.available() == 17;
    ok &= !a.map(0, 32)? && a.mapped() == 4 && pool.available() == 17 && a.map(30, 3).is_err();
    // From the middle of block 0 to the middle of block 3.
    let n = 3 * g / 4;
    let data: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2_654_435_761) | 1).collect();
    let mut x = DeviceBuffer::<u32>::in_range(&a, g / 2, n)?;
    ok &= x.to_vec()?.iter().all(|&v| v == 0);
    x.copy_from_slice(&data)?;
    let stream = Stream::new(ctx)?;
    let mut y = DeviceBuffer::<u32>::in_range(&b, 0, n)?;
    y.copy_range_from_async(0, &x, 0, n, &stream)?;
    let mut pin = PinnedBuffer::<u32>::zeroed(ctx, n)?;
    y.copy_to_pinned_async(&mut pin, 0, &stream)?;
    stream.synchronize()?;
    ok &= x.to_vec()? == data && y.to_vec()? == data && pin.as_slice() == data.as_slice();
    // Block 1 out and back: zeros there, the rest as it was.
    ok &= a.unmap(1, 1)? == 1 && a.unmap(1, 1)? == 0 && a.map(1, 1)?;
    let got = x.to_vec()?;
    let (lo, hi) = (g / 2 / 4, (g + g / 2) / 4);
    ok &= got[..lo] == data[..lo] && got[lo..hi].iter().all(|&v| v == 0) && got[hi..] == data[hi..];
    ok &= DeviceBuffer::<u32>::in_range(&a, 8, 1).is_err() && DeviceBuffer::<u32>::in_range(&a, 31 * g, g / 4 + 1).is_err();
    drop(b);
    ok &= y.to_vec()? == data;
    drop(y);
    let left = pool.available();
    a.unmap(0, 32)?;
    ok &= left == 20 && pool.available() == 24;
    let mut ms = [f64::MAX; 2];
    for _ in 0..5 {
        let t = std::time::Instant::now();
        ok &= a.map(0, 20)?;
        ms[0] = ms[0].min(t.elapsed().as_secs_f64() * 1e3);
        let t = std::time::Instant::now();
        ok &= a.unmap(0, 20)? == 20;
        ms[1] = ms[1].min(t.elapsed().as_secs_f64() * 1e3);
    }
    let info = format!("granule {} KiB; 20 blocks: map {:.2} ms, unmap {:.2} ms", g >> 10, ms[0], ms[1]);
    out.push(exact("gpu: block pool (KV-1)", "map/short/copies/zeros/drop".into(), ok, Some(info)));
    Ok(())
}

/// M4-A1: `copy_prefix_from_slice` writes only the first `data.len()` elements and leaves the rest; an empty prefix
/// changes nothing; a prefix longer than the buffer is refused and changes nothing.
pub(super) fn prefix_copy_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let base: Vec<u32> = (0..4099).collect();
    let mut b = DeviceBuffer::from_slice(ctx, &base)?;
    let head: Vec<u32> = (0..1000).map(|i| 1_000_000 + i).collect();
    b.copy_prefix_from_slice(&head)?;
    let mut want = base.clone();
    want[..head.len()].copy_from_slice(&head);
    let mut ok = b.to_vec()? == want;
    b.copy_prefix_from_slice(&[])?;
    ok &= b.to_vec()? == want;
    ok &= b.copy_prefix_from_slice(&vec![7u32; base.len() + 1]).is_err();
    ok &= b.to_vec()? == want;
    out.push(exact("gpu: host-to-device prefix copy (M4-A1)", "prefix/rest/empty/oversize".into(), ok, None));

    // Verify uninitialized uploads (`from_slice` and `from_slice_zero_padded`) overwrite reused
    // non-zero BumpScope memory and zero-pad only the trailing elements.
    let scope = ctx.bump_scope(1 << 20)?;
    let start = scope.carved()?;
    let dirty = DeviceBuffer::from_slice(ctx, &vec![0xA5u8; 8192])?;
    let dirty_ptr = dirty.device_ptr();
    drop(dirty);
    scope.set_carved(start)?;

    let payload: Vec<u8> = (0..4099).map(|i| ((i * 37 + 13) % 251 + 1) as u8).collect();
    let padded = DeviceBuffer::from_slice_zero_padded(ctx, &payload, 16)?;
    let mut want_padded = payload.clone();
    want_padded.resize(payload.len() + 16, 0);
    let mut upload_ok = padded.device_ptr() == dirty_ptr && padded.len() == payload.len() + 16 && padded.to_vec()? == want_padded;
    drop(padded);

    scope.set_carved(start)?;
    let dirty2 = DeviceBuffer::from_slice(ctx, &vec![0x5Au8; 8192])?;
    drop(dirty2);
    scope.set_carved(start)?;
    let exact_buf = DeviceBuffer::from_slice(ctx, &payload)?;
    upload_ok &= exact_buf.device_ptr() == dirty_ptr && exact_buf.to_vec()? == payload;
    drop(exact_buf);

    scope.set_carved(start)?;
    let pad_only = DeviceBuffer::<u8>::from_slice_zero_padded(ctx, &[], 16)?;
    upload_ok &= pad_only.device_ptr() == dirty_ptr && pad_only.to_vec()? == vec![0u8; 16];
    drop(pad_only);

    let no_pad = DeviceBuffer::from_slice_zero_padded(ctx, &payload, 0)?;
    upload_ok &= no_pad.to_vec()? == payload;
    let empty_slice = DeviceBuffer::<u8>::from_slice(ctx, &[])?;
    let empty_padded = DeviceBuffer::<u8>::from_slice_zero_padded(ctx, &[], 0)?;
    upload_ok &= empty_slice.is_empty() && empty_slice.device_ptr() == 0 && empty_slice.to_vec()?.is_empty();
    upload_ok &= empty_padded.is_empty() && empty_padded.device_ptr() == 0 && empty_padded.to_vec()?.is_empty();

    let u32_payload: Vec<u32> = (0..127).map(|i| 0xDEAD_0000 + i).collect();
    let u32_padded = DeviceBuffer::from_slice_zero_padded(ctx, &u32_payload, 4)?;
    let mut want_u32 = u32_payload.clone();
    want_u32.resize(u32_payload.len() + 4, 0);
    upload_ok &= u32_padded.to_vec()? == want_u32;

    upload_ok &= DeviceBuffer::<u8>::from_slice_zero_padded(ctx, &[1u8], usize::MAX).is_err();
    upload_ok &= DeviceBuffer::<u32>::from_slice_zero_padded(ctx, &[], usize::MAX / 2).is_err();
    scope.finish()?;

    out.push(exact("gpu: uninit host-to-device uploads", "from_slice/zero_padded/bump_reuse/edges".into(), upload_ok, None));
    Ok(())
}

/// CUDA graph: capture 48 RMSNorm launches, replay, compare bit-exact with eager, and time both.
pub(super) fn graph_cases(ctx: &Arc<Context>, out: &mut Vec<CaseResult>) -> Result<()> {
    let reg = KernelRegistry::load(ctx)?;
    let rms = RmsNormF32::new(&reg)?;
    let stream = Stream::new(ctx)?;
    let (rows, cols, steps) = (1u32, 2304u32, 48usize);
    let mut rng = Rng::new(0x6EA9);
    let x = rng.vec_f32((rows * cols) as usize, 2.0);
    let w = rng.vec_f32(cols as usize, 1.0);
    let dx = DeviceBuffer::from_slice(ctx, &x)?;
    let dw = DeviceBuffer::from_slice(ctx, &w)?;
    let mut a = DeviceBuffer::<f32>::zeroed(ctx, x.len())?;
    let mut b = DeviceBuffer::<f32>::zeroed(ctx, x.len())?;

    // One "forward": x -> a, then 47 more alternating a <-> b.
    let enqueue = |s: &Stream, a: &mut DeviceBuffer<f32>, b: &mut DeviceBuffer<f32>| -> Result<()> {
        rms.launch(s, &dx, Some(&dw as &dyn astral_gpu::Dev<f32>), a, rows, cols, 1e-6)?;
        for i in 1..steps {
            if i % 2 == 1 {
                rms.launch(s, a, None, b, rows, cols, 1e-6)?;
            } else {
                rms.launch(s, b, Some(&dw as &dyn astral_gpu::Dev<f32>), a, rows, cols, 1e-6)?;
            }
        }
        Ok(())
    };

    enqueue(&stream, &mut a, &mut b)?;
    stream.synchronize()?;
    let eager = b.to_vec()?;

    let graph = stream.capture(|s| enqueue(s, &mut a, &mut b))?;
    let zeros = vec![0f32; x.len()];
    a.copy_from_slice(&zeros)?;
    b.copy_from_slice(&zeros)?;
    graph.launch(&stream)?;
    stream.synchronize()?;
    let replay = b.to_vec()?;
    let same = eager.iter().zip(&replay).all(|(p, q)| p.to_bits() == q.to_bits());

    // Timing: host time to enqueue + GPU time per forward, eager vs graph.
    let iters = 200;
    let (e0, e1) = (Event::new(ctx)?, Event::new(ctx)?);
    let t = Instant::now();
    e0.record(&stream)?;
    for _ in 0..iters {
        enqueue(&stream, &mut a, &mut b)?;
    }
    e1.record(&stream)?;
    let eager_host_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    e1.synchronize()?;
    let eager_gpu_us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64;
    let t = Instant::now();
    e0.record(&stream)?;
    for _ in 0..iters {
        graph.launch(&stream)?;
    }
    e1.record(&stream)?;
    let graph_host_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
    e1.synchronize()?;
    let graph_gpu_us = e0.elapsed_ms(&e1)? as f64 * 1e3 / iters as f64;
    let info = format!("{steps} launches/forward: eager {eager_gpu_us:.1} us GPU ({eager_host_us:.1} us host enqueue), graph {graph_gpu_us:.1} us GPU ({graph_host_us:.1} us host)");
    out.push(exact("gpu: CUDA graph replay", format!("{steps}-launch forward == eager"), same, Some(info)));
    Ok(())
}
