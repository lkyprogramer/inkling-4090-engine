// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Virtual memory management (spec 04 §5): reserve one large device address range,
//! then map physical memory into it on demand. Addresses never move, which is what
//! CUDA graphs need, and the range can grow without copying.

use crate::{check, drv, sys, Context, PinnedBuffer, Stream};
use astral_core::{AstralError, Result};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

fn device_prop(ctx: &Context) -> sys::CUmemAllocationProp {
    sys::CUmemAllocationProp {
        type_: sys::CU_MEM_ALLOCATION_TYPE_PINNED,
        requested_handle_types: 0,
        location: sys::CUmemLocation { type_: sys::CU_MEM_LOCATION_TYPE_DEVICE, id: ctx.device().ordinal() as i32 },
        win32_handle_meta_data: std::ptr::null_mut(),
        alloc_flags: sys::CUmemAllocFlags::default(),
    }
}

fn round_up(v: usize, to: usize) -> usize {
    v.div_ceil(to) * to
}

/// A reserved device virtual address range, partially backed by physical memory.
pub struct VirtualRange {
    ctx: Arc<Context>,
    base: sys::CUdeviceptr,
    reserved: usize,
    granularity: usize,
    mapped: usize,
    failed: bool,
    /// (offset, size, handle) of each physical allocation, in mapping order.
    maps: Vec<(usize, usize, sys::CUmemGenericAllocationHandle)>,
}

// SAFETY: plain handles; all operations re-bind the context.
unsafe impl Send for VirtualRange {}

impl VirtualRange {
    /// Recommended physical allocation granularity for this device (2 MiB on current GPUs).
    pub fn granularity(ctx: &Arc<Context>) -> Result<usize> {
        ctx.bind()?;
        let d = drv()?;
        let prop = device_prop(ctx);
        let mut g = 0usize;
        // SAFETY: out-pointer to a local; `prop` outlives the call.
        check("cuMemGetAllocationGranularity", unsafe { (d.fns.cuMemGetAllocationGranularity)(&mut g, &prop, sys::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) })?;
        Ok(g.max(1))
    }

    /// Reserves `bytes` (rounded up to the granularity) of address space. Maps nothing yet.
    pub fn reserve(ctx: &Arc<Context>, bytes: usize) -> Result<Self> {
        let granularity = Self::granularity(ctx)?;
        let reserved = round_up(bytes.max(1), granularity);
        let d = drv()?;
        let mut base = 0;
        // SAFETY: out-pointer to a local; freed in Drop.
        check("cuMemAddressReserve", unsafe { (d.fns.cuMemAddressReserve)(&mut base, reserved, granularity, 0, 0) })?;
        Ok(Self { ctx: ctx.clone(), base, reserved, granularity, mapped: 0, failed: false, maps: Vec::new() })
    }

    pub fn base(&self) -> sys::CUdeviceptr {
        self.base
    }

    pub fn reserved(&self) -> usize {
        self.reserved
    }

    pub fn mapped(&self) -> usize {
        self.mapped
    }

    pub fn granule(&self) -> usize {
        self.granularity
    }

    /// Ensures `[0, bytes)` is backed by physical memory (rounded up to the granularity).
    pub fn map_up_to(&mut self, bytes: usize) -> Result<()> {
        let target = round_up(bytes, self.granularity);
        if self.failed {
            return Err(AstralError::Invalid("virtual range rollback failed".into()));
        }
        if target <= self.mapped {
            return Ok(());
        }
        if target > self.reserved {
            return Err(AstralError::Invalid(format!("map_up_to {target} exceeds reservation {}", self.reserved)));
        }
        self.ctx.bind()?;
        let d = drv()?;
        let size = target - self.mapped;
        let prop = device_prop(&self.ctx);
        let mut handle = 0;
        // SAFETY: out-pointer to a local; released in Drop after unmapping.
        check("cuMemCreate", unsafe { (d.fns.cuMemCreate)(&mut handle, size, &prop, 0) })?;
        let at = self.base + self.mapped as u64;
        // SAFETY: [at, at+size) lies inside our reservation and is currently unmapped.
        if let Err(e) = check("cuMemMap", unsafe { (d.fns.cuMemMap)(at, size, 0, handle, 0) }) {
            // SAFETY: handle was just created and is not mapped.
            unsafe { (d.fns.cuMemRelease)(handle) };
            return Err(e);
        }
        let access = sys::CUmemAccessDesc { location: prop.location, flags: sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
        // SAFETY: range just mapped; descriptor outlives the call.
        if let Err(error) = check("cuMemSetAccess", unsafe { (d.fns.cuMemSetAccess)(at, size, &access, 1) }) {
            // SAFETY: this new mapping has never been published. Drop retries a failed unmap.
            if unsafe { (d.fns.cuMemUnmap)(at, size) } == 0 {
                // SAFETY: the new handle has no remaining mapping.
                unsafe { (d.fns.cuMemRelease)(handle) };
            } else {
                self.failed = true;
                self.maps.push((self.mapped, size, handle));
            }
            return Err(error);
        }
        self.maps.push((self.mapped, size, handle));
        self.mapped = target;
        Ok(())
    }

    fn bounds(&self, offset: usize, len: usize) -> Result<()> {
        match offset.checked_add(len) {
            Some(end) if end <= self.mapped => Ok(()),
            _ => Err(AstralError::Invalid(format!("range [{offset}, +{len}) outside mapped {}", self.mapped))),
        }
    }

    /// Synchronous host-to-device write into the mapped region.
    pub fn write(&self, offset: usize, data: &[u8]) -> Result<()> {
        self.bounds(offset, data.len())?;
        if data.is_empty() {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: destination is inside the mapped range (checked); source slice is valid.
        check("cuMemcpyHtoD_v2", unsafe { (d.fns.cuMemcpyHtoD_v2)(self.base + offset as u64, data.as_ptr() as *const c_void, data.len()) })?;
        // See DeviceBuffer::copy_from_slice: finish the pageable DMA before returning.
        crate::sync_legacy_stream(d)
    }

    /// Synchronous device-to-host read from the mapped region.
    pub fn read(&self, offset: usize, out: &mut [u8]) -> Result<()> {
        self.bounds(offset, out.len())?;
        if out.is_empty() {
            return Ok(());
        }
        self.ctx.bind()?;
        let d = drv()?;
        // SAFETY: source is inside the mapped range (checked); destination slice is valid for writes.
        check("cuMemcpyDtoH_v2", unsafe { (d.fns.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, self.base + offset as u64, out.len()) })
    }
}

impl Drop for VirtualRange {
    fn drop(&mut self) {
        let Ok(d) = sys::driver() else { return };
        let _ = self.ctx.bind();
        // SAFETY: each mapping is unmapped and released exactly once, then the reservation freed.
        unsafe {
            for &(off, size, handle) in self.maps.iter().rev() {
                (d.fns.cuMemUnmap)(self.base + off as u64, size);
                (d.fns.cuMemRelease)(handle);
            }
            (d.fns.cuMemAddressFree)(self.base, self.reserved);
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>> {
    m.lock().map_err(|_| AstralError::Invalid("block pool poisoned".into()))
}

/// KV-1: physical device memory in blocks of one granule, all made at once ([`BlockPool::new`]) and handed to the
/// [`PagedRange`]s that need them. A block belongs to the pool or to exactly one range; it goes back when the range unmaps it
/// or drops, so no memory is made or freed while the pool is in use.
pub struct BlockPool {
    ctx: Arc<Context>,
    granule: usize,
    total: usize,
    free: Mutex<Vec<sys::CUmemGenericAllocationHandle>>,
}

impl BlockPool {
    /// `bytes / granule` blocks (an error, with nothing kept, when the device cannot hold them).
    pub fn new(ctx: &Arc<Context>, bytes: usize) -> Result<Arc<Self>> {
        let granule = VirtualRange::granularity(ctx)?;
        let total = bytes / granule;
        let pool = Self { ctx: ctx.clone(), granule, total, free: Mutex::new(Vec::with_capacity(total)) };
        let d = drv()?;
        let prop = device_prop(ctx);
        for _ in 0..total {
            let mut handle = 0;
            // SAFETY: out-pointer to a local; the pool releases it in Drop (also when a later block fails).
            check("cuMemCreate", unsafe { (d.fns.cuMemCreate)(&mut handle, granule, &prop, 0) })?;
            lock(&pool.free)?.push(handle);
        }
        Ok(Arc::new(pool))
    }

    /// Bytes of one block.
    pub fn granule(&self) -> usize {
        self.granule
    }

    /// Blocks of the pool, mapped or not.
    pub fn total(&self) -> usize {
        self.total
    }

    /// Blocks no range holds.
    pub fn available(&self) -> usize {
        self.free.lock().map_or(0, |f| f.len())
    }

    /// An address range of at least `bytes` whose blocks come from this pool; nothing is mapped yet.
    pub fn range(self: &Arc<Self>, bytes: usize) -> Result<Arc<PagedRange>> {
        self.ctx.bind()?;
        let reserved = round_up(bytes.max(1), self.granule);
        let d = drv()?;
        let mut base = 0;
        // SAFETY: out-pointer to a local; freed in the range's Drop.
        check("cuMemAddressReserve", unsafe { (d.fns.cuMemAddressReserve)(&mut base, reserved, self.granule, 0, 0) })?;
        Ok(Arc::new(PagedRange {
            pool: self.clone(),
            base,
            reserved,
            quarantined: AtomicBool::new(false),
            blocks: Mutex::new(BlockTable { slots: vec![None; reserved / self.granule], failed: false }),
        }))
    }
}

impl Drop for BlockPool {
    fn drop(&mut self) {
        let Ok(d) = sys::driver() else { return };
        let _ = self.ctx.bind();
        // Every range holds the pool: they are gone, so every block is back and unmapped (one a failed unmap kept is leaked).
        if let Ok(f) = self.free.get_mut() {
            for h in f.drain(..) {
                // SAFETY: made in new() and released once.
                unsafe { (d.fns.cuMemRelease)(h) };
            }
        }
    }
}

type Handle = sys::CUmemGenericAllocationHandle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageOp {
    Bind,
    Map(Handle),
    Access,
    Zero,
    Sync,
    Unmap,
}

struct BlockTable {
    slots: Vec<Option<Handle>>,
    failed: bool,
}

impl BlockTable {
    fn usable(&self) -> Result<()> {
        if self.failed {
            return Err(AstralError::Invalid("range quarantined after failed mapping rollback".into()));
        }
        Ok(())
    }

    fn map(&mut self, spans: impl IntoIterator<Item = (usize, usize)>, free: &mut Vec<Handle>, mut run: impl FnMut(PageOp, usize, usize) -> Result<()>) -> Result<bool> {
        self.usable()?;
        let mut missing = Vec::new();
        let mut previous = 0;
        for (first, n) in spans {
            let end = first
                .checked_add(n)
                .filter(|&e| first >= previous && e <= self.slots.len())
                .ok_or_else(|| AstralError::Invalid(format!("unordered or invalid map of blocks {first} + {n} in a range of {}", self.slots.len())))?;
            missing.extend((first..end).filter(|&i| self.slots[i].is_none()));
            previous = end;
        }
        if missing.is_empty() {
            return Ok(true);
        }
        if free.len() < missing.len() {
            return Ok(false);
        }
        run(PageOp::Bind, 0, 0)?;
        let mut pending = Vec::with_capacity(missing.len());
        let mut queued = false;
        let init = (|| {
            for &i in &missing {
                let h = free.pop().ok_or_else(|| AstralError::Invalid("missing pool block".into()))?;
                if let Err(e) = run(PageOp::Map(h), i, 1) {
                    free.push(h);
                    return Err(e);
                }
                pending.push((i, h));
            }
            for span in missing.chunk_by(|a, b| a + 1 == *b) {
                run(PageOp::Access, span[0], span.len())?;
                queued = true;
                run(PageOp::Zero, span[0], span.len())?;
            }
            run(PageOp::Sync, 0, 0)
        })();
        if let Err(error) = init {
            // A failed drain leaves possible writes in flight. Keep the VA and handles out of circulation.
            if queued && run(PageOp::Sync, 0, 0).is_err() {
                self.failed = true;
                return Err(error);
            }
            for (i, h) in pending.into_iter().rev() {
                if run(PageOp::Unmap, i, 1).is_ok() {
                    free.push(h);
                } else {
                    self.failed = true;
                }
            }
            return Err(error);
        }
        for (i, h) in pending {
            self.slots[i] = Some(h);
        }
        Ok(true)
    }
}

/// KV-1: an address range backed block by block from a [`BlockPool`]. Its addresses never move (captured graphs keep them); a
/// kernel that touches an unmapped block faults and takes the context with it, so the caller maps what a launch reaches first.
pub struct PagedRange {
    pool: Arc<BlockPool>,
    base: sys::CUdeviceptr,
    reserved: usize,
    blocks: Mutex<BlockTable>,
    quarantined: AtomicBool,
}

impl PagedRange {
    pub fn base(&self) -> sys::CUdeviceptr {
        self.base
    }

    pub fn reserved(&self) -> usize {
        self.reserved
    }

    /// Bytes of one block.
    pub fn granule(&self) -> usize {
        self.pool.granule
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        &self.pool.ctx
    }

    /// Blocks mapped now.
    pub fn mapped(&self) -> usize {
        self.blocks.lock().map_or(0, |b| b.slots.iter().flatten().count())
    }

    /// Backs blocks `first .. first + n` (those already mapped stay as they are); the new ones read as zeros. False, with nothing
    /// changed, when the pool has too few free blocks.
    pub fn map(&self, first: usize, n: usize) -> Result<bool> {
        self.map_spans([(first, n)])
    }

    /// Check quarantine even when a caller already holds enough rows.
    pub fn ensure_usable(&self) -> Result<()> {
        if self.quarantined.load(Ordering::Acquire) {
            return Err(AstralError::Invalid("range quarantined after failed mapping rollback".into()));
        }
        Ok(())
    }

    /// Initialize ascending, non-overlapping (first block, count) pairs as one transaction.
    pub fn map_spans(&self, spans: impl IntoIterator<Item = (usize, usize)>) -> Result<bool> {
        let mut blocks = lock(&self.blocks)?;
        let mut free = lock(&self.pool.free)?;
        let g = self.pool.granule;
        let result = blocks.map(spans, &mut free, |op, i, count| {
            let (at, len) = (self.base + (i * g) as u64, count * g);
            let d = drv()?;
            // SAFETY: BlockTable holds both locks and supplies only reserved, disjoint new runs.
            match op {
                PageOp::Bind => self.pool.ctx.bind(),
                PageOp::Map(h) => check("cuMemMap", unsafe { (d.fns.cuMemMap)(at, len, 0, h, 0) }),
                PageOp::Access => {
                    let access = sys::CUmemAccessDesc { location: device_prop(&self.pool.ctx).location, flags: sys::CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
                    check("cuMemSetAccess", unsafe { (d.fns.cuMemSetAccess)(at, len, &access, 1) })
                }
                PageOp::Zero => check("cuMemsetD8_v2", unsafe { (d.fns.cuMemsetD8_v2)(at, 0, len) }),
                PageOp::Sync => crate::sync_legacy_stream(d),
                PageOp::Unmap => check("cuMemUnmap", unsafe { (d.fns.cuMemUnmap)(at, len) }),
            }
        });
        if blocks.failed {
            self.quarantined.store(true, Ordering::Release);
        }
        result
    }

    /// KV-2: the device address of bytes `at .. at + bytes`, all of them in mapped blocks.
    fn mapped_at(&self, at: usize, bytes: usize) -> Result<sys::CUdeviceptr> {
        let table = lock(&self.blocks)?;
        table.usable()?;
        let blocks = &table.slots;
        let g = self.pool.granule;
        let end = at.checked_add(bytes).filter(|&e| e <= self.reserved);
        if end.is_none_or(|e| blocks[at / g..e.div_ceil(g)].iter().any(Option::is_none)) {
            return Err(AstralError::Invalid(format!("copy of {bytes} bytes at {at}: not mapped")));
        }
        Ok(self.base + at as u64)
    }

    /// KV-2: asynchronous copy of the range's bytes `at .. at + bytes` into the page-locked `dst[to..]`, ordered on `stream`. The blocks
    /// stay mapped, and `dst` is neither read nor freed, until the stream has passed it.
    pub fn copy_out_async(&self, at: usize, bytes: usize, dst: &mut PinnedBuffer<u8>, to: usize, stream: &Stream) -> Result<()> {
        let src = self.mapped_at(at, bytes)?;
        let host = dst.as_mut_slice().get_mut(to..to.saturating_add(bytes)).ok_or_else(|| AstralError::Invalid("copy past a host chunk".into()))?;
        self.pool.ctx.bind()?;
        let d = drv()?;
        // SAFETY: both ranges were bounds-checked and the source is mapped; ordering is on `stream`.
        check("cuMemcpyDtoHAsync_v2", unsafe { (d.fns.cuMemcpyDtoHAsync_v2)(host.as_mut_ptr() as *mut c_void, src, bytes, stream.raw()) })
    }

    /// KV-2: [`PagedRange::copy_out_async`] the other way: `src[from..]` into the range.
    pub fn copy_in_async(&self, at: usize, bytes: usize, src: &PinnedBuffer<u8>, from: usize, stream: &Stream) -> Result<()> {
        let dst = self.mapped_at(at, bytes)?;
        let host = src.as_slice().get(from..from.saturating_add(bytes)).ok_or_else(|| AstralError::Invalid("copy past a host chunk".into()))?;
        self.pool.ctx.bind()?;
        let d = drv()?;
        // SAFETY: both ranges were bounds-checked and the destination is mapped; ordering is on `stream`.
        check("cuMemcpyHtoDAsync_v2", unsafe { (d.fns.cuMemcpyHtoDAsync_v2)(dst, host.as_ptr() as *const c_void, bytes, stream.raw()) })
    }

    /// Gives blocks `first .. first + n` back to the pool (those not mapped are skipped) after the context's queued work ended;
    /// returns how many went.
    pub fn unmap(&self, first: usize, n: usize) -> Result<usize> {
        self.unmap_after(first, n, true)
    }

    /// KV-2: [`PagedRange::unmap`] without the wait: for blocks no queued work uses (the caller waited for the last that did). Other
    /// ranges' work goes on meanwhile.
    pub fn unmap_idle(&self, first: usize, n: usize) -> Result<usize> {
        self.unmap_after(first, n, false)
    }

    fn unmap_after(&self, first: usize, n: usize, wait: bool) -> Result<usize> {
        let mut blocks = lock(&self.blocks)?;
        blocks.usable()?;
        let blocks = &mut blocks.slots;
        let end = first.saturating_add(n).min(blocks.len());
        if first >= end || blocks[first..end].iter().all(Option::is_none) {
            return Ok(0);
        }
        if wait {
            self.pool.ctx.synchronize()?;
        } else {
            self.pool.ctx.bind()?;
        }
        let d = drv()?;
        let g = self.pool.granule;
        let mut free = lock(&self.pool.free)?;
        let mut gone = 0;
        for (i, b) in blocks.iter_mut().enumerate().take(end).skip(first) {
            if b.is_none() {
                continue;
            }
            // SAFETY: exactly one earlier cuMemMap of one granule at this address; nothing queued uses it (synchronised above, or by the caller).
            check("cuMemUnmap", unsafe { (d.fns.cuMemUnmap)(self.base + (i * g) as u64, g) })?;
            free.extend(b.take());
            gone += 1;
        }
        Ok(gone)
    }
}

impl Drop for PagedRange {
    fn drop(&mut self) {
        // A failed unmap keeps its blocks and the reservation (leaked): neither may be used again.
        if self.unmap(0, usize::MAX).is_ok()
            && let Ok(d) = sys::driver()
        {
            // SAFETY: our reservation, with nothing mapped in it, freed once.
            unsafe { (d.fns.cuMemAddressFree)(self.base, self.reserved) };
        }
    }
}

#[cfg(test)]
#[test]
fn mapping_faults_keep_old_blocks_and_require_full_initialization_on_retry() {
    use PageOp::*;
    for fault in [Map(1), Access, Zero, Sync] {
        let mut table = BlockTable { slots: vec![None, Some(9), None], failed: false };
        let mut free = vec![1, 2];
        let mut injected = false;
        assert!(table
            .map([(0, 3)], &mut free, |op, i, _| {
                if !injected && op == fault && (i == 2 || op == Sync) {
                    injected = true;
                    return Err(AstralError::Invalid("injected".into()));
                }
                assert_ne!(i, 1);
                Ok(())
            })
            .is_err());
        assert!(injected);
        assert_eq!(table.slots, [None, Some(9), None]);
        assert_eq!(free, [1, 2]);
        let mut calls = Vec::new();
        assert!(table
            .map([(0, 3)], &mut free, |op, _, _| {
                calls.push(op);
                Ok(())
            })
            .unwrap());
        assert_eq!(calls, [Bind, Map(2), Map(1), Access, Zero, Access, Zero, Sync]);
        assert!(free.is_empty());
    }
}

#[cfg(test)]
#[test]
fn failed_drain_or_unmap_quarantines_the_range() {
    use PageOp::*;
    for fault in [Sync, Unmap] {
        let mut table = BlockTable { slots: vec![None, Some(9)], failed: false };
        let mut free = vec![1];
        assert!(table
            .map([(0, 2)], &mut free, |op, _, _| {
                if op == Zero || op == fault {
                    return Err(AstralError::Invalid("injected".into()));
                }
                Ok(())
            })
            .is_err());
        assert!(free.is_empty());
        assert_eq!(table.slots, [None, Some(9)]);
        assert!(table.map([(1, 1)], &mut free, |_, _, _| panic!("fast path")).is_err());
    }
}

#[cfg(test)]
#[test]
fn third_region_failure_returns_the_entire_growth_budget() {
    let mut table = BlockTable { slots: vec![None; 8], failed: false };
    let mut free = vec![1, 2, 3, 4];
    let spans = [(0, 1), (2, 1), (4, 1), (6, 1)];
    assert!(table
        .map(spans, &mut free, |op, i, _| {
            if i == 4 && matches!(op, PageOp::Map(_)) {
                return Err(AstralError::Invalid("third region".into()));
            }
            Ok(())
        })
        .is_err());
    assert_eq!(free, [1, 2, 3, 4]);
    assert!(table.slots.iter().all(Option::is_none));
    assert!(table.map(spans, &mut free, |_, _, _| Ok(())).unwrap());
    assert_eq!(table.slots, [Some(4), None, Some(3), None, Some(2), None, Some(1), None]);
}
