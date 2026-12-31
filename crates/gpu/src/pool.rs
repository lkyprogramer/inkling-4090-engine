// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Persistent scoped host worker pool for parallel slice processing without per-call OS thread spawns.

use astral_core::{AstralError, Result};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{Builder, JoinHandle};

#[derive(Clone, Copy)]
struct RawJob {
    invoke: unsafe fn(*const (), usize) -> Result<()>,
    ctx: *const (),
    total: usize,
}

// SAFETY: `RawJob` only carries a type-erased pointer to a `JobCtx<T, F>` where `T: Send` and
// `F: Sync`, and `ScopedPool::run_each` blocks until every dispatched worker finishes before
// `JobCtx` leaves the caller's stack frame.
unsafe impl Send for RawJob {}

struct PoolState {
    generation: u64,
    shutdown: bool,
    job: Option<RawJob>,
    done: usize,
    err: Option<AstralError>,
}

/// Persistent `std::thread` worker pool that processes disjoint elements of a `&mut [T]` slice
/// synchronously across the calling thread and up to `threads - 1` background workers.
pub struct ScopedPool {
    dispatch: Mutex<()>,
    shared: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    handles: Vec<JoinHandle<()>>,
}

impl ScopedPool {
    /// Creates a pool with `threads.clamp(1, 64) - 1` background worker threads (the calling
    /// thread participates as worker 0).
    pub fn new(threads: usize) -> Self {
        let total = threads.clamp(1, 64);
        let shared = Arc::new((Mutex::new(PoolState { generation: 0, shutdown: false, job: None, done: 0, err: None }), Condvar::new(), Condvar::new()));
        let mut handles = Vec::with_capacity(total.saturating_sub(1));
        for id in 1..total {
            let shared = Arc::clone(&shared);
            let builder = Builder::new().name(format!("astral-row-{id}"));
            let Ok(h) = builder.spawn(move || {
                let mut seen = 0u64;
                let (lock, wake_workers, wake_caller) = &*shared;
                loop {
                    let job = {
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        st = wake_workers.wait_while(st, |s| !s.shutdown && s.generation == seen).unwrap_or_else(|e| e.into_inner());
                        if st.shutdown {
                            return;
                        }
                        seen = st.generation;
                        match st.job {
                            Some(j) if id < j.total => j,
                            _ => continue,
                        }
                    };
                    let res = catch_unwind(AssertUnwindSafe(|| {
                        // SAFETY: `ScopedPool::run_each` keeps `job.ctx` alive until `done + 1 >= job.total`.
                        unsafe { (job.invoke)(job.ctx, id) }
                    }));
                    let err = match res {
                        Ok(Ok(())) => None,
                        Ok(Err(e)) => Some(e),
                        Err(_) => Some(AstralError::Invalid("host row worker panicked".into())),
                    };
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(e) = err
                        && st.err.is_none()
                    {
                        st.err = Some(e);
                    }
                    st.done += 1;
                    if st.done + 1 >= job.total {
                        wake_caller.notify_one();
                    }
                }
            }) else {
                break;
            };
            handles.push(h);
        }
        Self { dispatch: Mutex::new(()), shared, handles }
    }

    /// Maximum total concurrent participants (background workers + calling thread).
    pub fn max_workers(&self) -> usize {
        self.handles.len() + 1
    }

    /// Runs `f` on every element of `items` in parallel across up to `self.max_workers()` threads.
    ///
    /// Returns the first error or caught worker panic as `Err` without hanging.
    pub fn run_each<T: Send, F: Fn(&mut T) -> Result<()> + Sync>(&self, items: &mut [T], f: F) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let total = items.len().min(self.max_workers());
        if total == 1 {
            for item in items.iter_mut() {
                match catch_unwind(AssertUnwindSafe(|| f(item))) {
                    Ok(r) => r?,
                    Err(_) => return Err(AstralError::Invalid("host row worker panicked".into())),
                }
            }
            return Ok(());
        }

        struct JobCtx<'a, T, F> {
            items_ptr: *mut T,
            items_len: usize,
            total: usize,
            func: &'a F,
        }

        unsafe fn trampoline<T, F: Fn(&mut T) -> Result<()> + Sync>(ctx: *const (), worker_id: usize) -> Result<()> {
            // SAFETY: `ctx` points to a live `JobCtx` on `run_each`'s stack for the entire
            // dispatch; each `worker_id < total` visits strictly disjoint indices `worker_id + k * total`.
            let c = unsafe { &*(ctx as *const JobCtx<'_, T, F>) };
            let mut idx = worker_id;
            while idx < c.items_len {
                // SAFETY: `idx < c.items_len` and disjoint across all `worker_id in 0..c.total`.
                let item = unsafe { &mut *c.items_ptr.add(idx) };
                (c.func)(item)?;
                idx += c.total;
            }
            Ok(())
        }

        let _guard = self.dispatch.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = JobCtx { items_ptr: items.as_mut_ptr(), items_len: items.len(), total, func: &f };
        let ctx_ptr = (&ctx as *const JobCtx<'_, T, F>).cast::<()>();
        let (lock, wake_workers, wake_caller) = &*self.shared;
        {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.job = Some(RawJob { invoke: trampoline::<T, F>, ctx: ctx_ptr, total });
            st.done = 0;
            st.err = None;
            st.generation += 1;
            wake_workers.notify_all();
        }
        let caller_res = match catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: Worker 0 visits indices `0, total, 2*total, ...`, disjoint from workers `1..total`.
            unsafe { trampoline::<T, F>(ctx_ptr, 0) }
        })) {
            Ok(r) => r,
            Err(_) => Err(AstralError::Invalid("host row worker panicked".into())),
        };
        let worker_err = {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st = wake_caller.wait_while(st, |s| s.done + 1 < total).unwrap_or_else(|e| e.into_inner());
            st.job = None;
            st.err.take()
        };
        caller_res?;
        if let Some(e) = worker_err {
            return Err(e);
        }
        Ok(())
    }
}

impl Drop for ScopedPool {
    fn drop(&mut self) {
        let (lock, wake_workers, _) = &*self.shared;
        {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            wake_workers.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_pool_runs_disjoint_slices_and_propagates_panics() {
        let pool = ScopedPool::new(4);
        assert_eq!(pool.max_workers(), 4);
        let mut data: Vec<u32> = (0..16).collect();
        pool.run_each(&mut data, |x| {
            *x = *x * 3 + 1;
            Ok(())
        })
        .unwrap();
        let want: Vec<u32> = (0..16).map(|x| x * 3 + 1).collect();
        assert_eq!(data, want);

        // Worker panic must be caught and returned as Err without hanging.
        let mut items = vec![0u32, 1, 2, 3];
        let err = pool
            .run_each(&mut items, |x| {
                if *x == 2 {
                    panic!("deliberate worker panic");
                }
                *x += 10;
                Ok(())
            })
            .unwrap_err()
            .to_string();
        assert!(err.contains("panicked"), "unexpected error: {err}");

        // Pool remains healthy after a caught panic.
        let mut after = vec![1u32, 2, 3, 4];
        pool.run_each(&mut after, |x| {
            *x *= 2;
            Ok(())
        })
        .unwrap();
        assert_eq!(after, vec![2, 4, 6, 8]);
    }
}
