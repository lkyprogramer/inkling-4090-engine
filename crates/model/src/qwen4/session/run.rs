// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The runs of a session: from one reset (or restore) of a state to the next. A checkpoint holds only what later launches overwrite in place;
//! the K / V rows below it are those of its run, so it is good for a state of that run and no other.

/// Names one run. Every state and checkpoint carries the one it belongs to.
#[derive(Clone, Copy, Debug)]
pub struct RunId(u64);

impl RunId {
    /// Of no run yet: buffers allocated and not filled.
    pub const NONE: RunId = RunId(0);

    #[cfg(test)]
    pub fn of(n: u64) -> Self {
        RunId(n)
    }

    /// Whether both are the same run; [`RunId::NONE`] is none, not even itself.
    pub fn is(self, o: RunId) -> bool {
        self.0 != 0 && self.0 == o.0
    }
}

/// Numbers a session's runs, none twice.
#[derive(Debug, Default)]
pub struct Runs(u64);

impl Runs {
    pub fn start(&mut self) -> RunId {
        self.0 += 1;
        RunId(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{RunId, Runs};

    #[test]
    fn a_run_is_itself_and_an_empty_checkpoint_is_of_none() {
        let mut r = Runs::default();
        let (a, b) = (r.start(), r.start());
        assert!(a.is(a) && !a.is(b) && !a.is(RunId::NONE) && !RunId::NONE.is(RunId::NONE));
    }
}
