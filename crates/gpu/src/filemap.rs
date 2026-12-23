// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! A file mapped read-only, for small reads of large host tables: a read from the page cache is a copy, without a system call.

use astral_core::{AstralError, Result};
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::os::fd::AsRawFd;

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
}

/// The whole of a file that nobody writes or truncates while it is mapped (weight files: they are replaced, never rewritten in place).
pub struct FileMap {
    ptr: *const u8,
    len: usize,
}

// SAFETY: the mapping is read-only and lives as long as the value.
unsafe impl Send for FileMap {}
// SAFETY: as above.
unsafe impl Sync for FileMap {}

impl FileMap {
    pub fn new(f: &File) -> Result<Self> {
        let len = usize::try_from(f.metadata()?.len()).map_err(|_| AstralError::Invalid("file too large to map".into()))?;
        if len == 0 {
            return Err(AstralError::Invalid("an empty file to map".into()));
        }
        // SAFETY: a new shared read-only mapping of an open file (PROT_READ, MAP_SHARED), checked against MAP_FAILED.
        let p = unsafe { mmap(std::ptr::null_mut(), len, 1, 1, f.as_raw_fd(), 0) };
        if p as isize == -1 {
            return Err(AstralError::Invalid(format!("mmap of a {len}-byte file: {}", std::io::Error::last_os_error())));
        }
        Ok(Self { ptr: p.cast_const().cast(), len })
    }

    /// Maps the pages of a range now (MADV_POPULATE_READ, Linux 5.14), so that later reads do not fault. False when the kernel cannot.
    pub fn populate(&self, at: usize, len: usize) -> bool {
        if at >= self.len || len == 0 {
            return false;
        }
        const PAGE: usize = 4096;
        let (from, to) = (at / PAGE * PAGE, at.saturating_add(len).min(self.len));
        // SAFETY: a page-aligned range inside the mapping; the advice only reads.
        to > from && unsafe { madvise(self.ptr.add(from).cast_mut().cast(), to - from, 22) } == 0
    }
}

impl std::ops::Deref for FileMap {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: `len` bytes mapped for the life of the value; the file is not written meanwhile (see the type).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for FileMap {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `new`, unmapped once.
        unsafe { munmap(self.ptr.cast_mut().cast(), self.len) };
    }
}

#[cfg(test)]
mod tests {
    use super::FileMap;
    use std::io::Write;

    #[test]
    fn reads_what_the_file_holds() {
        let p = std::env::temp_dir().join(format!("astral-filemap-{}", std::process::id()));
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::File::create(&p).unwrap().write_all(&data).unwrap();
        let m = FileMap::new(&std::fs::File::open(&p).unwrap()).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!(&m[..], &data[..]);
        m.populate(5000, 100_000);
        assert_eq!(m[9_999], data[9_999]);
        assert!(!m.populate(20_000, 5));
    }
}
