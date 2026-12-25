// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Files that hold what users wrote or what was answered to them.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;

/// Opens `path` to append to it. A new file is for its owner alone; one that others can already read is used as it is, with a warning.
pub fn append(path: &Path) -> io::Result<File> {
    let f = OpenOptions::new().create(true).append(true).mode(0o600).open(path)?;
    let m = f.metadata()?;
    let mode = m.permissions().mode();
    if mode & 0o077 != 0 && m.is_file() {
        eprintln!("astral: {} holds request data and is open to other users (mode {:o}): chmod 600 it", path.display(), mode & 0o777);
    }
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_file_is_its_owners_alone() {
        let p = std::env::temp_dir().join(format!("astral-private-{}", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let mode = || std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        drop(append(&p).unwrap());
        assert_eq!(mode(), 0o600);
        // One that is there keeps its mode.
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        drop(append(&p).unwrap());
        assert_eq!(mode(), 0o644);
        std::fs::remove_file(&p).unwrap();
    }
}
