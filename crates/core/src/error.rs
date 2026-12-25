// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
use std::fmt;

/// The single error type used across Astral crates.
#[derive(Debug)]
pub enum AstralError {
    /// A CUDA driver call returned a non-success code.
    Cuda {
        call: &'static str,
        code: i32,
        name: String,
    },
    /// A required shared library (e.g. `libcuda`) could not be loaded.
    LibraryNotFound {
        lib: String,
        detail: String,
    },
    /// The hardware or build does not support the requested operation.
    Unsupported(String),
    /// Invalid argument or state.
    Invalid(String),
    Io(std::io::Error),
}

impl fmt::Display for AstralError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AstralError::Cuda { call, code, name } => write!(f, "{call} failed: {name} ({code})"),
            AstralError::LibraryNotFound { lib, detail } => {
                write!(f, "could not load {lib}: {detail}")
            }
            AstralError::Unsupported(m) => write!(f, "unsupported: {m}"),
            AstralError::Invalid(m) => write!(f, "invalid: {m}"),
            AstralError::Io(e) => write!(f, "io: {e}"),
        }
    }
}

impl std::error::Error for AstralError {}

impl From<std::io::Error> for AstralError {
    fn from(e: std::io::Error) -> Self {
        AstralError::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, AstralError>;

/// `s` with what would steer a terminal (control characters, text direction marks) escaped: names in a model file are its author's.
pub fn printable(s: &str) -> String {
    let steers = |c: char| c.is_control() || matches!(c, '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if steers(c) {
            out.extend(c.escape_default());
        } else {
            out.push(c);
        }
    }
    out
}

/// [`printable`] for an error message: at most 1000 characters.
pub fn printable_error(s: &str) -> String {
    match s.char_indices().nth(1000) {
        Some((i, _)) => printable(&s[..i]) + "...",
        None => printable(s),
    }
}

#[cfg(test)]
mod printable_tests {
    use super::*;

    #[test]
    fn names_from_a_file_do_not_steer_the_terminal() {
        assert_eq!(printable("blk.0.attn_q.weight"), "blk.0.attn_q.weight");
        assert_eq!(printable("a\x1b[2J\nb"), r"a\u{1b}[2J\nb");
        assert_eq!(printable_error(&"a".repeat(5000)).len(), 1003);
    }
}
