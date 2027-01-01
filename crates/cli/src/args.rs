// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Zero-dependency command-line argument parser supporting interleaved positionals,
//! `--flag value`, `--flag=value`, boolean flags, repeatable options, and `--`.

/// A single parsed token from an argument slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arg<'a> {
    /// A positional argument (including bare `-` and anything after `--`).
    Positional(&'a str),
    /// An option flag name (with any attached `=value` buffered in [`ArgParser`]).
    Option(&'a str),
}

/// Cursor-based, zero-dependency CLI argument parser.
pub struct ArgParser<'a> {
    args: &'a [String],
    idx: usize,
    after_double_dash: bool,
    reject_separate_options: bool,
    attached_value: Option<(&'a str, &'a str)>,
}

impl<'a> ArgParser<'a> {
    pub fn new(args: &'a [String]) -> Self {
        Self { args, idx: 0, after_double_dash: false, reject_separate_options: false, attached_value: None }
    }

    /// Require `--flag=--value` for values starting with `--` so a missing value
    /// cannot swallow a later option or the end-of-options delimiter.
    pub fn reject_separate_options(mut self, enabled: bool) -> Self {
        self.reject_separate_options = enabled;
        self
    }

    /// Returns the next positional argument or option name.
    pub fn next_arg(&mut self) -> Option<Arg<'a>> {
        self.attached_value = None;
        while self.idx < self.args.len() {
            let raw = self.args[self.idx].as_str();
            self.idx += 1;
            if self.after_double_dash {
                return Some(Arg::Positional(raw));
            }
            if raw == "--" {
                self.after_double_dash = true;
                continue;
            }
            if raw.starts_with('-') && raw.len() > 1 {
                if let Some((name, val)) = raw.split_once('=') {
                    self.attached_value = Some((name, val));
                    return Some(Arg::Option(name));
                }
                return Some(Arg::Option(raw));
            }
            return Some(Arg::Positional(raw));
        }
        None
    }

    /// Consumes the value for `flag` from an attached `=value` or the next argv element.
    pub fn take_value(&mut self, flag: &str) -> Result<&'a str, String> {
        if let Some((_, val)) = self.attached_value.take() {
            return Ok(val);
        }
        if self.idx < self.args.len() {
            let val = self.args[self.idx].as_str();
            if self.reject_separate_options && val.starts_with("--") {
                return Err(format!("{flag} needs a value"));
            }
            self.idx += 1;
            return Ok(val);
        }
        Err(format!("{flag} needs a value"))
    }

    /// Asserts that a boolean `flag` was not given an attached `=value`.
    pub fn expect_no_value(&mut self, flag: &str) -> Result<(), String> {
        if self.attached_value.take().is_some() {
            return Err(format!("{flag} does not take a value"));
        }
        Ok(())
    }

    /// Formats a standard error for an unrecognized option flag.
    pub fn unknown_option(&mut self, flag: &str) -> String {
        self.attached_value = None;
        format!("unknown option {flag}")
    }
}

/// Collects all positional arguments, rejecting any option flag while supporting `--`.
pub fn parse_positionals_only(args: &[String]) -> Result<Vec<&str>, String> {
    let mut p = ArgParser::new(args);
    let mut pos = Vec::new();
    while let Some(arg) = p.next_arg() {
        match arg {
            Arg::Positional(v) => pos.push(v),
            Arg::Option(o) => return Err(p.unknown_option(o)),
        }
    }
    Ok(pos)
}

/// Validates that `pos` has at least `min` and at most `max` positional arguments.
pub fn validate_arity(pos: &[&str], min: usize, max: Option<usize>, usage: &str) -> Result<(), String> {
    if pos.len() < min {
        return Err(format!("requires at least {min} argument{}\nUsage: {usage}", if min == 1 { "" } else { "s" }));
    }
    if let Some(max) = max
        && let Some(extra) = pos.get(max)
    {
        return Err(format!("unexpected argument {extra}"));
    }
    Ok(())
}

/// Validates that `pos` has exactly `expected` positional arguments.
pub fn validate_exact_arity(pos: &[&str], expected: usize, usage: &str) -> Result<(), String> {
    if pos.len() < expected {
        return Err(format!("requires {expected} argument{}\nUsage: {usage}", if expected == 1 { "" } else { "s" }));
    }
    if let Some(extra) = pos.get(expected) {
        return Err(format!("unexpected argument {extra}"));
    }
    Ok(())
}

/// Parses exactly `N` positional arguments with no options (supporting `--`).
pub fn parse_exact_positionals<'a, const N: usize>(args: &'a [String], usage: &str) -> Result<[&'a str; N], String> {
    let pos = parse_positionals_only(args)?;
    validate_exact_arity(&pos, N, usage)?;
    Ok(pos.try_into().expect("length checked above"))
}

/// Parses between `min` and `max` (inclusive) positional arguments with no options (supporting `--`).
pub fn parse_bounded_positionals<'a>(args: &'a [String], min: usize, max: usize, usage: &str) -> Result<Vec<&'a str>, String> {
    let pos = parse_positionals_only(args)?;
    validate_arity(&pos, min, Some(max), usage)?;
    Ok(pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strs(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parses_interleaved_positionals_equals_and_repeatable_flags() {
        let input = strs(&["--port=8080", "model_dir", "--ctx", "4096", "--no-draft", "--origin=https://a.test", "--origin", "https://b.test", "-"]);
        let mut p = ArgParser::new(&input);
        let mut positionals = Vec::new();
        let mut port = None;
        let mut ctx = None;
        let mut no_draft = false;
        let mut origins = Vec::new();

        while let Some(arg) = p.next_arg() {
            match arg {
                Arg::Positional(v) => positionals.push(v),
                Arg::Option("--port") => port = Some(p.take_value("--port").unwrap()),
                Arg::Option("--ctx") => ctx = Some(p.take_value("--ctx").unwrap()),
                Arg::Option("--no-draft") => {
                    p.expect_no_value("--no-draft").unwrap();
                    no_draft = true;
                }
                Arg::Option("--origin") => origins.push(p.take_value("--origin").unwrap()),
                Arg::Option(o) => panic!("{}", p.unknown_option(o)),
            }
        }

        assert_eq!(positionals, vec!["model_dir", "-"]);
        assert_eq!(port, Some("8080"));
        assert_eq!(ctx, Some("4096"));
        assert!(no_draft);
        assert_eq!(origins, vec!["https://a.test", "https://b.test"]);
    }

    #[test]
    fn supports_double_dash_end_of_options_delimiter() {
        let input = strs(&["--port=9000", "--", "--not-a-flag", "-h", "extra"]);
        let mut p = ArgParser::new(&input);
        let mut port = None;
        let mut positionals = Vec::new();

        while let Some(arg) = p.next_arg() {
            match arg {
                Arg::Positional(v) => positionals.push(v),
                Arg::Option("--port") => port = Some(p.take_value("--port").unwrap()),
                Arg::Option(o) => panic!("unexpected option {o}"),
            }
        }

        assert_eq!(port, Some("9000"));
        assert_eq!(positionals, vec!["--not-a-flag", "-h", "extra"]);
    }

    #[test]
    fn reports_missing_value_unexpected_value_and_unknown_option() {
        // Missing value at end of argv
        let input = strs(&["--port"]);
        let mut p = ArgParser::new(&input);
        assert_eq!(p.next_arg(), Some(Arg::Option("--port")));
        assert_eq!(p.take_value("--port").unwrap_err(), "--port needs a value");

        // Boolean flag with attached =value
        let input = strs(&["--no-draft=true"]);
        let mut p = ArgParser::new(&input);
        assert_eq!(p.next_arg(), Some(Arg::Option("--no-draft")));
        assert_eq!(p.expect_no_value("--no-draft").unwrap_err(), "--no-draft does not take a value");

        // Empty attached value is passed through as ""
        let input = strs(&["--host="]);
        let mut p = ArgParser::new(&input);
        assert_eq!(p.next_arg(), Some(Arg::Option("--host")));
        assert_eq!(p.take_value("--host").unwrap(), "");

        // Unknown option (with and without =value)
        let input = strs(&["--bogus=1"]);
        let mut p = ArgParser::new(&input);
        assert_eq!(p.next_arg(), Some(Arg::Option("--bogus")));
        assert_eq!(p.unknown_option("--bogus"), "unknown option --bogus");
    }

    #[test]
    fn exact_positionals_validates_arity_flags_and_double_dash() {
        let usage = "astral verify-embd <file> <log>";
        let ok = strs(&["model.gguf", "dump.log"]);
        assert_eq!(parse_exact_positionals::<2>(&ok, usage), Ok(["model.gguf", "dump.log"]));

        let dashed = strs(&["--", "-model.gguf", "--dump.log"]);
        assert_eq!(parse_exact_positionals::<2>(&dashed, usage), Ok(["-model.gguf", "--dump.log"]));

        let too_few = strs(&["model.gguf"]);
        assert!(parse_exact_positionals::<2>(&too_few, usage).unwrap_err().contains("requires 2 arguments"));

        let too_many = strs(&["model.gguf", "dump.log", "extra"]);
        assert_eq!(parse_exact_positionals::<2>(&too_many, usage).unwrap_err(), "unexpected argument extra");

        let unknown_flag = strs(&["model.gguf", "dump.log", "--verbose"]);
        assert_eq!(parse_exact_positionals::<2>(&unknown_flag, usage).unwrap_err(), "unknown option --verbose");
    }

    #[test]
    fn bounded_positionals_validates_range_flags_and_double_dash() {
        let usage = "astral settings [<preset>]";
        assert_eq!(parse_bounded_positionals(&strs(&[]), 0, 1, usage), Ok(Vec::<&str>::new()));
        assert_eq!(parse_bounded_positionals(&strs(&["qwen4-rtx4090"]), 0, 1, usage), Ok(vec!["qwen4-rtx4090"]));
        assert_eq!(parse_bounded_positionals(&strs(&["--", "-weird"]), 0, 1, usage), Ok(vec!["-weird"]));
        assert_eq!(parse_bounded_positionals(&strs(&["a", "b"]), 0, 1, usage).unwrap_err(), "unexpected argument b");
        assert_eq!(parse_bounded_positionals(&strs(&["--verbose"]), 0, 1, usage).unwrap_err(), "unknown option --verbose");
    }
}
