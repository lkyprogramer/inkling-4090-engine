// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Golden checks against llama.cpp `llama-eval-callback` dumps (spec 08 L3).
//!
//! The dump prints, per op, the first and last three values of each row and the tensor
//! sum. For the token-embedding lookup, finding rows of `token_embd.weight` that match
//! those printed values identifies the prompt's token ids and checks the loader
//! (offsets, row size) and the dequantiser against llama.cpp on the same file.

use astral_core::{AstralError, Result};
use astral_loader::Gguf;
use serde::Serialize;

#[derive(Debug, Clone)]
pub struct PrintedTensor {
    pub name: String,
    /// (first three, last three) values of each printed row.
    pub rows: Vec<([f64; 3], [f64; 3])>,
    pub sum: f64,
}

fn parse_row(line: &str) -> Option<([f64; 3], [f64; 3])> {
    let inner = line.trim().trim_end_matches(',').strip_prefix('[')?.strip_suffix(']')?;
    let fields: Vec<&str> = inner.split(',').map(str::trim).collect();
    let [a, b, c, "...", d, e, f] = fields.as_slice() else { return None };
    let value = |s: &str| s.parse::<f64>().ok().filter(|v| v.is_finite());
    Some(([value(a)?, value(b)?, value(c)?], [value(d)?, value(e)?, value(f)?]))
}

/// Parses the first printed tensor whose name is `name` (e.g. `embd`).
pub fn parse_first(log: &str, name: &str) -> Option<PrintedTensor> {
    let marker = format!(" {name} = ");
    let mut lines = log.lines().skip_while(|l| !(l.contains("common_debug_cb_eval:") && l.contains(&marker)));
    lines.next()?;
    let mut rows = Vec::new();
    for l in lines {
        let t = l.trim();
        if let Some(rest) = t.strip_prefix("sum =") {
            return Some(PrintedTensor { name: name.to_string(), rows, sum: rest.trim().parse().ok()? });
        }
        if t.contains("...") {
            rows.push(parse_row(t)?);
        }
        if t.starts_with("common_debug_cb_eval:") {
            break;
        }
    }
    None
}

/// Parses one complete prompt's required two-dimensional tensors in the caller's order.
pub fn require_tensors(log: &str, expected: &[(String, [usize; 4])]) -> Result<Vec<PrintedTensor>> {
    let indices: std::collections::HashMap<_, _> = expected.iter().enumerate().map(|(i, (name, _))| (name.as_str(), i)).collect();
    let mut tensors = vec![None; expected.len()];
    let mut lines = log.lines();
    while let Some(line) = lines.next() {
        let Some((name, declaration)) = line.trim_start().strip_prefix("common_debug_cb_eval:").and_then(|h| h.trim_start().split_once(" = ")) else { continue };
        let Some(&i) = indices.get(name) else { continue };
        let shape = expected[i].1;
        if tensors[i].is_some() {
            return Err(AstralError::Invalid(format!("duplicate {name} tensor in the callback")));
        }
        let parsed_shape = declaration
            .rsplit_once(" = ")
            .and_then(|(op, dim)| op.starts_with("(f32)").then_some(dim))
            .and_then(|dim| dim.strip_prefix('{')?.strip_suffix('}'))
            .and_then(|dim| dim.split(',').map(|x| x.trim().parse::<usize>()).collect::<std::result::Result<Vec<_>, _>>().ok());
        if parsed_shape.as_deref() != Some(shape.as_slice()) {
            return Err(AstralError::Invalid(format!("callback {name}: expected f32 shape {shape:?}, got {declaration}")));
        }
        let mut next = || lines.next().map(str::trim);
        let incomplete = || AstralError::Invalid(format!("incomplete {name} tensor in the callback"));
        if next() != Some("[") || next() != Some("[") {
            return Err(incomplete());
        }
        let mut rows = Vec::with_capacity(shape[1]);
        for row in 0..shape[1] {
            let values = next().and_then(parse_row).ok_or_else(|| AstralError::Invalid(format!("callback {name}: malformed or non-finite row {row}")))?;
            rows.push(values);
        }
        if next() != Some("],") || next() != Some("]") {
            return Err(incomplete());
        }
        let sum = next().and_then(|l| l.strip_prefix("sum =")).and_then(|rest| rest.trim().parse::<f64>().ok()).filter(|v| v.is_finite()).ok_or_else(incomplete)?;
        tensors[i] = Some(PrintedTensor { name: name.to_string(), rows, sum });
    }
    tensors.into_iter().zip(expected).map(|(tensor, (name, _))| tensor.ok_or_else(|| AstralError::Invalid(format!("missing {name} tensor in the callback")))).collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct EmbdMatch {
    pub tensor: String,
    pub token_ids: Vec<Option<u64>>,
    pub our_sum: f64,
    pub printed_sum: f64,
    pub rows_scanned: u64,
}

impl EmbdMatch {
    /// Every printed row identified, and sums agree within `rel_tol`.
    pub fn pass(&self, rel_tol: f64) -> bool {
        self.token_ids.iter().all(|t| t.is_some()) && (self.our_sum - self.printed_sum).abs() <= rel_tol * self.printed_sum.abs().max(1.0)
    }
}

/// Finds the rows of `tensor` that match each printed row (values printed to 4 decimals).
pub fn match_embedding_rows(g: &Gguf, tensor: &str, printed: &PrintedTensor) -> Result<EmbdMatch> {
    let t = g.tensor(tensor).ok_or_else(|| AstralError::Invalid(format!("no tensor {tensor}")))?;
    let cols = t.dims[0] as usize;
    let rows = t.n_rows();
    let (blk, _) = t.ty.layout().unwrap();
    let bytes = g.read_tensor(t)?;
    let rb = t.row_bytes() as usize;
    let tol = 6e-5;
    let close = |a: &[f32], b: &[f64; 3]| a.iter().zip(b).all(|(&x, &y)| (x as f64 - y).abs() <= tol);
    let mut ids = vec![None; printed.rows.len()];
    for r in 0..rows as usize {
        let row = &bytes[r * rb..(r + 1) * rb];
        // Decode only the first and last block of the row for the search.
        let bb = rb / (cols / blk);
        let head = astral_quant::dequantize(t.ty, &row[..bb], blk)?;
        let tail = astral_quant::dequantize(t.ty, &row[rb - bb..], blk)?;
        for (i, (h, tl)) in printed.rows.iter().enumerate() {
            if ids[i].is_none() && close(&head[..3], h) && close(&tail[blk - 3..], tl) {
                ids[i] = Some(r as u64);
            }
        }
        if ids.iter().all(|x| x.is_some()) {
            break;
        }
    }
    let mut sum = 0f64;
    for id in ids.iter().flatten() {
        let r = *id as usize;
        sum += astral_quant::dequantize(t.ty, &bytes[r * rb..(r + 1) * rb], cols)?.iter().map(|&v| v as f64).sum::<f64>();
    }
    Ok(EmbdMatch { tensor: tensor.to_string(), token_ids: ids, our_sum: sum, printed_sum: printed.sum, rows_scanned: rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_incomplete_required_callback_tensors() {
        let layer = "common_debug_cb_eval: l_out-0 = (f32) ADD(x{7, 2, 1, 1}, y{7, 2, 1, 1}) = {7, 2, 1, 1}\n[\n[\n[1, 2, 3, ..., 4, 5, 6],\n[6, 5, 4, ..., 3, 2, 1],\n],\n]\nsum = 42\n";
        let output = "common_debug_cb_eval: result_output = (f32) CONT(x{7, 1, 1, 1}, }) = {7, 1, 1, 1}\n[\n[\n[1, 2, 3, ..., 4, 5, 6],\n],\n]\nsum = 21\n";
        let expected = [("l_out-0".into(), [7, 2, 1, 1]), ("result_output".into(), [7, 1, 1, 1])];
        let full = format!("{layer}{output}");
        let tensors = require_tensors(&full, &expected).unwrap();
        assert_eq!((tensors[0].rows.len(), tensors[1].rows.len()), (2, 1));
        assert_eq!(tensors[0].sum, 42.0);
        for malformed in [
            "".into(),
            layer.into(),
            output.into(),
            format!("{layer}{full}"),
            full.replace(" = {7, 2, 1, 1}", " = {8, 2, 1, 1}"),
            full.replace(" = {7, 1, 1, 1}", " = {7, 2, 1, 1}"),
            full.replace("[6, 5, 4, ..., 3, 2, 1],\n", ""),
            full.replace("[6, 5, 4, ..., 3, 2, 1],\n", "[6, 5, 4, ..., 3, 2, 1],\n[6, 5, 4, ..., 3, 2, 1],\n"),
            full.replace("sum = 21", "sum = NaN"),
            full.replace("[1, 2, 3, ..., 4, 5, 6]", "[1, 2, NaN, ..., 4, 5, 6]"),
            full.replace("[1, 2, 3, ..., 4, 5, 6]", "[wrong, 1, 2, 3, ..., 4, 5, 6]"),
            full.strip_suffix("sum = 21\n").unwrap().into(),
        ] {
            assert!(require_tensors(&malformed, &expected).is_err(), "{malformed}");
        }
    }

    #[test]
    fn accepts_the_archived_llama_cpp_callback() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/results/h100/eval_callback.log");
        let log = std::fs::read_to_string(path).unwrap();
        let expected: Vec<_> = (0..48).map(|i| (format!("l_out-{i}"), [2304, 5, 1, 1])).chain(std::iter::once(("result_output".into(), [200058, 1, 1, 1]))).collect();
        let tensors = require_tensors(&log, &expected).unwrap();
        assert_eq!(tensors.iter().map(|t| t.rows.len()).sum::<usize>(), 48 * 5 + 1);
    }

    #[test]
    fn parses_llama_cpp_dump_block() {
        let log = "noise\ncommon_debug_cb_eval:                     embd = (f32)   GET_ROWS(token_embd.weight{2304, 201024, 1, 1}, inp_tokens{2, 1, 1, 1}}) = {2304, 2, 1, 1}\n    [\n        [\n            [      2.4843,       0.0391,       0.2739,    ...,      -0.8621,       1.2931,       0.1257  ],\n            [      0.7514,      -0.4032,       0.5314,    ...,      -1.4172,       1.0629,      -0.3149  ],\n        ],\n    ]\n    sum = -144.010513\ncommon_debug_cb_eval: next = ...\n";
        let p = parse_first(log, "embd").unwrap();
        assert_eq!(p.rows.len(), 2);
        assert_eq!(p.rows[0].0, [2.4843, 0.0391, 0.2739]);
        assert_eq!(p.rows[1].1, [-1.4172, 1.0629, -0.3149]);
        assert_eq!(p.sum, -144.010513);
    }
}
