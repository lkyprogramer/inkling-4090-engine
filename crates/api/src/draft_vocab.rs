// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Corpus-derived draft vocabulary builder (`astral build-draft-vocab`) for Qwen4 hybrid LM head.

use astral_core::{AstralError, Result};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;
use tokenizers::Tokenizer;

/// Default maximum number of distinct token IDs emitted for `ASTRAL_Q4_DRAFT_VOCAB`.
pub const DEFAULT_LIMIT: usize = 65_536;

/// Minimum distinct valid token IDs required by `check_head_vocab()` (`DF2_TOPK`).
pub const MIN_DISTINCT_IDS: usize = 16;

/// Target chunk size in bytes when streaming UTF-8 text into the tokenizer.
const CHUNK_BYTES: usize = 64 * 1024;

/// Summary of a draft vocabulary build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftVocabStats {
    pub total_tokens: u64,
    pub distinct_tokens: usize,
    pub written_ids: usize,
    pub vocab_size: usize,
}

/// Tokenizes UTF-8 text and counts frequencies of token IDs below `vocab_size`.
pub struct DraftVocabBuilder {
    tok: Tokenizer,
    vocab_size: usize,
    counts: HashMap<u32, u64>,
    total_tokens: u64,
}

impl DraftVocabBuilder {
    /// Loads `<dir>/tokenizer-compat/tokenizer.json` and resolves the model vocabulary size from
    /// `<dir>/config.json` (falling back to the tokenizer's vocabulary size when `config.json` is absent).
    pub fn from_checkpoint(dir: &Path) -> Result<Self> {
        let tok_path = dir.join("tokenizer-compat").join("tokenizer.json");
        let tok = Tokenizer::from_file(&tok_path).map_err(|e| AstralError::Invalid(format!("load tokenizer {}: {e}", tok_path.display())))?;
        let vocab_size = resolve_vocab_size(dir, &tok)?;
        Ok(Self::with_tokenizer(tok, vocab_size))
    }

    /// Creates a builder from an already-loaded tokenizer and model vocabulary size.
    pub fn with_tokenizer(tok: Tokenizer, vocab_size: usize) -> Self {
        Self { tok, vocab_size, counts: HashMap::new(), total_tokens: 0 }
    }

    /// Feeds UTF-8 text from `reader` in line-aligned chunks targeting 64 KiB and updates token counts.
    pub fn feed_reader<R: BufRead>(&mut self, mut reader: R) -> Result<()> {
        let mut buf = String::with_capacity(CHUNK_BYTES);
        loop {
            let n = reader.read_line(&mut buf)?;
            if n == 0 {
                break;
            }
            if buf.len() >= CHUNK_BYTES {
                self.feed_str(&buf)?;
                buf.clear();
            }
        }
        if !buf.is_empty() {
            self.feed_str(&buf)?;
        }
        Ok(())
    }

    /// Tokenizes a UTF-8 string slice (`add_special_tokens = false`) and updates token counts.
    pub fn feed_str(&mut self, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let enc = self.tok.encode(text, false).map_err(|e| AstralError::Invalid(format!("tokenize: {e}")))?;
        for &id in enc.get_ids() {
            if (id as usize) < self.vocab_size {
                *self.counts.entry(id).or_insert(0) += 1;
                self.total_tokens += 1;
            }
        }
        Ok(())
    }

    /// Returns up to `limit` (and strictly fewer than `vocab_size`) distinct valid token IDs
    /// ordered by descending frequency, breaking ties by ascending token ID.
    ///
    /// Rejects inputs with fewer than [`MIN_DISTINCT_IDS`] distinct valid token IDs.
    pub fn finish(&self, limit: usize) -> Result<(Vec<u32>, DraftVocabStats)> {
        if limit < MIN_DISTINCT_IDS {
            return Err(AstralError::Invalid(format!("--limit must be at least {MIN_DISTINCT_IDS}, got {limit}")));
        }
        let distinct_tokens = self.counts.len();
        if distinct_tokens < MIN_DISTINCT_IDS {
            return Err(AstralError::Invalid(format!(
                "input produced only {distinct_tokens} distinct valid token IDs (need at least {MIN_DISTINCT_IDS} for ASTRAL_Q4_DRAFT_VOCAB); provide a larger or more diverse UTF-8 corpus"
            )));
        }
        let max_hybrid = self.vocab_size.saturating_sub(1);
        if max_hybrid < MIN_DISTINCT_IDS {
            return Err(AstralError::Invalid(format!("model vocabulary size {} is too small for hybrid draft vocabulary (need strictly more than {MIN_DISTINCT_IDS})", self.vocab_size)));
        }
        let mut ranked: Vec<(u32, u64)> = self.counts.iter().map(|(&id, &count)| (id, count)).collect();
        ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(limit.min(max_hybrid));
        let ids: Vec<u32> = ranked.into_iter().map(|(id, _)| id).collect();
        let stats = DraftVocabStats { total_tokens: self.total_tokens, distinct_tokens, written_ids: ids.len(), vocab_size: self.vocab_size };
        Ok((ids, stats))
    }

    /// Finalizes and writes one decimal token ID per line to `writer`.
    pub fn write_to<W: Write>(&self, limit: usize, mut writer: W) -> Result<DraftVocabStats> {
        let (ids, stats) = self.finish(limit)?;
        for id in ids {
            writeln!(writer, "{id}")?;
        }
        writer.flush()?;
        Ok(stats)
    }
}

/// Reads `vocab_size` from `<dir>/config.json` (`text_config.vocab_size` or `vocab_size`) if present,
/// otherwise falls back to `tok.get_vocab_size(true)`.
fn resolve_vocab_size(dir: &Path, tok: &Tokenizer) -> Result<usize> {
    let cfg_path = dir.join("config.json");
    if cfg_path.exists() {
        let raw = std::fs::read(&cfg_path)?;
        let root: serde_json::Value = serde_json::from_slice(&raw).map_err(|e| AstralError::Invalid(format!("parse {}: {e}", cfg_path.display())))?;
        let text_cfg = root.get("text_config").unwrap_or(&root);
        if let Some(value) = text_cfg.get("vocab_size") {
            let v = value.as_u64().ok_or_else(|| AstralError::Invalid(format!("{}: vocab_size must be a positive integer", cfg_path.display())))?;
            let vocab = usize::try_from(v).map_err(|_| AstralError::Invalid(format!("vocab_size {v} overflows usize")))?;
            if vocab == 0 {
                return Err(AstralError::Invalid(format!("{}: vocab_size must be positive", cfg_path.display())));
            }
            return Ok(vocab);
        }
    }
    Ok(tok.get_vocab_size(true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn ascii_tokenizer() -> Tokenizer {
        let mut vocab: HashMap<String, u32> = (0u8..128).map(|b| ((b as char).to_string(), u32::from(b))).collect();
        vocab.insert("[UNK]".into(), 200);
        let model = tokenizers::models::wordlevel::WordLevel::builder().vocab(vocab.into_iter().collect()).unk_token("[UNK]".into()).build().unwrap();
        let mut t = Tokenizer::new(model);
        let split = tokenizers::pre_tokenizers::split::Split::new(tokenizers::pre_tokenizers::split::SplitPattern::Regex(r"[\s\S]".into()), tokenizers::SplitDelimiterBehavior::Isolated, false);
        t.with_pre_tokenizer(Some(split.unwrap()));
        t
    }

    #[test]
    fn ranks_by_descending_frequency_with_ascending_id_tiebreak() {
        let mut b = DraftVocabBuilder::with_tokenizer(ascii_tokenizer(), 128);
        // 21 distinct ASCII chars: 'z' appears 5x, 'a' appears 3x, 'b' appears 3x, 'c'..'t' appear 1x each.
        let corpus = "zzzzzaaabbbcdefghijklmnopqrst";
        b.feed_reader(Cursor::new(corpus.as_bytes())).unwrap();
        let (ids, stats) = b.finish(18).unwrap();
        assert_eq!(stats.distinct_tokens, 21);
        assert_eq!(stats.written_ids, 18);
        assert_eq!(ids.len(), 18);
        // 'z' (122) first (count 5), then 'a' (97) before 'b' (98) (both count 3, lower ID first).
        assert_eq!(ids[0], u32::from(b'z'));
        assert_eq!(ids[1], u32::from(b'a'));
        assert_eq!(ids[2], u32::from(b'b'));
        // Remaining 15 IDs have count 1 and are sorted ascending: 'c' (99) ..= 'q' (113).
        let expected_tail: Vec<u32> = (b'c'..=b'q').map(u32::from).collect();
        assert_eq!(&ids[3..], &expected_tail[..]);
    }

    #[test]
    fn rejects_fewer_than_16_distinct_valid_ids() {
        let mut b = DraftVocabBuilder::with_tokenizer(ascii_tokenizer(), 128);
        b.feed_reader(Cursor::new(b"abcdefghijklmno")).unwrap(); // 15 distinct
        let err = b.finish(DEFAULT_LIMIT).unwrap_err().to_string();
        assert!(err.contains("15 distinct"), "{err}");
        assert!(err.contains("at least 16"), "{err}");
    }

    #[test]
    fn filters_ids_at_or_above_vocab_size_and_caps_below_vocab_size() {
        // Vocab size 120 excludes 'x'(120), 'y'(121), 'z'(122) and '[UNK]'(200 from non-ASCII).
        let mut b = DraftVocabBuilder::with_tokenizer(ascii_tokenizer(), 120);
        b.feed_str("abcdefghijklmnopxyz\u{4e2d}").unwrap();
        let (ids, stats) = b.finish(DEFAULT_LIMIT).unwrap();
        assert_eq!(stats.distinct_tokens, 16);
        assert!(ids.iter().all(|&id| (id as usize) < 120));
        assert!(!ids.contains(&u32::from(b'x')));
        assert!(!ids.contains(&200));

        // When corpus covers every token in a small vocab (18 tokens), output is capped at vocab_size - 1 = 17
        // so it still satisfies check_head_vocab(HeadKind::Hybrid) (`ids.len() < vocab`).
        let mut small_vocab: HashMap<String, u32> = (0u8..18).map(|i| (((b'a' + i) as char).to_string(), u32::from(i))).collect();
        small_vocab.insert("[UNK]".into(), 18);
        let model = tokenizers::models::wordlevel::WordLevel::builder().vocab(small_vocab.into_iter().collect()).unk_token("[UNK]".into()).build().unwrap();
        let mut tok = Tokenizer::new(model);
        let split = tokenizers::pre_tokenizers::split::Split::new(tokenizers::pre_tokenizers::split::SplitPattern::Regex(r"[\s\S]".into()), tokenizers::SplitDelimiterBehavior::Isolated, false);
        tok.with_pre_tokenizer(Some(split.unwrap()));
        let mut b2 = DraftVocabBuilder::with_tokenizer(tok, 18);
        b2.feed_str("abcdefghijklmnopqr").unwrap();
        let (ids2, _) = b2.finish(DEFAULT_LIMIT).unwrap();
        assert_eq!(ids2.len(), 17);
    }

    #[test]
    fn write_to_emits_newline_separated_ids() {
        let mut b = DraftVocabBuilder::with_tokenizer(ascii_tokenizer(), 128);
        b.feed_str("abcdefghijklmnop").unwrap();
        let mut out = Vec::new();
        let stats = b.write_to(DEFAULT_LIMIT, &mut out).unwrap();
        assert_eq!(stats.written_ids, 16);
        let text = String::from_utf8(out).unwrap();
        let parsed: Vec<u32> = text.lines().map(|l| l.parse().unwrap()).collect();
        assert_eq!(parsed.len(), 16);
    }
}
