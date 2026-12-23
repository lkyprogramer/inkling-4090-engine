// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! PLE n-gram hashing, transcribed from transformers `Qwen4MoeTextNGramEmbedding` (4906c77).
//!
//! Each token gets `(ngram - 1) * heads_per_ngram` row ids into one table (16 for the release).
//! For n-gram size n the hash mixes the current token and the n - 1 before it:
//! `t0*m0 ^ t1*m1 ^ ...`, then each head reduces it modulo its own prime and adds its offset.
//! Context does not cross an EOS: a token after EOS sees EOS in every earlier slot, and the first
//! tokens of a request see EOS before them. The engine uses the constants stored in the checkpoint
//! (`layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`); [`derive`] recomputes
//! them from the configuration so a checkpoint and its config can be checked against each other.

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const M1: u64 = 0xBF58_476D_1CE4_E5B9;
const M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(M1);
    let v = (v ^ (v >> 27)).wrapping_mul(M2);
    v ^ (v >> 31)
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleHash {
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub eos: i64,
    /// One per slot (current token first), all odd.
    pub multipliers: Vec<i64>,
    /// One prime per head.
    pub head_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
}

/// Constants as transformers builds them. `ple_index` is the position in `ple_layer_ids` (0 for the release).
pub fn derive(vocab: u64, ngram: usize, heads_per_ngram: usize, ple_index: u64, seed: u64, vocab_base: u64, eos: i64) -> PleHash {
    let half = (i64::MAX as u64 / vocab.max(1) / 2).max(1);
    let base = seed.wrapping_add(PRIME_1.wrapping_mul(ple_index));
    let multipliers = (0..ngram as u64).map(|i| (2 * (splitmix64(base.wrapping_add(GAMMA.wrapping_mul(i + 1))) % half) + 1) as i64).collect();
    let heads = (ngram - 1) * heads_per_ngram;
    let (mut sizes, mut offsets, mut total, mut p) = (Vec::new(), Vec::new(), 0i64, vocab_base - 1);
    // Head g of PLE layer k takes the (k * heads + g + 1)-th prime above vocab_base - 1.
    for _ in 0..ple_index as usize * heads {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    for _ in 0..heads {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
        sizes.push(p as i64);
        offsets.push(total);
        total += p as i64;
    }
    PleHash { ngram, heads_per_ngram, eos, multipliers, head_sizes: sizes, head_offsets: offsets }
}

impl PleHash {
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Rows the hash can address (before padding the table to a multiple).
    pub fn rows(&self) -> i64 {
        self.head_offsets.last().zip(self.head_sizes.last()).map_or(0, |(o, s)| o + s)
    }

    /// Every problem with stored or derived constants: lengths, odd multipliers small enough that
    /// `token * multiplier` cannot overflow, prime sizes, offsets as running sums, and the padded
    /// table rows.
    pub fn problems(&self, vocab: u64, table_rows: u64, pad_to: u64) -> Vec<String> {
        let mut p = Vec::new();
        if self.ngram < 2 || self.multipliers.len() != self.ngram {
            p.push(format!("{} multipliers for n-gram size {}", self.multipliers.len(), self.ngram));
        }
        let limit = i64::MAX / vocab.max(1) as i64;
        for (i, &m) in self.multipliers.iter().enumerate() {
            if m <= 0 || m % 2 == 0 || m > limit {
                p.push(format!("multiplier {i} = {m}: must be odd and in 1..={limit}"));
            }
        }
        if self.head_sizes.len() != self.heads() || self.head_offsets.len() != self.heads() {
            p.push(format!("{} sizes and {} offsets for {} heads", self.head_sizes.len(), self.head_offsets.len(), self.heads()));
            return p;
        }
        let mut total = 0i64;
        for (h, (&s, &o)) in self.head_sizes.iter().zip(&self.head_offsets).enumerate() {
            if s <= 0 || !is_prime(s as u64) {
                p.push(format!("head {h}: size {s} is not prime"));
            }
            if o != total {
                p.push(format!("head {h}: offset {o}, running sum {total}"));
            }
            total += s;
        }
        let padded = (total as u64).div_ceil(pad_to.max(1)) * pad_to.max(1);
        if padded != table_rows {
            p.push(format!("{total} hashed rows pad to {padded}, the table has {table_rows}"));
        }
        p
    }

    /// Row ids for `tokens`, given the `ngram - 1` tokens before them (EOS-filled at a request
    /// start). Returns `heads()` ids per token, n-gram size 2 first. Updates `history` in place.
    pub fn ids(&self, history: &mut [i64], tokens: &[i64]) -> Vec<i64> {
        let mut out = Vec::with_capacity(tokens.len() * self.heads());
        self.ids_into(history, tokens, &mut out);
        out
    }

    /// Zero-allocation version of [`Self::ids`] that writes into `out` (cleared first) and updates
    /// `history` in place.
    pub fn ids_into(&self, history: &mut [i64], tokens: &[i64], out: &mut Vec<i64>) {
        let ctx = self.ngram - 1;
        assert_eq!(history.len(), ctx, "history must hold ngram - 1 tokens");
        out.clear();
        let total = ctx + tokens.len();
        let tok_at = |idx: usize| if idx < ctx { history[idx] } else { tokens[idx - ctx] };
        for pos in ctx..total {
            // slot s: the token s places back, or EOS once an EOS lies strictly between it and pos.
            let mut mixed = tok_at(pos).wrapping_mul(self.multipliers[0]);
            let mut cut = false;
            for n in 2..=self.ngram {
                let prev = tok_at(pos - (n - 1));
                let s_val = if cut { self.eos } else { prev };
                cut |= prev == self.eos;
                mixed ^= s_val.wrapping_mul(self.multipliers[n - 1]);
                let base = (n - 2) * self.heads_per_ngram;
                for h in base..base + self.heads_per_ngram {
                    out.push(mixed.rem_euclid(self.head_sizes[h]) + self.head_offsets[h]);
                }
            }
        }
        if tokens.len() >= ctx {
            history.copy_from_slice(&tokens[tokens.len() - ctx..]);
        } else if !tokens.is_empty() {
            history.copy_within(tokens.len().., 0);
            history[ctx - tokens.len()..].copy_from_slice(tokens);
        }
    }
}

/// Shard and row of table row `r` when the table is split into equal contiguous parts of `rows_per_part`.
pub fn shard_of(r: i64, rows_per_part: i64) -> (usize, i64) {
    ((r / rows_per_part) as usize, r % rows_per_part)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EOS: i64 = 248_044;

    fn release() -> PleHash {
        derive(248_320, 3, 8, 0, 1234, 10_000_000, EOS)
    }

    #[test]
    fn release_constants() {
        let h = release();
        assert_eq!(h.heads(), 16);
        assert_eq!(h.head_sizes[0], 10_000_019, "first prime above 10^7");
        assert!(h.head_sizes.windows(2).all(|w| w[0] < w[1]));
        // 128 shards of 1,250,028 rows in the RadixArk NVFP4 and official BF16 checkpoints.
        assert!(h.problems(248_320, 128 * 1_250_028, 512).is_empty(), "{:?}", h.problems(248_320, 128 * 1_250_028, 512));
        assert!(h.multipliers.iter().all(|m| m % 2 == 1));
        let mut bad = h.clone();
        bad.head_offsets[3] += 1;
        bad.multipliers[1] += 1;
        assert_eq!(bad.problems(248_320, 128 * 1_250_028, 512).len(), 2);
        assert_eq!(h.problems(248_320, 128 * 1_250_028 + 512, 512).len(), 1);
    }

    /// The hash written out directly, one token at a time, from the definition.
    fn naive(h: &PleHash, seq: &[i64]) -> Vec<i64> {
        let mut out = Vec::new();
        for p in 0..seq.len() {
            let tok = |s: usize| -> i64 {
                // EOS if s reaches before the request or past an EOS between p - s and p.
                if s > p || (1..s).any(|q| seq[p - q] == EOS) {
                    EOS
                } else {
                    seq[p - s]
                }
            };
            for n in 2..=h.ngram {
                let mixed = (0..n).fold(0i64, |a, s| a ^ tok(s).wrapping_mul(h.multipliers[s]));
                for k in 0..h.heads_per_ngram {
                    let hh = (n - 2) * h.heads_per_ngram + k;
                    out.push(mixed.rem_euclid(h.head_sizes[hh]) + h.head_offsets[hh]);
                }
            }
        }
        out
    }

    /// Constants and ids from transformers `Qwen4MoeTextNGramEmbedding` (4906c77) on the official
    /// config, generated on the 4090 by `q4_ple_oracle.py` (the embedding replaced by one that
    /// returns its row ids).
    #[test]
    fn matches_transformers_oracle() {
        let o: serde_json::Value = serde_json::from_str(include_str!("testdata/ple_hash_oracle.json")).unwrap();
        let v = |k: &str| -> Vec<i64> { o[k].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect() };
        let h = release();
        assert_eq!(h.multipliers, v("multipliers"));
        assert_eq!(h.head_sizes, v("head_sizes"));
        assert_eq!(h.head_offsets, v("head_offsets"));
        assert_eq!(o["eos"].as_i64(), Some(EOS));
        assert!(h.problems(248_320, o["padded_rows"].as_u64().unwrap(), 512).is_empty());
        let cases = o["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 5);
        for (i, c) in cases.iter().enumerate() {
            let toks: Vec<i64> = c["tokens"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
            let want: Vec<i64> = c["ids"].as_array().unwrap().iter().flat_map(|r| r.as_array().unwrap().iter().map(|x| x.as_i64().unwrap())).collect();
            let mut hist = vec![EOS; 2];
            assert_eq!(h.ids(&mut hist, &toks), want, "case {i}");
            assert_eq!(naive(&h, &toks), want, "case {i} (naive)");
        }
    }

    #[test]
    fn chunked_equals_whole_and_eos_resets() {
        let h = release();
        let seq: Vec<i64> = vec![11, 220, 3, EOS, 5, 5, 248_319, EOS, EOS, 0, 7, 9];
        let want = naive(&h, &seq);
        for split in [1usize, 2, 3, 5, seq.len()] {
            let mut hist = vec![EOS; 2];
            let mut got = Vec::new();
            for c in seq.chunks(split) {
                got.extend(h.ids(&mut hist, c));
            }
            assert_eq!(got, want, "chunks of {split}");
        }
        // After EOS the next token hashes as at a request start.
        let mut a = vec![EOS; 2];
        let mut b = vec![EOS; 2];
        let x = h.ids(&mut a, &[42, 43]);
        let y = h.ids(&mut b, &[1, 2, EOS, 42, 43]);
        assert_eq!(x[..], y[3 * 16..]);
        assert!(want.iter().all(|&r| (0..h.rows()).contains(&r)));
        assert_eq!(shard_of(1_250_028 * 5 + 7, 1_250_028), (5, 7));
    }

    #[test]
    fn ids_into_reuses_buffer_without_reallocation() {
        let h = release();
        let mut hist_a = vec![EOS; 2];
        let mut hist_b = vec![EOS; 2];
        let mut buf = Vec::with_capacity(16 * h.heads());
        let cap0 = buf.capacity();
        let ptr0 = buf.as_ptr();
        for chunk in [&[11i64][..], &[220, 3][..], &[EOS, 5, 5, 248_319][..], &[EOS, 0, 7, 9][..]] {
            let want = h.ids(&mut hist_a, chunk);
            h.ids_into(&mut hist_b, chunk, &mut buf);
            assert_eq!(buf, want);
            assert_eq!(hist_b, hist_a);
            assert_eq!(buf.capacity(), cap0);
            assert_eq!(buf.as_ptr(), ptr0);
        }
    }
}
