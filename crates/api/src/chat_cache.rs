// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Shared bounded LRU caches for tokenized chat data segments and tool blocks, ordered JSON
//! hashing/equality helpers, and the thread-local cache bypass guard used by `/tokenize`.

use serde_json::Value;
use std::collections::hash_map::RandomState;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::Mutex;

pub(crate) const SEG_CACHE_MIN: usize = 64;
pub(crate) const SEG_CACHE_BUDGET: usize = 64 * 1024 * 1024;
pub(crate) const SEG_CACHE_SHARDS: usize = 16;
pub(crate) const TOOLS_CACHE_BUDGET: usize = 4 * 1024 * 1024;
pub(crate) const TOOLS_CACHE_MAX: usize = 64;

/// Reads the tokenizer cache toggle (`ASTRAL_Q4_TOK_CACHE=0` disables) and byte budget
/// (`ASTRAL_Q4_TOK_CACHE_BYTES`, defaulting to [`SEG_CACHE_BUDGET`]).
pub(crate) fn cache_budget_from_env() -> Option<usize> {
    if astral_core::settings::var_os("ASTRAL_Q4_TOK_CACHE").is_some_and(|v| v == "0") {
        return None;
    }
    Some(astral_core::settings::var("ASTRAL_Q4_TOK_CACHE_BYTES").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(SEG_CACHE_BUDGET))
}

// A parallel segment is at least 4096 bytes, with the first cut after its midpoint.
const PREFIX_STRIDE: usize = 2048;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct SegKey {
    salt: u64,
    hash: u64,
    len: usize,
}

pub(crate) type PrefixHit = (usize, Vec<u32>, Vec<(usize, usize)>);
pub(crate) type BorderEntry = (u64, Option<String>);

enum Bucket {
    One(usize),
    Many(Vec<usize>),
}

impl Bucket {
    fn push(&mut self, slot: usize) {
        match self {
            Bucket::One(first) => {
                let first = *first;
                *self = Bucket::Many(vec![first, slot]);
            }
            Bucket::Many(v) => v.push(slot),
        }
    }

    /// Removes `slot`; returns `true` if the bucket is now empty.
    fn remove(&mut self, slot: usize) -> bool {
        match self {
            Bucket::One(x) => *x == slot,
            Bucket::Many(v) => {
                if let Some(pos) = v.iter().position(|&x| x == slot) {
                    v.swap_remove(pos);
                }
                if v.len() == 1 {
                    *self = Bucket::One(v[0]);
                    false
                } else {
                    v.is_empty()
                }
            }
        }
    }
}

struct LruNode {
    key: SegKey,
    text: String,
    ids: Vec<u32>,
    cuts: Vec<(usize, usize)>,
    prefix_keys: Vec<SegKey>,
    /// Optional deduplicated parameter-border entries for Qwen4 non-assistant segments.
    /// `None` means borders have not been computed for this segment yet; `Some(vec)` means
    /// computed (empty `Vec` holds zero heap allocation).
    borders: Option<Vec<BorderEntry>>,
    bytes: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

struct LruShard {
    nodes: Vec<Option<LruNode>>,
    free: Vec<usize>,
    index: HashMap<SegKey, Bucket>,
    /// Fixed-stride prefix buckets `(hash(text[..len]), len)` -> candidate slots for `find_prefix`.
    prefix_index: HashMap<SegKey, Bucket>,
    #[cfg(test)]
    prefix_scans: std::cell::Cell<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    bytes: usize,
    budget: usize,
    len: usize,
}

impl LruShard {
    fn new(budget: usize) -> Self {
        Self {
            nodes: Vec::new(),
            free: Vec::new(),
            index: HashMap::new(),
            prefix_index: HashMap::new(),
            #[cfg(test)]
            prefix_scans: std::cell::Cell::new(0),
            head: None,
            tail: None,
            bytes: 0,
            budget,
            len: 0,
        }
    }

    fn border_bytes(borders: Option<&[BorderEntry]>) -> usize {
        let Some(entries) = borders else {
            return 0;
        };
        std::mem::size_of_val(entries) + entries.iter().map(|(_, opened)| opened.as_ref().map_or(0, String::len)).sum::<usize>()
    }

    fn entry_bytes(text: &str, ids: &[u32], cuts: &[(usize, usize)], prefix_keys: &[SegKey], borders: Option<&[BorderEntry]>) -> usize {
        text.len() + std::mem::size_of_val(ids) + std::mem::size_of_val(cuts) + std::mem::size_of_val(prefix_keys) + Self::border_bytes(borders) + std::mem::size_of::<LruNode>()
    }

    fn index_prefix_keys(&mut self, slot: usize, prefix_keys: &[SegKey]) {
        for &pk in prefix_keys {
            match self.prefix_index.get_mut(&pk) {
                Some(b) => b.push(slot),
                None => {
                    self.prefix_index.insert(pk, Bucket::One(slot));
                }
            }
        }
    }

    fn remove_prefix_keys(&mut self, slot: usize, prefix_keys: &[SegKey]) {
        for &pk in prefix_keys {
            if let Some(bucket) = self.prefix_index.get_mut(&pk)
                && bucket.remove(slot)
            {
                self.prefix_index.remove(&pk);
            }
        }
    }

    fn find_slot(&self, key: SegKey, text: &str) -> Option<usize> {
        match self.index.get(&key)? {
            Bucket::One(slot) => self.nodes[*slot].as_ref().is_some_and(|n| n.text == text).then_some(*slot),
            Bucket::Many(slots) => slots.iter().copied().find(|&slot| self.nodes[slot].as_ref().is_some_and(|n| n.text == text)),
        }
    }

    fn unlink(&mut self, slot: usize) {
        let (prev, next) = {
            let n = self.nodes[slot].as_mut().expect("live slot");
            (n.prev.take(), n.next.take())
        };
        match prev {
            Some(p) => self.nodes[p].as_mut().expect("prev live").next = next,
            None => self.head = next,
        }
        match next {
            Some(nx) => self.nodes[nx].as_mut().expect("next live").prev = prev,
            None => self.tail = prev,
        }
    }

    fn push_front(&mut self, slot: usize) {
        let old_head = self.head;
        {
            let n = self.nodes[slot].as_mut().expect("live slot");
            n.prev = None;
            n.next = old_head;
        }
        match old_head {
            Some(h) => self.nodes[h].as_mut().expect("head live").prev = Some(slot),
            None => self.tail = Some(slot),
        }
        self.head = Some(slot);
    }

    fn move_to_front(&mut self, slot: usize) {
        if self.head == Some(slot) {
            return;
        }
        self.unlink(slot);
        self.push_front(slot);
    }

    fn evict_lru(&mut self) -> bool {
        let Some(slot) = self.tail else { return false };
        self.unlink(slot);
        let node = self.nodes[slot].take().expect("tail live");
        self.bytes = self.bytes.saturating_sub(node.bytes);
        self.len -= 1;
        if let Some(bucket) = self.index.get_mut(&node.key)
            && bucket.remove(slot)
        {
            self.index.remove(&node.key);
        }
        self.remove_prefix_keys(slot, &node.prefix_keys);
        self.free.push(slot);
        true
    }

    fn get(&mut self, key: SegKey, text: &str, out: &mut Vec<u32>) -> bool {
        let Some(slot) = self.find_slot(key, text) else {
            return false;
        };
        out.extend_from_slice(&self.nodes[slot].as_ref().expect("live slot").ids);
        self.move_to_front(slot);
        true
    }

    /// Like [`LruShard::get`], returning `(hit, cached_borders_reused)`. When a cached segment has
    /// `borders: None` (e.g. first cached from an assistant turn), `scan` is invoked lazily to
    /// compute and backfill border metadata within the shard budget.
    fn get_with_borders<F, G>(&mut self, key: SegKey, text: &str, out: &mut Vec<u32>, scan: F, on_borders: G) -> (bool, bool)
    where
        F: FnOnce(&str) -> Vec<BorderEntry>,
        G: FnOnce(&[BorderEntry]),
    {
        let Some(slot) = self.find_slot(key, text) else {
            return (false, false);
        };
        let mut need_evict = false;
        let reused_cached;
        {
            let n = self.nodes[slot].as_mut().expect("live slot");
            out.extend_from_slice(&n.ids);
            if let Some(entries) = n.borders.as_deref() {
                on_borders(entries);
                reused_cached = true;
            } else {
                let entries = scan(text);
                on_borders(&entries);
                let extra = Self::border_bytes(Some(&entries));
                if n.bytes + extra <= self.budget {
                    n.borders = Some(entries);
                    n.bytes += extra;
                    self.bytes += extra;
                    need_evict = self.bytes > self.budget;
                }
                reused_cached = false;
            }
        }
        self.move_to_front(slot);
        if need_evict {
            while self.bytes > self.budget && self.len > 1 {
                self.evict_lru();
            }
        }
        (true, reused_cached)
    }

    fn insert(&mut self, key: SegKey, text: String, ids: Vec<u32>, cuts: Vec<(usize, usize)>, prefix_keys: Vec<SegKey>, borders: Option<Vec<BorderEntry>>) {
        let entry_bytes = Self::entry_bytes(&text, &ids, &cuts, &prefix_keys, borders.as_deref());
        if self.budget == 0 || entry_bytes > self.budget {
            return;
        }
        if let Some(slot) = self.find_slot(key, &text) {
            let mut backfill = None;
            {
                let n = self.nodes[slot].as_mut().expect("live slot");
                if n.cuts.is_empty() && !cuts.is_empty() {
                    let extra = std::mem::size_of_val(cuts.as_slice()) + std::mem::size_of_val(prefix_keys.as_slice());
                    if n.bytes + extra <= self.budget {
                        n.cuts = cuts;
                        n.bytes += extra;
                        self.bytes += extra;
                        backfill = Some(prefix_keys);
                    }
                }
                if n.borders.is_none()
                    && let Some(b) = borders
                {
                    let extra = Self::border_bytes(Some(&b));
                    if n.bytes + extra <= self.budget {
                        n.borders = Some(b);
                        n.bytes += extra;
                        self.bytes += extra;
                    }
                }
            }
            if let Some(pks) = backfill {
                self.index_prefix_keys(slot, &pks);
                self.nodes[slot].as_mut().expect("live slot").prefix_keys = pks;
            }
            self.move_to_front(slot);
            while self.bytes > self.budget && self.len > 1 {
                self.evict_lru();
            }
            return;
        }
        while self.bytes + entry_bytes > self.budget {
            if !self.evict_lru() {
                break;
            }
        }
        let slot = if let Some(s) = self.free.pop() {
            s
        } else {
            let s = self.nodes.len();
            self.nodes.push(None);
            s
        };
        self.index_prefix_keys(slot, &prefix_keys);
        self.nodes[slot] = Some(LruNode { key, text, ids, cuts, prefix_keys, borders, bytes: entry_bytes, prev: None, next: None });
        match self.index.get_mut(&key) {
            Some(b) => b.push(slot),
            None => {
                self.index.insert(key, Bucket::One(slot));
            }
        }
        self.push_front(slot);
        self.bytes += entry_bytes;
        self.len += 1;
    }

    fn find_prefix(&self, text: &str, prefix_keys: &[SegKey], best: &mut Option<PrefixHit>) {
        let text_bytes = text.as_bytes();
        let mut best_b = best.as_ref().map(|x| x.0);
        let mut shard_best: Option<(usize, usize, usize)> = None;
        let mut scanned = std::collections::HashSet::new();
        for &key in prefix_keys.iter().rev() {
            let len = key.len;
            if best_b.is_some_and(|b| len + PREFIX_STRIDE <= b + 4) {
                break;
            }
            let Some(bucket) = self.prefix_index.get(&key) else {
                continue;
            };
            let slots: &[usize] = match bucket {
                Bucket::One(slot) => std::slice::from_ref(slot),
                Bucket::Many(slots) => slots.as_slice(),
            };
            for &slot in slots.iter().rev() {
                let Some(node) = self.nodes[slot].as_ref() else {
                    continue;
                };
                if node.cuts.last().is_none_or(|&(last_b, _)| best_b.is_some_and(|cur| last_b <= cur)) {
                    continue;
                }
                let node_bytes = node.text.as_bytes();
                if scanned.contains(&slot) || node_bytes.len() < len || node_bytes[..len] != text_bytes[..len] {
                    continue;
                }
                // One exact match lets us check every cut. A hash collision must still
                // allow this slot to match at a shorter stride.
                scanned.insert(slot);
                #[cfg(test)]
                self.prefix_scans.set(self.prefix_scans.get() + 1);
                let tail_lcp = node_bytes[len..].iter().zip(&text_bytes[len..]).position(|(a, b)| a != b).unwrap_or((node_bytes.len() - len).min(text_bytes.len() - len));
                let lcp = len + tail_lcp;
                if let Some(&(b, k)) = node.cuts.iter().rev().find(|&&(b, _)| b + 4 <= lcp)
                    && best_b.is_none_or(|cur| b > cur)
                {
                    best_b = Some(b);
                    shard_best = Some((b, slot, k));
                }
            }
        }
        if let Some((b, slot, k)) = shard_best {
            let node = self.nodes[slot].as_ref().expect("live slot");
            *best = Some((b, node.ids[..k].to_vec(), node.cuts.iter().copied().filter(|&(x, _)| x <= b).collect()));
        }
    }
}

pub(crate) struct SegCache {
    hasher: RandomState,
    shards: Vec<Mutex<LruShard>>,
    #[cfg(test)]
    hits: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    prefix_hits: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    border_hits: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    border_backfills: std::sync::atomic::AtomicUsize,
}

impl SegCache {
    pub(crate) fn new(total_budget: usize) -> Self {
        let num_shards = if total_budget < SEG_CACHE_SHARDS * 64 * 1024 { 1 } else { SEG_CACHE_SHARDS };
        let shard_budget = total_budget / num_shards;
        let shards = (0..num_shards).map(|_| Mutex::new(LruShard::new(shard_budget))).collect();
        Self {
            hasher: RandomState::new(),
            shards,
            #[cfg(test)]
            hits: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            prefix_hits: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            border_hits: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            border_backfills: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn key(&self, salt: u64, text: &str) -> (usize, SegKey) {
        let hash = self.hasher.hash_one((salt, text));
        let shard = (hash as usize) & (self.shards.len() - 1);
        (shard, SegKey { salt, hash, len: text.len() })
    }

    pub(crate) fn get(&self, salt: u64, text: &str, out: &mut Vec<u32>) -> (usize, SegKey, bool) {
        let (shard_idx, key) = self.key(salt, text);
        let hit = self.shards[shard_idx].lock().is_ok_and(|mut s| s.get(key, text, out));
        #[cfg(test)]
        if hit {
            self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        (shard_idx, key, hit)
    }

    pub(crate) fn get_with_borders<F, G>(&self, salt: u64, text: &str, out: &mut Vec<u32>, scan: F, on_borders: G) -> (usize, SegKey, bool)
    where
        F: FnOnce(&str) -> Vec<BorderEntry>,
        G: FnOnce(&[BorderEntry]),
    {
        let (shard_idx, key) = self.key(salt, text);
        let (hit, reused_cached) = self.shards[shard_idx].lock().map_or((false, false), |mut s| s.get_with_borders(key, text, out, scan, on_borders));
        #[cfg(test)]
        if hit {
            self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if reused_cached {
                self.border_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.border_backfills.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        #[cfg(not(test))]
        let _ = reused_cached;
        (shard_idx, key, hit)
    }

    fn stride_prefix_keys(&self, salt: u64, text: &str, max_len: usize) -> Vec<SegKey> {
        let limit = max_len.min(text.len());
        if limit < PREFIX_STRIDE {
            return Vec::new();
        }
        let bytes = text.as_bytes();
        let mut keys = Vec::with_capacity(limit / PREFIX_STRIDE);
        let mut h = self.hasher.build_hasher();
        let mut pos = 0;
        while pos + PREFIX_STRIDE <= limit {
            h.write(&bytes[pos..pos + PREFIX_STRIDE]);
            pos += PREFIX_STRIDE;
            keys.push(SegKey { salt, hash: h.finish(), len: pos });
        }
        keys
    }

    pub(crate) fn insert(&self, shard_idx: usize, key: SegKey, text: String, ids: Vec<u32>, cuts: Vec<(usize, usize)>) {
        self.insert_with_borders(shard_idx, key, text, ids, cuts, None);
    }

    pub(crate) fn insert_with_borders(&self, shard_idx: usize, key: SegKey, text: String, ids: Vec<u32>, cuts: Vec<(usize, usize)>, borders: Option<Vec<BorderEntry>>) {
        let prefix_keys = match cuts.last() {
            Some(&(last_cut, _)) => self.stride_prefix_keys(key.salt, &text, last_cut.saturating_add(4)),
            None => Vec::new(),
        };
        if let Ok(mut s) = self.shards[shard_idx].lock() {
            s.insert(key, text, ids, cuts, prefix_keys, borders);
        }
    }

    pub(crate) fn find_prefix(&self, salt: u64, text: &str) -> Option<PrefixHit> {
        if text.len() < PREFIX_STRIDE + 4 {
            return None;
        }
        let prefix_keys = self.stride_prefix_keys(salt, text, text.len());
        let mut best = None;
        for shard in &self.shards {
            if let Ok(s) = shard.lock() {
                s.find_prefix(text, &prefix_keys, &mut best);
            }
        }
        #[cfg(test)]
        if best.is_some() {
            self.prefix_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        best
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.shards.iter().map(|s| s.lock().unwrap().len).sum()
    }

    #[cfg(test)]
    pub(crate) fn hits(&self) -> usize {
        self.hits.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn prefix_hits(&self) -> usize {
        self.prefix_hits.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn border_hits(&self) -> usize {
        self.border_hits.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn border_backfills(&self) -> usize {
        self.border_backfills.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Borrowed view of a tool schema entry that can be hashed and matched in key order without
/// cloning on cache hits.
pub(crate) trait ToolSpec {
    fn hash_spec<H: Hasher>(&self, h: &mut H);
    fn eq_ordered(&self, cached: &Value) -> bool;
    fn to_owned_value(&self) -> Value;
}

impl ToolSpec for Value {
    fn hash_spec<H: Hasher>(&self, h: &mut H) {
        hash_value(self, h);
    }

    fn eq_ordered(&self, cached: &Value) -> bool {
        value_eq_ordered(self, cached)
    }

    fn to_owned_value(&self) -> Value {
        self.clone()
    }
}

pub(crate) struct ToolsCacheEntry {
    salt: u64,
    hash: u64,
    tools: Vec<Value>,
    ids: Vec<u32>,
    bytes: usize,
}

pub(crate) struct ToolsCache {
    hasher: RandomState,
    pub(crate) entries: VecDeque<ToolsCacheEntry>,
    bytes: usize,
    budget: usize,
    #[cfg(test)]
    pub(crate) hits: usize,
}

impl ToolsCache {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            hasher: RandomState::new(),
            entries: VecDeque::new(),
            bytes: 0,
            budget,
            #[cfg(test)]
            hits: 0,
        }
    }

    pub(crate) fn hash_tools<T: ToolSpec>(&self, salt: u64, tools: &[T]) -> u64 {
        let mut h = self.hasher.build_hasher();
        salt.hash(&mut h);
        tools.len().hash(&mut h);
        for t in tools {
            t.hash_spec(&mut h);
        }
        h.finish()
    }

    pub(crate) fn get<T: ToolSpec>(&mut self, salt: u64, hash: u64, tools: &[T], out: &mut Vec<u32>) -> bool {
        let Some(pos) = self.entries.iter().position(|e| e.salt == salt && e.hash == hash && tool_specs_eq_ordered(tools, &e.tools)) else {
            return false;
        };
        out.extend_from_slice(&self.entries[pos].ids);
        #[cfg(test)]
        {
            self.hits += 1;
        }
        if pos > 0
            && let Some(entry) = self.entries.remove(pos)
        {
            self.entries.push_front(entry);
        }
        true
    }

    pub(crate) fn insert<T: ToolSpec>(&mut self, salt: u64, hash: u64, tools: &[T], ids: Vec<u32>) {
        if self.budget == 0 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.salt == salt && e.hash == hash && tool_specs_eq_ordered(tools, &e.tools)) {
            if pos > 0
                && let Some(entry) = self.entries.remove(pos)
            {
                self.entries.push_front(entry);
            }
            return;
        }
        let owned_tools: Vec<Value> = tools.iter().map(ToolSpec::to_owned_value).collect();
        let bytes = owned_tools.iter().map(estimate_value_bytes).sum::<usize>() + ids.len() * std::mem::size_of::<u32>() + std::mem::size_of::<ToolsCacheEntry>();
        if bytes > self.budget {
            return;
        }
        while self.bytes + bytes > self.budget || self.entries.len() >= TOOLS_CACHE_MAX {
            let Some(old) = self.entries.pop_back() else { break };
            self.bytes = self.bytes.saturating_sub(old.bytes);
        }
        self.bytes += bytes;
        self.entries.push_front(ToolsCacheEntry { salt, hash, tools: owned_tools, ids, bytes });
    }
}

fn tool_specs_eq_ordered<T: ToolSpec>(specs: &[T], cached: &[Value]) -> bool {
    specs.len() == cached.len() && specs.iter().zip(cached.iter()).all(|(s, c)| s.eq_ordered(c))
}

pub(crate) fn estimate_value_bytes(v: &Value) -> usize {
    match v {
        Value::Null | Value::Bool(_) | Value::Number(_) => std::mem::size_of::<Value>(),
        Value::String(s) => std::mem::size_of::<Value>() + s.len(),
        Value::Array(a) => std::mem::size_of::<Value>() + a.iter().map(estimate_value_bytes).sum::<usize>(),
        Value::Object(o) => std::mem::size_of::<Value>() + o.iter().map(|(k, x)| k.len() + estimate_value_bytes(x)).sum::<usize>(),
    }
}

pub(crate) fn hash_value<H: Hasher>(v: &Value, h: &mut H) {
    match v {
        Value::Null => 0u8.hash(h),
        Value::Bool(b) => {
            1u8.hash(h);
            b.hash(h);
        }
        Value::Number(n) => {
            2u8.hash(h);
            if let Some(u) = n.as_u64() {
                0u8.hash(h);
                u.hash(h);
            } else if let Some(i) = n.as_i64() {
                1u8.hash(h);
                i.hash(h);
            } else if let Some(f) = n.as_f64() {
                2u8.hash(h);
                f.to_bits().hash(h);
            }
        }
        Value::String(s) => {
            3u8.hash(h);
            s.hash(h);
        }
        Value::Array(a) => {
            4u8.hash(h);
            a.len().hash(h);
            for x in a {
                hash_value(x, h);
            }
        }
        Value::Object(o) => {
            5u8.hash(h);
            o.len().hash(h);
            for (k, x) in o {
                k.hash(h);
                hash_value(x, h);
            }
        }
    }
}

pub(crate) fn value_eq_ordered(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => match (x.as_u64(), y.as_u64()) {
            (Some(u1), Some(u2)) => u1 == u2,
            (None, None) => match (x.as_i64(), y.as_i64()) {
                (Some(i1), Some(i2)) => i1 == i2,
                (None, None) => x.as_f64().map(f64::to_bits) == y.as_f64().map(f64::to_bits),
                _ => false,
            },
            _ => false,
        },
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y.iter()).all(|(va, vb)| value_eq_ordered(va, vb)),
        (Value::Object(x), Value::Object(y)) => x.len() == y.len() && x.iter().zip(y.iter()).all(|((ka, va), (kb, vb))| ka == kb && value_eq_ordered(va, vb)),
        _ => false,
    }
}

thread_local! {
    /// Q4-21: set on this thread while a request only counts tokens ([`without_cache`]).
    static NO_CACHE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Q4-21: runs `f` without the caches of tokenised segments on this thread: a request that only counts tokens (/tokenize) does not push
/// the segments of conversations out, and how long it takes does not tell which texts other clients sent.
pub fn without_cache<R>(f: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            NO_CACHE.set(false);
        }
    }
    NO_CACHE.set(true);
    let _reset = Reset;
    f()
}

/// Whether this thread's request only counts tokens ([`without_cache`]).
pub(crate) fn counting() -> bool {
    NO_CACHE.get()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn find_prefix_matches_a_walk_over_all_nodes() {
        // Verify stride-indexed find_prefix matches a full walk over all live nodes and maintains prefix_index invariants.
        let walk = |s: &LruShard, text: &str| {
            let lcp = |a: &str| a.bytes().zip(text.bytes()).take_while(|(a, b)| a == b).count();
            s.nodes.iter().flatten().flat_map(|n| n.cuts.iter().filter(|c| c.0 + 4 <= lcp(&n.text)).map(|&(b, k)| (b, n.ids[..k].to_vec()))).max_by_key(|x| x.0)
        };
        let mut x = 7u64;
        let mut rand = |n: usize| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as usize % n
        };
        let cache = SegCache::new(160 * 1024);
        assert_eq!(cache.shards.len(), 1);
        let (mut found, mut evicted) = (0, 0);
        for _ in 0..300 {
            // Texts with shared 2 KiB+ prefixes and occasional branch bytes; one id per byte so equal prefixes have equal ids.
            let blocks = 1 + rand(4);
            let tail = 4 + rand(300);
            let mut text = String::with_capacity(blocks * PREFIX_STRIDE + tail);
            for blk in 0..blocks {
                let tag = if blk == 0 {
                    b'a'
                } else if rand(3) == 0 {
                    b'b'
                } else {
                    b'a'
                };
                for _ in 0..PREFIX_STRIDE - 1 {
                    text.push('a');
                }
                text.push(tag as char);
            }
            for i in 0..tail {
                text.push(if i % 7 == 0 { ['x', 'y'][rand(2)] } else { 'z' });
            }
            let got = cache.find_prefix(0, &text);
            {
                let shard = cache.shards[0].lock().unwrap();
                assert_eq!(got.as_ref().map(|b| (b.0, b.1.clone())), walk(&shard, &text));
            }
            found += usize::from(got.is_some());
            let cuts: Vec<(usize, usize)> =
                if rand(3) == 0 { Vec::new() } else { (1..=blocks).map(|b| b * PREFIX_STRIDE + rand(100)).filter(|&pos| pos + 4 <= text.len()).map(|pos| (pos, pos)).collect() };
            let before = cache.len();
            let (shard_idx, key) = cache.key(0, &text);
            let ids: Vec<u32> = text.bytes().map(u32::from).collect();
            cache.insert(shard_idx, key, text, ids, cuts);
            evicted += usize::from(cache.len() <= before);

            let shard = cache.shards[0].lock().unwrap();
            let mut expected: HashMap<SegKey, HashSet<usize>> = HashMap::new();
            for (slot, node) in shard.nodes.iter().enumerate() {
                if let Some(n) = node {
                    for &pk in &n.prefix_keys {
                        expected.entry(pk).or_default().insert(slot);
                    }
                }
            }
            assert_eq!(shard.prefix_index.len(), expected.len());
            for (pk, slots) in &expected {
                let actual: HashSet<usize> = match shard.prefix_index.get(pk).expect("expected prefix key") {
                    Bucket::One(s) => HashSet::from([*s]),
                    Bucket::Many(v) => v.iter().copied().collect(),
                };
                assert_eq!(actual, *slots);
            }
        }
        assert!(found > 50 && evicted > 50, "{found} {evicted}");
    }

    #[test]
    fn find_prefix_skips_short_misses_under_stride_plus_four() {
        let cache = SegCache::new(SEG_CACHE_BUDGET);
        let base = "a".repeat(PREFIX_STRIDE + 64);
        let (shard_idx, key) = cache.key(0, &base);
        let ids: Vec<u32> = (0..base.len() as u32).collect();
        cache.insert(shard_idx, key, base.clone(), ids, vec![(PREFIX_STRIDE, PREFIX_STRIDE)]);

        for short_len in [0, 64, 1024, PREFIX_STRIDE, PREFIX_STRIDE + 3] {
            assert!(cache.find_prefix(0, &base[..short_len]).is_none(), "short_len={short_len} must return None");
        }
        let hit = cache.find_prefix(0, &base[..PREFIX_STRIDE + 4]).expect("exact boundary PREFIX_STRIDE + 4 must match");
        assert_eq!(hit.0, PREFIX_STRIDE);
        assert_eq!(hit.1.len(), PREFIX_STRIDE);
    }

    #[test]
    fn find_prefix_backfill_on_duplicate_insert_and_eviction_cleanup() {
        // Single-shard budget large enough for 2 entries of ~4.5 KiB text + ids, forcing eviction on the 3rd.
        let text_a = format!("{}{}", "a".repeat(PREFIX_STRIDE * 2), "tail-a\n");
        let ids_a: Vec<u32> = (0..text_a.len() as u32).collect();
        let cuts_a = vec![(PREFIX_STRIDE, PREFIX_STRIDE), (PREFIX_STRIDE * 2 - 16, PREFIX_STRIDE * 2 - 16)];

        let cache = SegCache::new(60 * 1024);
        assert_eq!(cache.shards.len(), 1);
        let (shard_idx, key_a) = cache.key(0, &text_a);

        // First insert without cuts: prefix_index must remain empty and find_prefix returns None.
        cache.insert(shard_idx, key_a, text_a.clone(), ids_a.clone(), Vec::new());
        let bytes_without_cuts = {
            let shard = cache.shards[0].lock().unwrap();
            assert!(shard.prefix_index.is_empty());
            shard.bytes
        };
        let query_a = format!("{}other-ask", &text_a[..PREFIX_STRIDE * 2]);
        assert!(cache.find_prefix(0, &query_a).is_none());

        // Duplicate insert backfills cuts and registers prefix_keys in prefix_index.
        cache.insert(shard_idx, key_a, text_a.clone(), ids_a.clone(), cuts_a.clone());
        {
            let shard = cache.shards[0].lock().unwrap();
            assert!(!shard.prefix_index.is_empty());
            assert!(shard.bytes > bytes_without_cuts);
        }
        let hit = cache.find_prefix(0, &query_a).expect("backfilled cuts must be indexed");
        assert_eq!(hit.0, PREFIX_STRIDE * 2 - 16);
        assert_eq!(hit.1, ids_a[..PREFIX_STRIDE * 2 - 16]);

        // Evict text_a by inserting non-cut entries until text_a is pushed out; prefix_index must be empty again.
        for i in 0..8 {
            let filler = format!("filler-{i}-{}", "z".repeat(PREFIX_STRIDE * 2));
            let (s, k) = cache.key(0, &filler);
            let f_ids = vec![1u32; filler.len()];
            cache.insert(s, k, filler, f_ids, Vec::new());
        }
        let shard = cache.shards[0].lock().unwrap();
        assert!(shard.prefix_index.is_empty(), "eviction must remove all prefix_index buckets");
    }

    #[test]
    fn find_prefix_scans_a_long_line_once_when_it_diverges_before_the_first_cut() {
        let cache = SegCache::new(256 * 1024);
        let line = "a".repeat(32 * PREFIX_STRIDE);
        let text = format!("{line}x\nnext");
        let cut = line.len() + 2;
        let (shard, key) = cache.key(0, &text);
        cache.insert(shard, key, text, vec![1, 2], vec![(cut, 1)]);
        assert!(cache.find_prefix(0, &format!("{line}y\nnext")).is_none());
        assert_eq!(cache.shards[shard].lock().unwrap().prefix_scans.get(), 1);
    }

    #[test]
    fn find_prefix_retries_a_shorter_stride_after_a_longer_hash_collision() {
        let mut shard = LruShard::new(64 * 1024);
        let common = format!("{}\nnext", "a".repeat(PREFIX_STRIDE - 1));
        let text = format!("{common}{}", "b".repeat(PREFIX_STRIDE));
        let query = format!("{common}{}", "c".repeat(PREFIX_STRIDE));
        let short = SegKey { salt: 0, hash: 1, len: PREFIX_STRIDE };
        let collision = SegKey { salt: 0, hash: 2, len: 2 * PREFIX_STRIDE };
        let cuts = vec![(PREFIX_STRIDE, 1), (2 * PREFIX_STRIDE, 2)];
        shard.insert(SegKey { salt: 0, hash: 3, len: text.len() }, text, vec![42, 43, 44], cuts, vec![short, collision], None);
        let mut best = None;
        shard.find_prefix(&query, &[short, collision], &mut best);
        assert_eq!(best, Some((PREFIX_STRIDE, vec![42], vec![(PREFIX_STRIDE, 1)])));
        assert_eq!(shard.prefix_scans.get(), 1);
    }

    #[test]
    fn find_prefix_rejects_hash_collision_via_exact_prefix_check() {
        let mut shard = LruShard::new(64 * 1024);
        let text_a = "a".repeat(PREFIX_STRIDE + 32);
        let text_b = "b".repeat(PREFIX_STRIDE + 32);
        let forged_pk: SegKey = SegKey { salt: 0, hash: 0xDEAD_BEEF_CAFE_BABE, len: PREFIX_STRIDE };
        shard.insert(SegKey { salt: 0, hash: 1, len: text_a.len() }, text_a, vec![42; PREFIX_STRIDE + 32], vec![(PREFIX_STRIDE, PREFIX_STRIDE)], vec![forged_pk], None);

        let mut best = None;
        shard.find_prefix(&text_b, &[forged_pk], &mut best);
        assert!(best.is_none(), "hash collision with different prefix bytes must not match");
    }

    #[test]
    fn find_prefix_skips_other_salt_without_early_break() {
        let cache = SegCache::new(512 * 1024);
        let query = format!("{}{}", "a".repeat(PREFIX_STRIDE), "b".repeat(96));
        // The oldest candidate has the longest same-salt cut. A different salt
        // has an even longer one, and twelve recent candidates share the bucket.
        for (salt, offset) in [(2, 80), (1, 64)].into_iter().chain((0..12).map(|i| (1, i))) {
            let cut = PREFIX_STRIDE + offset;
            let text = format!("{}-suffix", &query[..cut + 4]);
            let (shard, key) = cache.key(salt, &text);
            cache.insert(shard, key, text.clone(), text.bytes().map(u32::from).collect(), vec![(cut, cut)]);
        }
        for (salt, expected) in [(1, PREFIX_STRIDE + 64), (2, PREFIX_STRIDE + 80)] {
            let (cut, ids, _) = cache.find_prefix(salt, &query).unwrap();
            assert_eq!(cut, expected);
            assert_eq!(ids, query.bytes().take(expected).map(u32::from).collect::<Vec<_>>());
        }
        assert!(cache.find_prefix(3, &query).is_none());
    }

    #[test]
    fn border_metadata_accounted_in_entry_bytes_and_evicts_within_budget() {
        let text_a = "a".repeat(128);
        let text_b = "b".repeat(128);
        let ids = vec![1u32; 32];
        let borders_a: Vec<BorderEntry> = (0..16).map(|i| (i as u64, Some(format!("param_key_number_{i:04}")))).collect();
        let borders_b: Vec<BorderEntry> = (0..16).map(|i| (100 + i as u64, Some(format!("other_key_number_{i:04}")))).collect();

        let base_bytes = LruShard::entry_bytes(&text_a, &ids, &[], &[], None);
        let border_extra = LruShard::border_bytes(Some(&borders_a));
        assert!(border_extra > 0);
        let with_borders_bytes = LruShard::entry_bytes(&text_a, &ids, &[], &[], Some(&borders_a));
        assert_eq!(with_borders_bytes, base_bytes + border_extra);

        // Budget fits two entries without borders, or one entry with borders + one without,
        // but NOT two entries that both carry borders.
        let budget = base_bytes + with_borders_bytes + 64;
        assert!(2 * with_borders_bytes > budget);
        let cache = SegCache::new(budget);
        assert_eq!(cache.shards.len(), 1);

        // Insert A with borders and B without borders: both fit within budget.
        let (sa, ka) = cache.key(1, &text_a);
        cache.insert_with_borders(sa, ka, text_a.clone(), ids.clone(), Vec::new(), Some(borders_a.clone()));
        let (sb, kb) = cache.key(1, &text_b);
        cache.insert_with_borders(sb, kb, text_b.clone(), ids.clone(), Vec::new(), None);
        {
            let shard = cache.shards[0].lock().unwrap();
            assert_eq!(shard.len, 2);
            assert_eq!(shard.bytes, with_borders_bytes + base_bytes);
            assert!(shard.bytes <= shard.budget);
        }

        // Lazily backfilling borders onto B pushes total bytes over budget and must evict LRU (A).
        let mut out = Vec::new();
        let mut collected = Vec::new();
        let (_, _, hit) = cache.get_with_borders(1, &text_b, &mut out, |_| borders_b.clone(), |e| collected.extend_from_slice(e));
        assert!(hit);
        assert_eq!(collected, borders_b);
        assert_eq!(cache.border_backfills(), 1);
        assert_eq!(cache.border_hits(), 0);
        {
            let shard = cache.shards[0].lock().unwrap();
            assert_eq!(shard.len, 1, "backfilling borders past budget must evict LRU entry");
            assert_eq!(shard.bytes, LruShard::entry_bytes(&text_b, &ids, &[], &[], Some(&borders_b)));
            assert!(shard.bytes <= shard.budget);
        }

        // Replaying B now reuses cached borders without invoking scan.
        let mut scanned = false;
        let mut out2 = Vec::new();
        let mut collected2 = Vec::new();
        let (_, _, hit2) = cache.get_with_borders(
            1,
            &text_b,
            &mut out2,
            |_| {
                scanned = true;
                Vec::new()
            },
            |e| collected2.extend_from_slice(e),
        );
        assert!(hit2);
        assert!(!scanned, "second lookup must reuse cached borders without rescanning");
        assert_eq!(collected2, borders_b);
        assert_eq!(cache.border_hits(), 1);

        // An entry whose borders alone push it past the shard budget must not be stored.
        let huge_borders: Vec<BorderEntry> = (0..128).map(|i| (i as u64, Some("x".repeat(64)))).collect();
        let text_c = "c".repeat(128);
        let (sc, kc) = cache.key(1, &text_c);
        cache.insert_with_borders(sc, kc, text_c.clone(), ids, Vec::new(), Some(huge_borders));
        let shard = cache.shards[0].lock().unwrap();
        assert!(shard.bytes <= shard.budget);
        assert_eq!(shard.len, 1, "oversized entry with borders must not evict existing valid entry");
    }
}
