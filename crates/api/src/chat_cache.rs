// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Shared bounded LRU caches for tokenized chat data segments and tool blocks, ordered JSON
//! hashing/equality helpers, and the thread-local cache bypass guard used by `/tokenize`.

use serde_json::Value;
use std::collections::hash_map::RandomState;
use std::collections::{BTreeSet, HashMap, VecDeque};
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

pub(crate) type SegKey = (u64, usize);
pub(crate) type PrefixHit = (usize, Vec<u32>, Vec<(usize, usize)>);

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

pub(crate) struct LruNode {
    key: SegKey,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) text: String,
    pub(crate) ids: Vec<u32>,
    pub(crate) cuts: Vec<(usize, usize)>,
    bytes: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

pub(crate) struct LruShard {
    pub(crate) nodes: Vec<Option<LruNode>>,
    free: Vec<usize>,
    index: HashMap<SegKey, Bucket>,
    /// The nodes with cuts, by their first one: what [`LruShard::find_prefix`] looks through.
    pub(crate) with_cuts: BTreeSet<(usize, usize)>,
    head: Option<usize>,
    tail: Option<usize>,
    bytes: usize,
    budget: usize,
    pub(crate) len: usize,
}

impl LruShard {
    pub(crate) fn new(budget: usize) -> Self {
        Self { nodes: Vec::new(), free: Vec::new(), index: HashMap::new(), with_cuts: BTreeSet::new(), head: None, tail: None, bytes: 0, budget, len: 0 }
    }

    fn entry_bytes(text: &str, ids: &[u32], cuts: &[(usize, usize)]) -> usize {
        text.len() + std::mem::size_of_val(ids) + std::mem::size_of_val(cuts) + std::mem::size_of::<LruNode>()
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
        if let Some(&(first, _)) = node.cuts.first() {
            self.with_cuts.remove(&(first, slot));
        }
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

    pub(crate) fn insert(&mut self, key: SegKey, text: String, ids: Vec<u32>, cuts: Vec<(usize, usize)>) {
        let entry_bytes = Self::entry_bytes(&text, &ids, &cuts);
        if self.budget == 0 || entry_bytes > self.budget {
            return;
        }
        if let Some(slot) = self.find_slot(key, &text) {
            let n = self.nodes[slot].as_mut().expect("live slot");
            if n.cuts.is_empty() && !cuts.is_empty() {
                let extra = cuts.len() * std::mem::size_of::<(usize, usize)>();
                self.with_cuts.insert((cuts[0].0, slot));
                n.cuts = cuts;
                n.bytes += extra;
                self.bytes += extra;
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
        let first = cuts.first().map(|c| c.0);
        let node = LruNode { key, text, ids, cuts, bytes: entry_bytes, prev: None, next: None };
        let slot = if let Some(s) = self.free.pop() {
            self.nodes[s] = Some(node);
            s
        } else {
            let s = self.nodes.len();
            self.nodes.push(Some(node));
            s
        };
        if let Some(first) = first {
            self.with_cuts.insert((first, slot));
        }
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

    pub(crate) fn find_prefix(&self, text: &str, best: &mut Option<PrefixHit>) {
        // A node whose first cut is not 4 bytes inside `text` has none that is.
        for &(first, slot) in &self.with_cuts {
            if first + 4 > text.len() {
                break;
            }
            let node = self.nodes[slot].as_ref().expect("live slot");
            let lcp = node.text.bytes().zip(text.bytes()).position(|(a, b)| a != b).unwrap_or(node.text.len().min(text.len()));
            if let Some(&(b, k)) = node.cuts.iter().rev().find(|&&(b, _)| b + 4 <= lcp)
                && best.as_ref().is_none_or(|x| b > x.0)
            {
                *best = Some((b, node.ids[..k].to_vec(), node.cuts.iter().copied().filter(|&(x, _)| x <= b).collect()));
            }
        }
    }
}

pub(crate) struct SegCache {
    hasher: RandomState,
    shards: Vec<Mutex<LruShard>>,
    #[cfg(test)]
    hits: std::sync::atomic::AtomicUsize,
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
        }
    }

    fn key(&self, text: &str) -> (usize, SegKey) {
        let hash = self.hasher.hash_one(text);
        let shard = (hash as usize) & (self.shards.len() - 1);
        (shard, (hash, text.len()))
    }

    pub(crate) fn get(&self, text: &str, out: &mut Vec<u32>) -> (usize, SegKey, bool) {
        let (shard_idx, key) = self.key(text);
        let hit = self.shards[shard_idx].lock().is_ok_and(|mut s| s.get(key, text, out));
        #[cfg(test)]
        if hit {
            self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        (shard_idx, key, hit)
    }

    pub(crate) fn insert(&self, shard_idx: usize, key: SegKey, text: String, ids: Vec<u32>, cuts: Vec<(usize, usize)>) {
        if let Ok(mut s) = self.shards[shard_idx].lock() {
            s.insert(key, text, ids, cuts);
        }
    }

    pub(crate) fn find_prefix(&self, text: &str) -> Option<PrefixHit> {
        let mut best = None;
        for shard in &self.shards {
            if let Ok(s) = shard.lock() {
                s.find_prefix(text, &mut best);
            }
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

    pub(crate) fn hash_tools<T: ToolSpec>(&self, tools: &[T]) -> u64 {
        let mut h = self.hasher.build_hasher();
        tools.len().hash(&mut h);
        for t in tools {
            t.hash_spec(&mut h);
        }
        h.finish()
    }

    pub(crate) fn get<T: ToolSpec>(&mut self, hash: u64, tools: &[T], out: &mut Vec<u32>) -> bool {
        let Some(pos) = self.entries.iter().position(|e| e.hash == hash && tool_specs_eq_ordered(tools, &e.tools)) else {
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

    pub(crate) fn insert<T: ToolSpec>(&mut self, hash: u64, tools: &[T], ids: Vec<u32>) {
        if self.budget == 0 {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| e.hash == hash && tool_specs_eq_ordered(tools, &e.tools)) {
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
        self.entries.push_front(ToolsCacheEntry { hash, tools: owned_tools, ids, bytes });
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
