// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Qwen4 chat protocol (Q4-15), as the release's `encoding_qwen4.py` builds it: a conversation is a list
//! of segments, scaffolding (control-token strings recognised) or data (encoded as ordinary text, so message text
//! cannot become a control token); each segment is tokenised on its own and the ids are concatenated. An answer is
//! parsed by control-token ids: reasoning until `</think>`, then content; tool calls sit between
//! `<tool_call>` and `</tool_call>` as XML-ish `<function=..>` / `<parameter=..>` text whose values are typed by the
//! tool's JSON schema, as the release's SGLang detector (`qwen4_detector.py`) does.
//!
//! Text only: image, video and audio parts are refused. JSON written into the prompt (tool schemas, non-string
//! argument values) follows Python's `json.dumps(ensure_ascii=False)` layout; floats print as serde_json prints
//! them, which can differ from Python's repr (`1e-5` against `1e-05`).

use crate::chat::{Part, TokenDecoder};
use serde_json::{json, Map, Value};
use std::path::Path;
use tokenizers::Tokenizer;

/// Control-token ids of the protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Controls {
    pub im_start: u32,
    pub im_end: u32,
    pub think_open: u32,
    pub think_close: u32,
    pub tool_open: u32,
    pub tool_close: u32,
    pub endoftext: u32,
}

/// Effective reasoning effort (the system line "Reasoning effort is set to <effort>.").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    XHigh,
    High,
    Low,
    Off,
}

impl Effort {
    pub fn name(self) -> &'static str {
        match self {
            Effort::XHigh => "xhigh",
            Effort::High => "high",
            Effort::Low => "low",
            Effort::Off => "off",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "xhigh" => Some(Effort::XHigh),
            "high" => Some(Effort::High),
            "low" => Some(Effort::Low),
            "off" | "none" => Some(Effort::Off),
            _ => None,
        }
    }

    /// The release's THINKING_MAPPING: `(enable_thinking, reasoning_effort)` to the effective effort; a
    /// conflict or an unknown value is an error (`"none"` is taken as `"off"`).
    pub fn resolve(enable_thinking: Option<bool>, effort: Option<&str>) -> Result<Self, String> {
        let e = match effort {
            None => None,
            Some(s) => Some(Effort::parse(s).ok_or_else(|| format!("reasoning_effort {s:?}: Qwen4 takes xhigh, high, low or off"))?),
        };
        match (enable_thinking, e) {
            (None, None) | (Some(true), None) => Ok(Effort::High),
            (None, Some(e)) => Ok(e),
            (Some(false), None) | (Some(false), Some(Effort::Off)) => Ok(Effort::Off),
            (Some(true), Some(Effort::Off)) => Err("conflicting thinking settings: enable_thinking true with reasoning_effort off".into()),
            (Some(true), Some(e)) => Ok(e),
            (Some(false), Some(e)) => Err(format!("conflicting thinking settings: enable_thinking false with reasoning_effort {}", e.name())),
        }
    }
}

/// Request options that shape the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    pub effort: Effort,
    /// False: reasoning of assistant turns before the last user turn is dropped.
    pub preserve_thinking: bool,
}

impl Options {
    /// From a request body: `reasoning_effort`, `enable_thinking` and `preserve_thinking`, each also read from
    /// `chat_template_kwargs`.
    pub fn from_body(body: &Value) -> Result<Self, String> {
        let get = |k: &str| match body.get(k) {
            None | Some(Value::Null) => body.get("chat_template_kwargs").and_then(|o| o.get(k)).filter(|v| !v.is_null()),
            v => v,
        };
        let flag = |k: &str| match get(k) {
            None => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(v) => Err(format!("{k} must be a boolean, got {v}")),
        };
        let effort = match get("reasoning_effort") {
            None => None,
            Some(Value::String(s)) => Some(s.as_str()),
            Some(v) => return Err(format!("reasoning_effort must be a string, got {v}")),
        };
        Ok(Self { effort: Effort::resolve(flag("enable_thinking")?, effort)?, preserve_thinking: flag("preserve_thinking")?.unwrap_or(true) })
    }
}

/// The tokenizer twice (scaffolding with the control tokens, data without) and the control ids.
pub struct Qwen4Chat {
    pub tok: Tokenizer,
    data: Tokenizer,
    /// Q4-21 (`ASTRAL_Q4_TOK_PAR=1`, default off): a data segment of `par_min` bytes or more is tokenised in pieces on up
    /// to TOK_PAR threads ([`par_pieces`], [`par_count`]).
    par: bool,
    /// Q4-21: `ASTRAL_Q4_TOK_PAR_MIN` (bytes, at least 4,096), TOK_PAR_MIN without it.
    par_min: usize,
    pub c: Controls,
    /// Q4-21 (`ASTRAL_Q4_TOK_CACHE=1`, default off): the token ids of the last SEG_CACHE data segments of at least
    /// SEG_CACHE_MIN bytes, so that a conversation sent again (a tool loop, a follow-up) does not tokenise its long turns again.
    /// A segment is tokenised on its own, so the ids are those encode gives.
    seg_cache: Option<std::sync::Mutex<std::collections::VecDeque<SegEntry>>>,
    /// Q4-21 (`ASTRAL_Q4_TOK_PREFIX=1`, default off, with TOK_CACHE): a segment that the cache does not hold but that shares a
    /// long start with one it holds keeps that segment's ids up to the last recorded cut inside the shared start and tokenises
    /// only the rest ([`Qwen4Chat::enc_cuts`]): a long first turn whose ask is reworded is not tokenised again.
    prefix: bool,
}

/// Q4-21: a cached data segment: its text, its ids, and (byte offset, id count) at each cut between its pieces.
type SegEntry = (String, Vec<u32>, Vec<(usize, usize)>);

#[cfg(test)]
static PREFIX_REUSED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

const SEG_CACHE: usize = 8;
const SEG_CACHE_MIN: usize = 8192;
const TOK_PAR: usize = 16;
const TOK_PAR_MIN: usize = 65536;

/// Q4-21: the number of pieces for a data segment of `len` bytes: one per 4 KiB, 2 to TOK_PAR (TOK_PAR from 64 KiB on, as
/// before `ASTRAL_Q4_TOK_PAR_MIN`).
pub fn par_count(len: usize) -> usize {
    (len / 4096).clamp(2, TOK_PAR)
}

/// Q4-21: `text` cut into at most `n` pieces whose ids, joined, are the whole text's: each cut is right after a '\n' that a
/// letter or digit follows. The pre-tokeniser's pattern never matches across that pair (its letter run's one-character
/// prefix excludes \r and \n, a punctuation run's newlines end it, and the whitespace runs hold no letter or digit), so a
/// pre-token ends at every such cut, and BPE runs within pre-tokens.
pub fn par_pieces(text: &str, n: usize) -> Vec<&str> {
    let b = text.as_bytes();
    let mut cuts = vec![0];
    for k in 1..n {
        let mut i = (text.len() * k / n).max(cuts[cuts.len() - 1] + 1);
        let found = loop {
            match b.get(i..).and_then(|r| r.iter().position(|&c| c == b'\n')) {
                None => break None,
                Some(j) => {
                    let at = i + j + 1;
                    if text[at..].chars().next().is_some_and(char::is_alphanumeric) {
                        break Some(at);
                    }
                    i = at;
                }
            }
        };
        match found {
            Some(at) if at < text.len() => cuts.push(at),
            _ => break,
        }
    }
    cuts.push(text.len());
    cuts.windows(2).map(|w| &text[w[0]..w[1]]).filter(|p| !p.is_empty()).collect()
}

thread_local! {
    /// Q4-21: set on this thread while a request only counts tokens ([`without_cache_insert`]).
    static NO_INSERT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Q4-21: runs `f` with the segment cache read but not filled on this thread: a request that only counts tokens (/tokenize)
/// does not push the segments of conversations out, and does not tokenise a prompt ahead of its chat request.
pub fn without_cache_insert<R>(f: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            NO_INSERT.set(false);
        }
    }
    NO_INSERT.set(true);
    let _reset = Reset;
    f()
}

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_O: &str = "<think>";
const THINK_C: &str = "</think>";
const TOOL_O: &str = "<tool_call>";
const TOOL_C: &str = "</tool_call>";

/// Python `json.dumps(v, ensure_ascii=False)`: ", " and ": " separators, keys in order.
pub fn py_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!("{{{}}}", o.iter().map(|(k, x)| format!("{}: {}", Value::String(k.clone()), py_json(x))).collect::<Vec<_>>().join(", ")),
        _ => v.to_string(),
    }
}

/// Python's `str.isspace`: Unicode whitespace and the separators U+001C..U+001F.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// Python `str(x)` of a JSON id (strings as they are).
fn id_text(v: &Value) -> String {
    v.as_str().map_or_else(|| v.to_string(), str::to_string)
}

/// Python `_as_text`: strings as they are, anything else as JSON.
fn as_text(v: &Value) -> String {
    v.as_str().map_or_else(|| py_json(v), str::to_string)
}

impl Qwen4Chat {
    /// From the release's `tokenizer-compat/tokenizer.json`.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let tok = Tokenizer::from_bytes(&raw).map_err(|e| format!("tokenizer: {e}"))?;
        let mut j: Value = serde_json::from_slice(&raw).map_err(|e| format!("tokenizer json: {e}"))?;
        drop(raw);
        // Without the added tokens every control-token string is ordinary text: the encoder's allow_special=False.
        j["added_tokens"] = json!([]);
        let data = Tokenizer::from_bytes(j.to_string()).map_err(|e| format!("data tokenizer: {e}"))?;
        drop(j);
        Self::with(tok, data)
    }

    /// From the two tokenizers (the second without added tokens).
    pub fn with(tok: Tokenizer, data: Tokenizer) -> Result<Self, String> {
        let id = |s: &str| tok.token_to_id(s).ok_or_else(|| format!("tokenizer has no {s}"));
        let c = Controls {
            im_start: id(IM_START)?,
            im_end: id(IM_END)?,
            think_open: id(THINK_O)?,
            think_close: id(THINK_C)?,
            tool_open: id(TOOL_O)?,
            tool_close: id(TOOL_C)?,
            endoftext: id("<|endoftext|>")?,
        };
        let all = [c.im_start, c.im_end, c.think_open, c.think_close, c.tool_open, c.tool_close, c.endoftext];
        if (1..all.len()).any(|i| all[..i].contains(&all[i])) {
            return Err("protocol control token ids must be distinct".into());
        }
        let cache = std::env::var_os("ASTRAL_Q4_TOK_CACHE").is_some_and(|v| v == "1");
        let par = std::env::var_os("ASTRAL_Q4_TOK_PAR").is_some_and(|v| v == "1");
        let par_min = std::env::var("ASTRAL_Q4_TOK_PAR_MIN").ok().and_then(|v| v.parse::<usize>().ok()).map_or(TOK_PAR_MIN, |v| v.max(4096));
        let prefix = std::env::var_os("ASTRAL_Q4_TOK_PREFIX").is_some_and(|v| v == "1");
        Ok(Self { tok, data, c, seg_cache: None, par, par_min, prefix }.with_seg_cache(cache))
    }

    /// Q4-21: with `on`, data segments of at least SEG_CACHE_MIN bytes are tokenised once ([`Qwen4Chat::seg_cache`]).
    pub fn with_seg_cache(mut self, on: bool) -> Self {
        self.seg_cache = on.then(|| std::sync::Mutex::new(std::collections::VecDeque::new()));
        self
    }

    /// Tokens that end a generation.
    pub fn stop_ids(&self) -> Vec<u32> {
        vec![self.c.im_end, self.c.endoftext]
    }

    /// v3.0.465: what a spent thinking budget sends in the model's place, ending the reasoning (Qwen's wording for it).
    pub fn budget_end(&self) -> Result<Vec<u32>, String> {
        let mut v = Vec::new();
        self.sp(&mut v, "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n")?;
        Ok(v)
    }

    fn enc(t: &Tokenizer, out: &mut Vec<u32>, text: &str) -> Result<(), String> {
        if !text.is_empty() {
            out.extend_from_slice(t.encode(text, false).map_err(|e| format!("tokenize: {e}"))?.get_ids());
        }
        Ok(())
    }

    /// A scaffolding segment.
    fn sp(&self, out: &mut Vec<u32>, text: &str) -> Result<(), String> {
        Self::enc(&self.tok, out, text)
    }

    /// Q4-21: a data segment's ids, in pieces on threads when it is long and TOK_PAR is on.
    fn enc_data(&self, out: &mut Vec<u32>, text: &str) -> Result<(), String> {
        if !self.par || text.len() < self.par_min {
            return Self::enc(&self.data, out, text);
        }
        let pieces = par_pieces(text, par_count(text.len()));
        let ids: Vec<Result<Vec<u32>, String>> = std::thread::scope(|sc| {
            let hs: Vec<_> = pieces
                .iter()
                .map(|p| {
                    sc.spawn(move || {
                        let mut v = Vec::new();
                        Self::enc(&self.data, &mut v, p).map(|()| v)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("tokenize: a piece's thread panicked".into()))).collect()
        });
        for v in ids {
            out.extend_from_slice(&v?);
        }
        Ok(())
    }

    /// Q4-21 (TOK_PREFIX): a data segment's ids and the cuts between its pieces ((byte offset, id count) after each piece but
    /// the last). From par_min bytes on, pieces of about 4 KiB ([`par_pieces`]) go to up to TOK_PAR threads, a contiguous run
    /// each; the cuts are where a later segment with the same start can pick up ([`Qwen4Chat::dt`]).
    fn enc_cuts(&self, text: &str) -> Result<(Vec<u32>, Vec<(usize, usize)>), String> {
        let mut ids = Vec::new();
        if text.len() < self.par_min {
            Self::enc(&self.data, &mut ids, text)?;
            return Ok((ids, Vec::new()));
        }
        let pieces = par_pieces(text, (text.len() / 4096).max(2));
        let per = pieces.len().div_ceil(TOK_PAR);
        let runs: Vec<Result<Vec<Vec<u32>>, String>> = std::thread::scope(|sc| {
            let hs: Vec<_> = pieces
                .chunks(per)
                .map(|run| {
                    sc.spawn(move || {
                        run.iter()
                            .map(|p| {
                                let mut v = Vec::new();
                                Self::enc(&self.data, &mut v, p).map(|()| v)
                            })
                            .collect()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("tokenize: a piece's thread panicked".into()))).collect()
        });
        let (mut cuts, mut at) = (Vec::new(), 0);
        let mut lens = pieces.iter().map(|p| p.len());
        for run in runs {
            for v in run? {
                ids.extend_from_slice(&v);
                at += lens.next().unwrap_or(0);
                cuts.push((at, ids.len()));
            }
        }
        cuts.pop();
        Ok((ids, cuts))
    }

    /// A data segment.
    fn dt(&self, out: &mut Vec<u32>, text: &str) -> Result<(), String> {
        let Some(cache) = self.seg_cache.as_ref().filter(|_| text.len() >= SEG_CACHE_MIN) else {
            return self.enc_data(out, text);
        };
        // TOK_PREFIX: the longest start of a cached segment that ends at one of its cuts at least 4 bytes inside the common
        // start, so that the character after the cut (a letter or digit after a '\n') is the same in both texts and the cut is
        // one in `text` too: its ids are encode's ids of that start.
        let mut base: Option<(usize, Vec<u32>, Vec<(usize, usize)>)> = None;
        if let Ok(c) = cache.lock() {
            if let Some((_, ids, _)) = c.iter().find(|(s, _, _)| s == text) {
                out.extend_from_slice(ids);
                return Ok(());
            }
            if self.prefix {
                for (s, ids, cuts) in c.iter() {
                    let lcp = s.bytes().zip(text.bytes()).position(|(a, b)| a != b).unwrap_or(s.len().min(text.len()));
                    if let Some(&(b, k)) = cuts.iter().rev().find(|&&(b, _)| b + 4 <= lcp)
                        && base.as_ref().is_none_or(|x| b > x.0)
                    {
                        base = Some((b, ids[..k].to_vec(), cuts.iter().copied().filter(|&(x, _)| x <= b).collect()));
                    }
                }
            }
        }
        let (ids, cuts) = match base {
            Some((b, mut ids, mut cuts)) => {
                #[cfg(test)]
                PREFIX_REUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let (rest, more) = self.enc_cuts(&text[b..])?;
                let k = ids.len();
                cuts.extend(more.into_iter().map(|(x, n)| (x + b, n + k)));
                ids.extend_from_slice(&rest);
                (ids, cuts)
            }
            None if self.prefix => self.enc_cuts(text)?,
            None => {
                let mut ids = Vec::new();
                self.enc_data(&mut ids, text)?;
                (ids, Vec::new())
            }
        };
        out.extend_from_slice(&ids);
        if NO_INSERT.get() {
            return Ok(());
        }
        if let Ok(mut c) = cache.lock() {
            if c.len() >= SEG_CACHE {
                c.pop_front();
            }
            c.push_back((text.to_string(), ids, cuts));
        }
        Ok(())
    }

    /// The prompt of a chat request with the generation prompt (`<|im_start|>assistant\n<think>`, and
    /// `</think>` when the effort is off).
    pub fn render(&self, messages: &Value, tools: Option<&Value>, opt: Options) -> Result<Vec<u32>, String> {
        self.render_anchored(messages, tools, opt).map(|(ids, _)| ids)
    }

    /// Q4-26: [`Qwen4Chat::render`] and where its leading system turns end, ascending: the effort and tools turn, then (when there
    /// are any) the system and developer messages before the first other one. A client sends the first alike in every
    /// conversation, the second in every conversation of one setting (a working directory may be in it).
    pub fn render_anchored(&self, messages: &Value, tools: Option<&Value>, opt: Options) -> Result<(Vec<u32>, Vec<usize>), String> {
        let msgs = normalize_messages(messages, opt.preserve_thinking)?;
        let tools = normalize_tools(tools)?;
        let mut out = Vec::new();
        // The effort line is a system turn of its own, first; the tools go into it.
        self.sp(&mut out, &format!("{IM_START}system\n"))?;
        let effort = format!("Reasoning effort is set to {}.", opt.effort.name());
        self.dt(&mut out, &effort)?;
        if !tools.is_empty() {
            self.sp(&mut out, "\n\n")?;
            self.tools_block(&mut out, &tools)?;
        }
        self.sp(&mut out, &format!("{IM_END}\n"))?;
        let first = out.len();
        let (mut anchor, mut lead) = (first, true);
        for m in &msgs {
            let role = m.get("role").and_then(Value::as_str);
            lead &= role == Some("system");
            match role {
                Some("system") => {
                    self.sp(&mut out, &format!("{IM_START}system\n"))?;
                    self.content(&mut out, m.get("content"))?;
                    self.sp(&mut out, &format!("{IM_END}\n"))?;
                }
                Some("user") => {
                    self.sp(&mut out, &format!("{IM_START}user\n"))?;
                    self.content(&mut out, m.get("content"))?;
                    self.sp(&mut out, &format!("{IM_END}\n"))?;
                }
                Some("tool") => {
                    self.sp(&mut out, &format!("{IM_START}tool\n"))?;
                    self.content(&mut out, m.get("content"))?;
                    self.sp(&mut out, &format!("\n{IM_END}\n"))?;
                }
                Some("assistant") => self.assistant(&mut out, m)?,
                r => return Err(format!("unsupported message role {r:?}")),
            }
            if lead {
                anchor = out.len();
            }
        }
        self.sp(&mut out, &format!("{IM_START}assistant\n"))?;
        self.sp(&mut out, THINK_O)?;
        if opt.effort == Effort::Off {
            self.sp(&mut out, THINK_C)?;
        }
        Ok((out, if anchor > first { vec![first, anchor] } else { vec![first] }))
    }

    /// The data segments of a content field (each part its own segment).
    fn content_parts(content: Option<&Value>) -> Result<Vec<String>, String> {
        match content {
            None | Some(Value::Null) => Ok(Vec::new()),
            Some(Value::String(s)) => Ok(vec![s.clone()]),
            Some(Value::Array(parts)) => parts
                .iter()
                .map(|p| match p {
                    Value::String(s) => Ok(s.clone()),
                    Value::Object(o) => match o.get("type").and_then(Value::as_str) {
                        Some("text") => Ok(o.get("text").and_then(Value::as_str).unwrap_or("").to_string()),
                        Some(t @ ("image" | "image_url" | "video" | "video_url" | "audio" | "audio_url")) => Err(format!("content part {t}: this server takes text only")),
                        t => Err(format!("unsupported content part type {t:?}")),
                    },
                    v => Err(format!("unsupported content part {v}")),
                })
                .collect(),
            Some(v) => Ok(vec![py_json(v)]),
        }
    }

    fn content(&self, out: &mut Vec<u32>, content: Option<&Value>) -> Result<(), String> {
        for p in Self::content_parts(content)? {
            self.dt(out, &p)?;
        }
        Ok(())
    }

    fn assistant(&self, out: &mut Vec<u32>, m: &Value) -> Result<(), String> {
        self.sp(out, &format!("{IM_START}assistant\n"))?;
        let mut parts = Self::content_parts(m.get("content"))?;
        // Only the outer whitespace of the content is canonicalised: from the first non-empty part on (a part
        // that empties passes the trim to the next), and likewise back from the last.
        for p in parts.iter_mut() {
            if p.is_empty() {
                continue;
            }
            *p = p.trim_start_matches(py_space).to_string();
            if !p.is_empty() {
                break;
            }
        }
        for p in parts.iter_mut().rev() {
            if p.is_empty() {
                continue;
            }
            *p = p.trim_end_matches(py_space).to_string();
            if !p.is_empty() {
                break;
            }
        }
        self.sp(out, THINK_O)?;
        self.dt(out, reasoning_text(m.get("reasoning_content")).trim_matches(py_space))?;
        self.sp(out, THINK_C)?;
        for p in &parts {
            self.dt(out, p)?;
        }
        if let Some(calls) = m.get("tool_calls").filter(|v| !v.is_null()) {
            let calls = calls.as_array().ok_or("tool_calls must be a list")?;
            for tc in calls {
                self.tool_call(out, tc)?;
            }
        }
        self.sp(out, IM_END)?;
        self.sp(out, "\n")
    }

    fn tool_call(&self, out: &mut Vec<u32>, tc: &Value) -> Result<(), String> {
        let (name, args) = match tc.get("function") {
            Some(f @ Value::Object(_)) => (f.get("name"), f.get("arguments")),
            _ => (tc.get("name"), tc.get("arguments")),
        };
        if let Some(raw) = raw_call_text(args) {
            // A call that did not parse, sent back as it was generated: the same text between the control tokens.
            match raw.strip_prefix('\n') {
                Some(rest) => {
                    self.sp(out, &format!("{TOOL_O}\n"))?;
                    self.dt(out, rest)?;
                }
                None => {
                    self.sp(out, TOOL_O)?;
                    self.dt(out, raw)?;
                }
            }
            return self.sp(out, TOOL_C);
        }
        let name = name.and_then(Value::as_str).unwrap_or("");
        let mut body = format!("<function={name}>\n");
        for (k, v) in arguments(args)? {
            body.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", as_text(&v)));
        }
        body.push_str("</function>\n");
        self.sp(out, &format!("{TOOL_O}\n"))?;
        self.dt(out, &body)?;
        self.sp(out, TOOL_C)
    }

    fn tools_block(&self, out: &mut Vec<u32>, tools: &[Value]) -> Result<(), String> {
        self.sp(out, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")?;
        for t in tools {
            self.dt(out, &py_json(t))?;
            self.sp(out, "\n")?;
        }
        self.sp(out, "</tools>\n\nIf you choose to call a function, use exactly this format:\n")?;
        self.sp(out, &format!("{TOOL_O}\n"))?;
        self.dt(out, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")?;
        self.sp(out, TOOL_C)
    }

    /// The parser of an answer to a prompt rendered with `opt`.
    pub fn parser(&self, opt: Options, tools: Option<&Value>) -> Qwen4Parser {
        Qwen4Parser {
            c: self.c,
            part: if opt.effort == Effort::Off { Part::Content } else { Part::Reasoning },
            decoder: TokenDecoder::default(),
            reasoning: String::new(),
            content: String::new(),
            calls: Vec::new(),
            // Q4-21 (audit F1): the tools as rendered, so that a bare definition's schema types its arguments too.
            tools: normalize_tools(tools).map_or(Value::Null, Value::Array),
        }
    }
}

/// Python `_reasoning_to_text`.
fn reasoning_text(r: Option<&Value>) -> String {
    match r {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .map(|p| match p {
                Value::String(s) => s.clone(),
                Value::Object(o) if matches!(o.get("type"), None | Some(Value::Null)) || o.get("type").and_then(Value::as_str) == Some("text") => {
                    o.get("text").and_then(Value::as_str).unwrap_or("").to_string()
                }
                v => as_text(v),
            })
            .collect(),
        Some(v) => as_text(v),
    }
}

/// Python `_normalize_arguments` (strict): ordered `(key, value)` pairs.
fn arguments(a: Option<&Value>) -> Result<Vec<(String, Value)>, String> {
    let parsed;
    let a = match a {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(s)) if s.trim().is_empty() => return Ok(Vec::new()),
        Some(Value::String(s)) => {
            parsed = serde_json::from_str::<Value>(s.trim()).map_err(|_| format!("tool arguments are not valid JSON: {s:?}"))?;
            &parsed
        }
        Some(v) => v,
    };
    match a {
        Value::Object(o) => Ok(o.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Value::Array(items) => {
            let mut v = Vec::new();
            for it in items {
                let o = it.as_object().ok_or_else(|| format!("list argument element must be an object, got {it}"))?;
                v.extend(o.iter().map(|(k, x)| (k.clone(), x.clone())));
            }
            Ok(v)
        }
        v => Err(format!("unsupported tool arguments {v}")),
    }
}

/// Python `_normalize_tools`.
fn normalize_tools(tools: Option<&Value>) -> Result<Vec<Value>, String> {
    let Some(list) = tools.filter(|t| !t.is_null()) else { return Ok(Vec::new()) };
    let list = list.as_array().ok_or("tools must be a list")?;
    list.iter()
        .map(|t| {
            let o = t.as_object().ok_or_else(|| format!("unsupported tool spec {t}"))?;
            Ok(if o.get("type").and_then(Value::as_str) == Some("function") && o.contains_key("function") {
                t.clone()
            } else if let Some(f) = o.get("function") {
                json!({ "type": "function", "function": f })
            } else {
                json!({ "type": "function", "function": t })
            })
        })
        .collect()
}

/// Python `normalize_messages`: developer as system, `reasoning` as `reasoning_content`, reasoning before
/// the last user turn dropped unless `preserve`, and each run of tool results put in the order of the calls
/// they answer when every result names a call of the preceding assistant turn.
fn normalize_messages(messages: &Value, preserve: bool) -> Result<Vec<Value>, String> {
    let list = messages.as_array().ok_or("messages must be a list")?;
    let mut msgs: Vec<Value> = Vec::with_capacity(list.len());
    for m in list {
        let mut m = m.as_object().ok_or_else(|| format!("message must be an object, got {m}"))?.clone();
        match m.get("role").and_then(Value::as_str) {
            Some("developer") => {
                m.insert("role".into(), json!("system"));
            }
            Some("system" | "user" | "assistant" | "tool") => {}
            r => return Err(format!("unsupported message role {r:?}: Qwen4 takes system, developer, user, assistant and tool")),
        }
        if !m.contains_key("reasoning_content")
            && let Some(r) = m.remove("reasoning")
        {
            m.insert("reasoning_content".into(), r);
        }
        msgs.push(Value::Object(m));
    }
    if !preserve && let Some(last) = msgs.iter().rposition(|m| m["role"] == "user") {
        for m in msgs[..last].iter_mut().filter(|m| m["role"] == "assistant") {
            m["reasoning_content"] = json!([]);
        }
    }
    Ok(reorder_tool_results(msgs))
}

fn call_index(calls: Option<&Value>) -> Vec<(String, usize)> {
    let mut index: Vec<(String, usize)> = Vec::new();
    for (pos, tc) in calls.and_then(Value::as_array).into_iter().flatten().enumerate() {
        let Some(id) = tc.as_object().and_then(|o| o.get("id")).filter(|v| !v.is_null()) else { continue };
        let key = id_text(id);
        if !index.iter().any(|(k, _)| *k == key) {
            index.push((key, pos + 1));
        }
    }
    index
}

fn reorder_tool_results(msgs: Vec<Value>) -> Vec<Value> {
    let mut out = Vec::with_capacity(msgs.len());
    let mut index = Vec::new();
    let mut it = msgs.into_iter().peekable();
    while let Some(m) = it.next() {
        if m["role"] != "tool" {
            if m["role"] == "assistant" {
                index = call_index(m.get("tool_calls"));
            }
            out.push(m);
            continue;
        }
        let mut run = vec![m];
        while it.peek().is_some_and(|n| n["role"] == "tool") {
            run.push(it.next().expect("peeked"));
        }
        let pos: Vec<Option<usize>> = run
            .iter()
            .map(|tm| {
                let o = tm.as_object().expect("messages are objects");
                let cid = if o.contains_key("tool_call_id") { o.get("tool_call_id") } else { o.get("id") };
                cid.filter(|v| !v.is_null()).and_then(|c| index.iter().find(|(k, _)| *k == id_text(c)).map(|&(_, p)| p))
            })
            .collect();
        if pos.iter().all(Option::is_some) {
            let mut keyed: Vec<(usize, usize, Value)> = run.into_iter().enumerate().map(|(off, tm)| (pos[off].expect("all resolved"), off, tm)).collect();
            keyed.sort_by_key(|&(p, off, _)| (p, off));
            out.extend(keyed.into_iter().map(|(_, _, tm)| tm));
        } else {
            out.extend(run);
        }
    }
    out
}

/// Incremental parse of a Qwen4 answer: feed tokens, get text deltas of the reasoning and the content.
pub struct Qwen4Parser {
    c: Controls,
    part: Part,
    decoder: TokenDecoder,
    pub reasoning: String,
    pub content: String,
    /// The text of each tool call (between the control tokens) and whether it was closed.
    calls: Vec<(String, bool)>,
    tools: Value,
}

impl Qwen4Parser {
    /// Feeds one generated token; returns a text delta of the reasoning or the content.
    pub fn push(&mut self, tok: u32, tk: &Tokenizer) -> Option<(Part, String)> {
        let c = self.c;
        let next = if tok == c.think_close && self.part == Part::Reasoning {
            Some(Part::Content)
        } else if tok == c.tool_open && self.part != Part::ToolCall {
            Some(Part::ToolCall)
        } else if tok == c.tool_close && self.part == Part::ToolCall {
            Some(Part::Content)
        } else {
            None
        };
        if let Some(p) = next {
            let tail = self.finish(tk);
            if self.part == Part::ToolCall {
                self.calls.last_mut().expect("a call is open").1 = true;
            }
            if p == Part::ToolCall {
                self.calls.push((String::new(), false));
            }
            self.part = p;
            return tail;
        }
        if tok == c.tool_open {
            // Inside a call. Written after a whole call, it starts the next one (the close token was left out); inside a value it
            // is text (the decoder would leave the control token out).
            self.finish(tk);
            let (text, closed) = self.calls.last_mut().expect("a call is open");
            if text.trim_end().ends_with("</function>") {
                *closed = true;
                self.calls.push((String::new(), false));
            } else {
                text.push_str(TOOL_O);
            }
            return None;
        }
        let delta = self.decoder.push(tok, tk)?;
        self.record(delta)
    }

    pub fn finish(&mut self, tk: &Tokenizer) -> Option<(Part, String)> {
        let tail = self.decoder.finish(tk)?;
        self.record(tail)
    }

    /// Whether the answer is still in its reasoning (before `</think>` and any tool call).
    pub fn in_reasoning(&self) -> bool {
        self.part == Part::Reasoning
    }

    fn record(&mut self, delta: String) -> Option<(Part, String)> {
        match self.part {
            Part::Reasoning => self.reasoning.push_str(&delta),
            Part::Content => self.content.push_str(&delta),
            Part::ToolCall => {
                self.calls.last_mut().expect("a call is open").0.push_str(&delta);
                return None;
            }
            Part::Header => return None,
        }
        Some((self.part, delta))
    }

    /// Tool calls made by the answer, as OpenAI `tool_calls` entries (`call_<prefix>_<i>` ids).
    ///
    /// A call that is unclosed (the answer ended inside it) or whose markup `parse_call` refuses goes out with its raw
    /// text as `arguments`, which is not JSON (the OpenAI API allows arguments that do not parse): clients such as pi
    /// and Codex then report the error to the model, which can write the call again, instead of the request failing.
    /// Nothing is cut or guessed, so the refusals that keep a value from being cut into an injected parameter still
    /// hold. A call whose text does not start with `<function=NAME>` invalidates the batch.
    pub fn tool_calls(&self, prefix: &str) -> Result<Vec<Value>, String> {
        let mut v = Vec::new();
        for (i, (raw, closed)) in self.calls.iter().enumerate() {
            let parsed = if *closed { parse_call(raw, &self.tools) } else { None };
            let (name, arguments) = match parsed {
                Some((name, args)) => (name, Value::Object(args).to_string()),
                None => (raw_call_name(raw).ok_or_else(|| format!("tool call {i}: no <function=NAME> markup"))?, raw.clone()),
            };
            v.push(json!({
                "id": format!("call_{prefix}_{i}"),
                "type": "function",
                "function": { "name": name, "arguments": arguments },
            }));
        }
        Ok(v)
    }
}

/// The function name of a call's raw text, which must start (after whitespace) with `<function=NAME>`; the text then
/// starts with `<`, so no client reads it as JSON arguments.
fn raw_call_name(raw: &str) -> Option<String> {
    let rest = raw.trim_start_matches(|c: char| c.is_ascii_whitespace()).strip_prefix("<function=")?;
    let name = rest[..rest.find('>')?].trim_matches(py_space);
    (!name.is_empty() && !name.contains(['\n', '<'])).then(|| name.to_string())
}

/// A call's raw text sent back as its `arguments` (see `Qwen4Parser::tool_calls`): not JSON and starting with
/// `<function=`, it is rendered as it was generated.
fn raw_call_text(args: Option<&Value>) -> Option<&str> {
    let s = args?.as_str()?;
    (raw_call_name(s).is_some() && serde_json::from_str::<Value>(s.trim()).is_err()).then_some(s)
}

/// Strips one leading line break (`\r\n` or `\n`).
fn eat_newline(s: &str) -> Option<&str> {
    s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n'))
}

/// `\n<function=NAME>\nBODY</function>\n` (the text between the control tokens) to the name and the arguments.
///
/// BODY is a run of `<parameter=K>\nVALUE\n</parameter>` blocks with only whitespace between them. A value ends at the first
/// `\n</parameter>` followed by the end of the body or the next block of a key the tool's schema declares; a close line
/// followed by other text belongs to the value. The call is invalid (instead of cut, skipped or injected) when a close
/// line is followed by a block of a key the schema does not declare, when a value holds the opening line of a declared
/// key's block (text between blocks, or a block swallowed by a value), when a key repeats, or when the body is not such
/// a run. A tool without a schema takes any key. Values keep their bytes (`\r\n` too).
pub fn parse_call(raw: &str, tools: &Value) -> Option<(String, Map<String, Value>)> {
    const CLOSE: &str = "\n</parameter>";
    let rest = eat_newline(raw)?.strip_prefix("<function=")?;
    let gt = rest.find('>')?;
    let name = rest[..gt].trim_matches(py_space).to_string();
    let rest = eat_newline(&rest[gt + 1..])?;
    let end = rest.rfind("</function>")?;
    let tail = &rest[end + "</function>".len()..];
    if !(tail == "\n" || tail == "\r\n") || name.is_empty() {
        return None;
    }
    let schemas = properties(&name, tools);
    let declared = |k: &str| schemas.is_none_or(|s| s.contains_key(k));
    // The key of a block opening at the start of `s` (None: no block opens there).
    let opens = |s: &str| s.strip_prefix("<parameter=").and_then(|a| a.find('>').map(|g| a[..g].to_string()));
    let ws = |c: char| c.is_ascii_whitespace();
    let mut args = Map::new();
    let mut rest = rest[..end].trim_start_matches(ws);
    while !rest.is_empty() {
        let key = opens(rest)?;
        if key.is_empty() || key.contains('\n') || !declared(&key) || args.contains_key(&key) {
            return None;
        }
        let value = rest["<parameter=".len() + key.len() + 1..].strip_prefix('\n')?;
        let mut from = 0;
        let (v, next) = loop {
            let close = from + value[from..].find(CLOSE)?;
            let next = value[close + CLOSE.len()..].trim_start_matches(ws);
            match opens(next) {
                _ if next.is_empty() => break (&value[..close], next),
                Some(k) if declared(&k) => break (&value[..close], next),
                Some(_) => return None,
                None => from = close + 1,
            }
        };
        if v.split('\n').any(|line| line.strip_prefix("<parameter=").and_then(|l| l.strip_suffix('>')).is_some_and(declared)) {
            return None;
        }
        args.insert(key.clone(), decode_value(v, schemas.and_then(|s| s.get(&key))));
        rest = next;
    }
    Some((name, args))
}

fn properties<'a>(name: &str, tools: &'a Value) -> Option<&'a Map<String, Value>> {
    tools.as_array()?.iter().find_map(|t| {
        let f = t.get("function").filter(|_| t.get("type").and_then(Value::as_str) == Some("function"))?;
        (f.get("name").and_then(Value::as_str) == Some(name)).then(|| f.get("parameters").and_then(|p| p.get("properties")).and_then(Value::as_object)).flatten()
    })
}

/// The detector's JSON-schema type of a parameter.
fn schema_type(s: &Value) -> Option<String> {
    let o = s.as_object()?;
    match o.get("type") {
        Some(Value::String(t)) => return Some(t.to_lowercase()),
        Some(Value::Array(ts)) => return Some(ts.iter().find(|t| *t != "null").map_or("null".into(), |t| id_text(t).to_lowercase())),
        _ => {}
    }
    for k in ["anyOf", "oneOf"] {
        if let Some(Value::Array(cs)) = o.get(k) {
            return cs.iter().filter_map(schema_type).find(|t| t != "null");
        }
    }
    if o.contains_key("properties") {
        return Some("object".into());
    }
    if o.contains_key("items") {
        return Some("array".into());
    }
    let vals: Vec<&Value> = o.get("enum")?.as_array()?.iter().filter(|v| !v.is_null()).collect();
    Some(
        if vals.is_empty() {
            "null"
        } else if vals.iter().all(|v| v.is_string()) {
            "string"
        } else if vals.iter().all(|v| v.is_boolean()) {
            "boolean"
        } else if vals.iter().all(|v| v.is_i64() || v.is_u64()) {
            "integer"
        } else if vals.iter().all(|v| v.is_number()) {
            "number"
        } else {
            return None;
        }
        .into(),
    )
}

/// The detector's `_decode_value`: the raw text, or its JSON value when that has the schema's type.
fn decode_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = schema.and_then(schema_type);
    if kind.as_deref() == Some("string") {
        return json!(raw);
    }
    let Ok(v) = serde_json::from_str::<Value>(raw) else { return json!(raw) };
    let ok = match kind.as_deref() {
        None => true,
        Some("integer") => {
            if let Some(f) = v.as_f64().filter(|f| !v.is_i64() && !v.is_u64() && f.fract() == 0.0 && f.abs() < 9.0e15) {
                return json!(f as i64);
            }
            v.is_i64() || v.is_u64()
        }
        Some("number") => v.is_number(),
        Some("boolean") => v.is_boolean(),
        Some("object") => v.is_object(),
        Some("array") => v.is_array(),
        Some("null") => v.is_null(),
        Some(_) => true,
    };
    if ok {
        v
    } else {
        json!(raw)
    }
}

/// A word-level stand-in tokenizer: every text segment one id per character, control strings their own ids.
#[cfg(test)]
pub(crate) fn toy() -> Qwen4Chat {
    let specials = [IM_START, IM_END, THINK_O, THINK_C, TOOL_O, TOOL_C, "<|endoftext|>"];
    let mut vocab: std::collections::HashMap<String, u32> = (0u8..128).map(|b| ((b as char).to_string(), u32::from(b))).collect();
    vocab.insert("[UNK]".into(), 500);
    let build = |with: bool| {
        let model = tokenizers::models::wordlevel::WordLevel::builder().vocab(vocab.clone().into_iter().collect()).unk_token("[UNK]".into()).build().unwrap();
        let mut t = Tokenizer::new(model);
        let split = tokenizers::pre_tokenizers::split::Split::new(tokenizers::pre_tokenizers::split::SplitPattern::Regex(r"[\s\S]".into()), tokenizers::SplitDelimiterBehavior::Isolated, false);
        t.with_pre_tokenizer(Some(split.unwrap()));
        t.with_decoder(Some(tokenizers::decoders::fuse::Fuse::new()));
        if with {
            t.add_special_tokens(&specials.iter().map(|s| tokenizers::AddedToken::from(s.to_string(), true)).collect::<Vec<_>>());
        }
        t
    };
    Qwen4Chat::with(build(true), build(false)).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_call_rejects_broken_parameters() {
        // Q4-21 (audit F1): a parameter that is not closed, has no line break after its name, or repeats makes the call
        // invalid; well-formed calls (no parameters, multi-line values) still parse.
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"properties": {"x": {"type": "integer"}, "s": {"type": "string"}}}}}]);
        let ok = parse_call("\n<function=f>\n<parameter=x>\n123\n</parameter>\n<parameter=s>\na\nb\n</parameter>\n</function>\n", &tools).unwrap();
        assert_eq!(Value::Object(ok.1), json!({"x": 123, "s": "a\nb"}));
        assert_eq!(parse_call("\n<function=f>\n</function>\n", &tools).map(|c| c.1.len()), Some(0));
        for bad in [
            "\n<function=f>\n<parameter=x>\n123\n</function>\n",
            "\n<function=f>\n<parameter=x\n123\n</parameter>\n</function>\n",
            "\n<function=f>\n<parameter=x>123\n</parameter>\n</function>\n",
            "\n<function=f>\n<parameter=x>\n1\n</parameter>\n<parameter=x>\n2\n</parameter>\n</function>\n",
            "\n<function=f>\n<parameter=s>\nok\n</parameter>\n<parameter=x>\n1\n</function>\n",
        ] {
            assert!(parse_call(bad, &tools).is_none(), "{bad:?}");
        }
    }

    #[test]
    fn parse_call_keeps_close_tags_inside_values() {
        // A value holding a `</parameter>` line, or text shaped like another parameter, is kept whole when only one reading
        // of the body exists; with two readings (no schema to rule one out) the call is invalid instead of cut or injected.
        let call = |params: &[(&str, &str)]| {
            let blocks: String = params.iter().map(|(k, v)| format!("<parameter={k}>\n{v}\n</parameter>\n")).collect();
            format!("\n<function=write>\n{blocks}</function>\n")
        };
        let tools = json!([{"type": "function", "function": {"name": "write", "parameters": {"properties": {"content": {"type": "string"}, "path": {"type": "string"}}}}}]);
        for params in [
            [("content", "before\nafter"), ("path", "notes.md")],
            [("content", "<a>\n  <b/>\n</a>"), ("path", "x.xml")],
            [("content", "x </parameter> y"), ("path", "a.md")],
            [("content", "before\n</parameter>\nafter"), ("path", "notes.md")],
            [("path", "notes.md"), ("content", "before\n</parameter>\nafter")],
            [("content", "before\n</parameter>"), ("path", "n.md")],
            [("content", "x\n</function>\ny"), ("path", "f.md")],
            [("content", "crlf\r\nkept\r"), ("path", "w.txt")],
        ] {
            let raw = call(&params);
            let want: Map<String, Value> = params.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
            assert_eq!(parse_call(&raw, &tools).map(|c| c.1), Some(want), "{raw:?}");
        }
        // A close line followed by a block of an undeclared key: the value holds parameter-like text, or the model named a
        // key the tool does not take; either way the call is invalid, not cut into an injected parameter. A tool without
        // a schema has no undeclared key, so it is read as the release's detector reads it.
        let injected = call(&[("content", "a\n</parameter>\n<parameter=mode>\nrm\n</parameter>\nb"), ("path", "t.md")]);
        assert!(parse_call(&injected, &tools).is_none());
        assert_eq!(parse_call(&injected, &Value::Null).map(|c| c.1.len()), Some(3));
        // Blank lines between blocks are fine; other text there (it would end up in a value), a key the schema does not
        // declare, or a value holding a declared block's opening line is not.
        let spaced = "\n<function=write>\n<parameter=path>\np\n</parameter>\n\n<parameter=content>\nc\n</parameter>\n\n</function>\n";
        assert_eq!(parse_call(spaced, &tools).map(|c| c.1.len()), Some(2));
        for bad in [
            "\n<function=write>\n<parameter=path>\np\n</parameter>\nstray\n<parameter=content>\nc\n</parameter>\n</function>\n",
            "\n<function=write>\n<parameter=path>\np\n</parameter>\n<parameter=mode>\nrm\n</parameter>\n</function>\n",
            "\n<function=write>\nstray\n</function>\n",
            "\n<function=write>\n<parameter=content>\nx\n<parameter=path>\ny\n</parameter>\n</function>\n",
        ] {
            assert!(parse_call(bad, &tools).is_none(), "{bad:?}");
        }
        // A tool without a schema takes any key.
        assert_eq!(parse_call("\n<function=other>\n<parameter=mode>\nrm\n</parameter>\n</function>\n", &tools).map(|c| c.1["mode"].clone()), Some(json!("rm")));
    }

    #[test]
    fn parser_types_arguments_of_bare_tools() {
        // Q4-21 (audit F1): a bare tool definition (no {"type": "function"} wrapper) types its arguments as the wrapped one does.
        let q = toy();
        let raw = "\n<function=f>\n<parameter=s>\n123\n</parameter>\n</function>\n";
        for tools in [
            json!([{"name": "f", "parameters": {"properties": {"s": {"type": "string"}}}}]),
            json!([{"type": "function", "function": {"name": "f", "parameters": {"properties": {"s": {"type": "string"}}}}}]),
        ] {
            let p = q.parser(Options::from_body(&json!({})).unwrap(), Some(&tools));
            assert_eq!(parse_call(raw, &p.tools).unwrap().1["s"], json!("123"), "{tools}");
        }
    }

    #[test]
    fn par_pieces_cut_after_newlines() {
        let t: String = (0..5000).map(|i| format!("line {i}, text.\n  indented\n\n{}\n", i % 7)).collect();
        let p = par_pieces(&t, 16);
        assert!(p.len() > 8 && p.concat() == t);
        assert!(p[1..].iter().all(|s| s.chars().next().is_some_and(char::is_alphanumeric)));
        assert!(p[..p.len() - 1].iter().all(|s| s.ends_with('\n')));
        assert_eq!(par_pieces("no newline here", 4), vec!["no newline here"]);
    }

    /// Q4-21: with the release's tokenizer (ASTRAL_Q4_TOK_TEST_JSON) and a long text (ASTRAL_Q4_TOK_TEST_TEXT), the pieces'
    /// ids joined equal the whole text's, for the text and for cuts of it at a few offsets (skipped without the files).
    #[test]
    fn par_pieces_keep_real_ids() {
        let (Some(j), Some(t)) = (std::env::var_os("ASTRAL_Q4_TOK_TEST_JSON"), std::env::var_os("ASTRAL_Q4_TOK_TEST_TEXT")) else {
            return;
        };
        let q = Qwen4Chat::from_file(std::path::Path::new(&j)).unwrap();
        let all = String::from_utf8_lossy(&std::fs::read(t).unwrap()).into_owned();
        let mut n = 0;
        for (a, len) in [(0usize, 1usize << 20), (12_345, 3 << 20), (777, 300_000), (0, all.len()), (4_321, 20_000), (99_999, 50_000)] {
            let (mut a, mut e) = (a.min(all.len()), (a + len).min(all.len()));
            while !all.is_char_boundary(a) {
                a += 1;
            }
            while !all.is_char_boundary(e) {
                e -= 1;
            }
            let text = &all[a..e];
            let mut whole = Vec::new();
            Qwen4Chat::enc(&q.data, &mut whole, text).unwrap();
            let mut parts = Vec::new();
            for p in par_pieces(text, TOK_PAR) {
                Qwen4Chat::enc(&q.data, &mut parts, p).unwrap();
            }
            assert_eq!(parts, whole, "text at {a}..{e}");
            parts.clear();
            for p in par_pieces(text, par_count(text.len())) {
                Qwen4Chat::enc(&q.data, &mut parts, p).unwrap();
            }
            assert_eq!(parts, whole, "text at {a}..{e}, {} pieces", par_count(text.len()));
            n += whole.len();
        }
        eprintln!("par_pieces_keep_real_ids: {n} ids equal");
    }

    /// Q4-21: with the release's tokenizer (ASTRAL_Q4_TOK_TEST_JSON) and a long text (ASTRAL_Q4_TOK_TEST_TEXT), the segment
    /// cache with TOK_PREFIX gives encode's ids for 600 KB of the text, then for it with an ask appended, with another ask, with
    /// a word put in the middle and with its last 1,000 bytes cut, the later ones reusing a cached start (skipped without the files).
    #[test]
    fn prefix_reuse_keeps_real_ids() {
        let (Some(j), Some(t)) = (std::env::var_os("ASTRAL_Q4_TOK_TEST_JSON"), std::env::var_os("ASTRAL_Q4_TOK_TEST_TEXT")) else {
            return;
        };
        let mut q = Qwen4Chat::from_file(std::path::Path::new(&j)).unwrap().with_seg_cache(true);
        (q.par, q.prefix, q.par_min) = (true, true, 16384);
        let all = String::from_utf8_lossy(&std::fs::read(t).unwrap()).into_owned();
        let floor = |s: &str, mut i: usize| {
            while !s.is_char_boundary(i) {
                i -= 1;
            }
            i
        };
        let base = &all[..floor(&all, 600_000.min(all.len()))];
        let mid = floor(base, base.len() / 2);
        let texts = [
            base.to_string(),
            format!("{base}\n\n请用一句话概括上文。"),
            format!("{base}\n\n请列出上文的三个要点。"),
            format!("{}改动{}", &base[..mid], &base[mid..]),
            base[..floor(base, base.len() - 1000)].to_string(),
        ];
        let before = PREFIX_REUSED.load(std::sync::atomic::Ordering::Relaxed);
        let mut n = 0;
        for x in &texts {
            let mut got = Vec::new();
            q.dt(&mut got, x).unwrap();
            let mut want = Vec::new();
            Qwen4Chat::enc(&q.data, &mut want, x).unwrap();
            assert_eq!(got, want, "text of {} bytes", x.len());
            n += want.len();
        }
        let reused = PREFIX_REUSED.load(std::sync::atomic::Ordering::Relaxed) - before;
        assert_eq!(reused, texts.len() - 1, "every text after the first reuses a cached start");
        eprintln!("prefix_reuse_keeps_real_ids: {n} ids equal, {reused} reused");
    }

    #[test]
    fn seg_cache_keeps_the_ids() {
        // Q4-21: a long segment rendered through the cache, first and again, gives encode's ids; so does a short one.
        let long: String = (0..2000).map(|i| format!("word{} ", i % 37)).collect();
        let msgs = serde_json::json!([{ "role": "user", "content": long }, { "role": "user", "content": "short" }]);
        let plain = toy().render(&msgs, None, Options::from_body(&serde_json::json!({})).unwrap()).unwrap();
        let cached = toy().with_seg_cache(true);
        assert_eq!(cached.render(&msgs, None, Options::from_body(&serde_json::json!({})).unwrap()).unwrap(), plain);
        assert_eq!(cached.render(&msgs, None, Options::from_body(&serde_json::json!({})).unwrap()).unwrap(), plain);
        assert_eq!(cached.seg_cache.as_ref().unwrap().lock().unwrap().len(), 1);
        // A count-only render reads the cache but does not fill it.
        let other = serde_json::json!([{ "role": "user", "content": format!("{long}x") }]);
        let ids = without_cache_insert(|| cached.render(&other, None, Options::from_body(&serde_json::json!({})).unwrap()).unwrap());
        assert_eq!(ids, toy().render(&other, None, Options::from_body(&serde_json::json!({})).unwrap()).unwrap());
        assert_eq!(cached.seg_cache.as_ref().unwrap().lock().unwrap().len(), 1);
    }

    fn text(q: &Qwen4Chat, ids: &[u32]) -> String {
        ids.iter().map(|&i| if i < 128 { (i as u8 as char).to_string() } else { format!("[{}]", q.tok.id_to_token(i).unwrap()) }).collect()
    }

    #[test]
    fn anchor_ends_the_leading_system_turns() {
        // Q4-26: the effort and tools turn, then the system and developer messages before the first other one.
        let q = toy();
        let opt = || Options { effort: Effort::High, preserve_thinking: true };
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
        let a = json!([{"role": "system", "content": "be brief"}, {"role": "developer", "content": "sandbox: none"}, {"role": "user", "content": "hi"}, {"role": "system", "content": "late"}]);
        let b = json!([{"role": "system", "content": "be brief"}, {"role": "developer", "content": "sandbox: none"}, {"role": "user", "content": "other"}]);
        let (ia, aa) = q.render_anchored(&a, Some(&tools), opt()).unwrap();
        let (ib, ab) = q.render_anchored(&b, Some(&tools), opt()).unwrap();
        assert_eq!(aa, ab);
        assert_eq!(aa.len(), 2);
        let (n1, na) = (aa[0], aa[1]);
        assert!(n1 < na);
        assert_eq!(ia[..na], ib[..na]);
        assert_ne!(ia[na..], ib[na..]);
        assert_eq!(ia, q.render(&a, Some(&tools), opt()).unwrap());
        // No leading system message: the first turn only, the same first anchor; another system message: the first anchor stays.
        let (ic, ac) = q.render_anchored(&json!([{"role": "user", "content": "hi"}, {"role": "system", "content": "late"}]), Some(&tools), opt()).unwrap();
        assert_eq!(ac, vec![n1]);
        assert_eq!(ia[..n1], ic[..n1]);
        let (ie, ae) = q.render_anchored(&json!([{"role": "system", "content": "other"}, {"role": "user", "content": "hi"}]), Some(&tools), opt()).unwrap();
        assert_eq!(ae[0], n1);
        assert_eq!(ia[..n1], ie[..n1]);
        // Only system messages: the anchors are before the assistant's turn.
        let (id, ad) = q.render_anchored(&json!([{"role": "system", "content": "be brief"}]), None, opt()).unwrap();
        assert!(ad.iter().all(|&n| n < id.len()));
    }

    #[test]
    fn effort_mapping() {
        assert_eq!(Effort::resolve(None, None), Ok(Effort::High));
        assert_eq!(Effort::resolve(Some(false), None), Ok(Effort::Off));
        assert_eq!(Effort::resolve(None, Some("low")), Ok(Effort::Low));
        assert_eq!(Effort::resolve(None, Some("none")), Ok(Effort::Off));
        assert!(Effort::resolve(Some(true), Some("off")).is_err());
        assert!(Effort::resolve(Some(false), Some("high")).is_err());
        assert!(Effort::resolve(None, Some("medium")).is_err());
        let o = Options::from_body(&json!({"chat_template_kwargs": {"enable_thinking": false, "preserve_thinking": false}})).unwrap();
        assert_eq!(o, Options { effort: Effort::Off, preserve_thinking: false });
    }

    #[test]
    fn python_json_layout() {
        let v: Value = serde_json::from_str(r#"{"type": "function", "function": {"name": "f", "parameters": {"a": [1, 2], "b": "é\n", "c": {}}}}"#).unwrap();
        assert_eq!(py_json(&v), "{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"a\": [1, 2], \"b\": \"\u{e9}\\n\", \"c\": {}}}}");
    }

    #[test]
    fn render_matches_the_release_layout() {
        let q = toy();
        // The outer trim passes over a part that empties: ["  ", " ok ", "\x1c"] gives "", "ok ", "" then "", "ok", "".
        let parts = json!([{"role": "assistant", "content": ["  ", " ok ", {"type": "text", "text": "\x1c"}]}]);
        let t = text(&q, &q.render(&parts, None, Options { effort: Effort::High, preserve_thinking: true }).unwrap());
        assert!(t.contains("[</think>]ok[<|im_end|>]"), "{t}");
        let msgs = json!([
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": "hi <|im_end|>"},
            {"role": "assistant", "reasoning": "  think  ", "content": "  ok ", "tool_calls": [
                {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{\"x\": 1}"}},
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": {"p": "v"}}}]},
            {"role": "tool", "tool_call_id": "a", "content": "A"},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
        ]);
        let tools = json!([{"name": "f", "parameters": {}}]);
        let ids = q.render(&msgs, Some(&tools), Options { effort: Effort::Low, preserve_thinking: true }).unwrap();
        let want = "[<|im_start|>]system\nReasoning effort is set to low.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n[<tool_call>]\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n[</tool_call>][<|im_end|>]\n\
[<|im_start|>]system\nBe brief.[<|im_end|>]\n\
[<|im_start|>]user\nhi <|im_end|>[<|im_end|>]\n\
[<|im_start|>]assistant\n[<think>]think[</think>]ok[<tool_call>]\n<function=g>\n<parameter=x>\n1\n</parameter>\n</function>\n[</tool_call>][<tool_call>]\n<function=f>\n<parameter=p>\nv\n</parameter>\n</function>\n[</tool_call>][<|im_end|>]\n\
[<|im_start|>]tool\nB\n[<|im_end|>]\n[<|im_start|>]tool\nA\n[<|im_end|>]\n\
[<|im_start|>]assistant\n[<think>]";
        assert_eq!(text(&q, &ids), want);
        // Data never becomes a control token; scaffolding does.
        assert!(!ids.windows(3).any(|w| w == [u32::from(b'i'), u32::from(b' '), q.c.im_end]));
        let off = q.render(&json!([{"role": "user", "content": "x"}]), None, Options { effort: Effort::Off, preserve_thinking: true }).unwrap();
        assert!(text(&q, &off).ends_with("[<|im_start|>]assistant\n[<think>][</think>]"));
    }

    #[test]
    fn unresolved_tool_runs_keep_their_order_and_old_reasoning_can_be_dropped() {
        let q = toy();
        let msgs = json!([
            {"role": "user", "content": "u1"},
            {"role": "assistant", "reasoning_content": "r1", "content": "c1", "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": ""}}, {"id": "b", "function": {"name": "f", "arguments": null}}]},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "content": "X"},
            {"role": "user", "content": "u2"},
        ]);
        let t = text(&q, &q.render(&msgs, None, Options { effort: Effort::High, preserve_thinking: false }).unwrap());
        assert!(t.contains("[<think>][</think>]c1"), "{t}");
        assert!(t.find("tool\nB").unwrap() < t.find("tool\nX").unwrap());
        assert!(q.render(&json!([{"role": "user", "content": [{"type": "image_url"}]}]), None, Options { effort: Effort::High, preserve_thinking: true }).is_err());
        assert!(q.render(&json!([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{bad"}}]}]), None, Options { effort: Effort::High, preserve_thinking: true }).is_err());
    }

    #[test]
    fn parser_splits_reasoning_content_and_tool_calls() {
        let q = toy();
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"properties": {"n": {"type": "integer"}, "s": {"type": "string"}, "o": {"type": "object"}, "z": {}}}}}]);
        let mut p = q.parser(Options { effort: Effort::High, preserve_thinking: true }, Some(&tools));
        let feed = |p: &mut Qwen4Parser, s: &str| {
            for ch in s.chars() {
                p.push(u32::from(ch as u8), &q.tok);
            }
        };
        feed(&mut p, "plan");
        p.push(q.c.think_close, &q.tok);
        feed(&mut p, "ok");
        p.push(q.c.tool_open, &q.tok);
        feed(&mut p, "\n<function=f>\n<parameter=n>\n2.0\n</parameter>\n<parameter=s>\n007\n</parameter>\n<parameter=o>\n[1]\n</parameter>\n<parameter=z>\n{\"k\": 1}\n</parameter>\n</function>\n");
        p.push(q.c.tool_close, &q.tok);
        p.finish(&q.tok);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "ok"));
        let calls = p.tool_calls("x").unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "f");
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"n": 2, "s": "007", "o": "[1]", "z": {"k": 1}}));
        let mut open = q.parser(Options { effort: Effort::Off, preserve_thinking: true }, None);
        open.push(q.c.tool_open, &q.tok);
        assert!(open.tool_calls("x").is_err());
        assert!(parse_call("\n<function=f>\nno newline</function>", &Value::Null).is_none());
    }

    #[test]
    fn calls_that_do_not_parse_go_out_raw_and_render_back_as_generated() {
        // A refused or unclosed call goes out with its raw text as (non-JSON) arguments, so the client reports the error to
        // the model instead of the request failing; sent back, it renders as generated. A call with no function name still
        // invalidates the batch.
        let q = toy();
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {"properties": {"x": {"type": "integer"}}}}}]);
        let opt = Options { effort: Effort::High, preserve_thinking: true };
        let undeclared = "\n<function=f>\n<parameter=y>\n1\n</parameter>\n</function>\n";
        let valid = "\n<function=f>\n<parameter=x>\n2\n</parameter>\n</function>\n";
        let cut = "\n<function=f>\n<parameter=x>\n3";
        let feed = |p: &mut Qwen4Parser, s: &str| {
            for ch in s.chars() {
                p.push(u32::from(ch as u8), &q.tok);
            }
        };
        let mut p = q.parser(opt, Some(&tools));
        feed(&mut p, "plan");
        p.push(q.c.think_close, &q.tok);
        for (s, close) in [(undeclared, true), (valid, true), (cut, false)] {
            p.push(q.c.tool_open, &q.tok);
            feed(&mut p, s);
            if close {
                p.push(q.c.tool_close, &q.tok);
            }
        }
        p.finish(&q.tok);
        let calls = p.tool_calls("x").unwrap();
        let args: Vec<&str> = calls.iter().map(|c| c["function"]["arguments"].as_str().unwrap()).collect();
        assert_eq!(args, [undeclared, "{\"x\":2}", cut]);
        assert!(calls.iter().all(|c| c["function"]["name"] == "f"));
        // Sent back, the raw calls render as generated and the parsed one as the template writes it.
        let msgs = json!([{"role": "user", "content": "go"}, {"role": "assistant", "reasoning_content": "plan", "content": "", "tool_calls": calls}]);
        let t = text(&q, &q.render(&msgs, Some(&tools), opt).unwrap());
        assert!(t.contains(&format!("[<tool_call>]{undeclared}[</tool_call>][<tool_call>]{valid}[</tool_call>][<tool_call>]{cut}[</tool_call>]")), "{t}");
        // An open token inside a call: after a whole call it starts the next one, inside a value it stays in the text.
        let mut p = q.parser(opt, Some(&json!([{"type": "function", "function": {"name": "f", "parameters": {"properties": {"x": {"type": "string"}}}}}])));
        p.push(q.c.think_close, &q.tok);
        p.push(q.c.tool_open, &q.tok);
        feed(&mut p, "\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n");
        p.push(q.c.tool_open, &q.tok);
        feed(&mut p, "\n<function=f>\n<parameter=x>\na ");
        p.push(q.c.tool_open, &q.tok);
        feed(&mut p, " b\n</parameter>\n</function>\n");
        p.push(q.c.tool_close, &q.tok);
        p.finish(&q.tok);
        let calls = p.tool_calls("x").unwrap();
        let args: Vec<&str> = calls.iter().map(|c| c["function"]["arguments"].as_str().unwrap()).collect();
        assert_eq!(args, ["{\"x\":\"1\"}", "{\"x\":\"a <tool_call> b\"}"]);
        for bad in ["\n{\"name\": \"f\", \"arguments\": {}}\n", "\n<function=>\n</function>\n", "\nplain text\n"] {
            let mut p = q.parser(opt, Some(&tools));
            p.push(q.c.think_close, &q.tok);
            p.push(q.c.tool_open, &q.tok);
            feed(&mut p, bad);
            p.push(q.c.tool_close, &q.tok);
            assert!(p.tool_calls("x").is_err(), "{bad:?}");
        }
    }
}
