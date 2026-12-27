// SPDX-License-Identifier: Apache-2.0
//! What a client may hold or make the server do: request bodies in memory, tokenisations at once, requests of one client,
//! the output of one request. Each has a setting (docs/configuration/environment_variables.md).

use std::collections::HashMap;
use std::hash::Hash;
use std::net::IpAddr;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// The error of a prompt that cannot fit the context, found before all of it was tokenised.
pub(crate) const TOO_LONG: &str = "the prompt exceeds the context window";
/// How many contexts of ids a request that only counts tokens (/tokenize) may reach.
pub(crate) const COUNT_TIMES: usize = 16;
/// How long a request waits for its turn to tokenise.
pub(crate) const TURN_TIME: Duration = Duration::from_secs(30);
/// Largest request body without a setting: far beyond a 200K-token history as JSON.
pub(crate) const MAX_BODY: usize = 8 << 20;
const BODIES: usize = 64 << 20;

pub(crate) struct Limits {
    /// Largest request body (`ASTRAL_MAX_BODY_MIB`).
    pub(crate) max_body: usize,
    /// Bytes of all request bodies read or parsed at once (`ASTRAL_BODIES_MIB`).
    pub(crate) bodies: Arc<Room>,
    /// Prompts tokenised at once (`ASTRAL_TOKENIZERS`).
    pub(crate) tokenizers: Turns,
    /// Most output tokens of a request (`ASTRAL_MAX_OUTPUT_TOKENS`; none without it).
    pub(crate) max_output: usize,
    /// Longest time from a request's first token to its end (`ASTRAL_MAX_REQUEST_SECONDS`; none without it).
    pub(crate) time: Option<Duration>,
    /// Whether `ignore_eos` is taken (`ASTRAL_IGNORE_EOS=0`: refused).
    pub(crate) ignore_eos: bool,
    /// Requests of one client, by its address (or `Authorization` header with `ASTRAL_TRUST_AUTH_CLIENT_KEY=1`) (`ASTRAL_CLIENT_REQUESTS`; none without it).
    pub(crate) client_requests: Tally<u64>,
    /// Whether `ASTRAL_CLIENT_REQUESTS` trusts the `Authorization` header hash to distinguish clients (`ASTRAL_TRUST_AUTH_CLIENT_KEY=1`).
    pub(crate) trust_auth_client_key: bool,
    /// Connections of one address still sending their request (`ASTRAL_CLIENT_READS`; none without it).
    pub(crate) client_reads: Tally<IpAddr>,
}

impl Default for Limits {
    fn default() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self {
            max_body: MAX_BODY,
            bodies: Room::new(BODIES),
            tokenizers: Turns::new((cores / 2).max(1)),
            max_output: usize::MAX,
            time: None,
            ignore_eos: true,
            client_requests: Tally::new(usize::MAX),
            trust_auth_client_key: false,
            client_reads: Tally::new(usize::MAX),
        }
    }
}

impl Limits {
    pub(crate) fn from_env() -> Result<Self, String> {
        let num = |k: &str| match astral_core::settings::var(k) {
            Ok(v) => v.parse::<usize>().ok().filter(|&n| n >= 1).map(Some).ok_or(format!("{k}={v}: a positive integer")),
            Err(_) => Ok(None),
        };
        let mut l = Self::default();
        if let Some(n) = num("ASTRAL_MAX_BODY_MIB")? {
            l.max_body = n.saturating_mul(1 << 20);
        }
        let bodies = num("ASTRAL_BODIES_MIB")?.map_or(BODIES, |n| n.saturating_mul(1 << 20));
        // One body of the largest size always has room.
        l.bodies = Room::new(bodies.max(l.max_body));
        if let Some(n) = num("ASTRAL_TOKENIZERS")? {
            l.tokenizers = Turns::new(n);
        }
        l.max_output = num("ASTRAL_MAX_OUTPUT_TOKENS")?.unwrap_or(usize::MAX);
        l.time = num("ASTRAL_MAX_REQUEST_SECONDS")?.map(|n| Duration::from_secs(n as u64));
        l.ignore_eos = astral_core::settings::var_os("ASTRAL_IGNORE_EOS").is_none_or(|v| v != "0");
        l.client_requests = Tally::new(num("ASTRAL_CLIENT_REQUESTS")?.unwrap_or(usize::MAX));
        l.trust_auth_client_key = astral_core::settings::var_os("ASTRAL_TRUST_AUTH_CLIENT_KEY").is_some_and(|v| v == "1");
        l.client_reads = Tally::new(num("ASTRAL_CLIENT_READS")?.unwrap_or(usize::MAX));
        Ok(l)
    }
}

/// A shared amount of bytes.
pub(crate) struct Room {
    left: Mutex<usize>,
}

/// Bytes taken from a [`Room`], given back when dropped.
pub(crate) struct Taken {
    room: Arc<Room>,
    bytes: usize,
}

impl Room {
    pub(crate) fn new(bytes: usize) -> Arc<Self> {
        Arc::new(Self { left: Mutex::new(bytes) })
    }

    pub(crate) fn take(self: &Arc<Self>, bytes: usize) -> Option<Taken> {
        let mut left = self.left.lock().unwrap();
        *left = left.checked_sub(bytes)?;
        Some(Taken { room: self.clone(), bytes })
    }

    #[cfg(test)]
    pub(crate) fn left(&self) -> usize {
        *self.left.lock().unwrap()
    }
}

impl Taken {
    /// Reserves `bytes` more from the same [`Room`], returning `false` if there is not enough room left.
    pub(crate) fn take_more(&mut self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        let mut left = self.room.left.lock().unwrap();
        let Some(next) = left.checked_sub(bytes) else { return false };
        *left = next;
        self.bytes += bytes;
        true
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        *self.room.left.lock().unwrap() += self.bytes;
    }
}

/// So many at once, the others wait.
pub(crate) struct Turns {
    left: Mutex<usize>,
    freed: Condvar,
}

pub(crate) struct Turn<'a>(&'a Turns);

impl Turns {
    pub(crate) fn new(n: usize) -> Self {
        Self { left: Mutex::new(n), freed: Condvar::new() }
    }

    /// A turn, waiting at most `wait` for it.
    pub(crate) fn take(&self, wait: Duration) -> Option<Turn<'_>> {
        let left = self.left.lock().unwrap();
        let (mut left, _) = self.freed.wait_timeout_while(left, wait, |l| *l == 0).unwrap();
        *left = left.checked_sub(1)?;
        Some(Turn(self))
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        *self.0.left.lock().unwrap() += 1;
        self.0.freed.notify_one();
    }
}

/// How many each key holds, at most `limit`.
pub(crate) struct Tally<K> {
    held: Arc<Mutex<HashMap<K, usize>>>,
    limit: usize,
}

pub(crate) struct Counted<K: Hash + Eq> {
    held: Arc<Mutex<HashMap<K, usize>>>,
    key: K,
}

impl<K: Hash + Eq + Copy> Tally<K> {
    pub(crate) fn new(limit: usize) -> Self {
        Self { held: Arc::default(), limit }
    }

    pub(crate) fn held(&self) -> usize {
        self.held.lock().unwrap().values().sum()
    }

    pub(crate) fn take(&self, key: K) -> Option<Counted<K>> {
        let mut held = self.held.lock().unwrap();
        let n = held.entry(key).or_insert(0);
        if *n >= self.limit {
            return None;
        }
        *n += 1;
        Some(Counted { held: self.held.clone(), key })
    }
}

impl<K: Hash + Eq> Drop for Counted<K> {
    fn drop(&mut self) {
        let mut held = self.held.lock().unwrap();
        if let Some(n) = held.get_mut(&self.key) {
            *n -= 1;
            if *n == 0 {
                held.remove(&self.key);
            }
        }
    }
}

/// The most a prompt may become, checked while it is rendered so that one past the context is not tokenised to its end.
#[derive(Clone, Copy)]
pub(crate) struct Cap {
    ids: usize,
    /// Bytes of text one id can stand for at most.
    bytes: usize,
}

impl Cap {
    pub(crate) const NONE: Self = Self { ids: usize::MAX, bytes: 1 };

    pub(crate) fn new(tok: &tokenizers::Tokenizer, context: usize) -> Self {
        // A token's text has at least as many bytes in the vocabulary as it stands for; the normaliser (NFC) may shorten the
        // text first, by less than four times.
        let longest = tok.get_vocab(true).keys().map(String::len).max().unwrap_or(1);
        Self { ids: context, bytes: longest.max(1) * 4 }
    }

    /// Whether `text` more bytes may still fit after `ids` ids; `counting`: for a request that only counts them.
    pub(crate) fn check(&self, ids: usize, text: usize, counting: bool) -> Result<(), String> {
        let max = self.max(counting);
        if ids > max || text > (max - ids).saturating_mul(self.bytes) {
            Err(TOO_LONG.into())
        } else {
            Ok(())
        }
    }

    pub(crate) fn max(&self, counting: bool) -> usize {
        self.ids.saturating_mul(if counting { COUNT_TIMES } else { 1 })
    }
}

/// `text` cut to at most `max` bytes: what an error message repeats of a request.
pub(crate) fn short(mut text: String, max: usize) -> String {
    if text.len() > max {
        text.truncate(text.floor_char_boundary(max));
        text.push('…');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_turns_and_tallies_come_back() {
        let room = Room::new(10);
        let a = room.take(6).unwrap();
        assert!(room.take(5).is_none());
        let b = room.take(4).unwrap();
        assert_eq!(room.left(), 0);
        drop((a, b));
        assert_eq!(room.left(), 10);

        let turns = Turns::new(1);
        let t = turns.take(Duration::ZERO).unwrap();
        assert!(turns.take(Duration::from_millis(10)).is_none());
        std::thread::scope(|s| {
            let waiting = s.spawn(|| turns.take(Duration::from_secs(5)).is_some());
            std::thread::sleep(Duration::from_millis(20));
            drop(t);
            assert!(waiting.join().unwrap());
        });
        assert!(turns.take(Duration::ZERO).is_some());

        let tally = Tally::new(2);
        let held = (tally.take(1u64).unwrap(), tally.take(1).unwrap());
        assert!(tally.take(1).is_none() && tally.take(2).is_some());
        drop(held);
        assert!(tally.take(1).is_some());
        assert!(tally.held.lock().unwrap().is_empty(), "a key without holders is forgotten");
    }

    #[test]
    fn a_cap_refuses_only_what_cannot_fit() {
        let cap = Cap { ids: 10, bytes: 8 };
        assert!(cap.check(0, 80, false).is_ok() && cap.check(10, 0, false).is_ok());
        assert_eq!(cap.check(0, 81, false), Err(TOO_LONG.to_string()));
        assert!(cap.check(11, 0, false).is_err() && cap.check(11, 0, true).is_ok() && cap.check(161, 0, true).is_err());
        assert!(Cap::NONE.check(usize::MAX, 0, true).is_ok() && Cap::NONE.check(5, 1 << 40, false).is_ok());
    }

    #[test]
    fn short_cuts_at_a_character() {
        assert_eq!(short("abc".into(), 3), "abc");
        assert_eq!(short("aéb".into(), 2), "a…");
    }

    #[test]
    fn chunk_reservations_are_released_after_refusal() {
        let room = Room::new(10);
        let mut body = room.take(0).unwrap();
        assert!(body.take_more(6));
        assert!(!body.take_more(5));
        assert_eq!(room.left(), 4);
        assert!(body.take_more(4));
        assert_eq!(room.left(), 0);
        drop(body);
        assert_eq!(room.left(), 10);
    }

    #[test]
    fn default_limits_do_not_trust_auth_client_key() {
        assert!(!Limits::default().trust_auth_client_key);
    }
}
