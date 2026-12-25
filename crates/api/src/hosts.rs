// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! The names this server is addressed by. A web page can point a name of its own at this server's address (DNS rebinding) and is then of
//! the same origin with it, past the CORS allowlist: a request that names another host is refused.

use std::net::IpAddr;

/// The names taken in a `Host` header beside `localhost` and addresses, which no page can rebind.
#[derive(Default)]
pub(crate) struct Hosts {
    names: Vec<String>,
    any: bool,
}

impl Hosts {
    /// The address to listen on (it may be a name), `--allowed-host` and the comma-separated `ASTRAL_ALLOWED_HOSTS`; `*` takes any.
    pub(crate) fn new(listen: &str, configured: &[String]) -> Self {
        let env = astral_core::settings::var("ASTRAL_ALLOWED_HOSTS").ok();
        let given = configured.iter().chain(&env).flat_map(|v| v.split(',')).chain([listen]);
        let names: Vec<String> = given.map(|n| name(n.trim()).to_string()).filter(|n| !n.is_empty()).collect();
        Hosts { any: names.iter().any(|n| n == "*"), names }
    }

    #[cfg(test)]
    pub(crate) fn any() -> Self {
        Hosts { names: Vec::new(), any: true }
    }

    /// Whether a request with this `Host` header is for this server. A browser always sends one.
    pub(crate) fn takes(&self, host: Option<&str>) -> bool {
        let Some(h) = host.map(name) else { return true };
        self.any || h.eq_ignore_ascii_case("localhost") || h.trim_matches(['[', ']']).parse::<IpAddr>().is_ok() || self.names.iter().any(|n| n.eq_ignore_ascii_case(h))
    }
}

/// A host without its port and the dot a full name may end with.
fn name(host: &str) -> &str {
    let h = match host.rsplit_once(':') {
        Some((h, port)) if port.bytes().all(|b| b.is_ascii_digit()) && (h.ends_with(']') || !h.contains(':')) => h,
        _ => host,
    };
    h.strip_suffix('.').unwrap_or(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_this_servers_names_are_taken() {
        let h = Hosts::new("gpu-box", &["llm.example.com, other.example".into()]);
        for ok in ["localhost", "LocalHost:8000", "127.0.0.1:8000", "10.1.2.3", "[::1]:8000", "[fe80::1]", "gpu-box:8000", "llm.example.com.", "Other.Example:443"] {
            assert!(h.takes(Some(ok)), "{ok}");
        }
        for bad in ["evil.example", "evil.example:8000", "127.0.0.1.evil.example", "localhost.evil.example", "", "llm.example.com.evil.example:80", "[::1].evil.example"] {
            assert!(!h.takes(Some(bad)), "{bad}");
        }
        // No header (HTTP/1.0): not a browser.
        assert!(h.takes(None));
        assert!(Hosts::new("0.0.0.0", &["*".into()]).takes(Some("evil.example")));
        assert!(!Hosts::new("0.0.0.0", &[]).takes(Some("evil.example")));
    }
}
