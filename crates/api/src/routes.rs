// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Declarative HTTP route table for `astral-api`.
//!
//! Each route entry declares its path pattern, allowed HTTP methods, feature gate, and whether it
//! is eligible for the reserved fast-probe saturation lane. Both the normal router and the
//! `fast_only` lane resolve requests through [`ROUTES`] so `HEAD`, `405` `Allow` headers, and
//! feature-gated `404` responses stay in sync.

/// Logical endpoint handled by `astral-api`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RouteId {
    Health,
    Ready,
    Metrics,
    Drained,
    Models,
    ModelById,
    CodexModels,
    Responses,
    Completions,
    ChatCompletions,
    Tokenize,
}

/// Path matching rule for a route entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PathPattern {
    Exact(&'static str),
    /// Matches `<prefix><tail>` where `<tail>` consists of one or more non-empty `/`-separated segments.
    PrefixSegment(&'static str),
}

impl PathPattern {
    pub(crate) fn match_path(self, path: &str) -> Option<Option<&str>> {
        match self {
            Self::Exact(exact) => (path == exact).then_some(None),
            Self::PrefixSegment(prefix) => {
                let segment = path.strip_prefix(prefix)?;
                (!segment.is_empty() && segment.split('/').all(|part| !part.is_empty())).then_some(Some(segment))
            }
        }
    }
}

/// Feature or visibility gate controlling whether a route is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Gate {
    Always,
    DrainLoopback,
    Responses,
    CodexCatalog,
}

/// Declarative descriptor for a single HTTP route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RouteSpec {
    pub(crate) id: RouteId,
    pub(crate) pattern: PathPattern,
    pub(crate) methods: &'static [&'static str],
    pub(crate) fast_probe: bool,
    pub(crate) gate: Gate,
}

const GET_HEAD: &[&str] = &["GET", "HEAD"];
const POST_ONLY: &[&str] = &["POST"];

/// Single source of truth for all HTTP endpoints exposed by `astral-api`.
pub(crate) const ROUTES: &[RouteSpec] = &[
    RouteSpec { id: RouteId::Health, pattern: PathPattern::Exact("/health"), methods: GET_HEAD, fast_probe: true, gate: Gate::Always },
    RouteSpec { id: RouteId::Ready, pattern: PathPattern::Exact("/ready"), methods: GET_HEAD, fast_probe: true, gate: Gate::Always },
    RouteSpec { id: RouteId::Metrics, pattern: PathPattern::Exact("/metrics"), methods: GET_HEAD, fast_probe: true, gate: Gate::Always },
    RouteSpec { id: RouteId::Drained, pattern: PathPattern::Exact("/drained"), methods: GET_HEAD, fast_probe: false, gate: Gate::DrainLoopback },
    RouteSpec { id: RouteId::Models, pattern: PathPattern::Exact("/v1/models"), methods: GET_HEAD, fast_probe: false, gate: Gate::Always },
    RouteSpec { id: RouteId::ModelById, pattern: PathPattern::PrefixSegment("/v1/models/"), methods: GET_HEAD, fast_probe: false, gate: Gate::Always },
    RouteSpec { id: RouteId::CodexModels, pattern: PathPattern::Exact("/v1/codex/models"), methods: GET_HEAD, fast_probe: false, gate: Gate::CodexCatalog },
    RouteSpec { id: RouteId::Responses, pattern: PathPattern::Exact("/v1/responses"), methods: POST_ONLY, fast_probe: false, gate: Gate::Responses },
    RouteSpec { id: RouteId::Completions, pattern: PathPattern::Exact("/v1/completions"), methods: POST_ONLY, fast_probe: false, gate: Gate::Always },
    RouteSpec { id: RouteId::ChatCompletions, pattern: PathPattern::Exact("/v1/chat/completions"), methods: POST_ONLY, fast_probe: false, gate: Gate::Always },
    RouteSpec { id: RouteId::Tokenize, pattern: PathPattern::Exact("/tokenize"), methods: POST_ONLY, fast_probe: false, gate: Gate::Always },
];

/// Outcome of resolving `(method, path)` against [`ROUTES`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Resolution<'a> {
    Matched { spec: &'static RouteSpec, param: Option<&'a str> },
    MethodNotAllowed(&'static [&'static str]),
    Disabled(Gate),
    NotFound,
}

/// Resolves an incoming HTTP method and path against [`ROUTES`].
///
/// Inactive public feature-gated routes (`Gate::Responses`, `Gate::CodexCatalog`) return
/// [`Resolution::Disabled`], while inactive hidden routes (`Gate::DrainLoopback`) return
/// [`Resolution::NotFound`].
pub(crate) fn resolve<'a>(method: &str, path: &'a str, active: impl Fn(Gate) -> bool) -> Resolution<'a> {
    for spec in ROUTES {
        let Some(param) = spec.pattern.match_path(path) else { continue };
        if spec.gate != Gate::Always && !active(spec.gate) {
            if matches!(spec.gate, Gate::Responses | Gate::CodexCatalog) {
                return Resolution::Disabled(spec.gate);
            }
            continue;
        }
        if spec.methods.contains(&method) {
            return Resolution::Matched { spec, param };
        }
        return Resolution::MethodNotAllowed(spec.methods);
    }
    Resolution::NotFound
}

/// Whether `path` belongs to a fast-probe route (exempt from `Host` header filtering).
pub(crate) fn is_fast_probe_path(path: &str) -> bool {
    ROUTES.iter().any(|spec| spec.fast_probe && spec.pattern.match_path(path).is_some())
}

/// Percent-decodes a single URI path segment per RFC 3986 (does not treat `+` as space).
pub(crate) fn percent_decode(input: &str) -> Result<String, &'static str> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("truncated percent-encoding in model id");
            }
            let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) else {
                return Err("invalid hex digit in percent-encoded model id");
            };
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| "percent-encoded model id is not valid UTF-8")
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_static_and_parameterized_routes() {
        let all_off = |_| false;
        assert!(matches!(resolve("GET", "/health", all_off), Resolution::Matched { spec, param: None } if spec.id == RouteId::Health && spec.fast_probe));
        assert!(matches!(resolve("HEAD", "/health", all_off), Resolution::Matched { spec, param: None } if spec.id == RouteId::Health && spec.fast_probe));
        assert!(matches!(resolve("HEAD", "/ready", all_off), Resolution::Matched { spec, param: None } if spec.id == RouteId::Ready && spec.fast_probe));
        assert!(matches!(resolve("GET", "/v1/models", all_off), Resolution::Matched { spec, param: None } if spec.id == RouteId::Models));
        assert!(matches!(resolve("GET", "/v1/models/org%2Fmodel", all_off), Resolution::Matched { spec, param: Some("org%2Fmodel") } if spec.id == RouteId::ModelById));
        assert!(matches!(resolve("GET", "/v1/models/org/model", all_off), Resolution::Matched { spec, param: Some("org/model") } if spec.id == RouteId::ModelById));
        assert!(matches!(resolve("GET", "/v1/models/a/b/c", all_off), Resolution::Matched { spec, param: Some("a/b/c") } if spec.id == RouteId::ModelById));
        assert!(matches!(resolve("HEAD", "/v1/models/fixture", all_off), Resolution::Matched { spec, param: Some("fixture") } if spec.id == RouteId::ModelById));
        assert_eq!(resolve("GET", "/v1/models/", all_off), Resolution::NotFound);
        assert_eq!(resolve("GET", "/v1/models//a", all_off), Resolution::NotFound);
        assert_eq!(resolve("GET", "/v1/models/a/", all_off), Resolution::NotFound);
        assert_eq!(resolve("GET", "/v1/models/a/b/", all_off), Resolution::NotFound);
        assert_eq!(resolve("GET", "/v1/models/a//b", all_off), Resolution::NotFound);
        assert_eq!(resolve("DELETE", "/v1/models/fixture", all_off), Resolution::MethodNotAllowed(GET_HEAD));
        assert_eq!(resolve("DELETE", "/v1/models/org/model", all_off), Resolution::MethodNotAllowed(GET_HEAD));
        assert_eq!(resolve("GET", "/v1/completions", all_off), Resolution::MethodNotAllowed(POST_ONLY));
        assert_eq!(resolve("HEAD", "/v1/completions", all_off), Resolution::MethodNotAllowed(POST_ONLY));
        assert_eq!(resolve("GET", "/v1/responses", all_off), Resolution::Disabled(Gate::Responses));
        assert_eq!(resolve("POST", "/v1/responses", all_off), Resolution::Disabled(Gate::Responses));
        assert_eq!(resolve("GET", "/v1/codex/models", all_off), Resolution::Disabled(Gate::CodexCatalog));
        assert_eq!(resolve("POST", "/v1/codex/models", all_off), Resolution::Disabled(Gate::CodexCatalog));
        assert_eq!(resolve("GET", "/drained", all_off), Resolution::NotFound);
    }

    #[test]
    fn resolves_gated_routes_when_active() {
        let all_on = |_| true;
        assert!(matches!(resolve("POST", "/v1/responses", all_on), Resolution::Matched { spec, param: None } if spec.id == RouteId::Responses));
        assert_eq!(resolve("GET", "/v1/responses", all_on), Resolution::MethodNotAllowed(POST_ONLY));
        assert!(matches!(resolve("GET", "/v1/codex/models", all_on), Resolution::Matched { spec, param: None } if spec.id == RouteId::CodexModels));
        assert!(matches!(resolve("HEAD", "/v1/codex/models", all_on), Resolution::Matched { spec, param: None } if spec.id == RouteId::CodexModels));
        assert_eq!(resolve("POST", "/v1/codex/models", all_on), Resolution::MethodNotAllowed(GET_HEAD));
        assert!(matches!(resolve("HEAD", "/drained", all_on), Resolution::Matched { spec, param: None } if spec.id == RouteId::Drained));
        assert_eq!(resolve("POST", "/drained", all_on), Resolution::MethodNotAllowed(GET_HEAD));
    }

    #[test]
    fn fast_probe_paths_match_health_ready_and_metrics() {
        assert!(is_fast_probe_path("/health"));
        assert!(is_fast_probe_path("/ready"));
        assert!(is_fast_probe_path("/metrics"));
        assert!(matches!(resolve("HEAD", "/metrics", |_| false), Resolution::Matched { spec, .. } if spec.id == RouteId::Metrics));
        assert_eq!(resolve("POST", "/metrics", |_| false), Resolution::MethodNotAllowed(GET_HEAD));
        assert!(!is_fast_probe_path("/v1/models"));
        assert!(!is_fast_probe_path("/drained"));
    }

    #[test]
    fn percent_decode_handles_valid_and_malformed_inputs() {
        assert_eq!(percent_decode("inkling-2-mini"), Ok("inkling-2-mini".into()));
        assert_eq!(percent_decode("Qwen%2FQwen4-35B-A3B"), Ok("Qwen/Qwen4-35B-A3B".into()));
        assert_eq!(percent_decode("a%2fb+c%20d"), Ok("a/b+c d".into()));
        assert_eq!(percent_decode("%E2%9C%93"), Ok("✓".into()));
        assert!(percent_decode("%").is_err());
        assert!(percent_decode("abc%2").is_err());
        assert!(percent_decode("%ZZ").is_err());
        assert!(percent_decode("%FF").is_err());
    }
}
