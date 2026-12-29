// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Synthetic Minds LTD
//! Graceful shutdown: what the signal handler, the accept loop and the engine share.

use super::*;

/// Default graceful-shutdown drain budget when neither `--shutdown-timeout` nor
/// `ASTRAL_SHUTDOWN_TIMEOUT_SECONDS` is set.
pub const DEFAULT_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(30);

/// Resolves the graceful shutdown timeout: CLI flag override, then
/// `ASTRAL_SHUTDOWN_TIMEOUT_SECONDS`, then [`DEFAULT_SHUTDOWN_TIMEOUT`].
pub fn resolve_shutdown_timeout(cli_override: Option<Duration>) -> Result<Duration> {
    let duration = match cli_override {
        Some(d) => d,
        None => match astral_core::settings::var("ASTRAL_SHUTDOWN_TIMEOUT_SECONDS") {
            Ok(v) => Duration::from_secs(v.parse::<u64>().map_err(|_| AstralError::Invalid(format!("ASTRAL_SHUTDOWN_TIMEOUT_SECONDS={v}: expected positive seconds")))?),
            Err(_) => DEFAULT_SHUTDOWN_TIMEOUT,
        },
    };
    if duration.is_zero() || Instant::now().checked_add(duration).is_none() {
        return Err(AstralError::Invalid("shutdown timeout is zero or exceeds the clock range".into()));
    }
    Ok(duration)
}

pub(super) struct ShutdownTarget {
    pub(super) engine: Option<Arc<Engine>>,
    pub(super) wake: Option<SocketAddr>,
}

/// Coordinates signal-driven graceful shutdown between the process signal handler,
/// the blocking TCP accept loop, and the engine drain state.
pub struct Shutdown {
    pub(super) stop: Arc<AtomicBool>,
    pub(super) target: Mutex<ShutdownTarget>,
}

impl std::fmt::Debug for Shutdown {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shutdown").field("requested", &self.is_requested()).finish()
    }
}

impl Shutdown {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { stop: Arc::new(AtomicBool::new(false)), target: Mutex::new(ShutdownTarget { engine: None, wake: None }) })
    }

    pub fn is_requested(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Whether a listener and engine are attached and can drain admitted work.
    pub fn is_serving(&self) -> bool {
        self.target.lock().unwrap().engine.is_some()
    }

    pub(crate) fn stop_flag(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }

    /// Triggers graceful shutdown. Returns `true` on the first call and `false` on
    /// subsequent calls so a second signal can force an immediate exit.
    pub fn trigger(&self) -> bool {
        let first = !self.stop.swap(true, Ordering::SeqCst);
        if first {
            let (engine, wake) = {
                let target = self.target.lock().unwrap();
                (target.engine.clone(), target.wake)
            };
            if let Some(engine) = engine {
                engine.begin_drain();
            }
            if let Some(addr) = wake {
                let _ = TcpStream::connect_timeout(&addr, Duration::from_millis(200));
            }
        }
        first
    }

    pub(super) fn attach(&self, engine: Arc<Engine>, wake: SocketAddr) {
        let mut target = self.target.lock().unwrap();
        target.engine = Some(engine.clone());
        target.wake = Some(wake);
        let already = self.stop.load(Ordering::Acquire);
        drop(target);
        if already {
            engine.begin_drain();
        }
    }

    pub(super) fn detach(&self) {
        let mut target = self.target.lock().unwrap();
        target.engine = None;
        target.wake = None;
    }
}

pub(super) fn wake_addr(addr: SocketAddr) -> SocketAddr {
    match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), addr.port()),
        IpAddr::V6(ip) if ip.is_unspecified() => SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), addr.port()),
        _ => addr,
    }
}
