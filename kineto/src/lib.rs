//! Kineto output logger that writes PADOC artifacts.
//!
//! The C++ half (`logger.cc`) is registered with Kineto for the `padoc://`
//! protocol. When a profile is saved to such a URL, Kineto replays its
//! in-memory activities into that logger, which describes each Chrome trace
//! record it would have written and hands it to the session defined here.
//! No JSON trace is produced.

use std::ffi::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use padoc::online::{OnlineCompressor, OnlineEvent};

static ZSTD_LEVEL: AtomicI32 = AtomicI32::new(3);
/// Stream events in the artifact most recently written by this process.
static LAST_EVENT_COUNT: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PadocStr {
    ptr: *const c_char,
    len: usize,
}

impl PadocStr {
    /// # Safety
    /// `ptr` must be null or valid for `len` bytes for the duration of the call.
    unsafe fn get(self) -> Option<String> {
        if self.ptr.is_null() {
            return None;
        }
        let bytes = std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.len);
        Some(String::from_utf8_lossy(bytes).into_owned())
    }
}

#[repr(C)]
pub struct PadocEvent {
    ph: u8,
    has_dur: u8,
    has_id: u8,
    pid_is_str: u8,
    tid_is_str: u8,
    ts_ns: i64,
    dur_ns: i64,
    pid: i64,
    tid: i64,
    id: i64,
    name: PadocStr,
    cat: PadocStr,
    pid_str: PadocStr,
    tid_str: PadocStr,
    args: PadocStr,
    bp: PadocStr,
    s: PadocStr,
}

pub struct PadocSession {
    output: PathBuf,
    compressor: Option<OnlineCompressor>,
    error: Option<String>,
}

fn default_rank(output: &Path) -> String {
    let name = output
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("0");
    name.strip_suffix(".padoc").unwrap_or(name).to_owned()
}

impl PadocSession {
    fn fail(&mut self, message: String) {
        if self.error.is_none() {
            self.error = Some(message);
        }
    }

    /// # Safety
    /// Every string in `event` must satisfy [`PadocStr::get`].
    unsafe fn push(&mut self, event: &PadocEvent) {
        let name = event.name.get().unwrap_or_default();
        let args = match event.args.get() {
            Some(body) if !body.trim().is_empty() => {
                match serde_json::from_str(&format!("{{{body}}}")) {
                    Ok(map) => Some(map),
                    Err(error) => {
                        self.fail(format!("event {name:?} has invalid args JSON: {error}"));
                        return;
                    }
                }
            }
            _ => None,
        };
        // A Chrome trace file would carry these as JSON; apply the conversions
        // PADOC's file parser applies to them.
        let pid = if event.pid_is_str != 0 {
            event
                .pid_str
                .get()
                .and_then(|pid| pid.parse().ok())
                .unwrap_or(0)
        } else {
            event.pid
        };
        let tid = if event.tid_is_str != 0 {
            event.tid_str.get().unwrap_or_default()
        } else {
            event.tid.to_string()
        };
        let record = OnlineEvent {
            ph: event.ph,
            name,
            cat: event.cat.get(),
            ts: event.ts_ns / 1000,
            dur: (event.has_dur != 0).then_some(event.dur_ns / 1000),
            pid,
            tid,
            args,
            id: (event.has_id != 0).then_some(event.id),
            bp: event.bp.get(),
            s: event.s.get(),
        };
        if let Some(compressor) = self.compressor.as_mut() {
            compressor.push(record);
        }
    }

    fn finish(&mut self) -> Result<(), String> {
        let compressor = self
            .compressor
            .take()
            .ok_or_else(|| "PADOC session was already finished".to_string())?;
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        let events = compressor.event_count() as u64;
        let compressed = compressor.finish().map_err(|e| e.to_string())?;
        compressed
            .write_to_path(&self.output, ZSTD_LEVEL.load(Ordering::Relaxed))
            .map_err(|e| format!("write {}: {e}", self.output.display()))?;
        LAST_EVENT_COUNT.store(events, Ordering::Relaxed);
        Ok(())
    }
}

/// Run `body` so that a Rust panic never unwinds into C++.
fn guarded<T>(fallback: T, body: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(fallback)
}

/// # Safety
/// `path` must satisfy [`PadocStr::get`].
#[no_mangle]
pub unsafe extern "C" fn padoc_kineto_session_new(path: PadocStr) -> *mut PadocSession {
    guarded(std::ptr::null_mut(), || {
        let output = PathBuf::from(path.get().unwrap_or_default());
        let compressor = OnlineCompressor::new(default_rank(&output));
        Box::into_raw(Box::new(PadocSession {
            output,
            compressor: Some(compressor),
            error: None,
        }))
    })
}

/// # Safety
/// `session` must be null or a live pointer from `padoc_kineto_session_new`.
#[no_mangle]
pub unsafe extern "C" fn padoc_kineto_session_free(session: *mut PadocSession) {
    if !session.is_null() {
        guarded((), || drop(Box::from_raw(session)));
    }
}

/// # Safety
/// `session` must be live; the strings must satisfy [`PadocStr::get`].
#[no_mangle]
pub unsafe extern "C" fn padoc_kineto_session_metadata(
    session: *mut PadocSession,
    key: PadocStr,
    value: PadocStr,
) {
    let Some(session) = session.as_mut() else {
        return;
    };
    guarded((), || {
        if key.get().as_deref() != Some("distributedInfo") {
            return;
        }
        // Same rank rule as PADOC's Chrome trace parser.
        let rank = value
            .get()
            .and_then(|value| serde_json::from_str::<serde_json::Value>(&value).ok())
            .and_then(|info| {
                let rank = info.get("rank")?;
                rank.as_i64()
                    .map(|rank| rank.to_string())
                    .or_else(|| rank.as_str().map(str::to_owned))
            });
        if let (Some(rank), Some(compressor)) = (rank, session.compressor.as_mut()) {
            compressor.set_rank(rank);
        }
    })
}

/// # Safety
/// `session` must be live; `rank` must satisfy [`PadocStr::get`].
#[no_mangle]
pub unsafe extern "C" fn padoc_kineto_session_set_rank(session: *mut PadocSession, rank: PadocStr) {
    let Some(session) = session.as_mut() else {
        return;
    };
    guarded((), || {
        if let (Some(rank), Some(compressor)) = (rank.get(), session.compressor.as_mut()) {
            compressor.set_rank(rank);
        }
    })
}

/// # Safety
/// `session` must be live and `event` must point to a valid [`PadocEvent`].
#[no_mangle]
pub unsafe extern "C" fn padoc_kineto_session_push(
    session: *mut PadocSession,
    event: *const PadocEvent,
) {
    let (Some(session), Some(event)) = (session.as_mut(), event.as_ref()) else {
        return;
    };
    if catch_unwind(AssertUnwindSafe(|| session.push(event))).is_err() {
        session.fail("PADOC panicked while recording an event".into());
    }
}

/// # Safety
/// `session` must be live; `error` must be null or valid for
/// `error_capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn padoc_kineto_session_finish(
    session: *mut PadocSession,
    error: *mut c_char,
    error_capacity: usize,
) -> i32 {
    let Some(session) = session.as_mut() else {
        return 1;
    };
    let result = catch_unwind(AssertUnwindSafe(|| session.finish()))
        .unwrap_or_else(|_| Err("PADOC panicked while writing the artifact".into()));
    let Err(message) = result else {
        return 0;
    };
    if !error.is_null() && error_capacity > 0 {
        let bytes = message.as_bytes();
        let n = bytes.len().min(error_capacity - 1);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), error.cast::<u8>(), n);
        *error.add(n) = 0;
    }
    1
}

extern "C" {
    fn padoc_kineto_register_logger();
    fn padoc_kineto_op_counter_start();
    fn padoc_kineto_op_counter_stop();
    fn padoc_kineto_op_counter_read() -> u64;
}

/// Start counting framework operations process-wide. Idempotent.
#[no_mangle]
pub extern "C" fn padoc_kineto_ops_start() {
    // SAFETY: the C++ side serializes registration of its callback.
    unsafe { padoc_kineto_op_counter_start() }
}

/// Stop counting framework operations. Idempotent.
#[no_mangle]
pub extern "C" fn padoc_kineto_ops_stop() {
    // SAFETY: as for `padoc_kineto_ops_start`.
    unsafe { padoc_kineto_op_counter_stop() }
}

/// Operations counted so far. Never resets; take differences.
#[no_mangle]
pub extern "C" fn padoc_kineto_ops_read() -> u64 {
    // SAFETY: reads an atomic.
    unsafe { padoc_kineto_op_counter_read() }
}

/// Register the `padoc://` protocol with the Kineto instance in this process.
#[no_mangle]
pub extern "C" fn padoc_kineto_register() {
    // SAFETY: the C++ side only records a factory in Kineto's registry.
    unsafe { padoc_kineto_register_logger() }
}

/// Set the zstd level used for artifacts written after this call.
#[no_mangle]
pub extern "C" fn padoc_kineto_set_zstd_level(level: i32) {
    ZSTD_LEVEL.store(level.clamp(-7, 22), Ordering::Relaxed);
}

/// Stream events in the artifact most recently written by this process.
#[no_mangle]
pub extern "C" fn padoc_kineto_last_event_count() -> u64 {
    LAST_EVENT_COUNT.load(Ordering::Relaxed)
}
