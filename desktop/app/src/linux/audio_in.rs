// SPDX-License-Identifier: GPL-3.0-or-later
//! Linux microphone capture as 16-bit mono PCM via PipeWire, PulseAudio,
//! or ALSA. Used for QUIC call audio uplink.

use std::{
    io::Read,
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

/// Why the microphone can't be recorded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MicError {
    /// No usable capture backend or microphone could be started.
    Missing,
    /// Something else, as the capture backend said it.
    Other(String),
}

impl std::fmt::Display for MicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MicError::Missing => f.write_str("no microphone or supported audio capture backend"),
            MicError::Other(e) => f.write_str(e),
        }
    }
}

/// Linux audio servers expose microphone access through the logged-in user's
/// PipeWire/PulseAudio session; there is no separate desktop-app privacy prompt.
pub fn request_access() -> Result<(), MicError> {
    Ok(())
}

/// Starts a capture process. PipeWire is preferred, followed by the
/// PulseAudio-compatible interface and finally the ALSA default device.
fn spawn_capture(device: Option<&str>, rate: u32) -> Result<Child, MicError> {
    let device = device.map(str::trim).filter(|s| {
        !s.is_empty() && *s != "default" && !s.starts_with('-') && !s.chars().any(char::is_control)
    });
    let rate = rate.to_string();
    let mut errors = Vec::new();

    // pw-record writes raw PCM to stdout when its destination is "-".
    let mut pw = Command::new("pw-record");
    pw.args(["--raw", "--format=s16", &format!("--rate={rate}"), "--channels=1"]);
    if let Some(device) = device {
        pw.arg(format!("--target={device}"));
    }
    pw.arg("-");
    if let Some(child) = start_command(pw, "pw-record", &mut errors) {
        return Ok(child);
    }

    // parec is available with both PulseAudio and PipeWire's Pulse server.
    let mut pulse = Command::new("parec");
    pulse.args([
        "--record", "--raw", "--format=s16le", &format!("--rate={rate}"),
        "--channels=1", "--latency-msec=20",
    ]);
    if let Some(device) = device {
        pulse.arg(format!("--device={device}"));
    }
    if let Some(child) = start_command(pulse, "parec", &mut errors) {
        return Ok(child);
    }

    // ALSA is a last resort. pactl source IDs are not ALSA PCM names, so only
    // use the ALSA default when no server source was explicitly selected.
    if device.is_none() {
        let mut alsa = Command::new("arecord");
        alsa.args([
            "-q", "-t", "raw", "-f", "S16_LE", "-r", &rate, "-c", "1", "-",
        ]);
        if let Some(child) = start_command(alsa, "arecord", &mut errors) {
            return Ok(child);
        }
    }

    if errors.is_empty() {
        Err(MicError::Missing)
    } else {
        Err(MicError::Other(errors.join("; ")))
    }
}

fn start_command(mut command: Command, name: &str, errors: &mut Vec<String>) -> Option<Child> {
    match command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn() {
        Ok(mut child) => {
            // A missing sound server often makes the client exit immediately.
            // Give it a short opportunity to report that before accepting it.
            thread::sleep(Duration::from_millis(80));
            match child.try_wait() {
                Ok(None) if child.stdout.is_some() => Some(child),
                Ok(Some(status)) => {
                    errors.push(format!("{name} exited during startup ({status})"));
                    None
                }
                Err(e) => {
                    errors.push(format!("{name}: {e}"));
                    let _ = child.kill();
                    let _ = child.wait();
                    None
                }
                Ok(None) => {
                    errors.push(format!("{name} did not provide an output stream"));
                    let _ = child.kill();
                    let _ = child.wait();
                    None
                }
            }
        }
        Err(e) => {
            if e.kind() != std::io::ErrorKind::NotFound {
                errors.push(format!("{name}: {e}"));
            }
            None
        }
    }
}

/// Records the selected microphone until dropped.
pub struct Recorder {
    running: Arc<AtomicBool>,
    child: Arc<Mutex<Option<Child>>>,
    thread: Option<JoinHandle<()>>,
}

impl Recorder {
    /// Starts recording from a PulseAudio/PipeWire source name when supplied,
    /// otherwise from the system default. Delivers 20 ms chunks of signed
    /// little-endian 16-bit mono PCM on the recorder thread.
    pub fn start(
        device: Option<String>,
        rate: u32,
        mut on_pcm: impl FnMut(Vec<u8>) + Send + 'static,
    ) -> Result<Recorder, MicError> {
        if rate < 8_000 {
            return Err(MicError::Other("the sample rate must be at least 8000 Hz".into()));
        }
        let mut child = spawn_capture(device.as_deref(), rate)?;
        let stdout = child.stdout.take().ok_or_else(|| {
            let _ = child.kill();
            MicError::Other("the audio capture backend has no output stream".into())
        })?;
        let child = Arc::new(Mutex::new(Some(child)));
        let worker_child = Arc::clone(&child);
        let running = Arc::new(AtomicBool::new(true));
        let worker_running = Arc::clone(&running);
        let bytes_per_chunk = ((rate as usize / 50).max(1)) * 2;

        let thread = thread::Builder::new()
            .name("pc-mic".into())
            .spawn(move || {
                let mut reader = stdout;
                let mut pcm = vec![0u8; bytes_per_chunk];
                while worker_running.load(Ordering::Acquire) {
                    match reader.read_exact(&mut pcm) {
                        Ok(()) => on_pcm(pcm.clone()),
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(e) => {
                            if worker_running.load(Ordering::Acquire) {
                                tracing::warn!(error = %e, "Linux microphone capture ended");
                            }
                            break;
                        }
                    }
                }
                // The child is normally killed by Recorder::drop. If the
                // stream ended on its own, reap it here.
                if let Some(mut process) = worker_child.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    let _ = process.wait();
                }
            })
            .map_err(|e| {
                if let Some(mut process) = child.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    let _ = process.kill();
                    let _ = process.wait();
                }
                MicError::Other(e.to_string())
            })?;

        Ok(Recorder { running, child, thread: Some(thread) })
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        if let Some(process) = self.child.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let _ = process.kill();
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if let Some(mut process) = self.child.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = process.wait();
        }
    }
}
