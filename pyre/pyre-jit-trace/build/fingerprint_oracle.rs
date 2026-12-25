//! Run the extraction driver's per-crate fingerprint oracle in configuration batches.

use super::llbc_fingerprint::{FingerprintFields, parse_fingerprint_batch_fields};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct OracleRequest<'a> {
    pub crate_name: &'a str,
    pub features: String,
    pub layout_targets: String,
}

// The oracle has one environment per process. Replay each stamp's exact
// feature/layout configuration rather than borrowing a sibling's defaults.
fn request_groups(requests: &[OracleRequest<'_>]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (index, request) in requests.iter().enumerate() {
        if let Some(group) = groups.iter_mut().find(|group| {
            let first = &requests[group[0]];
            first.features == request.features && first.layout_targets == request.layout_targets
        }) {
            group.push(index);
        } else {
            groups.push(vec![index]);
        }
    }
    groups
}

/// Answers stay in request order. A missing/malformed crate answer is unknown
/// for that crate alone; a failed process makes its entire batch unknown.
pub fn current_fingerprints(
    repo_root: &Path,
    driver: &Path,
    llbc_dir: &Path,
    requests: &[OracleRequest<'_>],
) -> Vec<Option<FingerprintFields>> {
    let mut answers = vec![None; requests.len()];
    for group in request_groups(requests) {
        let first = &requests[group[0]];
        for python in ["python3", "python"] {
            let child = Command::new(python)
                .arg(driver)
                .args(["--fingerprint", "--per-crate"])
                .args(group.iter().map(|&index| requests[index].crate_name))
                .current_dir(repo_root)
                .env("CARGO_FEATURES", &first.features)
                .env("LLBC_LAYOUT_TARGETS", &first.layout_targets)
                .env("LLBC_DEST", llbc_dir)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn();
            let Ok(child) = child else { continue };
            if let Some(stdout) = fingerprint_output(child, Duration::from_secs(120)) {
                for &index in &group {
                    answers[index] =
                        parse_fingerprint_batch_fields(&stdout, requests[index].crate_name);
                }
            }
            // As with the single-crate oracle, another Python is tried only
            // when spawning failed, not when a running producer failed.
            break;
        }
    }
    answers
}

/// Drain stdout while the producer runs: a batch can exceed a pipe's capacity.
/// The deadline covers both process exit and stdout EOF. Kill/reap a timed-out
/// producer and never block on joining a reader whose pipe may remain open.
fn fingerprint_output(mut child: Child, timeout: Duration) -> Option<String> {
    let deadline = Instant::now() + timeout;
    let Some(stdout) = child.stdout.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    };
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    if std::thread::Builder::new()
        .name("llbc-fingerprint-stdout".into())
        .spawn(move || {
            let _ = sender.send(std::io::read_to_string(stdout));
        })
        .is_err()
    {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    }
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return status.success().then(|| {
                    receiver
                        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                        .ok()?
                        .ok()
                })?;
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Ok(None) | Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_identical_stamp_configurations_share_an_oracle() {
        let request = |crate_name, features: &str, layout_targets: &str| OracleRequest {
            crate_name,
            features: features.into(),
            layout_targets: layout_targets.into(),
        };
        let requests = [
            request("object", "dynasm", "wasm32-unknown-unknown"),
            request("jit", "dynasm", ""),
            request("interpreter", "dynasm", "wasm32-unknown-unknown"),
            request("module", "cranelift", "wasm32-unknown-unknown"),
            request("other", "dynasm", ""),
        ];
        assert_eq!(
            request_groups(&requests),
            vec![vec![0, 2], vec![1, 4], vec![3]]
        );
        assert!(request_groups(&[]).is_empty());
    }

    fn python(script: &str) -> Child {
        Command::new("python3")
            .args(["-c", script])
            .stdout(Stdio::piped())
            .spawn()
            .expect("python3 is required for the oracle subprocess tests")
    }

    #[test]
    #[cfg_attr(windows, ignore = "no `python3` name on windows")]
    fn stdout_larger_than_a_pipe_is_drained_before_waiting_for_exit() {
        let child = python("import sys; sys.stdout.write('x' * (1024 * 1024))");
        let stdout = fingerprint_output(child, Duration::from_secs(10)).expect("oracle output");
        assert_eq!(stdout.len(), 1024 * 1024);
    }

    #[test]
    #[cfg_attr(windows, ignore = "no `python3` name on windows")]
    fn a_timed_out_or_nonzero_oracle_does_not_answer() {
        let child = python("import time; time.sleep(60)");
        let start = Instant::now();
        assert!(fingerprint_output(child, Duration::from_millis(100)).is_none());
        assert!(start.elapsed() < Duration::from_secs(10));
        assert!(
            fingerprint_output(python("raise SystemExit(1)"), Duration::from_secs(10)).is_none()
        );
    }
}
