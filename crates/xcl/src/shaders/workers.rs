use super::{graphics_summary, progress_count, LaunchPreparation};
use std::io::{BufRead, BufReader};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const DEFAULT_STALL_SECONDS: u64 = 15 * 60;
const POLL_INTERVAL: Duration = Duration::from_millis(100);

pub(super) fn stall_timeout() -> Duration {
    let seconds = std::env::var("XCL_PREPARE_WORKER_STALL_SECONDS").ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|&seconds| seconds > 0);
    Duration::from_secs(seconds.unwrap_or(DEFAULT_STALL_SECONDS))
}

pub(super) fn history_budget(default_seconds: u64) -> Option<Duration> {
    let seconds = std::env::var("XCL_PREPARE_USED_NATIVE_SECONDS").ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(default_seconds);
    (seconds != 0).then(|| Duration::from_secs(seconds))
}

#[derive(Default)]
struct Output {
    completed: AtomicUsize,
    summary: Mutex<String>,
    last_message: Mutex<String>,
}

struct Worker {
    child: Child,
    last_count: usize,
    last_progress: Instant,
    finished: bool,
}

impl Worker {
    fn stop(&mut self) {
        if !self.finished {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn read_output(stderr: impl std::io::Read, output: &Output) {
    let mut input = BufReader::new(stderr);
    let mut line = Vec::new();
    while input.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
        for part in String::from_utf8_lossy(&line).split(['\r', '\n']) {
            if let Some(count) = progress_count(part) {
                // Worker threads may print a lower count after a higher one.
                output.completed.fetch_max(count, Relaxed);
            } else if graphics_summary(part).is_some() || part.starts_with("compute pipelines: ") {
                *output.summary.lock().unwrap() = part.to_owned();
            } else if !part.trim().is_empty() {
                *output.last_message.lock().unwrap() = part.chars().take(1024).collect();
            }
        }
        line.clear();
    }
}

fn supervise(
    running: &mut [Worker], outputs: &[Output],
    records: usize, progress: &LaunchPreparation, timeout: Duration, budget: Option<Duration>,
) -> Result<(), (Option<usize>, String)> {
    let started = Instant::now();
    loop {
        if progress.cancel.load(Relaxed) {
            return Err((None, "Shader preparation cancelled".into()));
        }
        let now = Instant::now();
        let mut any_running = false;
        let mut completed = 0usize;
        for (i, worker) in running.iter_mut().enumerate() {
            let count = outputs[i].completed.load(Relaxed);
            completed = completed.saturating_add(count);
            if worker.finished {
                continue;
            }
            match worker.child.try_wait() {
                Ok(Some(status)) => {
                    worker.finished = true;
                    if !status.success() {
                        return Err((Some(i), format!("Shader preparation worker {i} exited with {status}")));
                    }
                }
                Err(error) => {
                    return Err((Some(i), format!("Could not check shader preparation worker {i}: {error}")));
                }
                Ok(None) => {
                    any_running = true;
                    if count > worker.last_count {
                        worker.last_count = count;
                        worker.last_progress = now;
                    }
                    if now.duration_since(worker.last_progress) >= timeout {
                        return Err((Some(i), format!(
                            "Shader preparation worker {i} made no progress for {} seconds after {count} records",
                            timeout.as_secs_f64()
                        )));
                    }
                }
            }
        }
        progress.done.store(completed.min(records), Relaxed);
        if !any_running {
            return Ok(());
        }
        if let Some(budget) = budget.filter(|budget| started.elapsed() >= *budget) {
            return Err((None, format!("Optional native preparation reached its {:.0} s budget after {completed} of {records} records", budget.as_secs_f64())));
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

pub(super) fn run(
    workers: usize, records: usize, progress: &LaunchPreparation, timeout: Duration, budget: Option<Duration>,
    mut command: impl FnMut(usize) -> Command,
) -> Result<Vec<String>, String> {
    let mut running: Vec<Worker> = Vec::with_capacity(workers);
    for i in 0..workers {
        if progress.cancel.load(Relaxed) {
            running.iter_mut().for_each(Worker::stop);
            return Err("Shader preparation cancelled".into());
        }
        match command(i).spawn() {
            Ok(child) => running.push(Worker {
                child,
                last_count: 0,
                last_progress: Instant::now(),
                finished: false,
            }),
            Err(error) => {
                running.iter_mut().for_each(Worker::stop);
                return Err(format!("Shader preparation worker {i} did not start: {error}"));
            }
        }
    }
    let outputs: Vec<_> = (0..workers).map(|_| Output::default()).collect();
    let result = std::thread::scope(|scope| {
        for (worker, output) in running.iter_mut().zip(&outputs) {
            if let Some(stderr) = worker.child.stderr.take() {
                scope.spawn(move || read_output(stderr, output));
            }
        }
        let result = supervise(&mut running, &outputs, records, progress, timeout, budget);
        if result.is_err() {
            running.iter_mut().for_each(Worker::stop);
        }
        result
    });
    if let Err((worker, mut reason)) = result {
        if let Some(i) = worker {
            let message = outputs[i].last_message.lock().unwrap();
            if !message.is_empty() {
                reason.push_str(". Last worker message: ");
                reason.push_str(&message);
            }
        }
        return Err(reason);
    }
    let completed = outputs.iter().fold(0usize, |total, output| {
        total.saturating_add(output.completed.load(Relaxed))
    });
    progress.done.store(completed.min(records), Relaxed);
    Ok(outputs.into_iter().map(|output| output.summary.into_inner().unwrap()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::windows::process::CommandExt;
    use std::process::Stdio;

    const MODE: &str = "XCL_TEST_PREPARATION_WORKER";

    #[test]
    fn worker_fixture() {
        match std::env::var(MODE).as_deref() {
            Ok("quiet") => {
                eprintln!("  1/2 (0 s)");
                std::thread::sleep(Duration::from_secs(20));
            }
            Ok("failed") => {
                eprintln!("sample driver failure");
                std::process::exit(2);
            }
            Ok("complete") => {
                eprintln!("  2/2 (0 s)");
                eprintln!("  1/2 (0 s)");
            }
            _ => {}
        }
    }

    fn command(mode: &str) -> Command {
        let mut child = Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", "shaders::workers::tests::worker_fixture", "--nocapture"])
            .env(MODE, mode)
            .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped())
            .creation_flags(0x0800_0000);
        child
    }

    #[test]
    fn worker_failure_stops_the_other_worker_and_includes_its_diagnostic() {
        let start = Instant::now();
        let error = run(2, 2, &LaunchPreparation::default(), Duration::from_secs(30), None, |i| {
            command(if i == 0 { "quiet" } else { "failed" })
        }).unwrap_err();
        assert!(error.contains("worker 1 exited"), "{error}");
        assert!(error.contains("sample driver failure"), "{error}");
        assert!(start.elapsed() < Duration::from_secs(10), "waited for the quiet worker");
    }

    #[test]
    fn quiet_worker_is_stopped_after_the_progress_deadline() {
        let start = Instant::now();
        let error = run(1, 2, &LaunchPreparation::default(), Duration::from_secs(1), None, |_| {
            command("quiet")
        }).unwrap_err();
        assert!(error.contains("worker 0 made no progress"), "{error}");
        assert!(start.elapsed() < Duration::from_secs(10), "waited for the quiet worker");
    }

    #[test]
    fn history_budget_returns_with_the_last_completed_count() {
        let progress = LaunchPreparation::default();
        let error = run(1, 2, &progress, Duration::from_secs(30), Some(Duration::from_secs(2)), |_| {
            command("quiet")
        }).unwrap_err();
        assert!(error.contains("after 1 of 2 records"), "{error}");
        assert_eq!(progress.done.load(Relaxed), 1);
    }

    #[test]
    fn worker_progress_does_not_go_backwards() {
        let output = Output::default();
        read_output(&b"  2/2 (0 s)\n  1/2 (0 s)\n"[..], &output);
        assert_eq!(output.completed.load(Relaxed), 2);
        let progress = LaunchPreparation::default();
        let summaries = run(1, 2, &progress, Duration::from_secs(5), None, |_| command("complete")).unwrap();
        assert_eq!(summaries.len(), 1);
        assert_eq!(progress.done.load(Relaxed), 2);
    }
}
