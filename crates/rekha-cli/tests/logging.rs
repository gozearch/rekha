//! Logging-policy tests: startup output is structured, quiet by default, goes
//! to stderr, and does not colour a redirected stream.

mod common;

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde_json::Value;
use tokio::process::{Child, Command};

use common::{SERIAL, free_port, temp_dir};

struct LogRun {
    child: Child,
    log_path: PathBuf,
    port: u16,
}

fn init_command(dir: &Path, port: u16, internal_port: u16) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rekha"));
    command
        .arg("init")
        .arg("--data-dir")
        .arg(dir)
        .arg("--port")
        .arg(port.to_string())
        .arg("--internal-port")
        .arg(internal_port.to_string())
        .arg("--node-id")
        .arg("1")
        .env_remove("RUST_LOG")
        .env_remove("REKHA_LOG")
        .env_remove("REKHA_LOG_LEVEL")
        .env_remove("REKHA_LOG_FORMAT")
        .env_remove("REKHA_TEST_RUST_LOG")
        .stdout(Stdio::null())
        .kill_on_drop(true);
    command
}

async fn spawn_logged(extra: &[&str]) -> LogRun {
    let dir = temp_dir();
    let port = free_port();
    let internal_port = free_port();
    let log_path = dir.join("stderr.log");
    let log = std::fs::File::create(&log_path).expect("create log");
    let mut command = init_command(&dir, port, internal_port);
    command.args(extra).stderr(Stdio::from(log));
    let child = command.spawn().expect("spawn init");
    LogRun {
        child,
        log_path,
        port,
    }
}

async fn wait_ready(port: u16) {
    let client = reqwest::Client::new();
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if let Ok(response) = client
            .get(format!("http://127.0.0.1:{port}/ready"))
            .send()
            .await
            && response.status().is_success()
        {
            return;
        }
        assert!(Instant::now() < deadline, "node on {port} was not ready");
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

async fn finish(mut run: LogRun) -> String {
    wait_ready(run.port).await;
    run.child.kill().await.ok();
    run.child.wait().await.ok();
    std::fs::read_to_string(&run.log_path).expect("read log")
}

fn json_lines(log: &str) -> Vec<Value> {
    log.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("log line is not JSON: {line:?}: {e}"))
        })
        .collect()
}

fn field<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    value
        .get("fields")
        .and_then(|fields| fields.get(name))
        .or_else(|| value.get(name))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn default_logging_is_quiet_structured_and_ansi_free() {
    let _guard = SERIAL.lock().await;
    let log = finish(spawn_logged(&[]).await).await;
    let lines = json_lines(&log);

    assert!(!lines.is_empty(), "startup produced no logs");
    assert!(
        lines.len() < 100,
        "default startup is too noisy: {} lines",
        lines.len()
    );
    for line in &lines {
        if let Some(target) = line.get("target").and_then(Value::as_str) {
            assert!(
                !target.starts_with("openraft"),
                "Raft internals leaked at the default filter: {line}"
            );
        }
        assert!(
            line.to_string().len() < 4000,
            "a log line is suspiciously large: {line}"
        );
    }
    assert!(!log.contains('\u{1b}'), "redirected logs contain ANSI");
    assert!(
        lines
            .iter()
            .any(|line| field(line, "message").and_then(Value::as_str) == Some("listening")),
        "missing the listening event: {log}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn text_format_has_no_ansi_when_redirected() {
    let _guard = SERIAL.lock().await;
    let log = finish(spawn_logged(&["--log-format", "text"]).await).await;
    assert!(!log.contains('\u{1b}'), "text log contains ANSI: {log}");
    assert!(log.contains("listening"), "missing listening event: {log}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_explicit_filter_can_enable_raft_internals() {
    let _guard = SERIAL.lock().await;
    let log = finish(spawn_logged(&["--log-filter", "info,openraft=info"]).await).await;
    let lines = json_lines(&log);
    assert!(
        lines.iter().any(|line| line
            .get("target")
            .and_then(Value::as_str)
            .is_some_and(|target| target.starts_with("openraft"))),
        "the explicit filter did not enable Raft internals: {log}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_invalid_filter_fails_before_opening_data() {
    let _guard = SERIAL.lock().await;
    let dir = temp_dir();
    let port = free_port();
    let internal_port = free_port();
    let mut command = init_command(&dir, port, internal_port);
    command
        .arg("--log-filter")
        .arg("info,rekha=definitely-not-a-level")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let output = tokio::time::timeout(Duration::from_secs(15), command.output())
        .await
        .expect("init did not exit")
        .expect("run init");
    assert!(!output.status.success(), "invalid filter was accepted");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("invalid log filter"),
        "unexpected stderr: {stderr}"
    );
}
