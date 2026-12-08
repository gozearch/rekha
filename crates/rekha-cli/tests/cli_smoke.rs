//! End-to-end smoke tests that spawn the real binary.
//!
//! These exist because of a bug that no unit test could see. The write path was
//! chosen with `raft.is_some()`, and a single-node deployment holds a Raft group
//! for metadata even though its data path is the local WAL. So `POST /add`
//! committed a log entry, the engine refused to apply it, `apply` returned `Ok`
//! anyway (openraft requires that), and the client got **201 for a record that
//! was never stored**.
//!
//! Every in-process test missed it: `api_tests` construct an `AppState` with no
//! Raft at all, and the cluster tests set `ApplyMode::Committed`. Only the real
//! wiring in `main()` had the mismatch, so these tests spawn it.

use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::json;

const KEY: &str = "smoke-key-0123456789abcdef0123456789";
const COLLECTIONS: &str = "/api/v2/tenants/default_tenant/databases/default_database/collections";

/// `free_port()` binds and releases a port, so two tests starting at the same
/// time can be handed the same one. The four server tests are short; run them
/// one at a time rather than turning a port race into a readiness timeout.
static SERVER_TESTS: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> u16 {
    // The CLI takes a port and cannot report one it chose. Bind a concrete
    // candidate instead of asking the OS for an ephemeral port: outgoing test
    // connections draw from the ephemeral range, and a port released by
    // `free_port` can be taken by one before the child binds. Keep a process-
    // wide set so public and internal listeners cannot collide either.
    static NEXT: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(30_000);
    static ISSUED: std::sync::LazyLock<std::sync::Mutex<std::collections::HashSet<u16>>> =
        std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    for _ in 0..2_000 {
        let port = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if ISSUED.lock().expect("ports").contains(&port) {
            continue;
        }
        let listener = match std::net::TcpListener::bind(("127.0.0.1", port)) {
            Ok(listener) => listener,
            Err(_) => continue,
        };
        drop(listener);
        if ISSUED.lock().expect("ports").insert(port) {
            return port;
        }
    }
    panic!("no free port in the test range");
}

fn test_stdio() -> Stdio {
    if std::env::var("REKHA_TEST_LOGS").is_ok() {
        Stdio::inherit()
    } else {
        Stdio::null()
    }
}

fn spawn(data_dir: &std::path::Path, port: u16) -> Server {
    let key_path = data_dir.join("admin.key");
    std::fs::write(&key_path, KEY).expect("write admin key");
    let internal_port = free_port();
    let child = Command::new(env!("CARGO_BIN_EXE_rekha"))
        .arg("init")
        .arg("--data-dir")
        .arg(data_dir)
        .arg("--port")
        .arg(port.to_string())
        .arg("--internal-port")
        .arg(internal_port.to_string())
        .arg("--admin-key-file")
        .arg(&key_path)
        .arg("--bootstrap-key-ttl")
        .arg("0")
        .env("REKHA_ADVERTISE_ADDR", format!("127.0.0.1:{internal_port}"))
        .env(
            "REKHA_LOG",
            std::env::var("REKHA_TEST_RUST_LOG").unwrap_or_else(|_| "warn".into()),
        )
        .stdout(test_stdio())
        .stderr(test_stdio())
        .spawn()
        .expect("spawn rekha");
    Server { child, port }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .expect("client")
}

async fn wait_ready(server: &Server) {
    let deadline = Instant::now() + Duration::from_secs(60);
    let http = client();
    let mut last = String::new();
    while Instant::now() < deadline {
        if let Ok(resp) = http
            .get(format!("http://127.0.0.1:{}/ready", server.port))
            .header("x-chroma-token", KEY)
            .send()
            .await
            && let Ok(body) = resp.text().await
        {
            if body.contains("\"ready\":true") {
                return;
            }
            last = body;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!(
        "server on port {} never became ready; last readiness: {last}",
        server.port
    );
}

fn url(server: &Server, path: &str) -> String {
    format!("http://127.0.0.1:{}{path}", server.port)
}

async fn post(server: &Server, path: &str, body: serde_json::Value) -> (u16, String) {
    let resp = client()
        .post(url(server, path))
        .header("x-chroma-token", KEY)
        .json(&body)
        .send()
        .await
        .expect("request");
    let status = resp.status().as_u16();
    (status, resp.text().await.unwrap_or_default())
}

async fn get(server: &Server, path: &str) -> (u16, String) {
    let resp = client()
        .get(url(server, path))
        .header("x-chroma-token", KEY)
        .send()
        .await
        .expect("request");
    let status = resp.status().as_u16();
    (status, resp.text().await.unwrap_or_default())
}

fn create_body(name: &str, dim: usize) -> serde_json::Value {
    json!({
        "name": name,
        "configuration": {"hnsw": {"space": "l2", "dimension": dim}},
    })
}

/// The regression. A single-node server must store what it acknowledges.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_node_stores_the_writes_it_acknowledges() {
    let _serial = SERVER_TESTS.lock().await;
    let dir = tempfile::tempdir().expect("tempdir");
    let server = spawn(dir.path(), free_port());
    wait_ready(&server).await;

    let (code, body) = post(&server, COLLECTIONS, create_body("smoke", 4)).await;
    assert!(code == 200 || code == 201, "create failed: {code} {body}");

    let (code, body) = post(
        &server,
        &format!("{COLLECTIONS}/smoke/add"),
        json!({"ids": ["a", "b"], "embeddings": [[1,0,0,0],[0,1,0,0]]}),
    )
    .await;
    assert_eq!(code, 201, "add should be accepted, got {code}: {body}");

    // The decisive assertion: acknowledged means stored.
    let (code, body) = get(&server, &format!("{COLLECTIONS}/smoke/count")).await;
    assert_eq!(code, 200, "count failed: {body}");
    assert_eq!(
        body.trim(),
        "2",
        "the server acknowledged the write but does not hold it"
    );

    let (_, ready) = get(&server, "/ready").await;
    assert!(
        ready.contains("\"ready\":true"),
        "a node that applied its own writes must be ready: {ready}"
    );
}

/// A write must survive a restart, through whatever path the deployment uses.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_node_write_survives_a_restart() {
    let _serial = SERVER_TESTS.lock().await;
    let dir = tempfile::tempdir().expect("tempdir");
    let port = free_port();

    {
        let server = spawn(dir.path(), port);
        wait_ready(&server).await;

        let (code, body) = post(&server, COLLECTIONS, create_body("durable", 3)).await;
        assert!(code == 200 || code == 201, "create failed: {body}");

        let (code, body) = post(
            &server,
            &format!("{COLLECTIONS}/durable/add"),
            json!({"ids": ["x"], "embeddings": [[1,2,3]]}),
        )
        .await;
        assert_eq!(code, 201, "add failed: {code} {body}");
        assert_eq!(
            get(&server, &format!("{COLLECTIONS}/durable/count"))
                .await
                .1
                .trim(),
            "1"
        );
    }

    // The first Server was dropped, which kills the process.
    tokio::time::sleep(Duration::from_millis(300)).await;

    let restarted = spawn(dir.path(), port);
    wait_ready(&restarted).await;

    let (_, count) = get(&restarted, &format!("{COLLECTIONS}/durable/count")).await;
    assert_eq!(count.trim(), "1", "the write did not survive a restart");
}

/// A `SIGKILL` must not lose a write that was acknowledged.
///
/// This is the promise the durability design exists for, and nothing tested it
/// end to end: the restart modes in CI stop the process cleanly, and the fault
/// seam injects failures into checkpoint phases rather than into the process.
/// A kill is the case where there is no chance to flush anything.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_acknowledged_write_survives_sigkill() {
    let _serial = SERVER_TESTS.lock().await;
    let dir = tempfile::tempdir().expect("tempdir");
    let port = free_port();

    let mut acknowledged = 0usize;
    {
        let mut server = spawn(dir.path(), port);
        wait_ready(&server).await;

        let (code, body) = post(&server, COLLECTIONS, create_body("crash", 4)).await;
        assert!(code == 200 || code == 201, "create failed: {body}");

        // Each batch is one request, and a 201 means the WAL batch was fsynced
        // before the response was written. Count what was acked, not what was
        // attempted.
        for batch in 0..20 {
            let ids: Vec<String> = (0..5).map(|i| format!("b{batch}-{i}")).collect();
            let embeddings: Vec<[f32; 4]> =
                (0..5).map(|i| [batch as f32, i as f32, 1.0, 0.0]).collect();
            let (code, body) = post(
                &server,
                &format!("{COLLECTIONS}/crash/add"),
                json!({ "ids": ids, "embeddings": embeddings }),
            )
            .await;
            assert_eq!(code, 201, "batch {batch} was not accepted: {body}");
            acknowledged += 5;
        }

        // Deliberately no graceful shutdown: SIGKILL, as the OOM killer or a
        // hard node failure would.
        let _ = server.child.kill();
        let _ = server.child.wait();
    }

    let restarted = spawn(dir.path(), port);
    wait_ready(&restarted).await;

    let (_, count) = get(&restarted, &format!("{COLLECTIONS}/crash/count")).await;
    assert_eq!(
        count.trim().parse::<usize>().unwrap_or(0),
        acknowledged,
        "acked {acknowledged} records but only {} survived SIGKILL",
        count.trim()
    );
}

/// The metrics scrape endpoint must not be exposed unauthenticated.
///
/// It reports cluster topology (term, applied index, quorum age) and the
/// exporter's listener has no way to check a credential, so binding it to a
/// non-loopback address is a decision the process refuses to make for you.
#[test]
fn a_public_metrics_listener_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let port = free_port();

    let key_path = dir.path().join("admin.key");
    std::fs::write(&key_path, KEY).expect("write admin key");

    let output = Command::new(env!("CARGO_BIN_EXE_rekha"))
        .arg("init")
        .arg("--data-dir")
        .arg(dir.path())
        .arg("--port")
        .arg(port.to_string())
        .arg("--admin-key-file")
        .arg(&key_path)
        .arg("--bootstrap-key-ttl")
        .arg("0")
        .env("REKHA_METRICS_PORT", "9999")
        .env("REKHA_METRICS_HOST", "0.0.0.0")
        .env("RUST_LOG", "error")
        .output()
        .expect("run rekha");

    assert!(
        !output.status.success(),
        "a node started with the metrics listener on 0.0.0.0 and no authentication"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("REKHA_METRICS_HOST") && stderr.contains("loopback"),
        "the refusal must name the variable and the reason: {stderr}"
    );
}

/// A non-loopback IPv4 address of this host, if it has one.
fn local_non_loopback_ip() -> Option<std::net::IpAddr> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("8.8.8.8:53").ok()?;
    let ip = socket.local_addr().ok()?.ip();
    (!ip.is_loopback() && !ip.is_unspecified()).then_some(ip)
}

/// The supported `init` takes ports, not hosts, and a local-only node binds its
/// internal listener to loopback rather than every interface.
#[tokio::test]
async fn init_needs_no_host_flags_and_binds_internal_to_loopback() {
    let _serial = SERVER_TESTS.lock().await;
    let dir = tempfile::tempdir().expect("tempdir");
    let port = free_port();
    let internal = free_port();
    let key_path = dir.path().join("admin.key");
    std::fs::write(&key_path, KEY).expect("write admin key");

    let child = Command::new(env!("CARGO_BIN_EXE_rekha"))
        .arg("init")
        .arg("--data-dir")
        .arg(dir.path())
        .arg("--port")
        .arg(port.to_string())
        .arg("--internal-port")
        .arg(internal.to_string())
        .arg("--admin-key-file")
        .arg(&key_path)
        .arg("--bootstrap-key-ttl")
        .arg("0")
        .env("REKHA_ADVERTISE_ADDR", format!("127.0.0.1:{internal}"))
        .env(
            "REKHA_LOG",
            std::env::var("REKHA_TEST_RUST_LOG").unwrap_or_else(|_| "warn".into()),
        )
        .stdout(test_stdio())
        .stderr(test_stdio())
        .spawn()
        .expect("spawn rekha");
    let server = Server { child, port };
    wait_ready(&server).await;

    std::net::TcpStream::connect(("127.0.0.1", internal))
        .expect("the internal listener must be reachable on loopback");

    // If the bind were the wildcard address, the same port would answer on the
    // host's routable address. Skipped where the host has no such address.
    if let Some(ip) = local_non_loopback_ip() {
        let refused = std::net::TcpStream::connect_timeout(
            &std::net::SocketAddr::new(ip, internal),
            Duration::from_millis(500),
        );
        assert!(
            refused.is_err(),
            "the internal listener must not be reachable on {ip}:{internal}"
        );
    }
}

/// Without TLS a non-loopback internal listener would be unauthenticated, so it
/// is refused rather than exposed.
#[test]
fn a_non_loopback_plaintext_internal_listener_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let key_path = dir.path().join("admin.key");
    std::fs::write(&key_path, KEY).expect("write admin key");

    let output = Command::new(env!("CARGO_BIN_EXE_rekha"))
        .arg("init")
        .arg("--data-dir")
        .arg(dir.path())
        .arg("--port")
        .arg(free_port().to_string())
        .arg("--internal-port")
        .arg(free_port().to_string())
        .arg("--admin-key-file")
        .arg(&key_path)
        .arg("--bootstrap-key-ttl")
        .arg("0")
        .env("REKHA_ADVERTISE_ADDR", "192.0.2.1")
        .env("RUST_LOG", "error")
        .output()
        .expect("run rekha");

    assert!(!output.status.success(), "the node started without TLS");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("REKHA_ADVERTISE_ADDR") && stderr.contains("TLS"),
        "the refusal must name the override and the missing TLS identity: {stderr}"
    );
}

/// The removed flags must not come back through help text.
#[test]
fn init_help_has_no_host_flags_or_cluster_secret() {
    let output = Command::new(env!("CARGO_BIN_EXE_rekha"))
        .args(["init", "--help"])
        .output()
        .expect("run rekha init --help");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(!text.contains("--host"), "{text}");
    assert!(!text.contains("--internal-host"), "{text}");
    assert!(!text.contains("REKHA_CLUSTER_SECRET"), "{text}");
}
