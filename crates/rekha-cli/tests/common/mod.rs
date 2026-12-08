//! Shared scaffolding for the cluster integration suites.
//!
//! Each test file is its own binary, and the scaffolding is identical: spawn
//! real processes, wait for readiness, talk HTTP. It lives here rather than
//! being copied because two copies of "how to start a cluster" drift, and the
//! copy that drifts starts a cluster the other test's assertions were not
//! written for.

#![allow(dead_code)] // each suite uses a subset

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use rekha_cluster::{Placement, PlacementConfig};

pub const KEY: &str = "shard-test-key-0123456789abcdef0123";
/// Optional defence-in-depth; tests exercise the peppered verification path.
pub const PEPPER: &str = "shard-test-key-pepper";
pub const DIM: usize = 8;
pub const RECORDS: usize = 40;

/// One cluster test at a time, within a suite.
///
/// Two clusters picking ephemeral ports in the same process can be handed the
/// same port by the OS, and then one test's assertions run against the other
/// test's cluster. This also keeps CPU contention down enough that elections
/// settle predictably.
///
/// Per binary: each test file links its own copy, and cargo runs test binaries
/// one at a time, so this covers the whole run anyway.
pub static SERIAL: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

pub struct Node {
    pub id: u64,
    pub port: u16,
    pub data_dir: PathBuf,
    pub child: Child,
}

impl Drop for Node {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Node {
    pub fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }
}

pub fn free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    listener.local_addr().expect("addr").port()
}

/// Child stdout/stderr: inherited when `REKHA_TEST_LOGS` is set, discarded
/// otherwise. A failed startup is otherwise invisible.
fn test_stdio() -> Stdio {
    if std::env::var("REKHA_TEST_LOGS").is_ok() {
        Stdio::inherit()
    } else {
        Stdio::null()
    }
}

/// A fresh data directory that outlives the child processes using it.
///
/// The guard is leaked on purpose: a `tempdir` dropped at the end of the
/// setup expression would delete the directory from under a running server.
pub fn temp_dir() -> PathBuf {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().to_path_buf();
    std::mem::forget(dir);
    path
}

/// Run a `rekha` subcommand against `url`.
///
/// `--url` is a global flag, so it precedes the subcommand.
pub fn rekha(args: &[&str], url: &str) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_rekha"))
        .arg("--url")
        .arg(url)
        .args(args)
        .env("REKHA_API_KEY", KEY)
        .env("RUST_LOG", "error")
        .output()
        .expect("run rekha");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// The parsed output of `rekha membership list` against `url`.
pub fn membership(url: &str) -> serde_json::Value {
    let (code, stdout, stderr) = rekha(&["membership", "list"], url);
    assert_eq!(code, 0, "membership list failed: {stderr}");
    serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("list output `{stdout}`: {e}"))
}

/// The `id@addr` topology string for a set of ports, ids `1..=ports.len()`.
pub fn peers_spec(ports: &[u16]) -> String {
    (0..ports.len())
        .map(|i| format!("{}@127.0.0.1:{}", i + 1, ports[i]))
        .collect::<Vec<_>>()
        .join(",")
}

/// The command that starts one node.
///
/// Shared by [`spawn_cluster`] and by tests that need to *watch* a node fail to
/// start: a refusal asserted against a differently built command could be
/// failing for a reason other than the one under test.
pub fn serve_command(
    dir: &std::path::Path,
    port: u16,
    id: u64,
    peers: &str,
    bootstrap: bool,
) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rekha"));
    // The server no longer reads `REKHA_API_KEY`; the first admin key is
    // supplied from a file. Tests use a known key so their HTTP clients can
    // authenticate against every node.
    let key_path = dir.join("admin.key");
    std::fs::create_dir_all(dir).expect("create data dir");
    std::fs::write(&key_path, KEY).expect("write admin key");
    // The supported flow always has a separate internal listener. The fixed
    // `--peers` path keeps the combined listener, because its peers point at
    // the public ports.
    let internal_port = if peers.is_empty() {
        Some(free_port())
    } else {
        None
    };
    command
        .arg("init")
        .arg("--data-dir")
        .arg(dir)
        .arg("--port")
        .arg(port.to_string())
        .arg("--node-id")
        .arg(id.to_string())
        .arg("--admin-key-file")
        .arg(&key_path)
        .arg("--bootstrap-key-ttl")
        .arg("0")
        .env(
            "REKHA_ADVERTISE_ADDR",
            format!("127.0.0.1:{}", internal_port.unwrap_or(port)),
        )
        .env("REKHA_API_KEY", KEY)
        .env("REKHA_KEY_PEPPER", PEPPER)
        // Slower than the defaults: these clusters share a small CI runner with
        // other test binaries, and 100 ms heartbeats thrash into repeated
        // elections there. The assertions use deadlines, not these values.
        .env("REKHA_HEARTBEAT_MS", "250")
        .env("REKHA_ELECTION_MIN_MS", "1000")
        .env("REKHA_ELECTION_MAX_MS", "2000")
        .env(
            "REKHA_LOG",
            std::env::var("REKHA_TEST_RUST_LOG").unwrap_or_else(|_| "warn,openraft=off".into()),
        );
    if let Some(internal_port) = internal_port {
        command
            .arg("--internal-port")
            .arg(internal_port.to_string());
    }
    if !peers.is_empty() {
        command.arg("--peers").arg(peers);
    }
    if bootstrap {
        command.arg("--bootstrap");
    }
    command
}

/// The command that starts a node which is joining an existing cluster.
///
/// `member` is any running member; the joining node asks it to admit it and
/// learns the placement in the same request.
pub fn join_command(dir: &std::path::Path, port: u16, id: u64, member: &str) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rekha"));
    let internal_port = free_port();
    command
        .arg("join")
        .arg("--adv-address")
        .arg(member)
        .arg("--data-dir")
        .arg(dir)
        .arg("--port")
        .arg(port.to_string())
        .arg("--internal-port")
        .arg(internal_port.to_string())
        .arg("--node-id")
        .arg(id.to_string())
        .env("REKHA_ADVERTISE_ADDR", format!("127.0.0.1:{internal_port}"))
        .env("REKHA_API_KEY", KEY)
        .env("REKHA_KEY_PEPPER", PEPPER)
        .env("REKHA_HEARTBEAT_MS", "250")
        .env("REKHA_ELECTION_MIN_MS", "1000")
        .env("REKHA_ELECTION_MAX_MS", "2000")
        .env(
            "REKHA_LOG",
            std::env::var("REKHA_TEST_RUST_LOG").unwrap_or_else(|_| "warn,openraft=off".into()),
        );
    command
}

/// Start a joining node and wait for the process to exist.
pub fn spawn_joining_node(dir: &std::path::Path, port: u16, id: u64, member: &str) -> Node {
    let child = join_command(dir, port, id, member)
        .stdout(test_stdio())
        .stderr(test_stdio())
        .spawn()
        .expect("spawn rekha");
    Node {
        id,
        port,
        data_dir: dir.to_path_buf(),
        child,
    }
}

/// Start one node and wait for the process to exist, not for it to be ready.
pub fn spawn_node(dir: &std::path::Path, port: u16, id: u64, peers: &str, bootstrap: bool) -> Node {
    let child = serve_command(dir, port, id, peers, bootstrap)
        .stdout(test_stdio())
        .stderr(test_stdio())
        .spawn()
        .expect("spawn rekha");
    Node {
        id,
        port,
        data_dir: dir.to_path_buf(),
        child,
    }
}

pub fn spawn_cluster(dirs: &[PathBuf], ports: &[u16]) -> Vec<Node> {
    if dirs.is_empty() {
        return Vec::new();
    }
    let peers = peers_spec(ports);
    let nodes: Vec<Node> = (0..dirs.len())
        .map(|i| spawn_node(&dirs[i], ports[i], (i + 1) as u64, &peers, i == 0))
        .collect();

    // `join` admits a learner; promotion happens on the reconciler's ticks.
    // Tests that create collections immediately would otherwise compute a
    // placement over a voter set that is still growing. Wait for every node to
    // be ready and promoted before returning.
    //
    // A raw TCP request, not `reqwest::blocking`: these helpers run inside a
    // Tokio test runtime, and dropping the blocking client's runtime there
    // panics.
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let all_ready = nodes.iter().all(|node| {
            http_get(node.port, "/ready", KEY).is_some_and(|body| body.contains("\"ready\":true"))
        });
        let voters = http_get(nodes[0].port, "/api/v2/cluster/membership", KEY)
            .and_then(|body| serde_json::from_str::<serde_json::Value>(&body).ok())
            .and_then(|body| body["voters"].as_array().map(|v| v.len()))
            .unwrap_or(0);
        if all_ready && voters >= nodes.len() {
            return nodes;
        }
        assert!(
            Instant::now() < deadline,
            "cluster did not become ready with {} voters within 120s",
            nodes.len()
        );
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// A minimal HTTP/1.1 GET, used only while blocking inside async test setup.
fn http_get(port: u16, path: &str, api_key: &str) -> Option<String> {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nx-chroma-token: {api_key}\r\nConnection: close\r\n\r\n"
    )
    .ok()?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).ok()?;
    let text = String::from_utf8_lossy(&raw);
    let (headers, body) = text.split_once("\r\n\r\n")?;
    if headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        Some(decode_chunked(body))
    } else {
        Some(body.to_string())
    }
}

fn decode_chunked(body: &str) -> String {
    let mut out = String::new();
    let mut rest = body;
    while let Some((size_line, tail)) = rest.split_once("\r\n") {
        let Ok(size) = usize::from_str_radix(size_line.trim(), 16) else {
            break;
        };
        if size == 0 {
            break;
        }
        if tail.len() < size {
            out.push_str(tail);
            break;
        }
        out.push_str(&tail[..size]);
        rest = tail[size..].strip_prefix("\r\n").unwrap_or(&tail[size..]);
    }
    out
}

pub fn client() -> reqwest::Client {
    // One client for the whole test binary: building one per request meant a
    // connection pool per call, and concurrent construction deadlocks in
    // macOS proxy detection. `no_proxy()` also keeps a developer's `HTTP_PROXY`
    // from redirecting requests meant for a node on localhost, which is a
    // genuinely confusing way for a test to fail.
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .timeout(Duration::from_secs(30))
                .no_proxy()
                .build()
                .expect("client")
        })
        .clone()
}

pub async fn wait_ready(nodes: &[Node]) {
    wait_ready_timeout(nodes, Duration::from_secs(120)).await;
}

/// Wait until the metadata group reports at least `expected` voters.
///
/// A `join` admits a learner; promotion happens on the reconciler's next ticks.
/// Tests that assert on placement need the voter set to have settled first.
pub async fn wait_voters(nodes: &[Node], expected: usize) {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let listed = membership(&nodes[0].url(""));
        let voters = listed["voters"].as_array().map(|v| v.len()).unwrap_or(0);
        if voters >= expected {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "voters never reached {expected}: {listed}"
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

/// [`wait_ready`] with a caller-chosen deadline.
pub async fn wait_ready_timeout(nodes: &[Node], timeout: Duration) {
    let deadline = Instant::now() + timeout;
    let http = client();
    let mut last: Vec<String> = Vec::new();
    while Instant::now() < deadline {
        let mut all = true;
        last.clear();
        for node in nodes {
            let body = match http
                .get(node.url("/ready"))
                .header("x-chroma-token", KEY)
                .send()
                .await
            {
                Ok(resp) => resp.text().await.unwrap_or_default(),
                Err(error) => format!("request failed: {error}"),
            };
            if !body.contains("\"ready\":true") {
                all = false;
            }
            last.push(format!("node {} port {}: {body}", node.id, node.port));
        }
        if all {
            return;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!(
        "cluster never became ready within {timeout:?}; last readiness: {}",
        last.join(" | ")
    );
}

pub async fn post_json(node: &Node, path: &str, body: serde_json::Value) -> (u16, String) {
    let resp = client()
        .post(node.url(path))
        .header("x-chroma-token", KEY)
        .json(&body)
        .send()
        .await
        .expect("request");
    let status = resp.status().as_u16();
    (status, resp.text().await.unwrap_or_default())
}

/// `POST`, retrying the one status that means "not yet".
///
/// A shard group elects its own leader, so between a collection's creation and
/// the first write there is a window in which the group answers `503` with
/// `Retry-After`. That is the contract — a client retries — and a test that did
/// not retry would be asserting that elections complete faster than they do.
pub async fn post_json_retrying(node: &Node, path: &str, body: serde_json::Value) -> (u16, String) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (status, body) = post_json(node, path, body.clone()).await;
        if status != 503 || Instant::now() >= deadline {
            return (status, body);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

pub fn placement_of(nodes: &[Node]) -> Placement {
    let bytes = std::fs::read(nodes[0].data_dir.join(PlacementConfig::FILE))
        .expect("the first node must have persisted its placement");
    let config: PlacementConfig =
        serde_json::from_slice(&bytes).expect("placement file must parse");
    // The voters come from the file, not from `nodes`: re-deriving them here
    // would let this helper agree with itself while the cluster disagreed.
    Placement::new(config.shard_count, config.replication_factor, config.voters).expect("placement")
}

/// Ask the cluster which shard a collection was placed on.
///
/// Deliberately not recomputed: the shard is a decision the metadata leader
/// makes for load, so a test that derived it from the id would be comparing its
/// own hash against itself rather than checking where the cluster put the data.
///
/// Retried, because creating a collection returns after the entry **commits**
/// and a node records the row when it **applies** it. Under a loaded CI run the
/// two are milliseconds apart but not the same moment, and a single pass turned
/// that into "the cluster reports no shard".
pub async fn shard_of(nodes: &[Node], collection: uuid::Uuid) -> Option<rekha_cluster::ShardId> {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        for node in nodes {
            let Ok(response) = client()
                .get(node.url(&format!("/api/v2/collections/{collection}")))
                .header("x-chroma-token", KEY)
                .send()
                .await
            else {
                continue;
            };
            let Ok(body) = response.json::<serde_json::Value>().await else {
                continue;
            };
            if let Some(shard) = body["shard"].as_u64() {
                return Some(rekha_cluster::ShardId(shard as u32));
            }
        }
        if Instant::now() >= deadline {
            return None;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

pub fn has_data(node: &Node, collection: uuid::Uuid) -> bool {
    let wal = node.data_dir.join("wal").join(format!("{collection}.wal"));
    if wal.exists() {
        return true;
    }
    if let Ok(entries) = std::fs::read_dir(node.data_dir.join("wal")) {
        for e in entries.flatten() {
            let name = e.file_name();
            let s = name.to_string_lossy();
            if s.starts_with(&format!("{collection}")) && s.ends_with(".wal") {
                return true;
            }
        }
    }
    false
}

/// Wait until `condition` holds, so the assertion is about placement rather
/// than about how quickly a follower applied a committed entry.
pub async fn eventually(label: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if condition() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("{label} did not happen within 20s");
}
