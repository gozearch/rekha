#![deny(clippy::unwrap_used, clippy::expect_used)]

mod repl;
mod telemetry;
mod tls;

use clap::{Parser, Subcommand};
use openraft::storage::RaftLogStorage;
use reqwest::Client;
use serde_json::Value;

#[derive(Subcommand)]
enum CaAction {
    /// Create a cluster CA (certificate and private key).
    Init {
        /// Directory to write `ca.pem` and `ca-key.pem` into.
        #[arg(long)]
        out: String,
    },
}

#[derive(Subcommand)]
enum CertAction {
    /// Issue a node certificate signed by the cluster CA.
    Issue {
        /// CA certificate (PEM).
        #[arg(long)]
        ca: String,
        /// CA private key (PEM).
        #[arg(long)]
        ca_key: String,
        /// Address the certificate must be valid for, for example `10.0.0.5:9000`.
        #[arg(long)]
        addr: String,
        /// Node id, included in the certificate subject when supplied.
        #[arg(long)]
        node_id: Option<u64>,
        /// Directory to write `node.pem` and `node-key.pem` into.
        #[arg(long)]
        out: String,
    },
}

#[derive(Subcommand)]
enum MembershipAction {
    /// List cluster members
    List,
    /// Add a node as learner
    Add {
        #[arg(long)]
        node_id: u64,
        #[arg(long)]
        addr: String,
    },
    /// Remove a node
    Remove {
        #[arg(long)]
        node_id: u64,
    },
}

#[derive(Subcommand)]
enum AuthAction {
    /// Create a new user (returns API key)
    CreateUser {
        /// User name
        name: String,
    },
    /// List all users
    ListUsers,
    /// Delete a user
    DeleteUser {
        /// User id
        id: String,
    },
    /// Create a new API key for a user
    CreateKey {
        /// User id
        user_id: String,
        /// Key label
        #[arg(long, default_value = "default")]
        label: String,
        /// Lifetime, for example `24h`, `90d`, or `30m`. Omit for no expiry.
        #[arg(long)]
        expires_in: Option<String>,
    },
    /// List keys for a user
    ListKeys {
        /// User id
        user_id: String,
    },
    /// Delete an API key by its hash (shown by `list-keys`)
    DeleteKey {
        /// User id
        user_id: String,
        /// Key hash (64 hex characters)
        hash: String,
    },
    /// Create a role
    CreateRole {
        /// Role name
        name: String,
        /// Description
        #[arg(long, default_value = "")]
        description: String,
    },
    /// List all roles
    ListRoles,
    /// Delete a role
    DeleteRole {
        /// Role id
        id: String,
    },
    /// Add a permission to a role
    AddPermission {
        /// Role id
        role_id: String,
        /// Action (e.g. record.query, collection.create, *)
        action: String,
        /// Tenant scope (optional)
        #[arg(long)]
        tenant: Option<String>,
        /// Database scope (optional)
        #[arg(long)]
        database: Option<String>,
    },
    /// Assign a role to a user
    AssignRole {
        /// User id
        user_id: String,
        /// Role id
        role_id: String,
    },
    /// Unassign a role from a user
    UnassignRole {
        /// User id
        user_id: String,
        /// Role id
        role_id: String,
    },
    /// Show current identity (whoami)
    Whoami,
}

#[derive(Parser)]
#[command(name = "rekha", about = "RekhaDB CLI")]
struct Cli {
    /// Base URL of the RekhaDB API server.
    #[arg(long, default_value = "http://localhost:8000", env = "REKHA_API_URL")]
    url: String,

    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Args)]
struct NodeOptions {
    /// Data directory path.
    #[arg(long, default_value = "rekha-data", env = "REKHA_DATA_DIR")]
    data_dir: String,
    /// Public listen port.
    #[arg(long, default_value_t = 8000, env = "REKHA_PORT")]
    port: u16,
    /// Internal listener port (Raft and forwarding). Defaults to 9000 for
    /// `init` and `join`. It must differ from `--port`.
    #[arg(long, env = "REKHA_INTERNAL_PORT")]
    internal_port: Option<u16>,
    /// This node's unique id. `0` assigns one: `init` uses 1, `join` asks the
    /// cluster for the next free id.
    #[arg(long, default_value_t = 0, env = "REKHA_NODE_ID")]
    node_id: u64,
    /// Raft heartbeat interval in milliseconds.
    #[arg(long, env = "REKHA_HEARTBEAT_MS", default_value_t = 200)]
    heartbeat_ms: u64,
    /// Raft election timeout floor in milliseconds.
    #[arg(long, env = "REKHA_ELECTION_MIN_MS", default_value_t = 800)]
    election_min_ms: u64,
    /// Raft election timeout ceiling in milliseconds.
    #[arg(long, env = "REKHA_ELECTION_MAX_MS", default_value_t = 1600)]
    election_max_ms: u64,
    /// Path to the cluster CA certificate (PEM).
    #[arg(long, env = "REKHA_TLS_CA")]
    tls_ca: Option<String>,
    /// Path to this node's TLS certificate (PEM).
    #[arg(long, env = "REKHA_TLS_CERT")]
    tls_cert: Option<String>,
    /// Path to this node's TLS private key (PEM).
    #[arg(long, env = "REKHA_TLS_KEY")]
    tls_key: Option<String>,
    /// Number of placement shards.
    #[arg(long, env = "REKHA_SHARDS", default_value_t = 0)]
    shards: u32,
    /// Replicas per shard. Three tolerates one node loss.
    #[arg(long, env = "REKHA_REPLICATION_FACTOR", default_value_t = 3)]
    replication_factor: usize,
    /// What a successful write promises about surviving a crash.
    #[arg(
        long,
        env = "REKHA_WAL_DURABILITY",
        default_value = "durable",
        value_name = "durable|relaxed"
    )]
    wal_durability: rekha_engine::Durability,
    /// Supply the first admin key from a file instead of generating one.
    #[arg(long, env = "REKHA_ADMIN_KEY_FILE")]
    admin_key_file: Option<String>,
    /// Lifetime of the generated bootstrap admin key. `0` disables expiry.
    #[arg(long, default_value = "24h", env = "REKHA_BOOTSTRAP_KEY_TTL")]
    bootstrap_key_ttl: String,
    /// Where to write the generated bootstrap admin key. Defaults to
    /// `<data-dir>/bootstrap-admin.key`.
    #[arg(long, env = "REKHA_BOOTSTRAP_KEY_OUT")]
    bootstrap_key_out: Option<String>,
    /// Legacy single-node mode: local WAL, no shards, no cluster metadata
    /// placement. Used by recovery tests and for opening a pre-cluster data
    /// directory.
    #[arg(long, hide = true, default_value_t = false, env = "REKHA_SINGLE_NODE")]
    single_node: bool,
    /// Fixed initial topology, for tests and migration only.
    #[arg(long, hide = true, default_value = "", env = "REKHA_PEERS")]
    peers: String,
    /// Initialize a fixed topology instead of the dynamic `init`/`join` flow.
    #[arg(long, hide = true, default_value_t = false, env = "REKHA_BOOTSTRAP")]
    bootstrap: bool,
    /// Minimum log level. Raft internals stay at `warn` unless
    /// `--log-filter` overrides them.
    #[arg(long, value_enum, env = "REKHA_LOG_LEVEL")]
    log_level: Option<telemetry::LogLevel>,
    /// Full `tracing` filter directives, for example
    /// `"debug,openraft=info"`. Overrides `--log-level`.
    #[arg(long, env = "REKHA_LOG", value_name = "DIRECTIVES")]
    log_filter: Option<String>,
    /// Log output format. `auto` is text on a terminal and JSON otherwise.
    #[arg(long, value_enum, env = "REKHA_LOG_FORMAT", default_value = "auto")]
    log_format: telemetry::LogFormat,
}

#[derive(Subcommand)]
enum Command {
    /// Create a one-node cluster in a fresh data directory and serve it.
    ///
    /// Additional nodes join with `rekha join`. This node owns the first
    /// placement and the first admin credential.
    Init {
        #[command(flatten)]
        node: NodeOptions,
    },
    /// Join an existing cluster and serve this node.
    ///
    /// `--adv-address` is the address of a running member. This node derives
    /// its own advertised address from the route to that member. Remote
    /// membership requires `--tls-ca`, `--tls-cert` and `--tls-key`.
    Join {
        /// Address of a running member to join, for example `10.0.0.5:9000`.
        /// The port defaults to 9000.
        #[arg(long, env = "REKHA_JOIN_ADDRESS")]
        adv_address: String,
        #[command(flatten)]
        node: NodeOptions,
    },
    /// Certificate authority operations.
    Ca {
        #[command(subcommand)]
        action: CaAction,
    },
    /// Node certificate operations.
    Cert {
        #[command(subcommand)]
        action: CertAction,
    },
    /// Check a data directory for damage, without modifying it.
    ///
    /// Reports every problem found, not the first: an operator deciding whether
    /// to restore needs the whole list. Exits non-zero if anything would prevent
    /// the node from opening its data.
    Verify {
        /// Data directory to inspect.
        #[arg(long, default_value = "rekha-data", env = "REKHA_DATA_DIR")]
        data_dir: String,
        /// Emit the report as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Copy a data directory into a sealed backup.
    ///
    /// Refuses to write into a directory that already holds a backup: the
    /// previous one is the thing you would need if this one were bad.
    Backup {
        /// Data directory to copy.
        #[arg(long, default_value = "rekha-data", env = "REKHA_DATA_DIR")]
        data_dir: String,
        /// Destination directory (must not exist, or be empty).
        #[arg(long)]
        out: String,
    },
    /// Restore a backup into an empty data directory.
    ///
    /// Stages the copy, verifies it against the backup's manifest, and only then
    /// moves it into place. A refused restore leaves the target untouched.
    Restore {
        /// Data directory to create.
        #[arg(long, default_value = "rekha-data", env = "REKHA_DATA_DIR")]
        data_dir: String,
        /// Backup directory produced by `backup`.
        #[arg(long)]
        from: String,
    },
    /// Collection operations.
    Collection {
        #[command(subcommand)]
        action: CollectionAction,
    },
    /// Cluster membership management.
    Membership {
        #[command(subcommand)]
        action: MembershipAction,
    },
    /// RBAC user and role management.
    Auth {
        #[command(subcommand)]
        action: AuthAction,
    },
    /// Add records to a collection.
    Add {
        /// Collection id (UUID).
        collection_id: String,
        /// JSON file with { ids, embeddings, metadatas?, documents? }.
        file: String,
    },
    /// Upsert records in a collection.
    Upsert {
        /// Collection id (UUID).
        collection_id: String,
        /// JSON file with { ids, embeddings, metadatas?, documents? }.
        file: String,
    },
    /// Update record metadata.
    Update {
        /// Collection id (UUID).
        collection_id: String,
        /// JSON file with { ids, metadatas?, documents? }.
        file: String,
    },
    /// Delete records from a collection.
    Delete {
        /// Collection id (UUID).
        collection_id: String,
        /// JSON array of ids: ["id1", "id2"]
        file: String,
    },
    /// Query a collection.
    Query {
        /// Collection id (UUID).
        collection_id: String,
        /// JSON file with { query_embeddings, n_results?, where_filter? }.
        file: String,
    },
    /// Get records from a collection.
    Get {
        /// Collection id (UUID).
        collection_id: String,
        /// JSON file with { ids: ["id1", "id2"] }.
        file: String,
    },
    /// Count records in a collection.
    Count {
        /// Collection id (UUID).
        collection_id: String,
    },
    /// Interactive Vector Command REPL.
    Repl {
        /// Initial collection to use.
        #[arg(long, short)]
        collection: Option<String>,
        /// API key. Precedence: this flag, then --api-key-file, then
        /// REKHA_API_KEY.
        #[arg(long, hide_env_values = true)]
        api_key: Option<String>,
        /// Read the API key from this file (for example
        /// `<data-dir>/bootstrap-admin.key`).
        #[arg(long)]
        api_key_file: Option<String>,
        /// Emit one compact JSON object per command; no banner or prompts.
        #[arg(long)]
        json: bool,
        /// HTTP timeout in seconds.
        #[arg(long, default_value_t = 10)]
        timeout: u64,
        /// Cluster CA certificate (PEM) for an HTTPS node.
        #[arg(long, env = "REKHA_TLS_CA")]
        tls_ca: Option<String>,
    },
}

#[derive(Subcommand)]
enum CollectionAction {
    /// Create a new collection.
    Create {
        /// Collection name.
        name: String,
        /// Vector dimension.
        dimension: usize,
        /// Distance metric (l2, cosine, ip).
        #[arg(long, default_value = "l2")]
        distance: String,
    },
    /// List all collections.
    List,
    /// Get a collection by id.
    Get {
        /// Collection id (UUID).
        id: String,
    },
    /// Delete a collection.
    Delete {
        /// Collection id (UUID).
        id: String,
    },
}

/// Report a startup or command failure as a sentence, not as a Rust value.
///
/// `Termination for Result` prints the error with `Debug`, which for a typed
/// error is its struct dump: an operator who refused to start because their
/// `--peers` disagreed with the data directory would be shown
/// `VotersDiffer { configured: [1, 2, 3, 4, 5], .. }`. Every error that reaches
/// here already carries a `Display` message written for a human, so this is the
/// one place that decides how it is shown. The exit code is unchanged (1).
fn main() -> std::process::ExitCode {
    // The workspace enables both rustls crypto backends (reqwest and
    // axum-server pull different ones). Pick one explicitly before any TLS
    // configuration is built, or rustls refuses to choose.
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            if telemetry::is_active() {
                tracing::error!(target: "rekha::node", error = %e, "fatal");
            } else {
                eprintln!("Error: {e}");
            }
            std::process::ExitCode::FAILURE
        }
    }
}

/// What this process is.
///
/// Three states rather than a placement and two booleans. `Option<Placement>`
/// used to mean "cluster or single node", which left a node joining an existing
/// cluster with nowhere to land: it either derived a voter set from `--peers`
/// and disagreed with every peer about where shards live, or was mistaken for a
/// single node and opened every collection.
enum Topology {
    /// One process owns everything. There are no shards.
    ///
    /// Retained for legacy single-node data directories; new deployments
    /// start as a one-node cluster.
    #[allow(dead_code)]
    Single,
    /// A voting member of a sharded cluster, placed across these voters.
    Sharded(std::sync::Arc<rekha_cluster::Placement>),
    /// Told to join. Routes by the cluster's placement, hosts nothing.
    Joining(std::sync::Arc<rekha_cluster::Placement>),
}

impl Topology {
    /// Whether this process takes part in consensus, and therefore whether the
    /// engine writes through the log instead of its own WAL.
    fn is_clustered(&self) -> bool {
        !matches!(self, Self::Single)
    }

    /// Which catalog rows this process materializes.
    ///
    /// A joining node owns nothing until it is promoted, so it materializes
    /// nothing. It still holds the catalog, which is what lets it route and
    /// authorize while it catches up.
    fn engine_scope(&self, hosted: &[rekha_cluster::ShardId]) -> rekha_engine::EngineScope {
        match self {
            Self::Single => rekha_engine::EngineScope::All,
            Self::Sharded(_) | Self::Joining(_) => {
                rekha_engine::EngineScope::Shards(hosted.to_vec())
            }
        }
    }
}

/// Ask a running member to admit this node, and return the id it assigned plus
/// the cluster's placement.
///
/// The node's own address is advertised here; it is not a flag separate from
/// the seed. `seed` is the running member, `adv_addr` is this node.
async fn join_cluster(
    seed: &str,
    node_id: u64,
    adv_addr: &str,
    client: &reqwest::Client,
    tls: bool,
) -> Result<(u64, rekha_cluster::Placement, Vec<(u64, String)>), Box<dyn std::error::Error>> {
    let seed = seed.trim().trim_end_matches('/');
    let base = if seed.contains("://") {
        seed.to_string()
    } else if tls {
        format!("https://{seed}")
    } else {
        format!("http://{seed}")
    };
    let endpoint = format!("{base}/internal/cluster/join");
    let body = serde_json::json!({ "node_id": node_id, "addr": adv_addr });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let mut last;
    loop {
        let request = client.post(&endpoint).json(&body);
        match request.send().await {
            Ok(response) if response.status().is_success() => {
                let value: serde_json::Value = response.json().await?;
                let assigned = value["node_id"]
                    .as_u64()
                    .ok_or("the join response has no node_id")?;
                let config: rekha_cluster::PlacementConfig =
                    serde_json::from_value(value["placement"].clone())?;
                let placement = rekha_cluster::Placement::new(
                    config.shard_count,
                    config.replication_factor,
                    config.voters,
                )?;
                let nodes = value["nodes"]
                    .as_array()
                    .map(|nodes| {
                        nodes
                            .iter()
                            .filter_map(|node| {
                                Some((
                                    node["node_id"].as_u64()?,
                                    node["addr"].as_str()?.to_string(),
                                ))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                return Ok((assigned, placement, nodes));
            }
            Ok(response) => last = response.status().to_string(),
            Err(e) => last = e.to_string(),
        }
        if std::time::Instant::now() >= deadline {
            return Err(format!(
                "could not join the cluster at {endpoint} after 60s ({last}). \
                 `--adv-address` takes the internal address of a running member; check it, \
                 and that its TLS certificate is signed by the same cluster CA."
            )
            .into());
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
}

/// Ask a cluster member for the placement this node must route by.
///
/// A joining node has no `--peers`, so the only node it can ask is the one it
/// was told to join. That node answers from its own persisted document, so the
/// joiner ends up with the same three inputs every member has.
///
/// Retried rather than attempted once: `--join` is normally given while the
/// cluster is still starting, and a node that refused to boot because a peer
/// was two seconds from listening would be a poor first experience.
///
/// # Errors
///
/// Returns a message naming the endpoint and the last thing it heard, because
/// "connection refused" from a shell script says nothing about which flag is
/// wrong.
async fn fetch_placement(
    url: &str,
) -> Result<rekha_cluster::Placement, Box<dyn std::error::Error>> {
    let endpoint = format!(
        "{}/internal/cluster/placement",
        url.trim().trim_end_matches('/')
    );
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        // Cluster-internal traffic: a system or `HTTP_PROXY` proxy would send
        // the placement request to something that cannot answer it.
        .no_proxy()
        .build()?;

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    // Assigned by every non-successful attempt before it is read below.
    let mut last;
    loop {
        let request = client.get(&endpoint);
        match request.send().await {
            Ok(response) if response.status().is_success() => {
                let config: rekha_cluster::PlacementConfig = response.json().await?;
                return Ok(rekha_cluster::Placement::new(
                    config.shard_count,
                    config.replication_factor,
                    config.voters,
                )?);
            }
            Ok(response) => last = response.status().to_string(),
            Err(e) => last = e.to_string(),
        }
        if std::time::Instant::now() >= deadline {
            return Err(format!(
                "could not learn the cluster's placement from {endpoint} after 60s ({last}). \
                 `join --adv-address` takes the internal address of a running member."
            )
            .into());
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
}

/// The voter set a group starts with, before any membership entry is replayed.
///
/// Reconstructing membership from the placement document rather than the log is
/// only sound because the two cannot currently diverge: promotion and
/// `remove_member` are not implemented, so a group's voters are exactly the
/// owners the placement assigned. When membership changes land, this must be
/// replaced by a persisted `StoredMembership`.
fn seeded_membership(
    voters: impl IntoIterator<Item = u64>,
    log_id: Option<openraft::LogId<u64>>,
) -> openraft::StoredMembership<u64, u64> {
    let voters: std::collections::BTreeSet<u64> = voters.into_iter().collect();
    openraft::StoredMembership::new(log_id, openraft::Membership::new(vec![voters], ()))
}

/// The HTTP client every command shares.
///
/// `REKHA_API_KEY` used to be read only by `rekha auth …`, so every other
/// command sent an unauthenticated request and a key-protected server answered
/// 401. Attaching the key as a default header fixes the whole command surface at
/// once, including any command added later.
fn cli_http_client() -> Result<Client, reqwest::Error> {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Ok(key) = std::env::var("REKHA_API_KEY")
        && !key.is_empty()
        && let Ok(value) = reqwest::header::HeaderValue::from_str(&key)
    {
        headers.insert("x-chroma-token", value.clone());
        headers.insert("x-api-key", value);
    }
    let mut builder = Client::builder().default_headers(headers);
    // Public HTTPS uses the cluster CA. Reading it here keeps every command
    // working against a TLS node; `cert init`/system trust is not required.
    if let Ok(path) = std::env::var("REKHA_TLS_CA")
        && let Ok(bytes) = std::fs::read(path)
        && let Ok(cert) = reqwest::Certificate::from_pem(&bytes)
    {
        builder = builder.add_root_certificate(cert);
    }
    builder.build()
}

#[tokio::main]
async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let client = cli_http_client()?;

    match cli.command {
        Command::Init { node } => {
            run_node(node, None).await?;
        }

        Command::Join { adv_address, node } => {
            run_node(node, Some(adv_address)).await?;
        }

        Command::Ca { action } => match action {
            CaAction::Init { out } => {
                use rcgen::{
                    BasicConstraints, CertificateParams, DnType, IsCa, KeyPair, KeyUsagePurpose,
                };
                let dir = std::path::Path::new(&out);
                std::fs::create_dir_all(dir)?;
                let mut params = CertificateParams::new(Vec::<String>::new())?;
                params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
                // OpenSSL refuses a CA without an explicit key usage extension.
                params.key_usages = vec![
                    KeyUsagePurpose::KeyCertSign,
                    KeyUsagePurpose::CrlSign,
                    KeyUsagePurpose::DigitalSignature,
                ];
                params
                    .distinguished_name
                    .push(DnType::CommonName, "rekha cluster CA");
                let key = KeyPair::generate()?;
                let cert = params.self_signed(&key)?;
                let ca_path = dir.join("ca.pem");
                let key_path = dir.join("ca-key.pem");
                write_public(&ca_path, &cert.pem())?;
                write_private(&key_path, &key.serialize_pem())?;
                println!("CA certificate: {}", ca_path.display());
                println!("CA private key: {} (keep this offline)", key_path.display());
            }
        },

        Command::Cert { action } => match action {
            CertAction::Issue {
                ca,
                ca_key,
                addr,
                node_id,
                out,
            } => {
                use rcgen::{CertificateParams, DnType, ExtendedKeyUsagePurpose, KeyPair};
                let ca_pem = std::fs::read_to_string(&ca)?;
                let ca_key_pem = std::fs::read_to_string(&ca_key)?;
                let ca_params = CertificateParams::from_ca_cert_pem(&ca_pem)?;
                let issuer_key = KeyPair::from_pem(&ca_key_pem)?;
                let issuer = ca_params.self_signed(&issuer_key)?;

                let host = host_of(&addr);
                let mut params = CertificateParams::new(vec![host.to_string()])?;
                let name = match node_id {
                    Some(id) => format!("rekha-node-{id}"),
                    None => format!("rekha-node-{host}"),
                };
                params.distinguished_name.push(DnType::CommonName, name);
                params
                    .extended_key_usages
                    .push(ExtendedKeyUsagePurpose::ServerAuth);
                params
                    .extended_key_usages
                    .push(ExtendedKeyUsagePurpose::ClientAuth);
                // OpenSSL (and therefore the Python `ssl` module used by
                // chromadb/httpx) rejects a leaf that does not name its
                // issuer's key identifier, even though rustls accepts it.
                params.use_authority_key_identifier_extension = true;

                let key = KeyPair::generate()?;
                let cert = params.signed_by(&key, &issuer, &issuer_key)?;

                let dir = std::path::Path::new(&out);
                std::fs::create_dir_all(dir)?;
                let cert_path = dir.join("node.pem");
                let key_path = dir.join("node-key.pem");
                write_public(&cert_path, &cert.pem())?;
                write_private(&key_path, &key.serialize_pem())?;
                println!("Node certificate: {}", cert_path.display());
                println!("Node private key: {}", key_path.display());
                println!("Valid for: {host}");
            }
        },

        Command::Verify { data_dir, json } => {
            use rekha_engine::verify::{Severity, verify_data_dir};

            let report = verify_data_dir(std::path::Path::new(&data_dir))?;
            let errors = report.count(Severity::Error);
            let warnings = report.count(Severity::Warning);

            if json {
                let findings: Vec<serde_json::Value> = report
                    .findings
                    .iter()
                    .map(|f| {
                        serde_json::json!({
                            "collection": f.scope,
                            "class": f.class.as_str(),
                            "severity": match f.class.severity() {
                                Severity::Error => "error",
                                Severity::Warning => "warning",
                            },
                            "detail": f.detail,
                        })
                    })
                    .collect();
                println!(
                    "{}",
                    serde_json::json!({
                        "data_dir": data_dir,
                        "collections": report.collections,
                        "wal_records": report.wal_records,
                        "errors": errors,
                        "warnings": warnings,
                        "clean": report.is_clean(),
                        "findings": findings,
                    })
                );
            } else {
                for finding in &report.findings {
                    let severity = match finding.class.severity() {
                        Severity::Error => "ERROR",
                        Severity::Warning => "WARN ",
                    };
                    println!(
                        "{severity} {:<22} {}: {}",
                        finding.class.as_str(),
                        finding.scope,
                        finding.detail
                    );
                }
                println!(
                    "{} collections, {} WAL records, {errors} error(s), {warnings} warning(s)",
                    report.collections, report.wal_records
                );
                if report.is_clean() {
                    println!("clean");
                }
            }

            if !report.is_clean() {
                std::process::exit(1);
            }
        }

        Command::Backup { data_dir, out } => {
            match rekha_engine::backup::create_backup(
                std::path::Path::new(&data_dir),
                std::path::Path::new(&out),
            ) {
                Ok(report) => println!(
                    "backup: {} files, {} bytes -> {out}",
                    report.files, report.bytes
                ),
                Err(e) => {
                    eprintln!("backup failed: {e}");
                    std::process::exit(1);
                }
            }
        }

        Command::Restore { data_dir, from } => {
            match rekha_engine::backup::restore_backup(
                std::path::Path::new(&from),
                std::path::Path::new(&data_dir),
            ) {
                Ok(report) => println!(
                    "restore: {} files, {} bytes -> {data_dir}",
                    report.files, report.bytes
                ),
                Err(e) => {
                    eprintln!("restore failed: {e}");
                    std::process::exit(1);
                }
            }
        }

        Command::Collection { action } => match action {
            CollectionAction::Create {
                name,
                dimension,
                distance,
            } => {
                let body = serde_json::json!({
                    "name": name,
                    "dimension": dimension,
                    "distance": distance,
                });
                let resp = client
                    .post(format!("{}/api/v2/collections", cli.url))
                    .json(&body)
                    .send()
                    .await?;
                print_response(resp).await?;
            }
            CollectionAction::List => {
                let resp = client
                    .get(format!("{}/api/v2/collections", cli.url))
                    .send()
                    .await?;
                print_response(resp).await?;
            }
            CollectionAction::Get { id } => {
                let resp = client
                    .get(format!("{}/api/v2/collections/{id}", cli.url))
                    .send()
                    .await?;
                print_response(resp).await?;
            }
            CollectionAction::Delete { id } => {
                let resp = client
                    .delete(format!("{}/api/v2/collections/{id}", cli.url))
                    .send()
                    .await?;
                print_response(resp).await?;
            }
        },

        Command::Add {
            collection_id,
            file,
        } => {
            let body = std::fs::read_to_string(&file)?;
            let body: Value = serde_json::from_str(&body)?;
            let resp = client
                .post(format!(
                    "{}/api/v2/collections/{collection_id}/add",
                    cli.url
                ))
                .json(&body)
                .send()
                .await?;
            print_response(resp).await?;
        }

        Command::Upsert {
            collection_id,
            file,
        } => {
            let body = std::fs::read_to_string(&file)?;
            let body: Value = serde_json::from_str(&body)?;
            let resp = client
                .post(format!(
                    "{}/api/v2/collections/{collection_id}/upsert",
                    cli.url
                ))
                .json(&body)
                .send()
                .await?;
            print_response(resp).await?;
        }

        Command::Update {
            collection_id,
            file,
        } => {
            let body = std::fs::read_to_string(&file)?;
            let body: Value = serde_json::from_str(&body)?;
            let resp = client
                .post(format!(
                    "{}/api/v2/collections/{collection_id}/update",
                    cli.url
                ))
                .json(&body)
                .send()
                .await?;
            print_response(resp).await?;
        }

        Command::Delete {
            collection_id,
            file,
        } => {
            let body = std::fs::read_to_string(&file)?;
            let body: Value = serde_json::from_str(&body)?;
            // `rekha delete` documents the file as a bare array of ids, while
            // the endpoint takes `{ "ids": [...] }`. Accepting both keeps every
            // operator's existing script working; sending the array straight
            // through was a 422 that looked like a server bug.
            let body = match body {
                Value::Array(ids) => serde_json::json!({ "ids": ids }),
                other => other,
            };
            let resp = client
                .post(format!(
                    "{}/api/v2/collections/{collection_id}/delete",
                    cli.url
                ))
                .json(&body)
                .send()
                .await?;
            print_response(resp).await?;
        }

        Command::Query {
            collection_id,
            file,
        } => {
            let body = std::fs::read_to_string(&file)?;
            let body: Value = serde_json::from_str(&body)?;
            let resp = client
                .post(format!(
                    "{}/api/v2/collections/{collection_id}/query",
                    cli.url
                ))
                .json(&body)
                .send()
                .await?;
            print_response(resp).await?;
        }

        Command::Get {
            collection_id,
            file,
        } => {
            let body = std::fs::read_to_string(&file)?;
            let body: Value = serde_json::from_str(&body)?;
            let resp = client
                .post(format!(
                    "{}/api/v2/collections/{collection_id}/get",
                    cli.url
                ))
                .json(&body)
                .send()
                .await?;
            print_response(resp).await?;
        }

        Command::Count { collection_id } => {
            let resp = client
                .post(format!(
                    "{}/api/v2/collections/{collection_id}/count",
                    cli.url
                ))
                .send()
                .await?;
            print_response(resp).await?;
        }

        Command::Repl {
            collection,
            api_key,
            api_key_file,
            json,
            timeout,
            tls_ca,
        } => {
            repl::run_repl(
                cli.url,
                repl::ReplOptions {
                    collection,
                    api_key,
                    api_key_file,
                    json,
                    timeout,
                    tls_ca,
                },
            )
            .await?;
        }

        Command::Membership { action } => {
            // Cluster administration is on the public API behind RBAC. The
            // CLI's default headers carry the API key.
            match action {
                MembershipAction::List => {
                    let resp = client
                        .get(format!("{}/api/v2/cluster/membership", cli.url))
                        .send()
                        .await?;
                    print_response(resp).await?;
                }
                MembershipAction::Add { node_id, addr } => {
                    let body = serde_json::json!({ "node_id": node_id, "addr": addr });
                    let resp = client
                        .post(format!("{}/api/v2/cluster/add_learner", cli.url))
                        .json(&body)
                        .send()
                        .await?;
                    print_response(resp).await?;
                }
                MembershipAction::Remove { node_id } => {
                    let body = serde_json::json!({ "node_id": node_id });
                    let resp = client
                        .post(format!("{}/api/v2/cluster/remove_member", cli.url))
                        .json(&body)
                        .send()
                        .await?;
                    print_response(resp).await?;
                }
            }
        }

        Command::Auth { action } => {
            // Attach auth header if REKHA_API_KEY is set
            let auth_header = std::env::var("REKHA_API_KEY").ok();
            let mut req_builder;
            match action {
                AuthAction::CreateUser { name } => {
                    let body = serde_json::json!({ "name": name });
                    req_builder = client.post(format!("{}/api/v2/auth/users", cli.url));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.json(&body).send().await?;
                    print_response(resp).await?;
                }
                AuthAction::ListUsers => {
                    req_builder = client.get(format!("{}/api/v2/auth/users", cli.url));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.send().await?;
                    print_response(resp).await?;
                }
                AuthAction::DeleteUser { id } => {
                    req_builder = client.delete(format!("{}/api/v2/auth/users/{id}", cli.url));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.send().await?;
                    print_response(resp).await?;
                }
                AuthAction::CreateKey {
                    user_id,
                    label,
                    expires_in,
                } => {
                    let mut body = serde_json::json!({ "name": label });
                    if let Some(raw) = expires_in {
                        let ttl = parse_duration_ms(&raw)?;
                        let now = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_millis() as u64;
                        body["expires_at_ms"] = serde_json::json!(now.saturating_add(ttl));
                    }
                    req_builder =
                        client.post(format!("{}/api/v2/auth/users/{user_id}/keys", cli.url));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.json(&body).send().await?;
                    print_response(resp).await?;
                }
                AuthAction::ListKeys { user_id } => {
                    req_builder =
                        client.get(format!("{}/api/v2/auth/users/{user_id}/keys", cli.url));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.send().await?;
                    print_response(resp).await?;
                }
                AuthAction::DeleteKey { user_id, hash } => {
                    req_builder = client.delete(format!(
                        "{}/api/v2/auth/users/{user_id}/keys/{hash}",
                        cli.url
                    ));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.send().await?;
                    print_response(resp).await?;
                }
                AuthAction::CreateRole { name, description } => {
                    let body = serde_json::json!({ "name": name, "description": description });
                    req_builder = client.post(format!("{}/api/v2/auth/roles", cli.url));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.json(&body).send().await?;
                    print_response(resp).await?;
                }
                AuthAction::ListRoles => {
                    req_builder = client.get(format!("{}/api/v2/auth/roles", cli.url));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.send().await?;
                    print_response(resp).await?;
                }
                AuthAction::DeleteRole { id } => {
                    req_builder = client.delete(format!("{}/api/v2/auth/roles/{id}", cli.url));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.send().await?;
                    print_response(resp).await?;
                }
                AuthAction::AddPermission {
                    role_id,
                    action: perm_action,
                    tenant,
                    database,
                } => {
                    let mut body = serde_json::json!({ "action": perm_action });
                    if let Some(t) = tenant {
                        body["tenant"] = serde_json::Value::String(t);
                    }
                    if let Some(d) = database {
                        body["database"] = serde_json::Value::String(d);
                    }
                    req_builder = client.post(format!(
                        "{}/api/v2/auth/roles/{role_id}/permissions",
                        cli.url
                    ));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.json(&body).send().await?;
                    print_response(resp).await?;
                }
                AuthAction::AssignRole { user_id, role_id } => {
                    let body = serde_json::json!({ "role_id": role_id });
                    req_builder =
                        client.post(format!("{}/api/v2/auth/users/{user_id}/roles", cli.url));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.json(&body).send().await?;
                    print_response(resp).await?;
                }
                AuthAction::UnassignRole { user_id, role_id } => {
                    req_builder = client.delete(format!(
                        "{}/api/v2/auth/users/{user_id}/roles/{role_id}",
                        cli.url
                    ));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.send().await?;
                    print_response(resp).await?;
                }
                AuthAction::Whoami => {
                    req_builder = client.get(format!("{}/api/v2/auth/whoami", cli.url));
                    if let Some(ref key) = auth_header {
                        req_builder = req_builder.header("x-api-key", key);
                    }
                    let resp = req_builder.send().await?;
                    print_response(resp).await?;
                }
            }
        }
    }

    Ok(())
}

async fn run_node(
    node: NodeOptions,
    join_seed: Option<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let NodeOptions {
        data_dir,
        port,
        internal_port,
        node_id,
        heartbeat_ms,
        election_min_ms,
        election_max_ms,
        tls_ca,
        tls_cert,
        tls_key,
        shards,
        replication_factor,
        wal_durability,
        admin_key_file,
        bootstrap_key_ttl,
        bootstrap_key_out,
        single_node,
        peers,
        bootstrap: fixed_bootstrap,
        log_level,
        log_filter,
        log_format,
    } = node;
    telemetry::init(telemetry::LogConfig {
        level: log_level,
        filter: log_filter,
        format: log_format,
    })?;
    let join = join_seed;
    // A fixed topology is the hidden test/migration path. The supported flow
    // starts one node and joins the rest.
    let fixed_peers = rekha_cluster::parse_peers(&peers)?;
    let fixed_topology = !fixed_peers.is_empty();
    if fixed_topology && join.is_some() {
        return Err("a fixed --peers topology cannot be combined with `join`".into());
    }
    let bootstrap = if fixed_topology {
        fixed_bootstrap
    } else {
        join.is_none()
    };

    // The supported flow always has a separate internal listener. The hidden
    // fixed-topology path keeps the combined listener when no port is given,
    // because its peers point at the public ports.
    let internal_port = if fixed_topology {
        internal_port
    } else {
        Some(internal_port.unwrap_or(9000))
    };

    // The cluster credential is the node's TLS certificate. The internal
    // listener requires a client certificate signed by the CA; the peer client
    // presents this node's certificate and trusts the CA. Without TLS the node
    // is local-only and binds the internal listener to loopback.
    let tls = match (&tls_ca, &tls_cert, &tls_key) {
        (Some(ca), Some(cert), Some(key)) => Some(tls::TlsFiles::load(ca, cert, key)?),
        (None, None, None) => None,
        _ => {
            return Err("--tls-ca, --tls-cert and --tls-key must be supplied together".into());
        }
    };
    let internal_tls = tls.is_some();
    if internal_tls && internal_port.is_none() {
        return Err(
            "TLS requires --internal-port: the internal listener terminates mTLS, and \
             public clients cannot be asked for a node certificate"
                .into(),
        );
    }
    let peer_client = tls.as_ref().map(tls::TlsFiles::peer_client).transpose()?;
    let peer_http = peer_client.clone().unwrap_or_else(|| {
        reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap_or_default()
    });
    let bootstrap_ttl = if bootstrap_key_ttl.trim() == "0" {
        None
    } else {
        Some(parse_duration_ms(&bootstrap_key_ttl)?)
    };
    let supplied_admin = admin_key_file
        .as_deref()
        .map(rekha_auth::bootstrap::read_key_file)
        .transpose()?;
    let bootstrap_key_path = bootstrap_key_out
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            rekha_auth::bootstrap::default_key_path(std::path::Path::new(&data_dir))
        });

    // Without TLS this node is local-only. A remote seed would need an
    // unauthenticated internal listener, which is refused rather than exposed.
    if !internal_tls && let Some(seed) = join.as_deref() {
        let seed = seed.trim().trim_end_matches('/');
        let seed = seed.split_once("://").map_or(seed, |(_, rest)| rest);
        let (host, _) = split_host_port(seed);
        if !is_loopback_host(host) {
            return Err(format!(
                "--adv-address {seed} is remote, but this node has no TLS certificates. \
                 A local-only cluster cannot accept remote members; supply \
                 --tls-ca/--tls-cert/--tls-key."
            )
            .into());
        }
    }

    // The address this node advertises to the cluster. Without TLS it is
    // loopback; with TLS it is the address the OS uses to reach the seed (or
    // the default route for `init`). `REKHA_ADVERTISE_ADDR` overrides the
    // detection for multi-homed hosts.
    let advertised = resolve_advertised(
        !internal_tls,
        join.as_deref(),
        internal_port.unwrap_or(port),
        internal_tls,
    )?;
    let internal_bind_host = if internal_tls { "0.0.0.0" } else { "127.0.0.1" };
    let internal_loopback = !internal_tls;

    let dir = std::path::Path::new(&data_dir);
    let placement_path = dir.join(rekha_cluster::PlacementConfig::FILE);
    let mut first_join = false;
    let mut joined_nodes: Vec<(u64, String)> = Vec::new();
    let mut node_id = node_id;
    if let Some(seed) = join.as_deref() {
        if !placement_path.exists() {
            // One command: ask the member to admit us, learn the placement, and
            // persist both before serving so a restart needs no seed.
            let seed = with_default_port(seed, 9000);
            let (assigned, placement, nodes) =
                join_cluster(&seed, node_id, &advertised, &peer_http, internal_tls).await?;
            NodeIdentity::open_or_create(dir, assigned)?;
            placement.save(dir)?;
            joined_nodes = nodes;
            node_id = assigned;
            first_join = true;
        } else if node_id == 0 {
            node_id = NodeIdentity::read(dir)?
                .map(|identity| identity.node_id())
                .ok_or(
                    "this data directory has a placement but no node.id; restore it from a backup",
                )?;
        }
    } else if node_id == 0 {
        // The first node of a new cluster. `--node-id 0` means "assign", and the
        // only sensible assignment for the creator is 1.
        node_id = 1;
    }
    use std::sync::Arc;

    use rekha_api::{AppState, internal_router, public_router, router};
    use std::sync::atomic::AtomicBool;

    use rekha_cluster::{
        ClusterStateMachine, LeaderTracker, NodeIdentity, PeerDirectory, Placement,
        RaftNetworkFactoryImpl, RedbLogStore, ShardCluster, ShardId,
    };
    use rekha_engine::{Engine, EngineConfig};
    use rekha_storage::{LocalStorage, RedbCatalog};

    // Two listeners on one port fail with an `Address already in use`
    // after Raft has started, which leaves a half-initialized data
    // directory and a misleading error. It is a configuration mistake;
    // refuse it before anything opens.
    if internal_port == Some(port) {
        return Err(
            "--internal-port must differ from --port: the internal listener would \
                     collide with the public one"
                .into(),
        );
    }

    let wal_dir = std::path::PathBuf::from(&data_dir).join("wal");
    std::fs::create_dir_all(&wal_dir)?;

    // A node id belongs to a data directory. Refusing on mismatch keeps
    // a replaced or cloned disk from campaigning under an id another
    // node already holds.
    let identity = NodeIdentity::open_or_create(std::path::Path::new(&data_dir), node_id)?;
    let node_id = identity.node_id();

    // The pepper is optional. Keys are high-entropy, so a stolen
    // catalog yields hashes that cannot be cracked; the pepper is
    // defence in depth for deployments that want a secret the data
    // directory does not contain.
    let pepper = rekha_core::auth::pepper_from_env();
    let catalog_path = std::path::PathBuf::from(&data_dir).join("catalog.redb");
    let catalog = Arc::new(
        RedbCatalog::open_with_pepper(catalog_path.clone(), pepper.clone()).map_err(|e| {
            format!(
                "could not open {}: {e}. This data directory is damaged or was written by \
                 an incompatible version; use a fresh --data-dir, or restore it from a backup.",
                catalog_path.display()
            )
        })?,
    );
    // Authentication and authorization live in their own store. Every
    // node opens it; only the metadata leader writes through the log.
    let auth = Arc::new(rekha_auth::AuthService::new(
        Arc::new(rekha_auth::AuthStore::open(
            std::path::PathBuf::from(&data_dir).join("auth.redb"),
        )?),
        pepper.clone(),
    ));
    auth.ensure_builtin_roles()?;
    // Existing deployments kept their RBAC rows in `catalog.redb`. Move them
    // into `auth.redb` once, before any authentication happens, so their keys
    // keep working.
    if !auth.has_users()? {
        migrate_catalog_auth(catalog.as_ref(), &auth)?;
    }
    let storage = Arc::new(LocalStorage::new(
        std::path::PathBuf::from(&data_dir).join("objects"),
    ));
    // Cluster mode gets its durability from the Raft log, so the engine
    // must not also append to its own WAL: that would fsync every write
    // twice. Single-node mode is unchanged. Which mode this is comes
    // from the placement below, not from a flag: the flag is an input.

    // One address book for the process. It is loaded from disk so a
    // restart needs no flags, then extended by committed membership
    // entries. This node's own advertised address is seeded locally
    // because no one else is guaranteed to have recorded it yet.
    let peer_dir = if fixed_topology {
        PeerDirectory::new(&fixed_peers)
    } else {
        PeerDirectory::load(std::path::Path::new(&data_dir))?
    };
    for (id, addr) in &joined_nodes {
        peer_dir.insert(*id, addr.clone());
    }
    if !single_node {
        if !peer_dir.contains(node_id) {
            peer_dir.insert(node_id, advertised.clone());
        }
        let _ = peer_dir.save(std::path::Path::new(&data_dir));
    }

    // Placement is a property of the cluster, not of a start. A fresh
    // `init` seeds a one-node cluster; a restart reads the persisted
    // document. A joining node starts with no voters and receives them
    // from the member it contacts.
    let seed_voters: Vec<u64> = if fixed_topology {
        fixed_peers.iter().map(|peer| peer.node_id).collect()
    } else if join.is_some() {
        Vec::new()
    } else if peer_dir.is_empty() {
        vec![node_id]
    } else {
        peer_dir.ids()
    };
    let placement = if single_node {
        None
    } else {
        Some(Placement::open(
            std::path::Path::new(&data_dir),
            shards,
            replication_factor,
            &seed_voters,
        )?)
    }
    .flatten();

    let topology = match (join.as_deref(), placement) {
        (Some(url), None) => {
            let placement = fetch_placement(&with_default_port(url, 9000)).await?;
            placement.save(std::path::Path::new(&data_dir))?;
            Topology::Joining(std::sync::Arc::new(placement))
        }
        // A restart of a node that already joined: the persisted
        // document is the authority and the seed is not contacted.
        (Some(_), Some(placement)) => {
            if first_join {
                Topology::Joining(std::sync::Arc::new(placement))
            } else {
                Topology::Sharded(std::sync::Arc::new(placement))
            }
        }
        (None, Some(placement)) => Topology::Sharded(std::sync::Arc::new(placement)),
        (None, None) => {
            if single_node {
                Topology::Single
            } else {
                return Err(
                    "this data directory has no placement; start it with `rekha init`".into(),
                );
            }
        }
    };
    match &topology {
        Topology::Sharded(placement) => tracing::info!(
            target: "rekha::node",
            shards = placement.shard_count(),
            replication_factor = placement.replication_factor(),
            voters = ?placement.voters(),
            "topology"
        ),
        Topology::Joining(placement) => tracing::info!(
            target: "rekha::node",
            node_id,
            shards = placement.shard_count(),
            replication_factor = placement.replication_factor(),
            voters = ?placement.voters(),
            "joining as a learner; this node hosts no shards until promoted"
        ),
        Topology::Single => tracing::info!(target: "rekha::node", "single-node topology"),
    }

    // The shards this node replicates, computed once and used for both
    // the engine's row filter and the consensus groups it runs. A node
    // that filtered with one set and voted with another would open data
    // it does not own, or refuse data it does.
    let hosted_shards: Vec<ShardId> = match &topology {
        Topology::Sharded(placement) => (0..placement.shard_count())
            .map(ShardId)
            .filter(|shard| placement.owns(*shard, node_id))
            .collect(),
        // A joining node routes but must not host: whether it is
        // destined to own a shard is a decision that comes with
        // promotion, not with reading someone else's placement.
        Topology::Single | Topology::Joining(_) => Vec::new(),
    };
    let config = EngineConfig {
        // Which catalog rows are this node's data.
        node_id,
        scope: topology.engine_scope(&hosted_shards),
        durability: wal_durability,
        apply_mode: if topology.is_clustered() {
            rekha_engine::ApplyMode::Committed
        } else {
            rekha_engine::ApplyMode::Durable
        },
        ..EngineConfig::default()
    };
    if !wal_durability.is_durable() {
        tracing::warn!(
            target: "rekha::node",
            durability = %wal_durability,
            "relaxed WAL durability can discard acknowledged writes on power loss"
        );
    }
    tracing::info!(target: "rekha::node", durability = %wal_durability, "wal durability");
    let apply_mode = config.apply_mode;
    let engine = Arc::new(Engine::open(catalog, storage, &wal_dir, config)?);

    // Built-in roles are materialised from one table on every node, with
    // ids derived from the role name, so the same role is the same row
    // everywhere. They are not log entries — which is exactly why the
    // ids must be deterministic rather than random per node.
    engine.catalog().ensure_builtin_roles()?;
    // The server never reads an API key from the environment. If one is
    // set it is a client credential for the CLI, not a server
    // bootstrap secret.
    if std::env::var("REKHA_API_KEY").is_ok() {
        tracing::warn!(
            target: "rekha::node",
            "REKHA_API_KEY is a client-side credential; the server ignores it. \
             The bootstrap admin key is written to <data-dir>/bootstrap-admin.key."
        );
    }
    // A clustered deployment writes its bootstrap admin through the log
    // below, once a leader exists. A legacy single-node directory has no
    // placement, so it cannot propose through a metadata group yet;
    // create the admin locally. The key is written to a 0600 file, not
    // printed.
    if !topology.is_clustered()
        && let Some(bootstrap) =
            auth.prepare_bootstrap_admin(supplied_admin.clone(), bootstrap_ttl)?
    {
        auth.apply(&bootstrap.command)?;
        rekha_auth::bootstrap::write_key_file(&bootstrap_key_path, &bootstrap.issued.plaintext)?;
        tracing::info!(
            target: "rekha::node",
            user_id = %bootstrap.issued.user_id,
            path = %bootstrap_key_path.display(),
            "bootstrap admin key created"
        );
    }

    // Whether this node already holds the cluster's bootstrap
    // credentials. A fresh cluster starts false and the metadata apply
    // flips it; a restart, or a node restored from a snapshot with
    // users, starts true. `/ready` gates on it so a client cannot
    // authenticate before the role assignment has landed.
    let bootstrap_ready = Arc::new(AtomicBool::new(auth.has_users()?));

    // Create Raft components.
    let mut log_store =
        RedbLogStore::open(std::path::PathBuf::from(&data_dir).join("raft_log.redb"))?;
    // If this log was previously compacted, the entries that carried
    // the membership and the applied boundary are gone. Both have to be
    // restored before Raft starts, or it asks for a prefix that no
    // longer exists and refuses to start.
    let purge_watermark = log_store.purge_watermark().await;
    let mut sm = ClusterStateMachine::new();
    sm.set_bootstrap_ready_flag(bootstrap_ready.clone());
    // Replicated RBAC/collection operations are applied by the state
    // machine, not the HTTP handlers, so it must hold the catalog or
    // every replicated administrative change silently no-ops.
    sm.set_catalog(engine.catalog());
    sm.set_auth(auth.clone());
    sm.set_engine(engine.clone() as Arc<dyn rekha_cluster::EngineSnapshotProvider>);
    // The state machine is what learns a new node's address when the
    // entry commits, so it has to write into the same directory the
    // network factory reads from.
    sm.set_addresses(peer_dir.clone());
    let apply_failure = Arc::new(rekha_cluster::ApplyFailureState::new());
    sm.set_apply_failure_state(apply_failure.clone());
    // Where this group's snapshots live. A clustered node must have one:
    // openraft only asks for a snapshot when a follower is behind the
    // purged prefix, and a node that cannot answer that has no way to
    // recover the follower.
    // Under the engine's storage directory (beside the WALs and
    // checkpoints), so the archive and the staging area are on the same
    // filesystem as the data they describe.
    let snapshot_root = wal_dir.join("snapshots");
    sm.set_snapshot_store(Arc::new(rekha_cluster::SnapshotStore::open(
        snapshot_root.join("metadata"),
        sm.group_label(),
    )?));

    // Resume from the compaction boundary. Without this, the state
    // machine reports "applied nothing" and openraft tries to replay
    // the purged prefix.
    //
    // Everything here is gated on an actual purge. On a first start the
    // log is intact and replay reconstructs all of it; seeding it early
    // would give the node a voter set before the cluster has been
    // initialised, which changes election behaviour rather than
    // recovering it.
    if let Some(boundary) = purge_watermark {
        // The maps this machine carries in a snapshot are normally
        // rebuilt by replaying the log. Those entries are gone, so seed
        // them from the sources that are durable regardless: the
        // catalog for placement, the peer list for addresses.
        sm.seed_nodes(
            peer_dir
                .ids()
                .into_iter()
                .filter_map(|id| peer_dir.addr(id).map(|addr| (id, addr))),
        );
        if let Err(e) = sm.seed_placements(engine.catalog().as_ref()) {
            // Not fatal: a node that routes by catalog row still serves,
            // and this only affects what a future snapshot would contain.
            tracing::warn!(
                target: "rekha::node",
                error = %e,
                "placement could not be rebuilt from the catalog"
            );
        }
        let voters: Vec<u64> = match &topology {
            Topology::Sharded(placement) | Topology::Joining(placement) => {
                placement.voters().to_vec()
            }
            Topology::Single => vec![node_id],
        };
        sm.resume_from(Some(boundary), seeded_membership(voters, Some(boundary)));
        tracing::info!(
            target: "rekha::node",
            boundary = boundary.index,
            "resuming after log compaction; state before the boundary is in durable storage"
        );
    }
    let network = RaftNetworkFactoryImpl::new(peer_dir.clone()).with_http_client(peer_http.clone());
    // Election timing is a durability-adjacent decision, so it is
    // validated rather than trusted. A heartbeat that cannot outpace
    // the election floor produces a cluster that elects under load for
    // no reason; a ceiling below the floor is a config error that
    // openraft would otherwise absorb silently.
    if election_min_ms <= heartbeat_ms * 2 {
        return Err(format!(
            "--election-min-ms ({election_min_ms}) must exceed twice \
                     --heartbeat-ms ({heartbeat_ms}): heartbeats could not arrive fast \
                     enough to prevent elections"
        )
        .into());
    }
    if election_max_ms < election_min_ms {
        return Err(format!(
            "--election-max-ms ({election_max_ms}) is below \
                     --election-min-ms ({election_min_ms})"
        )
        .into());
    }

    // Snapshotting is what purges the Raft log, and purging shortens the
    // history a node can replay. Two recoveries have to stay possible:
    //
    // * a node that **restarts** resumes from the purge watermark, since
    //   its applied state is in durable storage;
    // * a node that **fell behind** is repaired by installing a snapshot
    //   the leader persisted and streams in chunks.
    //
    // Both are implemented and tested. The default stays off anyway: with
    // purge enabled, membership is reconstructed from the placement
    // document at the watermark, which is sound only while membership is
    // static — promotion and removal are not implemented yet. An operator
    // who needs the disk bound back can enable it for a cluster that is
    // not being resized.
    let snapshot_every: u64 = match std::env::var("REKHA_SNAPSHOT_EVERY_N_LOGS") {
        Ok(raw) => raw.trim().parse().map_err(|e| {
            format!(
                "REKHA_SNAPSHOT_EVERY_N_LOGS must be a whole number of log entries \
                         (0 disables snapshotting): {e}"
            )
        })?,
        Err(std::env::VarError::NotPresent) => 0,
        Err(e) => return Err(format!("REKHA_SNAPSHOT_EVERY_N_LOGS: {e}").into()),
    };
    let snapshot_policy = if snapshot_every == 0 {
        openraft::SnapshotPolicy::Never
    } else {
        openraft::SnapshotPolicy::LogsSinceLast(snapshot_every)
    };
    match snapshot_policy {
        openraft::SnapshotPolicy::Never => tracing::info!(
            target: "rekha::node",
            "raft snapshots disabled; the log is never purged"
        ),
        openraft::SnapshotPolicy::LogsSinceLast(n) => {
            tracing::info!(
                target: "rekha::node",
                every_n_logs = n,
                keep = n,
                "raft snapshots enabled; a lagging replica is repaired by a streamed snapshot"
            );
            if topology.is_clustered() {
                tracing::warn!(
                    target: "rekha::node",
                    "snapshotting is enabled; membership is reconstructed from the placement \
                     document after a purge, so keep --shards and the peer list fixed"
                );
            }
        }
    }

    let raft_config = Arc::new(openraft::Config {
        heartbeat_interval: heartbeat_ms,
        election_timeout_min: election_min_ms,
        election_timeout_max: election_max_ms,
        replication_lag_threshold: 10000,
        snapshot_policy,
        // A snapshot is the one RPC whose cost is a function of corpus
        // size, and openraft's default is 200 ms. That value is a
        // sensible bound for a heartbeat and a permanent barrier to
        // recovery for an archive: a lagging replica would time out on
        // every attempt, forever. Ten minutes covers a multi-gigabyte
        // transfer on a slow link; the per-chunk requests still fail
        // fast if the peer is gone.
        install_snapshot_timeout: 10 * 60 * 1000,
        // openraft keeps 1,000 entries *before* a snapshot by default,
        // so a snapshot alone does not purge anything until the log is
        // far past the threshold. The same knob bounds that history:
        // "compact every N, keep N" is one number an operator can reason
        // about, and a small value lets the purge path be tested without
        // writing thousands of entries.
        max_in_snapshot_log_to_keep: snapshot_every.max(1),
        ..Default::default()
    });

    let shard_cluster_registry = match &topology {
        Topology::Sharded(placement) | Topology::Joining(placement) => {
            Some(Arc::new(ShardCluster::new(placement.clone())))
        }
        Topology::Single => None,
    };
    if let Some(ref sc) = shard_cluster_registry {
        sm.set_shards(sc.clone(), std::path::PathBuf::from(&data_dir));
    }

    let raft = Arc::new(
        openraft::Raft::<rekha_cluster::RaftTypeConfig>::new(
            node_id,
            // Cloned because every shard group below builds its own
            // `Raft` from the same timing configuration.
            raft_config.clone(),
            network,
            log_store,
            sm,
        )
        .await
        .map_err(|e| format!("metadata Raft initialization failed: {e}"))?,
    );

    // Only the bootstrap node initializes. Every other node starts as a
    // follower with an empty log and waits for a leader to reach it;
    // letting each node initialize with its own member list is how a
    // cluster ends up with two disagreeing configurations.
    //
    // Single-node mode (no peers) bootstraps itself so the default
    // `rekha init` still works with no flags. A joining node must not:
    // it is empty on purpose and waits to be admitted by a cluster that
    // already exists.
    let should_bootstrap = bootstrap || !topology.is_clustered();
    if should_bootstrap {
        let raft_clone = raft.clone();
        let members: std::collections::BTreeSet<u64> = peer_dir.ids().into_iter().collect();
        let members = if members.is_empty() {
            // Single-node mode with no --peers.
            std::collections::BTreeSet::from([node_id])
        } else {
            members
        };
        // Where every member lives, to be written into the log below.
        let known: Vec<(u64, String)> = peer_dir
            .ids()
            .into_iter()
            .filter_map(|id| peer_dir.addr(id).map(|addr| (id, addr)))
            .collect();
        let clustered = topology.is_clustered();
        let auth_for_bootstrap = auth.clone();
        tokio::spawn(async move {
            // initialize() waits for a quorum, which may not be up yet,
            // so it must not block server startup.
            match raft_clone.initialize(members).await {
                Ok(_) => {
                    tracing::info!(target: "rekha::node", node_id, "cluster initialized");
                    // The address book has to live in the log, not only
                    // in each node's flags. A node that joins later
                    // replays this log with an empty `--peers`, and it
                    // cannot reach peers it never learned about.
                    for (member, addr) in known {
                        let mut attempts = 0;
                        loop {
                            let entry = rekha_cluster::ClusterOperation::AddNode {
                                node_id: member,
                                addr: addr.clone(),
                            };
                            match raft_clone.client_write(entry).await {
                                Ok(_) => break,
                                Err(e) if attempts >= 50 => {
                                    tracing::warn!(
                                        target: "rekha::node",
                                        node_id,
                                        member,
                                        error = %e,
                                        "could not record a peer address; a later join will not reach it"
                                    );
                                    break;
                                }
                                Err(_) => {
                                    // initialize() returns before this
                                    // node is guaranteed to be the
                                    // leader that has to write.
                                    attempts += 1;
                                    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                                }
                            }
                        }
                    }
                    if clustered {
                        bootstrap_superadmin_via_log(
                            &raft_clone,
                            &auth_for_bootstrap,
                            &bootstrap_key_path,
                            supplied_admin.clone(),
                            bootstrap_ttl,
                        )
                        .await;
                    }
                }
                Err(e) => {
                    let msg = e.to_string();
                    if msg.contains("AlreadyInitialized") || msg.contains("leader") {
                        tracing::info!(target: "rekha::node", node_id, "cluster already initialized");
                    } else {
                        tracing::error!(target: "rekha::node", node_id, error = %e, "raft initialization failed");
                    }
                }
            }
        });
    } else {
        tracing::info!(
            target: "rekha::node",
            node_id,
            "not the bootstrap node; waiting for an elected leader"
        );
    }

    // The single source of truth for leadership, read from consensus.
    let tracker = LeaderTracker::spawn(raft.clone(), peer_dir.clone());

    // One Raft per shard this node replicates. A node that is not an
    // owner has no instance, which makes "this is not my data"
    // structural rather than a check in a handler.
    let shard_cluster = match &topology {
        Topology::Sharded(placement) | Topology::Joining(placement) => {
            let placement = placement.clone();
            let log_dir = std::path::PathBuf::from(&data_dir).join("raft_log");
            std::fs::create_dir_all(&log_dir)?;
            let cluster = shard_cluster_registry
                .clone()
                .ok_or("shard cluster registry missing")?;
            for shard in &hosted_shards {
                let index = shard.0;
                let mut log_store =
                    RedbLogStore::open(log_dir.join(format!("shard-{index}.redb")))?;
                // A restart has this group's entries on disk. `initialize()` is
                // only for a brand-new group, so read the persisted state
                // before the Raft core starts and uses it.
                let persisted_log = log_store.get_log_state().await?;
                let has_log = persisted_log.last_log_id.is_some()
                    || persisted_log.last_purged_log_id.is_some();
                let purge_watermark = log_store.purge_watermark().await;
                let mut shard_sm = ClusterStateMachine::for_shard(node_id, *shard);
                shard_sm.set_catalog(engine.catalog());
                shard_sm
                    .set_engine(engine.clone() as Arc<dyn rekha_cluster::EngineSnapshotProvider>);
                shard_sm.set_apply_failure_state(apply_failure.clone());
                let snapshot_root = wal_dir.join("snapshots");
                shard_sm.set_snapshot_store(Arc::new(rekha_cluster::SnapshotStore::open(
                    snapshot_root.join(format!("shard-{index}")),
                    shard_sm.group_label(),
                )?));
                // Same resume logic as the metadata group, and gated the
                // same way: only a purged log needs its membership and
                // placement reconstructed rather than replayed.
                if let Some(boundary) = purge_watermark {
                    shard_sm.seed_nodes(
                        peer_dir
                            .ids()
                            .into_iter()
                            .filter_map(|id| peer_dir.addr(id).map(|addr| (id, addr))),
                    );
                    if let Err(e) = shard_sm.seed_placements(engine.catalog().as_ref()) {
                        tracing::warn!(
                            target: "rekha::shard",
                            shard = index,
                            error = %e,
                            "placement could not be rebuilt from the catalog"
                        );
                    }
                    shard_sm.resume_from(
                        Some(boundary),
                        seeded_membership(placement.owners(*shard).iter().copied(), Some(boundary)),
                    );
                }
                let network = RaftNetworkFactoryImpl::new(peer_dir.clone())
                    .with_http_client(peer_http.clone())
                    .with_group(ShardCluster::group_id(*shard));
                let shard_raft = Arc::new(
                    openraft::Raft::<rekha_cluster::RaftTypeConfig>::new(
                        node_id,
                        raft_config.clone(),
                        network,
                        log_store,
                        shard_sm,
                    )
                    .await
                    .map_err(|e| format!("shard {shard} Raft initialization failed: {e}"))?,
                );

                // Exactly one node initializes a group: its first owner. Every
                // other owner starts uninitialized and is reached by the
                // leader's append-entries once the group exists.
                //
                // A restart already has this group's entries on disk.
                // `initialize()` is only for a brand-new group; openraft
                // refuses it on a non-empty log, and retrying that refusal
                // forever turns a normal restart into a startup stall.
                let owners = placement.owners(*shard);
                if owners.first() == Some(&node_id) && !has_log {
                    let raft = shard_raft.clone();
                    let members: std::collections::BTreeSet<u64> = owners.iter().copied().collect();
                    tokio::spawn(async move {
                        // initialize() waits for a quorum, and the other
                        // owners may not be listening yet, so this cannot
                        // block startup. A group that is never
                        // initialized holds no data and never will, which
                        // is why it retries rather than giving up.
                        let mut attempts = 0u32;
                        loop {
                            match raft.initialize(members.clone()).await {
                                Ok(()) => break,
                                Err(e) if terminal_init_error(&e.to_string()) => {
                                    tracing::warn!(
                                        target: "rekha::shard",
                                        shard = index,
                                        error = %e,
                                        "shard group initialization stopped"
                                    );
                                    break;
                                }
                                Err(e) => {
                                    attempts += 1;
                                    if attempts == 1 || attempts.is_multiple_of(120) {
                                        tracing::warn!(
                                            target: "rekha::shard",
                                            shard = index,
                                            attempt = attempts,
                                            error = %e,
                                            "shard group initialization pending; retrying"
                                        );
                                    } else {
                                        tracing::debug!(
                                            target: "rekha::shard",
                                            shard = index,
                                            attempt = attempts,
                                            error = %e,
                                            "shard group initialization pending"
                                        );
                                    }
                                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                                }
                            }
                        }
                    });
                }
                cluster.insert(*shard, shard_raft);
            }
            let hosted = cluster.shards();
            tracing::info!(
                target: "rekha::node",
                hosted = hosted.len(),
                shards = placement.shard_count(),
                ?hosted,
                "shard groups ready"
            );
            Some(cluster)
        }
        Topology::Single => None,
    };

    // No shared server credential. Authentication is RBAC keys only.
    let api_key = None;
    if !auth.has_users().unwrap_or(false) {
        tracing::warn!(
            target: "rekha::node",
            "the auth store has no users yet; requests are unauthenticated until the bootstrap admin key is applied"
        );
    }
    // The data path and the engine's durability model must agree. If
    // they do not, writes are acknowledged by one half and refused by
    // the other, which reads to a client as success and to a reader as
    // an empty collection.
    let data_via_log = topology.is_clustered();
    let engine_is_committed = apply_mode == rekha_engine::ApplyMode::Committed;
    if data_via_log != engine_is_committed {
        return Err(format!(
            "inconsistent write path: data_via_log={data_via_log} but the engine is \
                     configured with apply_mode={:?}. Clustered deployments must use \
                     ApplyMode::Committed; single-node must use ApplyMode::Durable",
            apply_mode
        )
        .into());
    }
    tracing::info!(
        target: "rekha::node",
        clustered = data_via_log,
        write_path = if data_via_log { "raft-log" } else { "local-wal" },
        "write path"
    );

    let state = AppState::new(
        engine.clone(),
        Some(raft.clone()),
        rekha_api::ServerConfig {
            tenant: "default_tenant".into(),
            database: "default_database".into(),
            api_key,
            pepper,
            allow_open_mode: false,
        },
    )
    .with_auth(auth.clone())
    .with_internal_tls(internal_tls)
    .with_internal_loopback(internal_loopback)
    .with_http_client(peer_http.clone())
    .with_peer_directory(peer_dir.clone())
    .with_leader_tracker(tracker.clone())
    .with_apply_failure_state(apply_failure.clone())
    .with_bootstrap_ready_flag(bootstrap_ready.clone())
    .with_data_via_log(topology.is_clustered())
    .with_node_id(node_id)
    .with_raft_config(raft_config.clone());
    let state = match shard_cluster.clone() {
        Some(cluster) => state.with_shards(cluster),
        None => state,
    };
    let state = Arc::new(state);
    spawn_lifecycle_logger(raft.clone(), node_id);

    if let Some(ref sc) = shard_cluster {
        rekha_cluster::rebalancer::spawn_auto_rebalancer(
            node_id,
            raft.clone(),
            sc.clone(),
            peer_dir.clone(),
            peer_http.clone(),
        );
    }

    // Data reaches this node as committed log entries, so there is no
    // replication loop to run. What remains is housekeeping: a
    // checkpoint is no longer durability in cluster mode — the log is —
    // so it moves off the write path entirely and runs here instead.
    // That removes the checkpoint from the write tail, which is what
    // made p99 four hundred milliseconds while p50 was twenty.
    if topology.is_clustered() {
        let engine_clone = engine.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                let engine = engine_clone.clone();
                match tokio::task::spawn_blocking(move || engine.checkpoint_if_due()).await {
                    Ok(Ok(0)) => {}
                    Ok(Ok(n)) => {
                        tracing::debug!(target: "rekha::node", collections = n, "checkpoint written")
                    }
                    Ok(Err(e)) => tracing::warn!(
                        target: "rekha::node",
                        error = %e,
                        "background checkpoint failed; the WAL tail is retained"
                    ),
                    Err(e) => tracing::warn!(
                        target: "rekha::node",
                        error = %e,
                        "background checkpoint task failed"
                    ),
                }
            }
        });
    }

    if !peer_dir.is_empty() {
        tracing::debug!(target: "rekha::node", peers = ?peer_dir.to_vec(), "peer directory");
    }

    // Initialize the metrics exporter if configured.
    //
    // Loopback only. The exporter's own listener cannot authenticate a
    // scrape, and this endpoint reports cluster topology (term, applied
    // index, quorum age) that a caller should not have to guess access
    // to. An operator scraping from another pod uses a sidecar, a
    // service mesh, or the pod network namespace; there is deliberately
    // no flag that puts an unauthenticated endpoint on every interface.
    if let Ok(metrics_port) = std::env::var("REKHA_METRICS_PORT") {
        let port: u16 = metrics_port.parse().map_err(|_| {
            format!("REKHA_METRICS_PORT must be a valid port, got `{metrics_port}`")
        })?;
        let host_str =
            std::env::var("REKHA_METRICS_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
        let parsed: std::net::IpAddr = host_str
            .parse()
            .map_err(|_| format!("REKHA_METRICS_HOST must be an IP address, got `{host_str}`"))?;
        let allow_unauthenticated = std::env::var("REKHA_ALLOW_UNAUTHENTICATED_METRICS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if !parsed.is_loopback() && !allow_unauthenticated {
            return Err(format!(
                "REKHA_METRICS_HOST=`{host_str}` is not a loopback address, and the \
                         metrics listener cannot authenticate scrapes. Bind 127.0.0.1 and \
                         scrape through a sidecar or reverse proxy instead."
            )
            .into());
        }
        let metrics_addr = std::net::SocketAddr::new(parsed, port);
        metrics_exporter_prometheus::PrometheusBuilder::new()
            .with_http_listener(metrics_addr)
            .install()?;
        tracing::info!(target: "rekha::node", addr = %metrics_addr, "metrics exporter listening");
    }

    // After the exporter is installed: readings taken before then are
    // dropped, and a gauge that is never set afterwards never registers
    // with the recorder at all.
    spawn_raft_metrics(raft.clone());
    if let Some(ref sc) = shard_cluster {
        spawn_shard_raft_metrics(sc.clone());
    }
    spawn_raft_log_size_metrics(std::path::PathBuf::from(&data_dir));

    // If --internal-port is set, run separate listeners for public and
    // internal routes. Otherwise use a single combined router.
    if let Some(internal_port) = internal_port {
        let public_app = public_router(state.clone());
        let internal_app = internal_router(state.clone());
        let public_addr = format!("0.0.0.0:{port}");
        let internal_addr = format!("{internal_bind_host}:{internal_port}");

        if let Some(tls) = &tls {
            // Public: server authentication only. Internal: require a
            // client certificate signed by the cluster CA.
            let public_config =
                axum_server::tls_rustls::RustlsConfig::from_config(tls.server_config(false)?);
            let internal_config =
                axum_server::tls_rustls::RustlsConfig::from_config(tls.server_config(true)?);
            let handle = axum_server::Handle::<std::net::SocketAddr>::new();
            let handle_clone = handle.clone();
            let handle2 = handle.clone();
            tokio::spawn(async move {
                shutdown_signal().await;
                handle_clone.graceful_shutdown(None);
                handle2.graceful_shutdown(None);
            });
            tracing::info!(
                target: "rekha::node",
                node_id,
                public_addr = %public_addr,
                internal_addr = %internal_addr,
                tls = true,
                "listening"
            );
            let h1 = handle.clone();
            let public_fut = axum_server::bind_rustls(public_addr.parse()?, public_config)
                .handle(h1)
                .serve(public_app.into_make_service());
            let h2 = handle.clone();
            let internal_fut = axum_server::bind_rustls(internal_addr.parse()?, internal_config)
                .handle(h2)
                .serve(internal_app.into_make_service());
            tokio::try_join!(public_fut, internal_fut)?;
        } else {
            tracing::info!(
                target: "rekha::node",
                node_id,
                public_addr = %public_addr,
                internal_addr = %internal_addr,
                tls = false,
                "listening"
            );
            let pub_listener = tokio::net::TcpListener::bind(&public_addr).await?;
            let int_listener = tokio::net::TcpListener::bind(&internal_addr).await?;
            let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
            tokio::spawn(async move {
                shutdown_signal().await;
                let _ = shutdown_tx.send(true);
            });
            let pub_serve = axum::serve(pub_listener, public_app)
                .with_graceful_shutdown(wait_for_shutdown(shutdown_rx.clone()));
            let int_serve = axum::serve(int_listener, internal_app)
                .with_graceful_shutdown(wait_for_shutdown(shutdown_rx));
            tokio::try_join!(pub_serve, int_serve)?;
        }
    } else {
        let app = router(state);
        // A combined listener carries internal routes, so it is only reachable
        // in local-only mode; bind it to loopback rather than every interface.
        let addr = format!("127.0.0.1:{port}");
        if let Some(tls) = &tls {
            let config =
                axum_server::tls_rustls::RustlsConfig::from_config(tls.server_config(false)?);
            tracing::info!(
                target: "rekha::node",
                node_id,
                addr = %addr,
                tls = true,
                "listening"
            );
            let handle = axum_server::Handle::<std::net::SocketAddr>::new();
            let handle_clone = handle.clone();
            tokio::spawn(async move {
                shutdown_signal().await;
                handle_clone.graceful_shutdown(None);
            });
            axum_server::bind_rustls(addr.parse()?, config)
                .handle(handle)
                .serve(app.into_make_service())
                .await?;
        } else {
            tracing::info!(
                target: "rekha::node",
                node_id,
                addr = %addr,
                tls = false,
                "listening"
            );
            let listener = tokio::net::TcpListener::bind(&addr).await?;
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await?;
        }
    }

    // Listeners have drained, so no new writes can arrive. Stopping the
    // Raft task now persists the log and vote state through its own
    // storage rather than leaving it to process teardown.
    if let Err(e) = raft.shutdown().await {
        tracing::warn!(target: "rekha::node", error = %e, "raft shutdown failed");
    }
    if let Some(cluster) = shard_cluster.as_ref() {
        for shard in cluster.shards() {
            if let Some(shard_raft) = cluster.raft(shard)
                && let Err(e) = shard_raft.shutdown().await
            {
                tracing::warn!(target: "rekha::shard", shard = shard.0, error = %e, "shard shutdown failed");
            }
        }
    }
    tracing::info!(target: "rekha::node", node_id, "stopped");

    Ok(())
}

/// Parse `30m`, `24h`, or `90d` into milliseconds.
fn parse_duration_ms(raw: &str) -> Result<u64, Box<dyn std::error::Error>> {
    let raw = raw.trim();
    let (value, unit) = raw.split_at(raw.len().saturating_sub(1));
    let n: u64 = value
        .parse()
        .map_err(|_| format!("invalid duration `{raw}`: expected a number and s/m/h/d"))?;
    let multiplier = match unit {
        "s" => 1_000,
        "m" => 60_000,
        "h" => 3_600_000,
        "d" => 86_400_000,
        _ => return Err(format!("invalid duration `{raw}`: use s, m, h or d").into()),
    };
    Ok(n.saturating_mul(multiplier))
}

/// Initialization errors that will not become success on a retry.
fn terminal_init_error(message: &str) -> bool {
    message.contains("AlreadyInitialized") || message.contains("not allowed to initialize")
}

/// Strip a port from `host:port`, including bracketed IPv6.
fn host_of(addr: &str) -> &str {
    if let Some(rest) = addr.strip_prefix('[') {
        return rest.split(']').next().unwrap_or(rest);
    }
    if addr.matches(':').count() == 1 {
        return addr.split(':').next().unwrap_or(addr);
    }
    addr
}

/// True when `host` names this machine's loopback interface.
fn is_loopback_host(host: &str) -> bool {
    let host = host.trim().trim_matches(['[', ']']);
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Split `host:port` (including bracketed IPv6) into a host and optional port.
fn split_host_port(addr: &str) -> (&str, Option<u16>) {
    let addr = addr.trim();
    if let Some(rest) = addr.strip_prefix('[')
        && let Some((host, tail)) = rest.split_once(']')
    {
        let port = tail.strip_prefix(':').and_then(|p| p.parse().ok());
        return (host, port);
    }
    if let Some((host, port)) = addr.rsplit_once(':')
        && !host.contains(':')
        && let Ok(port) = port.parse()
    {
        return (host, Some(port));
    }
    (addr, None)
}

/// Add `default_port` to an address that does not name one, preserving a scheme.
fn with_default_port(addr: &str, default_port: u16) -> String {
    let trimmed = addr.trim().trim_end_matches('/');
    let (scheme, rest) = match trimmed.split_once("://") {
        Some((scheme, rest)) => (Some(scheme), rest),
        None => (None, trimmed),
    };
    let (host, port) = split_host_port(rest);
    let port = port.unwrap_or(default_port);
    let rendered = if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    match scheme {
        Some(scheme) => format!("{scheme}://{rendered}"),
        None => rendered,
    }
}

/// The local address the OS would use to reach `target`, without sending a
/// packet. `None` for `target` asks the default route.
fn detect_local_ip(target: Option<&str>) -> Option<std::net::IpAddr> {
    use std::net::{ToSocketAddrs, UdpSocket};
    let (host, port) = match target {
        Some(addr) => {
            let addr = addr.trim().trim_end_matches('/');
            let addr = addr.split_once("://").map_or(addr, |(_, rest)| rest);
            let (host, port) = split_host_port(addr);
            (host.to_string(), port.unwrap_or(9000))
        }
        None => ("8.8.8.8".to_string(), 53),
    };
    let addrs = (host.as_str(), port).to_socket_addrs().ok()?;
    for addr in addrs {
        let bind = if addr.is_ipv4() {
            "0.0.0.0:0"
        } else {
            "[::]:0"
        };
        let Ok(socket) = UdpSocket::bind(bind) else {
            continue;
        };
        if socket.connect(addr).is_ok()
            && let Ok(local) = socket.local_addr()
            && !local.ip().is_unspecified()
        {
            return Some(local.ip());
        }
    }
    None
}

/// The address this node advertises to peers.
///
/// Local-only nodes advertise loopback. TLS nodes advertise the address the OS
/// uses to reach the seed (or the default route for `init`). The
/// `REKHA_ADVERTISE_ADDR` environment variable overrides detection for a
/// multi-homed host, and may include a port.
fn resolve_advertised(
    loopback_only: bool,
    seed: Option<&str>,
    default_port: u16,
    tls: bool,
) -> Result<String, Box<dyn std::error::Error>> {
    let (host, port) = if let Ok(value) = std::env::var("REKHA_ADVERTISE_ADDR") {
        let value = value.trim();
        if value.is_empty() {
            return Err("REKHA_ADVERTISE_ADDR is empty".into());
        }
        let (host, port) = split_host_port(value);
        let host = host.trim().trim_matches(['[', ']']).to_string();
        if host.is_empty() {
            return Err("REKHA_ADVERTISE_ADDR has no host".into());
        }
        if loopback_only && !is_loopback_host(&host) {
            return Err(format!(
                "REKHA_ADVERTISE_ADDR={host} is not loopback, but this node has no TLS \
                 certificates. A non-loopback internal listener would be unauthenticated; \
                 configure --tls-ca/--tls-cert/--tls-key for a multi-host cluster."
            )
            .into());
        }
        (host, port.unwrap_or(default_port))
    } else if loopback_only {
        ("127.0.0.1".to_string(), default_port)
    } else {
        let ip = detect_local_ip(seed).ok_or(
            "could not determine this node's reachable address; set REKHA_ADVERTISE_ADDR \
             to the address peers should use",
        )?;
        (ip.to_string(), default_port)
    };

    let host_port = if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    Ok(if tls {
        format!("https://{host_port}")
    } else {
        host_port
    })
}

fn write_private(path: &std::path::Path, contents: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(contents.as_bytes())?;
    file.sync_all()
}

fn write_public(path: &std::path::Path, contents: &str) -> std::io::Result<()> {
    std::fs::write(path, contents)
}

async fn print_response(resp: reqwest::Response) -> Result<(), Box<dyn std::error::Error>> {
    let status = resp.status();
    let body = resp.text().await?;
    if !status.is_success() {
        eprintln!("Error ({status}): {body}");
        std::process::exit(1);
    }
    match serde_json::from_str::<Value>(&body) {
        Ok(v) => println!("{}", serde_json::to_string_pretty(&v)?),
        Err(_) => println!("{body}"),
    }
    Ok(())
}

/// Copy RBAC rows from the collection catalog into the dedicated auth store.
///
/// This is the one-time migration for a data directory created before
/// `rekha-auth` existed. It is best-effort: a row that already exists is the
/// normal case and is ignored.
fn migrate_catalog_auth(
    catalog: &rekha_storage::RedbCatalog,
    auth: &rekha_auth::AuthService,
) -> Result<(), Box<dyn std::error::Error>> {
    use rekha_auth::AuthCommand;
    use rekha_storage::Catalog;

    let roles = catalog.list_roles()?;
    for role in &roles {
        let _ = auth.apply(&AuthCommand::CreateRole { role: role.clone() });
        if let Ok(perms) = catalog.get_role_permissions(&role.id) {
            for permission in perms {
                let _ = auth.apply(&AuthCommand::AddPermission {
                    role_id: role.id.clone(),
                    permission,
                });
            }
        }
    }

    for user in catalog.list_users()? {
        let _ = auth.apply(&AuthCommand::CreateUser { user: user.clone() });
        if let Ok(keys) = catalog.list_user_keys(&user.id) {
            for key in keys {
                let _ = auth.apply(&AuthCommand::CreateKey {
                    user_id: user.id.clone(),
                    key,
                });
            }
        }
    }

    for assignment in catalog.list_assignments()? {
        let _ = auth.apply(&AuthCommand::AssignRole { assignment });
    }
    Ok(())
}

/// Create the bootstrap admin as a log entry, once this node leads.
///
/// The key is generated here and written to `<data-dir>/bootstrap-admin.key`
/// with mode `0600`; it is never printed and never read from the environment.
/// The file is written before the log entry is proposed, so a crash after the
/// commit cannot lose the only copy of the credential.
async fn bootstrap_superadmin_via_log(
    raft: &std::sync::Arc<openraft::Raft<rekha_cluster::RaftTypeConfig>>,
    auth: &rekha_auth::AuthService,
    key_path: &std::path::Path,
    supplied_key: Option<String>,
    ttl_ms: Option<u64>,
) {
    let bootstrap = match auth.prepare_bootstrap_admin(supplied_key, ttl_ms) {
        Ok(Some(bootstrap)) => bootstrap,
        // A store that already has a user is not fresh.
        Ok(None) => return,
        Err(e) => {
            tracing::error!(
                target: "rekha::node",
                error = %e,
                "could not prepare the bootstrap admin"
            );
            return;
        }
    };
    if let Err(e) = rekha_auth::bootstrap::write_key_file(key_path, &bootstrap.issued.plaintext) {
        tracing::error!(
            target: "rekha::node",
            path = %key_path.display(),
            error = %e,
            "could not write the bootstrap admin key"
        );
        return;
    }
    let user_id = bootstrap.issued.user_id.clone();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while std::time::Instant::now() < deadline {
        let op = rekha_cluster::ClusterOperation::Auth(bootstrap.command.clone());
        if raft.client_write(op).await.is_ok() {
            tracing::info!(
                target: "rekha::node",
                user_id = %user_id,
                path = %key_path.display(),
                "bootstrap admin key created; create your own key, then delete this one"
            );
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
    tracing::error!(
        target: "rekha::node",
        path = %key_path.display(),
        "could not create the bootstrap superadmin in the log; the key is not yet valid"
    );
}

/// Emit one event when the metadata leader or voter set changes.
///
/// Raft's own INFO stream logs every internal state transition, which is why
/// the default filter keeps it at `warn`. These are the transitions an operator
/// actually pages on, written once each instead of once per tick.
fn spawn_lifecycle_logger(
    raft: std::sync::Arc<openraft::Raft<rekha_cluster::RaftTypeConfig>>,
    node_id: u64,
) {
    tokio::spawn(async move {
        let mut metrics = raft.metrics();
        let mut last_observation: Option<(Option<u64>, u64)> = None;
        let mut last_voters: Vec<u64> = Vec::new();
        loop {
            let observed = metrics.borrow_and_update().clone();
            let observation = (observed.current_leader, observed.current_term);
            if last_observation != Some(observation) {
                match observed.current_leader {
                    Some(leader) => {
                        let had_leader = last_observation
                            .and_then(|(previous, _)| previous)
                            .is_some();
                        if had_leader {
                            tracing::info!(
                                target: "rekha::node",
                                node_id,
                                leader_id = leader,
                                term = observed.current_term,
                                role = ?observed.state,
                                "leader changed"
                            );
                        } else {
                            tracing::info!(
                                target: "rekha::node",
                                node_id,
                                leader_id = leader,
                                term = observed.current_term,
                                role = ?observed.state,
                                "leader elected"
                            );
                        }
                    }
                    None if last_observation
                        .and_then(|(previous, _)| previous)
                        .is_some() =>
                    {
                        tracing::warn!(
                            target: "rekha::node",
                            node_id,
                            term = observed.current_term,
                            "leader lost; waiting for quorum"
                        );
                    }
                    None => tracing::info!(
                        target: "rekha::node",
                        node_id,
                        term = observed.current_term,
                        "waiting for a leader"
                    ),
                }
                last_observation = Some(observation);
            }

            let voters: Vec<u64> = observed
                .membership_config
                .membership()
                .voter_ids()
                .collect();
            if voters != last_voters {
                tracing::info!(
                    target: "rekha::node",
                    node_id,
                    ?voters,
                    "cluster voters changed"
                );
                last_voters = voters;
            }

            if metrics.changed().await.is_err() {
                break;
            }
        }
    });
}

fn spawn_raft_metrics(raft: std::sync::Arc<openraft::Raft<rekha_cluster::RaftTypeConfig>>) {
    tokio::spawn(async move {
        let mut metrics = raft.metrics();
        loop {
            {
                let m = metrics.borrow_and_update();
                let last_log = m.last_log_index.unwrap_or(0);
                let applied = m.last_applied.map(|id| id.index).unwrap_or(0);

                metrics::gauge!("rekha_raft_term").set(m.current_term as f64);
                metrics::gauge!("rekha_raft_is_leader").set(if m.state.is_leader() {
                    1.0
                } else {
                    0.0
                });
                metrics::gauge!("rekha_raft_leader_id")
                    .set(m.current_leader.map(|id| id as f64).unwrap_or(-1.0));
                metrics::gauge!("rekha_raft_last_log_index").set(last_log as f64);
                metrics::gauge!("rekha_raft_last_applied_index").set(applied as f64);
                metrics::gauge!("rekha_raft_apply_lag_entries")
                    .set(last_log.saturating_sub(applied) as f64);
                metrics::gauge!("rekha_raft_quorum_age_ms")
                    .set(m.millis_since_quorum_ack.unwrap_or(0) as f64);
                metrics::gauge!("rekha_raft_voter_count")
                    .set(m.membership_config.membership().voter_ids().count() as f64);

                // Per-replica catch-up, which is the number that predicts a
                // failed election: a follower far behind cannot win one quickly.
                if let Some(replication) = &m.replication {
                    for (node, matched) in replication {
                        let matched_index = matched.map(|id| id.index).unwrap_or(0);
                        metrics::gauge!(
                            "rekha_raft_replication_lag_entries",
                            "node" => node.to_string()
                        )
                        .set(last_log.saturating_sub(matched_index) as f64);
                    }
                }
            }
            if metrics.changed().await.is_err() {
                break;
            }
        }
    });
}

fn spawn_shard_raft_metrics(shards: std::sync::Arc<rekha_cluster::ShardCluster>) {
    tokio::spawn(async move {
        let mut last_leaders: std::collections::HashMap<u32, Option<u64>> =
            std::collections::HashMap::new();
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            for shard in shards.shards() {
                if let Some(raft) = shards.raft(shard) {
                    let m = raft.metrics().borrow().clone();
                    if last_leaders.get(&shard.0) != Some(&m.current_leader) {
                        tracing::debug!(
                            target: "rekha::shard",
                            shard = shard.0,
                            leader_id = ?m.current_leader,
                            term = m.current_term,
                            "shard leader changed"
                        );
                        last_leaders.insert(shard.0, m.current_leader);
                    }
                    let last_log = m.last_log_index.unwrap_or(0);
                    let applied = m.last_applied.map(|id| id.index).unwrap_or(0);
                    let group_label = format!("shard-{}", shard.0);

                    metrics::gauge!("rekha_raft_term", "group" => group_label.clone())
                        .set(m.current_term as f64);
                    metrics::gauge!("rekha_raft_is_leader", "group" => group_label.clone())
                        .set(if m.state.is_leader() { 1.0 } else { 0.0 });
                    metrics::gauge!("rekha_raft_last_log_index", "group" => group_label.clone())
                        .set(last_log as f64);
                    metrics::gauge!(
                        "rekha_raft_last_applied_index",
                        "group" => group_label.clone()
                    )
                    .set(applied as f64);
                    metrics::gauge!(
                        "rekha_raft_apply_lag_entries",
                        "group" => group_label.clone()
                    )
                    .set(last_log.saturating_sub(applied) as f64);
                    metrics::gauge!("rekha_raft_quorum_age_ms", "group" => group_label.clone())
                        .set(m.millis_since_quorum_ack.unwrap_or(0) as f64);
                }
            }
        }
    });
}

/// Publish the on-disk size of every Raft log this node holds.
///
/// Snapshotting is off by default, so a log grows with every metadata
/// operation and every write to a hosted shard, and nothing truncates it. That
/// is a deliberate trade (see the snapshot policy in `serve`), and it is only
/// acceptable if the growth is observable: an unmeasured log becomes a disk-full
/// outage, and the failure mode of a full disk here is worse than a slow one.
fn spawn_raft_log_size_metrics(data_dir: std::path::PathBuf) {
    tokio::spawn(async move {
        let metadata_log = data_dir.join("raft_log.redb");
        let shard_logs = data_dir.join("raft_log");
        loop {
            if let Ok(metadata) = std::fs::metadata(&metadata_log) {
                metrics::gauge!("rekha_raft_log_bytes", "group" => "metadata")
                    .set(metadata.len() as f64);
            }
            if let Ok(entries) = std::fs::read_dir(&shard_logs) {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let Some(rest) = name.to_str().and_then(|n| n.strip_prefix("shard-")) else {
                        continue;
                    };
                    let Some(shard) = rest.strip_suffix(".redb") else {
                        continue;
                    };
                    if let Ok(metadata) = entry.metadata() {
                        metrics::gauge!("rekha_raft_log_bytes", "group" => format!("shard-{shard}"))
                            .set(metadata.len() as f64);
                    }
                }
            }
            tokio::time::sleep(std::time::Duration::from_secs(15)).await;
        }
    });
}

/// Resolve on SIGINT or SIGTERM, then log the shutdown.
///
/// `ctrl_c()` alone only catches SIGINT. Containers stop with SIGTERM — `docker
/// stop`, a Kubernetes rollout, `systemctl stop` — and the default action for
/// SIGTERM is to terminate immediately: no drain, in-flight requests dropped
/// mid-write, and an election triggered by a node that vanished without saying
/// goodbye.
async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut terminate) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = terminate.recv() => {}
                }
            }
            Err(e) => {
                tracing::warn!(
                    target: "rekha::node",
                    error = %e,
                    "could not install a SIGTERM handler; stopping on SIGINT only"
                );
                tokio::signal::ctrl_c().await.ok();
            }
        }
    }
    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c().await.ok();
    }
    tracing::info!(target: "rekha::node", "shutdown signal received");
}

/// Resolve once `rx` reports shutdown.
async fn wait_for_shutdown(mut rx: tokio::sync::watch::Receiver<bool>) {
    while !*rx.borrow_and_update() {
        if rx.changed().await.is_err() {
            break;
        }
    }
}
