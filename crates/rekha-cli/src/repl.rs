//! Interactive Vector Command REPL for RekhaDB.
//!
//! Provides a `redis-cli` / `mongosh`-style terminal shell for interacting
//! with RekhaDB collections, vectors, nearest-neighbor queries, and cluster status.

use std::io::{self, BufRead, IsTerminal, Write};
use std::time::Duration;

use reqwest::StatusCode;
use serde_json::Value;

/// Command-line options for the interactive shell.
pub(crate) struct ReplOptions {
    pub(crate) collection: Option<String>,
    pub(crate) api_key: Option<String>,
    pub(crate) api_key_file: Option<String>,
    pub(crate) json: bool,
    pub(crate) timeout: u64,
    pub(crate) tls_ca: Option<String>,
}

/// Context maintained across REPL commands.
struct ReplContext {
    base_url: String,
    api_key: Option<String>,
    client: reqwest::Client,
    current_collection: Option<CollectionInfo>,
    json: bool,
    tenant: String,
    database: String,
    node_id: Option<u64>,
    history: Vec<String>,
}

#[derive(Debug, Clone)]
struct CollectionInfo {
    id: String,
    name: String,
    dimension: Option<usize>,
    distance: Option<String>,
    count: Option<u64>,
    shard: Option<u32>,
}

impl ReplContext {
    fn new(base_url: String, api_key: Option<String>, client: reqwest::Client, json: bool) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            client,
            current_collection: None,
            json,
            tenant: "default_tenant".to_string(),
            database: "default_database".to_string(),
            node_id: None,
            history: Vec::new(),
        }
    }

    fn auth_request(&self, mut builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if let Some(ref key) = self.api_key {
            builder = builder
                .header("x-chroma-token", key)
                .header("x-api-key", key);
        }
        builder
    }
    /// One JSON request. A 401/403 is turned into an actionable message; every
    /// other status is returned with its body so callers like `status` can show
    /// a 503 body instead of treating it as a failure.
    async fn send_json(
        &self,
        builder: reqwest::RequestBuilder,
    ) -> Result<(StatusCode, Value), String> {
        let response = builder
            .send()
            .await
            .map_err(|e| format!("network error: {e}"))?;
        let status = response.status();
        let text = response
            .text()
            .await
            .map_err(|e| format!("could not read response: {e}"))?;
        let body = serde_json::from_str(&text).unwrap_or_else(
            |_| serde_json::json!({ "raw": text.trim_end_matches('\n').to_string() }),
        );
        match status {
            StatusCode::UNAUTHORIZED => Err(
                "401 unauthorized: the API key was rejected. Check --api-key, \
                 --api-key-file, or REKHA_API_KEY."
                    .to_string(),
            ),
            StatusCode::FORBIDDEN => Err(format!(
                "403 forbidden: {}. The key needs the matching permission \
                 (cluster.read for membership/placement).",
                body.get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("the server refused this action")
            )),
            _ => Ok((status, body)),
        }
    }

    async fn get_json(&self, path: &str) -> Result<(StatusCode, Value), String> {
        self.send_json(self.auth_request(self.client.get(format!("{}{path}", self.base_url))))
            .await
    }

    async fn post_json(&self, path: &str, body: Value) -> Result<(StatusCode, Value), String> {
        self.send_json(
            self.auth_request(self.client.post(format!("{}{path}", self.base_url)))
                .json(&body),
        )
        .await
    }

    fn print_json(&self, value: &Value) {
        println!("{value}");
    }

    fn error(&self, message: impl AsRef<str>) {
        let message = message.as_ref();
        if self.json {
            println!("{}", serde_json::json!({ "error": message }));
        } else {
            eprintln!("Error: {message}");
        }
    }

    fn usage(&self, message: impl AsRef<str>) {
        let message = message.as_ref();
        if self.json {
            println!("{}", serde_json::json!({ "error": message }));
        } else {
            eprintln!("{message}");
        }
    }

    /// The Chroma `get` endpoint accepts `limit`/`offset` without ids, which is
    /// the only existing API that can browse a collection without knowing ids.
    fn records_url(&self, name: &str) -> Result<reqwest::Url, String> {
        let mut url = reqwest::Url::parse(&format!("{}/api/v2/tenants", self.base_url))
            .map_err(|e| format!("invalid base URL: {e}"))?;
        url.path_segments_mut()
            .map_err(|_| "base URL cannot be extended with path segments".to_string())?
            .extend([
                self.tenant.as_str(),
                "databases",
                self.database.as_str(),
                "collections",
                name,
                "get",
            ]);
        Ok(url)
    }

    async fn fetch_collections(&self) -> Result<Vec<CollectionInfo>, String> {
        let (status, body) = self.get_json("/api/v2/collections").await?;
        if !status.is_success() {
            return Err(format!(
                "failed to list collections ({status}): {}",
                body.get("error").and_then(Value::as_str).unwrap_or("")
            ));
        }
        let arr = body
            .as_array()
            .ok_or_else(|| "expected a JSON array of collections".to_string())?;
        let mut collections = Vec::with_capacity(arr.len());
        for item in arr {
            let Some(id) = item["id"].as_str() else {
                continue;
            };
            let Some(name) = item["name"].as_str() else {
                continue;
            };
            collections.push(CollectionInfo {
                id: id.to_string(),
                name: name.to_string(),
                dimension: item["dimension"]
                    .as_u64()
                    .map(|d| d as usize)
                    .filter(|d| *d > 0),
                distance: item["distance"].as_str().map(str::to_string),
                count: item["count"].as_u64(),
                shard: item["shard"].as_u64().map(|s| s as u32),
            });
        }
        Ok(collections)
    }

    async fn resolve_collection(&self, name_or_id: &str) -> Result<CollectionInfo, String> {
        let collections = self.fetch_collections().await?;
        if let Some(c) = collections
            .iter()
            .find(|c| c.name == name_or_id || c.id == name_or_id)
        {
            return Ok(c.clone());
        }
        Err(format!("collection '{name_or_id}' not found"))
    }
}

/// Tokenize an input command line into whitespace-separated arguments,
/// preserving quotes (`"..."`, `'...'`) and bracketed blocks (`[...]`, `{...}`).
pub fn tokenize_line(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = input.chars().collect();
    let len = chars.len();
    let mut i = 0;

    while i < len {
        let c = chars[i];

        if c.is_whitespace() {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            i += 1;
            continue;
        }

        if c == '"' || c == '\'' {
            let quote = c;
            i += 1;
            while i < len && chars[i] != quote {
                if chars[i] == '\\' && i + 1 < len {
                    i += 1;
                    current.push(chars[i]);
                } else {
                    current.push(chars[i]);
                }
                i += 1;
            }
            if i < len && chars[i] == quote {
                i += 1;
            }
            continue;
        }

        if c == '[' || c == '{' {
            let (open, close) = if c == '[' { ('[', ']') } else { ('{', '}') };
            let mut depth = 1;
            current.push(c);
            i += 1;
            while i < len && depth > 0 {
                let ch = chars[i];
                if ch == open {
                    depth += 1;
                } else if ch == close {
                    depth -= 1;
                }
                current.push(ch);
                i += 1;
            }
            continue;
        }

        current.push(c);
        i += 1;
    }

    if !current.is_empty() {
        tokens.push(current);
    }

    tokens
}

fn parse_f32_vec(text: &str) -> Result<Vec<f32>, String> {
    let trimmed = text.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);

    if inner.trim().is_empty() {
        return Ok(Vec::new());
    }

    let mut vec = Vec::new();
    for part in inner.split(',') {
        let val = part
            .trim()
            .parse::<f32>()
            .map_err(|e| format!("Invalid vector number '{part}': {e}"))?;
        vec.push(val);
    }
    Ok(vec)
}

/// Resolve the client credential: explicit flag, key file, then the legacy
/// environment variable.
fn resolve_api_key(options: &ReplOptions) -> Result<Option<String>, Box<dyn std::error::Error>> {
    if options.api_key.is_some() && options.api_key_file.is_some() {
        return Err("pass either --api-key or --api-key-file, not both".into());
    }
    if let Some(ref key) = options.api_key {
        return Ok(Some(key.clone()));
    }
    if let Some(ref path) = options.api_key_file {
        let key =
            std::fs::read_to_string(path).map_err(|e| format!("could not read {path}: {e}"))?;
        let key = key.trim().to_string();
        if key.is_empty() {
            return Err(format!("{path} is empty").into());
        }
        return Ok(Some(key));
    }
    Ok(std::env::var("REKHA_API_KEY")
        .ok()
        .map(|key| key.trim().to_string())
        .filter(|key| !key.is_empty()))
}

/// Run the interactive vector REPL.
pub(crate) async fn run_repl(
    url: String,
    options: ReplOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    let api_key = resolve_api_key(&options)?;
    let mut builder =
        reqwest::Client::builder().timeout(Duration::from_secs(options.timeout.max(1)));
    if let Some(ref ca) = options.tls_ca {
        let pem =
            std::fs::read(ca).map_err(|e| format!("could not read CA certificate {ca}: {e}"))?;
        let cert = reqwest::Certificate::from_pem(&pem)
            .map_err(|e| format!("invalid CA certificate {ca}: {e}"))?;
        builder = builder.add_root_certificate(cert);
    }
    let client = builder.build()?;

    let mut ctx = ReplContext::new(url.clone(), api_key, client, options.json);

    if !ctx.json {
        println!("===========================================================");
        println!("RekhaDB Interactive Vector REPL");
        println!("Connected to: {url}");
        println!("Type 'help' for command reference, 'exit' or Ctrl-D to quit.");
        println!("===========================================================");
    }

    // `/ready` is public, but sending the key costs nothing and makes the
    // startup report show the same node a command will reach.
    match ctx.get_json("/ready").await {
        Ok((status, body)) => {
            if let Some(tenant) = body["tenant"].as_str() {
                ctx.tenant = tenant.to_string();
            }
            if let Some(database) = body["database"].as_str() {
                ctx.database = database.to_string();
            }
            ctx.node_id = body["cluster"]["node_id"].as_u64();
            if !ctx.json {
                let ready = body["ready"].as_bool().unwrap_or(false);
                let role = body["cluster"]["role"].as_str().unwrap_or("-");
                let leader = body["cluster"]["leader"]
                    .as_u64()
                    .map(|id| id.to_string())
                    .unwrap_or_else(|| "none".to_string());
                let node = ctx
                    .node_id
                    .map(|id| id.to_string())
                    .unwrap_or_else(|| "-".to_string());
                if status.is_success() && ready {
                    println!("Status: ready (node {node}, role {role}, leader {leader})");
                } else {
                    println!(
                        "Warning: not ready (HTTP {status}): {}",
                        body["error"].as_str().unwrap_or("no error detail")
                    );
                }
            }
        }
        Err(e) => {
            if !ctx.json {
                println!("Warning: {e}");
            }
        }
    }

    // Set initial collection if specified
    if let Some(col_name) = options.collection {
        match ctx.resolve_collection(&col_name).await {
            Ok(info) => {
                if !ctx.json {
                    println!("Active collection set to '{}' ({})", info.name, info.id);
                }
                ctx.current_collection = Some(info);
            }
            Err(_) => {
                if !ctx.json {
                    println!("Initial collection '{col_name}' does not exist yet.");
                }
            }
        }
    }

    if !ctx.json {
        println!();
    }

    let interactive = !ctx.json && io::stdin().is_terminal();
    let stdin = io::stdin();
    let mut reader = stdin.lock();

    loop {
        if interactive {
            let prompt = match ctx.current_collection {
                Some(ref col) => format!("rekha({})> ", col.name),
                None => "rekha> ".to_string(),
            };
            print!("{prompt}");
            io::stdout().flush()?;
        }

        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            // EOF reached (Ctrl-D)
            if !ctx.json {
                println!("\nBye!");
            }
            break;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let tokens = tokenize_line(trimmed);
        if tokens.is_empty() {
            continue;
        }

        ctx.history.push(trimmed.to_string());
        let cmd = tokens[0].to_lowercase();
        let args = &tokens[1..];

        match cmd.as_str() {
            "exit" | "quit" | "\\q" => {
                if !ctx.json {
                    println!("Bye!");
                }
                break;
            }
            "help" | "\\h" | "?" => {
                if ctx.json {
                    ctx.print_json(&serde_json::json!({ "commands": HELP_COMMANDS }));
                } else {
                    print_help();
                }
            }
            "clear" | "\\clear" | "cls" => {
                if !ctx.json {
                    print!("\x1b[2J\x1b[1;1H");
                    let _ = io::stdout().flush();
                }
            }
            "history" => {
                if ctx.json {
                    ctx.print_json(&serde_json::json!({ "history": ctx.history }));
                } else {
                    for (index, command) in ctx.history.iter().enumerate() {
                        println!("{:>4}  {command}", index + 1);
                    }
                }
            }
            "use" => {
                if args.is_empty() {
                    ctx.usage("Usage: use <collection_name_or_id>");
                    continue;
                }
                match ctx.resolve_collection(&args[0]).await {
                    Ok(info) => {
                        if ctx.json {
                            ctx.print_json(&serde_json::json!({
                                "name": info.name,
                                "id": info.id,
                                "dimension": info.dimension,
                                "count": info.count,
                                "shard": info.shard,
                            }));
                        } else {
                            println!("Using collection '{}' (id: {})", info.name, info.id);
                        }
                        ctx.current_collection = Some(info);
                    }
                    Err(e) => ctx.error(e),
                }
            }
            "collections" | "list" | "\\d" | "\\dt" => {
                handle_list_collections(&ctx).await;
            }
            "describe" => {
                let target = args
                    .first()
                    .cloned()
                    .or_else(|| ctx.current_collection.as_ref().map(|c| c.name.clone()));
                if let Some(target) = target {
                    handle_describe_collection(&ctx, &target).await;
                } else {
                    ctx.usage(
                        "Usage: describe <collection_name> (or select one with 'use <name>')",
                    );
                }
            }
            "create" => {
                if args.len() < 2 {
                    ctx.usage("Usage: create <name> <dimension> [l2|cosine|ip]");
                    continue;
                }
                let name = &args[0];
                let dim = match args[1].parse::<usize>() {
                    Ok(d) => d,
                    Err(_) => {
                        ctx.error("dimension must be a positive integer");
                        continue;
                    }
                };
                let distance = args.get(2).map(|s| s.as_str()).unwrap_or("l2");
                handle_create_collection(&mut ctx, name, dim, distance).await;
            }
            "drop" => {
                let target = args
                    .first()
                    .cloned()
                    .or_else(|| ctx.current_collection.as_ref().map(|c| c.id.clone()));
                if let Some(target) = target {
                    handle_drop_collection(&mut ctx, &target).await;
                } else {
                    ctx.usage("Usage: drop <collection_name_or_id>");
                }
            }
            "count" => {
                let target = args
                    .first()
                    .cloned()
                    .or_else(|| ctx.current_collection.as_ref().map(|c| c.id.clone()));
                if let Some(target) = target {
                    handle_count(&ctx, &target).await;
                } else {
                    ctx.usage("Usage: count [collection_name_or_id] (or 'use <name>')");
                }
            }
            "add" | "insert" => {
                handle_add_or_upsert(&ctx, args, false).await;
            }
            "upsert" => {
                handle_add_or_upsert(&ctx, args, true).await;
            }
            "get" => {
                handle_get(&ctx, args).await;
            }
            "delete" | "del" => {
                handle_delete(&ctx, args).await;
            }
            "query" | "search" => {
                handle_query(&ctx, args).await;
            }
            "records" | "ls" | "sample" => {
                handle_records(&ctx, args).await;
            }
            "nodes" => {
                handle_nodes(&ctx).await;
            }
            "shards" => {
                handle_shards(&ctx).await;
            }
            "placement" => {
                handle_placement(&ctx).await;
            }
            "membership" | "members" | "cluster" => {
                handle_cluster(&ctx, args).await;
            }
            "status" | "ready" | "health" => {
                handle_status(&ctx).await;
            }
            unknown => {
                ctx.usage(format!(
                    "Unknown command: '{unknown}'. Type 'help' for command list."
                ));
            }
        }
    }

    Ok(())
}

const HELP_COMMANDS: &[&str] = &[
    "status",
    "nodes",
    "shards",
    "placement",
    "membership",
    "collections",
    "describe",
    "records",
    "use",
    "create",
    "drop",
    "count",
    "add",
    "upsert",
    "get",
    "delete",
    "query",
    "cluster add",
    "cluster remove",
    "history",
    "clear",
    "help",
    "exit",
];

fn print_help() {
    println!("\nRekhaDB Operator REPL:");
    println!("--------------------------------------------------------------------------------");
    println!("OPERATOR:");
    println!("  status, ready, health     Local /ready: role, term, leader, shards, collections");
    println!("  nodes                     Voters/learners, leader marker, learner lag");
    println!("  shards                    Shards this node hosts, with their leaders");
    println!("  placement                 Shard count, replication factor, voters");
    println!("  membership, members       Voter/learner summary and last promotion");
    println!();
    println!("COLLECTIONS:");
    println!("  collections, list         List collections: dimension, distance, count, shard");
    println!("  use <name_or_id>          Set the active collection");
    println!("  describe [name_or_id]     Collection metadata, count, shard, leader if hosted");
    println!("  create <name> <dim> [dst] Create a collection (distance: l2, cosine, ip)");
    println!("  drop [name_or_id]         Drop a collection");
    println!("  count [name_or_id]        Return the live record count");
    println!();
    println!("RECORDS:");
    println!("  records [collection] [limit] [offset]");
    println!("                            Browse records (default limit 20)");
    println!("  get <id1> [id2 ...]       Fetch records by ID");
    println!("  query <[f32,...]> [k] [where_json]");
    println!("                            Nearest-neighbour vector search");
    println!("  add <id> <[f32,...]> [\"doc\"] [{{\"k\":\"v\"}}]");
    println!("  upsert <id> <[f32,...]> [\"doc\"] [{{\"k\":\"v\"}}]");
    println!("  delete <id1> [id2 ...]    Delete records by ID");
    println!();
    println!("ADMIN:");
    println!("  cluster add <id> <addr>   Admit a learner node");
    println!("  cluster remove <id>       Remove a node");
    println!();
    println!("UTILITIES:");
    println!("  history                   Show this session's commands");
    println!("  clear                     Clear screen");
    println!("  help, ?                   Show this help");
    println!("  exit, quit                Exit the REPL");
    println!("--------------------------------------------------------------------------------\n");
}

async fn handle_list_collections(ctx: &ReplContext) {
    if ctx.json {
        match ctx.get_json("/api/v2/collections").await {
            Ok((_, body)) => ctx.print_json(&body),
            Err(e) => ctx.error(e),
        }
        return;
    }
    match ctx.fetch_collections().await {
        Ok(cols) => {
            if cols.is_empty() {
                println!("No collections found.");
                return;
            }
            println!(
                "{:<24} {:<6} {:<8} {:<8} {:<6} {:<36}",
                "NAME", "DIM", "DISTANCE", "COUNT", "SHARD", "ID"
            );
            println!("{}", "-".repeat(96));
            for c in cols {
                let dim = c.dimension.map_or("-".to_string(), |d| d.to_string());
                let distance = c.distance.unwrap_or_else(|| "-".to_string());
                let count = c
                    .count
                    .map_or_else(|| "-".to_string(), |count| count.to_string());
                let shard = c
                    .shard
                    .map_or_else(|| "-".to_string(), |shard| shard.to_string());
                println!(
                    "{:<24} {:<6} {:<8} {:<8} {:<6} {:<36}",
                    c.name, dim, distance, count, shard, c.id
                );
            }
            println!("count '-' means no replica answered; it does not mean zero.");
        }
        Err(e) => ctx.error(e),
    }
}

async fn handle_describe_collection(ctx: &ReplContext, name_or_id: &str) {
    let col = match ctx.resolve_collection(name_or_id).await {
        Ok(c) => c,
        Err(e) => {
            ctx.error(e);
            return;
        }
    };

    let collection = match ctx
        .get_json(&format!("/api/v2/collections/{}", col.id))
        .await
    {
        Ok((status, body)) if status.is_success() => body,
        Ok((_, body)) => {
            ctx.error(
                body.get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("could not read the collection"),
            );
            return;
        }
        Err(e) => {
            ctx.error(e);
            return;
        }
    };

    let count = collection["count"].as_u64();
    let shard = collection["shard"].as_u64().map(|s| s as u32);
    let shard_entry = if let Some(shard) = shard {
        match ctx.get_json("/api/v2/cluster/membership").await {
            Ok((status, body)) if status.is_success() => {
                body["shards"].as_array().and_then(|shards| {
                    shards
                        .iter()
                        .find(|entry| entry["shard"].as_u64() == Some(u64::from(shard)))
                        .cloned()
                })
            }
            _ => None,
        }
    } else {
        None
    };

    if ctx.json {
        ctx.print_json(&serde_json::json!({
            "collection": collection,
            "shard": shard_entry,
        }));
        return;
    }

    println!(
        "Collection: {}",
        collection["name"].as_str().unwrap_or(&col.name)
    );
    println!("ID:         {}", col.id);
    println!(
        "Dimension:  {}",
        collection["dimension"]
            .as_u64()
            .filter(|d| *d > 0)
            .map_or("-".to_string(), |d| d.to_string())
    );
    println!(
        "Distance:   {}",
        collection["distance"].as_str().unwrap_or("-")
    );
    println!(
        "Count:      {}",
        count.map_or_else(|| "- (no replica answered)".to_string(), |c| c.to_string())
    );
    match shard {
        Some(shard) => {
            println!("Shard:      {shard}");
            match shard_entry {
                Some(entry) => println!(
                    "Leader:     {}",
                    entry["leader"]
                        .as_u64()
                        .map(|l| l.to_string())
                        .unwrap_or_else(|| "-".to_string())
                ),
                None => println!(
                    "Leader:     - (this node does not host the shard; use 'nodes' or 'shards')"
                ),
            }
            println!("Ownership:  not exposed by the current membership API");
        }
        None => println!("Shard:      - (single-node collection)"),
    }
}

async fn handle_create_collection(
    ctx: &mut ReplContext,
    name: &str,
    dimension: usize,
    distance: &str,
) {
    let url = format!("{}/api/v2/collections", ctx.base_url);
    let body = serde_json::json!({
        "name": name,
        "dimension": dimension,
        "distance": distance,
    });

    let resp = match ctx
        .auth_request(ctx.client.post(url).json(&body))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            ctx.error(format!("network error: {e}"));
            return;
        }
    };

    if resp.status().is_success() {
        let created: Value = resp.json().await.unwrap_or_default();
        let id = created["id"].as_str().unwrap_or("").to_string();
        if ctx.json {
            ctx.print_json(&created);
        } else {
            println!("Collection '{name}' created successfully (id: {id})");
        }
        ctx.current_collection = Some(CollectionInfo {
            id,
            name: name.to_string(),
            dimension: Some(dimension),
            distance: Some(distance.to_string()),
            count: Some(0),
            shard: created["shard"].as_u64().map(|s| s as u32),
        });
    } else {
        let status = resp.status();
        let err = resp.text().await.unwrap_or_default();
        ctx.error(format!("creating collection ({status}): {err}"));
    }
}

async fn handle_drop_collection(ctx: &mut ReplContext, name_or_id: &str) {
    let col = match ctx.resolve_collection(name_or_id).await {
        Ok(c) => c,
        Err(e) => {
            ctx.error(e);
            return;
        }
    };

    let url = format!("{}/api/v2/collections/{}", ctx.base_url, col.id);
    let resp = match ctx.auth_request(ctx.client.delete(url)).send().await {
        Ok(r) => r,
        Err(e) => {
            ctx.error(format!("network error: {e}"));
            return;
        }
    };

    if resp.status().is_success() {
        if ctx.json {
            ctx.print_json(&serde_json::json!({ "dropped": col.id }));
        } else {
            println!("Collection '{}' ({}) dropped.", col.name, col.id);
        }
        if let Some(ref curr) = ctx.current_collection
            && curr.id == col.id
        {
            ctx.current_collection = None;
        }
    } else {
        let status = resp.status();
        let err = resp.text().await.unwrap_or_default();
        ctx.error(format!("dropping collection ({status}): {err}"));
    }
}

async fn handle_count(ctx: &ReplContext, name_or_id: &str) {
    let col = match ctx.resolve_collection(name_or_id).await {
        Ok(c) => c,
        Err(e) => {
            ctx.error(e);
            return;
        }
    };

    let url = format!("{}/api/v2/collections/{}/count", ctx.base_url, col.id);
    let resp = match ctx.auth_request(ctx.client.post(url)).send().await {
        Ok(r) => r,
        Err(e) => {
            ctx.error(format!("network error: {e}"));
            return;
        }
    };

    if resp.status().is_success() {
        let body: Value = resp.json().await.unwrap_or_default();
        if ctx.json {
            ctx.print_json(&body);
        } else {
            let count = body["count"].as_u64().unwrap_or(0);
            println!("{count} records in collection '{}'", col.name);
        }
    } else {
        let status = resp.status();
        let err = resp.text().await.unwrap_or_default();
        ctx.error(format!("count ({status}): {err}"));
    }
}

async fn handle_add_or_upsert(ctx: &ReplContext, args: &[String], is_upsert: bool) {
    let col = match ctx.current_collection.as_ref() {
        Some(c) => c,
        None => {
            ctx.error("No active collection. Run 'use <collection>' first.");
            return;
        }
    };

    if args.len() < 2 {
        ctx.usage("Usage: add <id> <[f32, ...]> [document] [metadata_json]");
        return;
    }

    let id = &args[0];
    let embedding = match parse_f32_vec(&args[1]) {
        Ok(v) => v,
        Err(e) => {
            ctx.error(format!("parsing embedding: {e}"));
            return;
        }
    };

    let document = args.get(2).cloned();
    let metadata: Option<Value> = if let Some(m_str) = args.get(3) {
        match serde_json::from_str(m_str) {
            Ok(v) => Some(v),
            Err(e) => {
                ctx.error(format!("parsing metadata JSON: {e}"));
                return;
            }
        }
    } else {
        None
    };

    let mut body = serde_json::json!({
        "ids": vec![id],
        "embeddings": vec![embedding],
    });

    if let Some(doc) = document {
        body["documents"] = serde_json::json!(vec![doc]);
    }
    if let Some(meta) = metadata {
        body["metadatas"] = serde_json::json!(vec![meta]);
    }

    let action = if is_upsert { "upsert" } else { "add" };
    let url = format!("{}/api/v2/collections/{}/{}", ctx.base_url, col.id, action);

    let resp = match ctx
        .auth_request(ctx.client.post(url).json(&body))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            ctx.error(format!("network error: {e}"));
            return;
        }
    };

    if resp.status().is_success() {
        if ctx.json {
            ctx.print_json(&serde_json::json!({
                "ok": true,
                "id": id,
                "collection": col.name,
                "operation": action,
            }));
        } else {
            let op_name = if is_upsert { "Upserted" } else { "Added" };
            println!("{op_name} record '{id}' into '{}'", col.name);
        }
    } else {
        let status = resp.status();
        let err = resp.text().await.unwrap_or_default();
        ctx.error(format!("{action} ({status}): {err}"));
    }
}

async fn handle_get(ctx: &ReplContext, args: &[String]) {
    let col = match ctx.current_collection.as_ref() {
        Some(c) => c,
        None => {
            ctx.error("No active collection. Run 'use <collection>' first.");
            return;
        }
    };

    if args.is_empty() {
        ctx.usage("Usage: get <id1> [id2 ...]");
        return;
    }

    let body = serde_json::json!({
        "ids": args,
        "include": ["documents", "metadatas", "embeddings"]
    });

    let url = format!("{}/api/v2/collections/{}/get", ctx.base_url, col.id);
    let resp = match ctx
        .auth_request(ctx.client.post(url).json(&body))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            ctx.error(format!("network error: {e}"));
            return;
        }
    };

    if resp.status().is_success() {
        let result: Value = resp.json().await.unwrap_or_default();
        if ctx.json {
            ctx.print_json(&result);
        } else {
            print_formatted_records(&result);
        }
    } else {
        let status = resp.status();
        let err = resp.text().await.unwrap_or_default();
        ctx.error(format!("get ({status}): {err}"));
    }
}

async fn handle_delete(ctx: &ReplContext, args: &[String]) {
    let col = match ctx.current_collection.as_ref() {
        Some(c) => c,
        None => {
            ctx.error("No active collection. Run 'use <collection>' first.");
            return;
        }
    };

    if args.is_empty() {
        ctx.usage("Usage: delete <id1> [id2 ...]");
        return;
    }

    let body = serde_json::json!({ "ids": args });
    let url = format!("{}/api/v2/collections/{}/delete", ctx.base_url, col.id);

    let resp = match ctx
        .auth_request(ctx.client.post(url).json(&body))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            ctx.error(format!("network error: {e}"));
            return;
        }
    };

    if resp.status().is_success() {
        if ctx.json {
            ctx.print_json(&serde_json::json!({
                "deleted": args.len(),
                "collection": col.name,
            }));
        } else {
            println!("Deleted {} record(s) from '{}'", args.len(), col.name);
        }
    } else {
        let status = resp.status();
        let err = resp.text().await.unwrap_or_default();
        ctx.error(format!("delete ({status}): {err}"));
    }
}

async fn handle_query(ctx: &ReplContext, args: &[String]) {
    let col = match ctx.current_collection.as_ref() {
        Some(c) => c,
        None => {
            ctx.error("No active collection. Run 'use <collection>' first.");
            return;
        }
    };

    if args.is_empty() {
        ctx.usage("Usage: query <[f32, ...]> [n_results=5] [where_json]");
        return;
    }

    let embedding = match parse_f32_vec(&args[0]) {
        Ok(v) => v,
        Err(e) => {
            ctx.error(format!("parsing query embedding: {e}"));
            return;
        }
    };

    let n_results = args
        .get(1)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(5);

    let where_filter = if let Some(w) = args.get(2) {
        match serde_json::from_str::<Value>(w) {
            Ok(v) => Some(v),
            Err(e) => {
                ctx.error(format!("parsing where JSON filter: {e}"));
                return;
            }
        }
    } else {
        None
    };

    let mut body = serde_json::json!({
        "query_embeddings": vec![embedding],
        "n_results": n_results,
        "include": ["distances", "documents", "metadatas"],
    });

    if let Some(w) = where_filter {
        body["where"] = w;
    }

    let url = format!("{}/api/v2/collections/{}/query", ctx.base_url, col.id);
    let resp = match ctx
        .auth_request(ctx.client.post(url).json(&body))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            ctx.error(format!("network error: {e}"));
            return;
        }
    };

    if resp.status().is_success() {
        let result: Value = resp.json().await.unwrap_or_default();
        if ctx.json {
            ctx.print_json(&result);
        } else {
            print_query_results(&result);
        }
    } else {
        let status = resp.status();
        let err = resp.text().await.unwrap_or_default();
        ctx.error(format!("query ({status}): {err}"));
    }
}

async fn handle_cluster(ctx: &ReplContext, args: &[String]) {
    match args.first().map(|s| s.as_str()) {
        None | Some("list" | "status" | "info" | "membership") => {
            handle_membership(ctx).await;
        }
        Some("add") => {
            if args.len() < 3 {
                ctx.usage("Usage: cluster add <node_id> <addr>");
                return;
            }
            let node_id = match args[1].parse::<u64>() {
                Ok(id) => id,
                Err(_) => {
                    ctx.error("node_id must be a positive integer");
                    return;
                }
            };
            let body = serde_json::json!({ "node_id": node_id, "addr": args[2] });
            match ctx.post_json("/api/v2/cluster/add_learner", body).await {
                Ok((status, body)) if status.is_success() => {
                    if ctx.json {
                        ctx.print_json(&body);
                    } else {
                        println!("{body:#}");
                    }
                }
                Ok((status, body)) => ctx.error(format!(
                    "adding a learner ({status}): {}",
                    body.get("error").and_then(Value::as_str).unwrap_or("")
                )),
                Err(e) => ctx.error(e),
            }
        }
        Some("remove") => {
            if args.len() < 2 {
                ctx.usage("Usage: cluster remove <node_id>");
                return;
            }
            let node_id = match args[1].parse::<u64>() {
                Ok(id) => id,
                Err(_) => {
                    ctx.error("node_id must be a positive integer");
                    return;
                }
            };
            let body = serde_json::json!({ "node_id": node_id });
            match ctx.post_json("/api/v2/cluster/remove_member", body).await {
                Ok((status, body)) if status.is_success() => {
                    if ctx.json {
                        ctx.print_json(&body);
                    } else {
                        println!("{body:#}");
                    }
                }
                Ok((status, body)) => ctx.error(format!(
                    "removing a member ({status}): {}",
                    body.get("error").and_then(Value::as_str).unwrap_or("")
                )),
                Err(e) => ctx.error(e),
            }
        }
        Some(sub) => ctx.usage(format!(
            "Unknown cluster subcommand '{sub}'. Usage: cluster [list | add <id> <addr> | remove <id>]"
        )),
    }
}

fn ids_to_string(value: &Value) -> String {
    value
        .as_array()
        .map(|ids| {
            ids.iter()
                .filter_map(Value::as_u64)
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        })
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| "-".to_string())
}

fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

async fn handle_membership(ctx: &ReplContext) {
    let ready = ctx.get_json("/ready").await.ok().map(|(_, body)| body);
    let membership = match ctx.get_json("/api/v2/cluster/membership").await {
        Ok((status, body)) if status.is_success() => body,
        Ok((status, body)) => {
            ctx.error(format!(
                "membership unavailable ({status}): {}. The key needs `cluster.read`.",
                body.get("error").and_then(Value::as_str).unwrap_or("")
            ));
            return;
        }
        Err(e) => {
            ctx.error(e);
            return;
        }
    };

    if ctx.json {
        ctx.print_json(&serde_json::json!({
            "ready": ready,
            "membership": membership,
        }));
        return;
    }

    if let Some(ready) = &ready {
        let cluster = &ready["cluster"];
        println!(
            "Node Status : ready={} (role: {}, term: {}, leader: {}, applied_index: {})",
            ready["ready"].as_bool().unwrap_or(false),
            cluster["role"].as_str().unwrap_or("-"),
            cluster["term"]
                .as_u64()
                .map_or("-".to_string(), |v| v.to_string()),
            cluster["leader"]
                .as_u64()
                .map_or("none".to_string(), |v| v.to_string()),
            cluster["applied_index"]
                .as_u64()
                .map_or("-".to_string(), |v| v.to_string()),
        );
    }
    println!(
        "Leader      : {}",
        membership["leader"]
            .as_u64()
            .map_or("none".to_string(), |v| v.to_string())
    );
    println!("Voters      : {}", ids_to_string(&membership["voters"]));
    let learners = membership["learners"].as_array();
    if learners.is_some_and(|l| l.is_empty()) {
        println!("Learners    : none");
    } else if let Some(learners) = learners {
        println!(
            "Learners    : {}",
            learners
                .iter()
                .map(|entry| format!(
                    "{} (lag {})",
                    entry["node"]
                        .as_u64()
                        .map_or("-".to_string(), |v| v.to_string()),
                    entry["lag"]
                        .as_u64()
                        .map_or("unknown".to_string(), |v| v.to_string())
                ))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    if !membership["last_promotion"].is_null() {
        println!("Last promotion: {:#}", membership["last_promotion"]);
    }
}

async fn handle_nodes(ctx: &ReplContext) {
    let (status, body) = match ctx.get_json("/api/v2/cluster/membership").await {
        Ok((status, body)) if status.is_success() => (status, body),
        Ok((status, body)) => {
            ctx.error(format!(
                "membership unavailable ({status}): {}",
                body.get("error").and_then(Value::as_str).unwrap_or("")
            ));
            return;
        }
        Err(e) => {
            ctx.error(e);
            return;
        }
    };
    let _ = status;
    let leader = body["leader"].as_u64();
    let mut nodes: Vec<Value> = body["nodes"].as_array().cloned().unwrap_or_default();
    if nodes.is_empty() {
        // The metadata membership response carries the leader's per-voter
        // replication table. On a follower it is present but every position is
        // null with `replication_known: false`; keep the nulls so the caller
        // sees "unknown", never a fabricated zero.
        if let Some(details) = body["voters_detail"].as_array().filter(|d| !d.is_empty()) {
            for detail in details {
                let node = detail["node"].as_u64().unwrap_or(0);
                nodes.push(serde_json::json!({
                    "node": node,
                    "role": "voter",
                    "leader": detail["is_leader"].as_bool().unwrap_or(leader == Some(node)),
                    "local": detail["is_local"].as_bool().unwrap_or(ctx.node_id == Some(node)),
                    "matched_index": detail["matched_index"],
                    "lag": detail["lag"],
                }));
            }
        } else if let Some(voters) = body["voters"].as_array() {
            for id in voters.iter().filter_map(Value::as_u64) {
                nodes.push(serde_json::json!({
                    "node": id,
                    "role": "voter",
                    "leader": leader == Some(id),
                    "local": ctx.node_id == Some(id),
                    "matched_index": Value::Null,
                    "lag": Value::Null,
                }));
            }
        }
        if let Some(learners) = body["learners"].as_array() {
            for learner in learners {
                let node = learner["node"].as_u64().unwrap_or(0);
                nodes.push(serde_json::json!({
                    "node": node,
                    "role": "learner",
                    "leader": leader == Some(node),
                    "local": ctx.node_id == Some(node),
                    "matched_index": learner["matched_index"],
                    "lag": learner["lag"],
                }));
            }
        }
        nodes.sort_by_key(|node| node["node"].as_u64().unwrap_or(0));
    }

    if ctx.json {
        ctx.print_json(&serde_json::json!({
            "leader": leader,
            "nodes": nodes,
        }));
        return;
    }

    println!(
        "{:<6} {:<8} {:<8} {:<10} {:<8} {:<6}",
        "NODE", "ROLE", "LEADER", "MATCHED", "LAG", "LOCAL"
    );
    println!("{}", "-".repeat(54));
    let mut lag_unknown = false;
    for node in &nodes {
        let node_id = node["node"].as_u64().unwrap_or(0);
        let role = node["role"].as_str().unwrap_or("-");
        let matched = node["matched_index"].as_u64();
        let lag = node["lag"].as_u64();
        if lag.is_none() && role == "voter" {
            lag_unknown = true;
        }
        println!(
            "{:<6} {:<8} {:<8} {:<10} {:<8} {:<6}",
            node_id,
            role,
            if leader == Some(node_id) { "yes" } else { "-" },
            matched.map_or("-".to_string(), |value| value.to_string()),
            lag.map_or("-".to_string(), |value| value.to_string()),
            if ctx.node_id == Some(node_id) {
                "yes"
            } else {
                "-"
            },
        );
    }
    if lag_unknown {
        if body["replication_known"].as_bool() == Some(false) {
            println!(
                "note: this node is not the leader; per-voter replication positions are unknown here. Open the leader's REPL/UI for that view."
            );
        } else {
            println!("note: some voter replication positions are not known on this node.");
        }
    }
}

async fn handle_shards(ctx: &ReplContext) {
    let membership = match ctx.get_json("/api/v2/cluster/membership").await {
        Ok((status, body)) if status.is_success() => body,
        Ok((status, body)) => {
            ctx.error(format!(
                "membership unavailable ({status}): {}",
                body.get("error").and_then(Value::as_str).unwrap_or("")
            ));
            return;
        }
        Err(e) => {
            ctx.error(e);
            return;
        }
    };
    let ready = ctx.get_json("/ready").await.ok().map(|(_, body)| body);
    let shards = membership["shards"].as_array().cloned().unwrap_or_default();

    if ctx.json {
        ctx.print_json(&serde_json::json!({
            "shards": shards,
            "hosted": ready
                .as_ref()
                .and_then(|r| r["shards"]["hosted"].as_u64()),
            "without_leader": ready
                .as_ref()
                .map(|r| r["shards"]["without_leader"].clone()),
        }));
        return;
    }

    let hosted = ready
        .as_ref()
        .and_then(|r| r["shards"]["hosted"].as_u64())
        .unwrap_or(shards.len() as u64);
    let without_leader = ready
        .as_ref()
        .and_then(|r| r["shards"]["without_leader"].as_array().cloned())
        .unwrap_or_default();
    println!("Hosted shards: {hosted}");
    if !without_leader.is_empty() {
        println!(
            "Without leader: {}",
            ids_to_string(&Value::Array(without_leader))
        );
    }
    if shards.is_empty() {
        println!(
            "This node hosts no shards. Shard leadership is reported only by a node that hosts the shard."
        );
    } else {
        println!("{:<6} {:<8}", "SHARD", "LEADER");
        println!("{}", "-".repeat(16));
        for entry in &shards {
            println!(
                "{:<6} {:<8}",
                entry["shard"]
                    .as_u64()
                    .map_or("-".to_string(), |v| v.to_string()),
                entry["leader"]
                    .as_u64()
                    .map_or("-".to_string(), |v| v.to_string()),
            );
        }
    }
    println!("Owner mapping and per-shard voters are not exposed by the current membership API.");
}

async fn handle_placement(ctx: &ReplContext) {
    let (status, body) = match ctx.get_json("/api/v2/cluster/placement").await {
        Ok((status, body)) if status.is_success() => (status, body),
        Ok((status, body)) => {
            ctx.error(format!(
                "placement unavailable ({status}): {}",
                body.get("error").and_then(Value::as_str).unwrap_or("")
            ));
            return;
        }
        Err(e) => {
            ctx.error(e);
            return;
        }
    };
    let _ = status;
    if ctx.json {
        ctx.print_json(&body);
        return;
    }
    println!(
        "Shard count       : {}",
        body["shard_count"]
            .as_u64()
            .map_or("-".to_string(), |v| v.to_string())
    );
    println!(
        "Replication factor: {}",
        body["replication_factor"]
            .as_u64()
            .map_or("-".to_string(), |v| v.to_string())
    );
    println!("Voters            : {}", ids_to_string(&body["voters"]));
    println!("Owner mapping     : not exposed by the current placement API.");
}

async fn handle_status(ctx: &ReplContext) {
    let (status, body) = match ctx.get_json("/ready").await {
        Ok((status, body)) => (status, body),
        Err(e) => {
            ctx.error(e);
            return;
        }
    };

    if ctx.json {
        let mut body = body;
        body["http_status"] = serde_json::json!(status.as_u16());
        ctx.print_json(&body);
        return;
    }

    println!("/ready -> HTTP {status}");
    let cluster = &body["cluster"];
    println!("Ready       : {}", body["ready"].as_bool().unwrap_or(false));
    println!(
        "Node        : {}",
        cluster["node_id"]
            .as_u64()
            .map_or("-".to_string(), |v| v.to_string())
    );
    println!("Role        : {}", cluster["role"].as_str().unwrap_or("-"));
    println!(
        "Term        : {}",
        cluster["term"]
            .as_u64()
            .map_or("-".to_string(), |v| v.to_string())
    );
    println!(
        "Leader      : {}",
        cluster["leader"]
            .as_u64()
            .map_or("none".to_string(), |v| v.to_string())
    );
    println!(
        "Applied     : {}",
        cluster["applied_index"]
            .as_u64()
            .map_or("-".to_string(), |v| v.to_string())
    );
    println!(
        "Quorum age  : {}",
        cluster["quorum_age_ms"]
            .as_u64()
            .map_or("-".to_string(), |v| format!("{v} ms"))
    );
    println!(
        "Shards      : hosted {}, without leader {}",
        body["shards"]["hosted"]
            .as_u64()
            .map_or("-".to_string(), |v| v.to_string()),
        ids_to_string(&body["shards"]["without_leader"])
    );
    println!(
        "Collections : {}",
        body["collections"]
            .as_u64()
            .map_or("-".to_string(), |v| v.to_string())
    );
    println!(
        "Tenant      : {} / {}",
        body["tenant"].as_str().unwrap_or("-"),
        body["database"].as_str().unwrap_or("-")
    );
    println!(
        "Durability  : {}",
        body["durability"].as_str().unwrap_or("-")
    );
    println!(
        "Bootstrap   : {}",
        body["bootstrap_ready"].as_bool().unwrap_or(false)
    );
    if let Some(error) = body["error"].as_str() {
        println!("Error       : {error}");
    }
    if let Some(failure) = body.get("apply_failure").filter(|value| !value.is_null()) {
        println!("Failed group: {}", failure["group"].as_str().unwrap_or("-"));
        println!(
            "Failed coll : {}",
            failure["collection_id"].as_str().unwrap_or("-")
        );
        println!(
            "Failed index: {} (term {})",
            failure["index"]
                .as_u64()
                .map_or("-".to_string(), |v| v.to_string()),
            failure["term"]
                .as_u64()
                .map_or("-".to_string(), |v| v.to_string())
        );
        println!("Failed error: {}", failure["error"].as_str().unwrap_or("-"));
    }
}

async fn handle_records(ctx: &ReplContext, args: &[String]) {
    let (col, index) = if let Some(first) = args.first() {
        if first.parse::<usize>().is_ok() {
            match ctx.current_collection.as_ref() {
                Some(collection) => (collection.clone(), 0),
                None => {
                    ctx.usage("Usage: records <collection> [limit] [offset]");
                    return;
                }
            }
        } else {
            match ctx.resolve_collection(first).await {
                Ok(collection) => (collection, 1),
                Err(e) => {
                    ctx.error(e);
                    return;
                }
            }
        }
    } else if let Some(collection) = ctx.current_collection.as_ref() {
        (collection.clone(), 0)
    } else {
        ctx.usage("Usage: records [collection] [limit] [offset] (or 'use <name>')");
        return;
    };

    let limit = args
        .get(index)
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(20)
        .clamp(1, 100);
    let offset = args
        .get(index + 1)
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    let url = match ctx.records_url(&col.name) {
        Ok(url) => url,
        Err(e) => {
            ctx.error(e);
            return;
        }
    };
    let body = serde_json::json!({
        "limit": limit,
        "offset": offset,
        "include": ["documents", "metadatas"],
    });
    let response = ctx
        .send_json(ctx.auth_request(ctx.client.post(url).json(&body)))
        .await;
    let (status, body) = match response {
        Ok((status, body)) if status.is_success() => (status, body),
        Ok((status, body)) => {
            ctx.error(format!(
                "records ({status}): {}",
                body.get("error").and_then(Value::as_str).unwrap_or("")
            ));
            return;
        }
        Err(e) => {
            ctx.error(e);
            return;
        }
    };
    let _ = status;

    if ctx.json {
        ctx.print_json(&body);
        return;
    }

    let ids = body["ids"].as_array().cloned().unwrap_or_default();
    if ids.is_empty() {
        println!("No records.");
        return;
    }
    let documents = body["documents"].as_array();
    let metadatas = body["metadatas"].as_array();
    println!("{:<24} {:<52} {:<40}", "ID", "DOCUMENT", "METADATA");
    println!("{}", "-".repeat(118));
    for (index, id) in ids.iter().enumerate() {
        let id = id.as_str().unwrap_or("-");
        let document = documents
            .and_then(|docs| docs.get(index))
            .and_then(Value::as_str)
            .unwrap_or("-");
        let metadata = metadatas
            .and_then(|metas| metas.get(index))
            .filter(|meta| !meta.is_null())
            .map(|meta| meta.to_string())
            .unwrap_or_else(|| "-".to_string());
        println!(
            "{:<24} {:<52} {:<40}",
            truncate_chars(id, 24),
            truncate_chars(document, 52),
            truncate_chars(&metadata, 40),
        );
    }
    println!("({} records, offset {offset})", ids.len());
}

fn print_formatted_records(data: &Value) {
    let ids = match data["ids"].as_array() {
        Some(a) => a,
        None => {
            println!("No records returned.");
            return;
        }
    };

    if ids.is_empty() {
        println!("Empty set.");
        return;
    }

    let docs = data["documents"].as_array();
    let metas = data["metadatas"].as_array();

    println!("{:<20} {:<30} {:<30}", "ID", "DOCUMENT", "METADATA");
    println!("{}", "-".repeat(82));

    for (i, id_val) in ids.iter().enumerate() {
        let id_str = id_val.as_str().unwrap_or("-");
        let doc_str = docs
            .and_then(|d| d.get(i))
            .and_then(|v| v.as_str())
            .unwrap_or("-");
        let meta_str = metas
            .and_then(|m| m.get(i))
            .map(|v| v.to_string())
            .unwrap_or_else(|| "-".to_string());

        let doc_trunc = if doc_str.len() > 28 {
            format!("{}...", &doc_str[..25])
        } else {
            doc_str.to_string()
        };
        let meta_trunc = if meta_str.len() > 28 {
            format!("{}...", &meta_str[..25])
        } else {
            meta_str
        };

        println!("{:<20} {:<30} {:<30}", id_str, doc_trunc, meta_trunc);
    }
    println!("({} records)", ids.len());
}

fn print_query_results(data: &Value) {
    // query results format: ids: [[id1, id2, ...]], distances: [[d1, d2, ...]]
    let empty_vec = Vec::new();
    let ids_outer = data["ids"].as_array();
    let ids = ids_outer
        .and_then(|o| o.first())
        .and_then(|a| a.as_array())
        .unwrap_or(&empty_vec);

    if ids.is_empty() {
        println!("No nearest neighbors found.");
        return;
    }

    let dists = data["distances"]
        .as_array()
        .and_then(|o| o.first())
        .and_then(|a| a.as_array());
    let docs = data["documents"]
        .as_array()
        .and_then(|o| o.first())
        .and_then(|a| a.as_array());
    let metas = data["metadatas"]
        .as_array()
        .and_then(|o| o.first())
        .and_then(|a| a.as_array());

    println!(
        "{:<4} {:<18} {:<12} {:<24} {:<24}",
        "#", "ID", "DISTANCE", "DOCUMENT", "METADATA"
    );
    println!("{}", "-".repeat(84));

    for (i, id_val) in ids.iter().enumerate() {
        let id_str = id_val.as_str().unwrap_or("-");
        let dist_str = dists
            .and_then(|d| d.get(i))
            .and_then(|v| v.as_f64())
            .map(|d| format!("{d:.4}"))
            .unwrap_or_else(|| "-".to_string());
        let doc_str = docs
            .and_then(|d| d.get(i))
            .and_then(|v| v.as_str())
            .unwrap_or("-");
        let meta_str = metas
            .and_then(|m| m.get(i))
            .map(|v| v.to_string())
            .unwrap_or_else(|| "-".to_string());

        let doc_trunc = if doc_str.len() > 22 {
            format!("{}...", &doc_str[..19])
        } else {
            doc_str.to_string()
        };
        let meta_trunc = if meta_str.len() > 22 {
            format!("{}...", &meta_str[..19])
        } else {
            meta_str
        };

        println!(
            "{:<4} {:<18} {:<12} {:<24} {:<24}",
            i + 1,
            id_str,
            dist_str,
            doc_trunc,
            meta_trunc
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize_line() {
        let tokens = tokenize_line("use my_collection");
        assert_eq!(tokens, vec!["use", "my_collection"]);

        let tokens = tokenize_line("add doc1 [0.1, 0.2, 0.3] \"some document\" {\"k\": \"v\"}");
        assert_eq!(
            tokens,
            vec![
                "add",
                "doc1",
                "[0.1, 0.2, 0.3]",
                "some document",
                "{\"k\": \"v\"}"
            ]
        );
    }

    #[test]
    fn test_parse_f32_vec() {
        let v = parse_f32_vec("[0.1, 0.2, 0.3]").unwrap();
        assert_eq!(v, vec![0.1f32, 0.2f32, 0.3f32]);

        let v2 = parse_f32_vec("1.0, 2.5, -3.2").unwrap();
        assert_eq!(v2, vec![1.0f32, 2.5f32, -3.2f32]);

        assert!(parse_f32_vec("[]").unwrap().is_empty());
        assert!(parse_f32_vec("not_a_number").is_err());
    }

    #[test]
    fn test_tokenize_quotes_and_brackets() {
        let tokens = tokenize_line("query [0.5, 0.9] 10 {'nested': {'a': 1}}");
        assert_eq!(
            tokens,
            vec!["query", "[0.5, 0.9]", "10", "{'nested': {'a': 1}}"]
        );

        let tokens_empty = tokenize_line("   ");
        assert!(tokens_empty.is_empty());
    }
}
