//! What `/ready` promises, and the states in which it must refuse.
//!
//! Readiness is the contract a load balancer and a test suite both rely on, and
//! every false "ready" is a request routed into a node that cannot serve it.
//! These tests pin the two local refusal reasons the handler can decide without
//! a cluster: an apply divergence and bootstrap credentials that have not
//! finished applying.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use axum_test::TestServer;
use rekha_api::{AppState, ServerConfig, router};
use rekha_engine::{Engine, EngineConfig};
use rekha_storage::{LocalStorage, RedbCatalog};
use tempfile::TempDir;

fn app_state() -> (TempDir, AppState) {
    let dir = TempDir::new().unwrap();
    let catalog = Arc::new(RedbCatalog::open(dir.path().join("catalog.redb")).unwrap());
    let storage = Arc::new(LocalStorage::new(dir.path().join("objects")));
    let wal_dir = dir.path().join("wal");
    std::fs::create_dir_all(&wal_dir).unwrap();
    let engine =
        Arc::new(Engine::open(catalog, storage, &wal_dir, EngineConfig::default()).unwrap());
    (
        dir,
        AppState::new(
            engine,
            None,
            ServerConfig {
                tenant: "default_tenant".into(),
                database: "default_database".into(),
                api_key: None,
                pepper: Vec::new(),
                allow_open_mode: true,
            },
        ),
    )
}

async fn ready(state: AppState) -> (u16, serde_json::Value) {
    let server = TestServer::new(router(Arc::new(state)));
    let resp = server.get("/ready").await;
    (resp.status_code().as_u16(), resp.json())
}

#[tokio::test]
async fn a_healthy_node_reports_ready_with_its_durability() {
    let (_dir, state) = app_state();
    let (status, body) = ready(state).await;
    assert_eq!(status, 200);
    assert_eq!(body["ready"], true);
    assert_eq!(body["bootstrap_ready"], true);
    assert_eq!(body["tenant"], "default_tenant");
    assert_eq!(body["database"], "default_database");
    assert!(body["durability"].is_string());
    assert!(
        body["cluster"].is_null(),
        "no raft group in single-node mode"
    );
    assert!(body["shards"].is_null());
}

#[tokio::test]
async fn a_diverged_node_is_not_ready_whatever_else_it_reports() {
    let (_dir, state) = app_state();
    let failures = Arc::new(rekha_cluster::ApplyFailureState::new());
    failures.record(rekha_cluster::ApplyFailure {
        group: "metadata".into(),
        role: "metadata".into(),
        collection_id: None,
        index: 7,
        term: 2,
        error: "injected apply failure".into(),
    });
    let (status, body) = ready(state.with_apply_failure_state(failures)).await;
    assert_eq!(status, 503);
    assert_eq!(body["ready"], false);
    assert!(
        body["error"]
            .as_str()
            .unwrap()
            .contains("could not be applied"),
        "{body}"
    );
    assert_eq!(body["apply_failure"]["index"], 7, "{body}");
}

#[tokio::test]
async fn a_failed_apply_refuses_data_routes_but_keeps_liveness() {
    let (_dir, state) = app_state();
    let failures = Arc::new(rekha_cluster::ApplyFailureState::new());
    failures.record(rekha_cluster::ApplyFailure {
        group: "shard:4".into(),
        role: "shard:4".into(),
        collection_id: None,
        index: 9,
        term: 3,
        error: "injected".into(),
    });
    let server = TestServer::new(router(Arc::new(state.with_apply_failure_state(failures))));

    let health = server.get("/health").await;
    assert_eq!(health.status_code(), 200, "liveness is not readiness");

    let ready = server.get("/ready").await;
    assert_eq!(ready.status_code(), 503);

    let data = server.get("/api/v2/collections").await;
    assert_eq!(
        data.status_code(),
        503,
        "a diverged node must not answer a data route"
    );
    let body: serde_json::Value = data.json();
    assert_eq!(body["apply_failure"]["index"], 9, "{body}");
}

#[tokio::test]
async fn a_node_whose_bootstrap_credentials_have_not_applied_is_not_ready() {
    let (_dir, state) = app_state();
    let bootstrap = Arc::new(AtomicBool::new(false));
    let failures = Arc::new(rekha_cluster::ApplyFailureState::new());
    let (status, body) = ready(
        state
            .with_bootstrap_ready_flag(bootstrap)
            .with_apply_failure_state(failures),
    )
    .await;
    assert_eq!(status, 503);
    assert_eq!(body["ready"], false);
    assert_eq!(body["bootstrap_ready"], false);
    assert!(
        body["error"].is_null(),
        "the node is healthy but still bootstrapping, not diverged"
    );
}
