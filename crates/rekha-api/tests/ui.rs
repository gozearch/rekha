//! The operator UI is static and public; the API beside it is not.
//!
//! These tests pin the boundary because the two live on one listener. A change
//! that serves assets through the auth layer makes the login page unreachable;
//! a change that serves the API through the asset layer is a security defect.

use std::sync::Arc;

use axum::http::Method;
use axum_test::TestServer;
use rekha_api::{AppState, ServerConfig, router};
use rekha_engine::{Engine, EngineConfig};
use rekha_storage::{LocalStorage, RedbCatalog};
use tempfile::TempDir;

fn test_server(api_key: Option<&str>) -> (TempDir, TestServer) {
    let dir = TempDir::new().unwrap();
    let catalog = Arc::new(RedbCatalog::open(dir.path().join("catalog.redb")).unwrap());
    let storage = Arc::new(LocalStorage::new(dir.path().join("objects")));
    let wal_dir = dir.path().join("wal");
    std::fs::create_dir_all(&wal_dir).unwrap();
    let engine =
        Arc::new(Engine::open(catalog, storage, &wal_dir, EngineConfig::default()).unwrap());
    let state = Arc::new(AppState::new(
        engine,
        None,
        ServerConfig {
            tenant: "default_tenant".into(),
            database: "default_database".into(),
            api_key: api_key.map(str::to_owned),
            pepper: Vec::new(),
            allow_open_mode: api_key.is_none(),
        },
    ));
    (dir, TestServer::new(router(state)))
}

#[tokio::test]
async fn the_ui_loads_without_a_key_while_the_api_still_requires_one() {
    let (_dir, server) = test_server(Some("secret"));

    let ui = server.get("/ui/").await;
    assert_eq!(ui.status_code().as_u16(), 200);
    assert!(ui.text().contains("RekhaDB"));

    let api = server.get("/api/v2/collections").await;
    assert_eq!(api.status_code().as_u16(), 401);
}

#[tokio::test]
async fn the_ui_redirects_to_a_trailing_slash_so_relative_assets_resolve() {
    let (_dir, server) = test_server(None);
    let response = server.get("/ui").await;
    assert_eq!(response.status_code().as_u16(), 308);
    assert_eq!(response.header("location"), "/ui/");
}

#[tokio::test]
async fn every_embedded_asset_is_served_with_its_content_type() {
    let (_dir, server) = test_server(None);
    for (path, content_type) in [
        ("/ui/app.js", "text/javascript; charset=utf-8"),
        ("/ui/api.js", "text/javascript; charset=utf-8"),
        ("/ui/styles.css", "text/css; charset=utf-8"),
        ("/ui/favicon.svg", "image/svg+xml"),
        ("/ui/views/overview.js", "text/javascript; charset=utf-8"),
        ("/ui/views/collection.js", "text/javascript; charset=utf-8"),
    ] {
        let response = server.get(path).await;
        assert_eq!(response.status_code().as_u16(), 200, "{path}");
        assert_eq!(response.header("content-type"), content_type, "{path}");
        assert!(!response.text().is_empty(), "{path}");
    }
}

#[tokio::test]
async fn the_shell_carries_a_strict_content_security_policy() {
    let (_dir, server) = test_server(None);
    let response = server.get("/ui/").await;
    let csp = response.header("content-security-policy");
    let csp = csp.to_str().unwrap();
    assert!(csp.contains("default-src 'none'"), "{csp}");
    assert!(csp.contains("script-src 'self'"), "{csp}");
    assert!(csp.contains("connect-src 'self'"), "{csp}");
    assert!(csp.contains("frame-ancestors 'none'"), "{csp}");
    assert_eq!(response.header("x-content-type-options"), "nosniff");
    assert_eq!(response.header("referrer-policy"), "no-referrer");
    assert_eq!(response.header("x-frame-options"), "DENY");
}

#[tokio::test]
async fn unknown_and_traversing_asset_paths_never_serve_a_file() {
    let (_dir, server) = test_server(None);
    let missing = server.get("/ui/missing.js").await;
    assert_eq!(missing.status_code().as_u16(), 404);

    // The HTTP client normalizes some of these paths before the router sees
    // them, so the exact status can be the auth layer's 401. The invariant is
    // that no file outside the asset map is returned.
    for path in [
        "/ui/../Cargo.toml",
        "/ui/%2e%2e/Cargo.toml",
        "/ui/views/../../Cargo.toml",
    ] {
        let response = server.get(path).await;
        assert_ne!(response.status_code().as_u16(), 200, "{path}");
        assert!(!response.text().contains("[package]"), "{path}");
    }
}

#[tokio::test]
async fn the_ui_does_not_shadow_the_api_or_health_routes() {
    let (_dir, server) = test_server(None);
    assert_eq!(server.get("/health").await.status_code().as_u16(), 200);
    assert_eq!(server.get("/ready").await.status_code().as_u16(), 200);
    // An unknown API path is not served by the asset fallback. Depending on
    // whether the test state has authentication enabled, the auth layer answers
    // 401 before routing; either way it is not the UI shell.
    let response = server.get("/api/v2/not-a-route").await;
    assert!(matches!(response.status_code().as_u16(), 401 | 404));
    assert!(!response.text().contains("RekhaDB"));
}

#[tokio::test]
async fn head_returns_the_shell_without_a_body() {
    let (_dir, server) = test_server(None);
    let response = server.method(Method::HEAD, "/ui/").await;
    assert_eq!(response.status_code().as_u16(), 200);
    assert!(response.text().is_empty());
}
