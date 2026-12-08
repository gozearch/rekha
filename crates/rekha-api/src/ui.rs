//! Embedded operator web UI.
//!
//! The assets are compiled into the binary so a node ships one artifact and
//! needs no separate static server. They are served from `/ui/` on the public
//! listener, outside the JSON API's authentication layer: the shell contains no
//! secrets and every request it makes to `/api/v2/...` still passes through RBAC.
//!
//! Keeping the UI router out of [`public_routes`] is deliberate. The auth
//! middleware classifies paths with `route_action` and answers an unknown path
//! with `404` before the router sees it, so a UI route added inside that layer
//! would need a bypass entry in the authorization table. Merging the UI after
//! the layer keeps the public surface explicit: assets here, authenticated API
//! there.

use axum::Router;
use axum::extract::Path;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Redirect, Response};
use axum::routing::get;
use std::sync::Arc;

use crate::AppState;

const CSP: &str = "default-src 'none'; script-src 'self'; style-src 'self'; \
                   img-src 'self' data:; connect-src 'self'; font-src 'self'; \
                   base-uri 'none'; form-action 'self'; frame-ancestors 'none'; \
                   object-src 'none'";

macro_rules! asset {
    ($path:literal, $mime:literal) => {
        ($path, include_str!(concat!("../ui/", $path)), $mime)
    };
}

/// Every file the UI may serve, keyed by its path below `/ui/`.
///
/// `include_str!` makes the set explicit: a file that is not on this list does
/// not exist at runtime, and a view added without an entry fails the UI tests
/// instead of failing in a browser.
const ASSETS: &[(&str, &str, &str)] = &[
    asset!("index.html", "text/html; charset=utf-8"),
    asset!("app.js", "text/javascript; charset=utf-8"),
    asset!("api.js", "text/javascript; charset=utf-8"),
    asset!("store.js", "text/javascript; charset=utf-8"),
    asset!("router.js", "text/javascript; charset=utf-8"),
    asset!("authz.js", "text/javascript; charset=utf-8"),
    asset!("format.js", "text/javascript; charset=utf-8"),
    asset!("validate.js", "text/javascript; charset=utf-8"),
    asset!("ui.js", "text/javascript; charset=utf-8"),
    asset!("views/overview.js", "text/javascript; charset=utf-8"),
    asset!("views/cluster.js", "text/javascript; charset=utf-8"),
    asset!("views/collections.js", "text/javascript; charset=utf-8"),
    asset!("views/collection.js", "text/javascript; charset=utf-8"),
    asset!("views/diagnostics.js", "text/javascript; charset=utf-8"),
    asset!("styles.css", "text/css; charset=utf-8"),
    asset!("favicon.svg", "image/svg+xml"),
];

fn find(path: &str) -> Option<&'static (&'static str, &'static str, &'static str)> {
    ASSETS.iter().find(|(name, _, _)| *name == path)
}

fn response_for(entry: &'static (&'static str, &'static str, &'static str)) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(entry.2));
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, must-revalidate"),
    );
    headers.insert(
        HeaderName::from_static("content-security-policy"),
        HeaderValue::from_static(CSP),
    );
    headers.insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        HeaderName::from_static("referrer-policy"),
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        HeaderName::from_static("x-frame-options"),
        HeaderValue::from_static("DENY"),
    );
    headers.insert(
        HeaderName::from_static("cross-origin-opener-policy"),
        HeaderValue::from_static("same-origin"),
    );
    headers.insert(
        HeaderName::from_static("cross-origin-resource-policy"),
        HeaderValue::from_static("same-origin"),
    );
    headers.insert(
        HeaderName::from_static("permissions-policy"),
        HeaderValue::from_static("camera=(), microphone=(), geolocation=()"),
    );
    (headers, entry.1).into_response()
}

/// `/ui` without the trailing slash would resolve `./app.js` against `/`, so
/// redirect instead of serving a page whose relative assets 404.
async fn ui_root() -> Redirect {
    Redirect::permanent("/ui/")
}

async fn ui_index() -> Response {
    match find("index.html") {
        Some(entry) => response_for(entry),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn ui_asset(Path(path): Path<String>) -> Response {
    // The asset table is an exact map, but a path that reaches the handler with
    // `..` or an empty segment is refused explicitly rather than relying on the
    // lookup alone.
    if path.is_empty()
        || path
            .split('/')
            .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return StatusCode::NOT_FOUND.into_response();
    }
    match find(&path) {
        Some(entry) => response_for(entry),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

pub(crate) fn ui_router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/ui", get(ui_root))
        .route("/ui/", get(ui_index))
        .route("/ui/{*path}", get(ui_asset))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_asset_path_is_unique_and_relative() {
        let mut seen = std::collections::BTreeSet::new();
        for (path, body, mime) in ASSETS {
            assert!(seen.insert(*path), "duplicate asset path {path}");
            assert!(!path.starts_with('/'), "{path} must be relative to /ui/");
            assert!(
                !path
                    .split('/')
                    .any(|part| part.is_empty() || part == "." || part == ".."),
                "unsafe asset path {path}"
            );
            assert!(!body.is_empty(), "{path} is empty");
            assert!(mime.contains('/'), "{path} has no content type");
        }
        assert!(seen.contains("index.html"));
        assert!(seen.contains("app.js"));
        assert!(seen.contains("styles.css"));
    }

    #[test]
    fn the_shell_references_assets_that_are_served() {
        let index = find("index.html").expect("index").1;
        for referenced in ["app.js", "styles.css", "favicon.svg"] {
            assert!(
                index.contains(referenced),
                "index.html does not reference {referenced}"
            );
            assert!(
                find(referenced).is_some(),
                "{referenced} is referenced but not served"
            );
        }
    }
}
