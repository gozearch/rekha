//! Request authentication middleware.

use axum::http::{HeaderMap, Request, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use subtle::ConstantTimeEq;

use rekha_core::auth::{RouteAction, has_permission, route_action};

/// Authenticated request context attached to request extensions after successful auth.
pub use rekha_auth::AuthContext;

/// The identity the configured shared key authenticates as.
///
/// Kept during the migration for tests and legacy deployments. Production
/// authentication uses [`rekha_auth::AuthService`].
pub(crate) fn shared_key_context() -> AuthContext {
    AuthContext {
        user_id: "legacy".into(),
        user_name: "legacy".into(),
        key_id: None,
        permissions: vec![rekha_core::auth::Permission {
            id: "legacy-wide".into(),
            action: "*".into(),
            tenant: None,
            database: None,
        }],
    }
}

/// Import RBAC rows that predate `rekha-auth` into its store.
///
/// A data directory created before the split keeps users, keys, roles and
/// permissions in `catalog.redb`. The first authenticated request performs this
/// one-time copy, so existing deployments — and tests that populate the catalog
/// directly — keep working. Once the auth store has any user, this is a no-op.
fn import_legacy_auth(state: &super::AppState) {
    if state.auth.has_users().unwrap_or(true) {
        return;
    }
    let catalog = state.engine.catalog();
    let Ok(users) = catalog.list_users() else {
        return;
    };
    if users.is_empty() {
        return;
    }
    use rekha_auth::AuthCommand;
    for role in catalog.list_roles().unwrap_or_default() {
        let _ = state
            .auth
            .apply(&AuthCommand::CreateRole { role: role.clone() });
        if let Ok(perms) = catalog.get_role_permissions(&role.id) {
            for permission in perms {
                let _ = state.auth.apply(&AuthCommand::AddPermission {
                    role_id: role.id.clone(),
                    permission,
                });
            }
        }
    }
    for user in users {
        let _ = state
            .auth
            .apply(&AuthCommand::CreateUser { user: user.clone() });
        if let Ok(keys) = catalog.list_user_keys(&user.id) {
            for key in keys {
                let _ = state.auth.apply(&AuthCommand::CreateKey {
                    user_id: user.id.clone(),
                    key,
                });
            }
        }
    }
    for assignment in catalog.list_assignments().unwrap_or_default() {
        let _ = state.auth.apply(&AuthCommand::AssignRole { assignment });
    }
}

/// Authenticate a key that only exists in the pre-`rekha-auth` catalog.
///
/// This is the migration path for a request that arrives before the startup
/// import has copied every row — for example a node that received a replicated
/// user before it saw the catalog's existing admin. It reads, it does not
/// write; the startup import is what makes the row durable in `auth.redb`.
fn legacy_authenticate(state: &super::AppState, token: &str) -> Option<AuthContext> {
    use rekha_core::auth::hash_api_key_with_pepper;
    let catalog = state.engine.catalog();
    let hash = hash_api_key_with_pepper(token, &state.pepper);
    let (user_id, meta) = catalog.lookup_api_key(&hash).ok()??;
    let user = catalog.get_user(&user_id).ok()??;
    if !user.enabled {
        return None;
    }
    let permissions = catalog.get_user_permissions(&user_id).ok()?;
    Some(AuthContext {
        user_id: user.id,
        user_name: user.name,
        key_id: (!meta.id.is_empty()).then_some(meta.id),
        permissions,
    })
}

/// Public RBAC auth middleware.
///
/// 1. Extract API key from `x-chroma-token` / `x-api-key` / `Authorization: Bearer`.
/// 2. If RBAC users exist, require a valid RBAC key (lookup via catalog).
/// 3. Else if legacy `api_key` is set, check via constant-time compare and treat as superadmin.
/// 4. Else (no RBAC, no legacy key) allow through (bootstrap / open mode).
/// 5. For matched routes, check `route_action` against the caller's permissions.
pub async fn auth(
    mut request: Request<axum::body::Body>,
    next: Next,
) -> Result<Response, StatusCode> {
    let state = request
        .extensions()
        .get::<std::sync::Arc<super::AppState>>()
        .cloned()
        .ok_or(StatusCode::INTERNAL_SERVER_ERROR)?;

    let path = request.uri().path().to_owned();
    let method = request.method().to_string();
    let is_public = matches!(
        path.as_str(),
        "/health"
            | "/ready"
            | "/api/v2/heartbeat"
            | "/api/v2/version"
            | "/api/v2/pre-flight-checks"
    );
    if is_public {
        return Ok(next.run(request).await);
    }

    let headers: HeaderMap = request.headers().clone();
    let provided = headers
        .get("x-chroma-token")
        .or_else(|| headers.get("x-api-key"))
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .or_else(|| {
            headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| {
                    if s.to_ascii_lowercase().starts_with("bearer ") {
                        Some(s[7..].trim().to_string())
                    } else {
                        None
                    }
                })
        });

    // A failed read is not "there are no users": that would fall through to
    // the legacy shared-key path, so a storage error would be a fail-open.
    import_legacy_auth(&state);
    let users_exist = state
        .auth
        .has_users()
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let auth_ctx = if users_exist {
        let token = provided.ok_or(StatusCode::UNAUTHORIZED)?;
        match state.auth.authenticate(&token) {
            Ok(ctx) => ctx,
            Err(rekha_auth::AuthError::UnknownKey) => {
                // A node can observe a replicated user before its own legacy
                // catalog rows have been imported, or the bootstrap user before
                // its key row is applied. Try the catalog, then the configured
                // legacy key, before answering 401.
                if let Some(ctx) = legacy_authenticate(&state, &token) {
                    ctx
                } else if state.api_key.as_deref().is_some_and(|expected| {
                    token.as_bytes().ct_eq(expected.as_bytes()).unwrap_u8() == 1
                }) {
                    shared_key_context()
                } else {
                    return Err(StatusCode::UNAUTHORIZED);
                }
            }
            Err(_) => return Err(StatusCode::UNAUTHORIZED),
        }
    } else if let Some(ref expected) = state.api_key {
        let token = provided.ok_or(StatusCode::UNAUTHORIZED)?;
        let authorized = token.as_bytes().ct_eq(expected.as_bytes()).unwrap_u8() == 1;
        if !authorized {
            return Err(StatusCode::UNAUTHORIZED);
        }
        shared_key_context()
    } else {
        if !state.allow_open_mode {
            return Err(StatusCode::UNAUTHORIZED);
        }
        AuthContext {
            user_id: "anonymous".into(),
            user_name: "anonymous".into(),
            key_id: None,
            permissions: vec![rekha_core::auth::Permission {
                id: "open".into(),
                action: "*".into(),
                tenant: None,
                database: None,
            }],
        }
    };

    // Authorization fails closed. The previous form checked permissions
    // `if let Some(..)` and skipped everything else, so a route the mapping
    // did not recognise was allowed for any authenticated caller — which is
    // how `/optimize` was unprotected until it was patched by hand.
    match route_action(method.as_str(), &path) {
        RouteAction::Public | RouteAction::AuthenticatedOnly => {}
        RouteAction::Permission {
            action,
            tenant,
            database,
        } => {
            // Native v2 collection routes carry no tenant in the path; the
            // handler resolves the collection's tenant and re-checks with
            // `check_collection_access`. Here the gate is coarse on purpose,
            // so a tenant-scoped operator is not denied before that check.
            let is_native = tenant.is_none()
                && database.is_none()
                && (action.starts_with("collection.") || action.starts_with("record."))
                && !path.starts_with("/api/v2/auth/");
            let allowed = if is_native {
                auth_ctx
                    .permissions
                    .iter()
                    .any(|p| p.action == "*" || p.action == action)
            } else {
                has_permission(
                    &auth_ctx.permissions,
                    &action,
                    tenant.as_deref(),
                    database.as_deref(),
                )
            };
            if !allowed {
                return Err(StatusCode::FORBIDDEN);
            }
        }
        RouteAction::Unmatched => {
            // Not a route this build knows. Deny rather than skip, and do it
            // before the router so an unlisted path cannot reach a handler
            // that forgot to authorise itself.
            return Err(StatusCode::NOT_FOUND);
        }
    }

    request.extensions_mut().insert(auth_ctx);
    Ok(next.run(request).await)
}

pub async fn internal_auth(
    request: Request<axum::body::Body>,
    next: Next,
) -> Result<Response, StatusCode> {
    let state = request
        .extensions()
        .get::<std::sync::Arc<super::AppState>>()
        .cloned()
        .ok_or(StatusCode::INTERNAL_SERVER_ERROR)?;

    // The internal listener is wrapped in a rustls server config that requires
    // a client certificate signed by the cluster CA. A request that reached
    // this middleware therefore already authenticated at the transport layer.
    // A loopback internal listener is the local-only equivalent: only this
    // machine can reach it.
    if state.internal_tls || state.internal_loopback {
        return Ok(next.run(request).await);
    }

    // Fail closed. Startup refuses a non-loopback plaintext internal listener,
    // so this is a defence-in-depth path rather than a reachable mode.
    Err(StatusCode::UNAUTHORIZED)
}
