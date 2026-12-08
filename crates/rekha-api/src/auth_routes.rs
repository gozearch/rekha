//! RBAC management API handlers.

use std::sync::Arc;

use axum::extract::{Extension, Path, State};
use axum::http::StatusCode;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};

use rekha_auth::{AuthCommand, AuthError};
use rekha_cluster::raft_types::ClusterOperation;
use rekha_core::auth::hash_api_key_with_pepper;
use rekha_core::auth::{KeyMeta, KeyStatus, Permission, RoleRecord, UserRecord, has_permission};

use crate::AppState;
use crate::middleware::AuthContext;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn auth_status(e: AuthError) -> (StatusCode, Json<serde_json::Value>) {
    let (code, msg) = match &e {
        AuthError::UserNotFound | AuthError::RoleNotFound | AuthError::KeyNotFound => {
            (StatusCode::NOT_FOUND, e.to_string())
        }
        AuthError::AlreadyExists => (StatusCode::CONFLICT, e.to_string()),
        AuthError::InvalidArgument(m) => (StatusCode::BAD_REQUEST, m.clone()),
        AuthError::UnknownKey
        | AuthError::ExpiredKey
        | AuthError::RevokedKey
        | AuthError::UserDisabled => (StatusCode::UNAUTHORIZED, e.to_string()),
        AuthError::NoUsers | AuthError::Store(_) => {
            (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
        }
    };
    (code, Json(serde_json::json!({ "error": msg })))
}

/// Apply an auth command through consensus when this node has a log, and
/// directly otherwise. Single-node deployments still have a metadata group, so
/// the first branch is the normal one.
async fn commit_auth(
    state: &AppState,
    command: AuthCommand,
) -> Result<(), (StatusCode, Json<serde_json::Value>)> {
    if let Some(ref raft) = state.raft {
        raft.client_write(ClusterOperation::Auth(command))
            .await
            .map(|_| ())
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": e.to_string() })),
                )
            })
    } else {
        state.auth.apply(&command).map_err(auth_status)
    }
}

fn require(auth: &AuthContext, action: &str) -> Result<(), (StatusCode, Json<serde_json::Value>)> {
    if has_permission(&auth.permissions, action, None, None) {
        Ok(())
    } else {
        Err((
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "error": format!("missing permission {action}") })),
        ))
    }
}

fn not_found(what: &str) -> (StatusCode, Json<serde_json::Value>) {
    (
        StatusCode::NOT_FOUND,
        Json(serde_json::json!({ "error": format!("{what} not found") })),
    )
}

fn conflict(message: impl Into<String>) -> (StatusCode, Json<serde_json::Value>) {
    (
        StatusCode::CONFLICT,
        Json(serde_json::json!({ "error": message.into() })),
    )
}

/// Reject a request that could never commit successfully, before proposing it.
async fn ensure_user_exists(
    state: &AppState,
    user_id: &str,
) -> Result<(), (StatusCode, Json<serde_json::Value>)> {
    // A read on a follower can lag the entry that created the user. Retry
    // briefly before turning a committed create into a 404.
    for _ in 0..20 {
        if state.auth.get_user(user_id).map_err(auth_status)?.is_some() {
            return Ok(());
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    Err(not_found("user"))
}

async fn ensure_role_exists(
    state: &AppState,
    role_id: &str,
) -> Result<RoleRecord, (StatusCode, Json<serde_json::Value>)> {
    for _ in 0..20 {
        if let Some(role) = state.auth.get_role(role_id).map_err(auth_status)? {
            return Ok(role);
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    Err(not_found("role"))
}

// ---------------------------------------------------------------------------
// Request / response DTOs
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
pub struct CreateUserRequest {
    pub name: String,
}

#[derive(Serialize)]
pub struct CreateUserResponse {
    pub id: String,
    pub name: String,
    pub api_key: String,
}

#[derive(Serialize)]
pub struct UserResponse {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    pub created_at_ms: u64,
}

impl From<UserRecord> for UserResponse {
    fn from(u: UserRecord) -> Self {
        Self {
            id: u.id,
            name: u.name,
            enabled: u.enabled,
            created_at_ms: u.created_at_ms,
        }
    }
}

#[derive(Deserialize)]
pub struct CreateKeyRequest {
    pub name: String,
    /// Absolute expiry in milliseconds since the Unix epoch. Omitted means the
    /// key does not expire.
    #[serde(default)]
    pub expires_at_ms: Option<u64>,
}

#[derive(Serialize)]
pub struct CreateKeyResponse {
    pub key_id: String,
    pub api_key: String,
    pub key_hash_hex: String,
    pub expires_at_ms: Option<u64>,
}

#[derive(Serialize)]
pub struct KeyResponse {
    pub id: String,
    pub name: String,
    pub key_hash_hex: String,
    pub created_at_ms: u64,
    pub expires_at_ms: Option<u64>,
    pub revoked_at_ms: Option<u64>,
    pub status: &'static str,
}

impl KeyResponse {
    fn from_meta(meta: KeyMeta) -> Self {
        let status = match meta.status(rekha_auth::now_ms()) {
            KeyStatus::Active => "active",
            KeyStatus::Expired => "expired",
            KeyStatus::Revoked => "revoked",
        };
        let key_hash_hex = meta
            .key_hash
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        Self {
            id: meta.id,
            name: meta.name,
            key_hash_hex,
            created_at_ms: meta.created_at_ms,
            expires_at_ms: meta.expires_at_ms,
            revoked_at_ms: meta.revoked_at_ms,
            status,
        }
    }
}

#[derive(Deserialize)]
pub struct CreateRoleRequest {
    pub name: String,
    pub description: Option<String>,
}

#[derive(Serialize)]
pub struct RoleResponse {
    pub id: String,
    pub name: String,
    pub description: String,
    pub built_in: bool,
}

impl From<RoleRecord> for RoleResponse {
    fn from(r: RoleRecord) -> Self {
        Self {
            id: r.id,
            name: r.name,
            description: r.description,
            built_in: r.built_in,
        }
    }
}

#[derive(Deserialize)]
pub struct AddPermissionRequest {
    pub action: String,
    pub tenant: Option<String>,
    pub database: Option<String>,
}

#[derive(Deserialize)]
pub struct AssignRoleRequest {
    pub role_id: String,
}

// ---------------------------------------------------------------------------
// Handlers — Users
// ---------------------------------------------------------------------------

async fn create_user(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Json(req): Json<CreateUserRequest>,
) -> Result<Json<CreateUserResponse>, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "user.create")?;
    if req.name.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "name must not be empty" })),
        ));
    }
    if state
        .auth
        .get_user_by_name(&req.name)
        .map_err(auth_status)?
        .is_some()
    {
        return Err(conflict(format!("user `{}` already exists", req.name)));
    }
    let (command, issued) = state
        .auth
        .prepare_user_with_key(&req.name, "default", None)
        .map_err(auth_status)?;
    let id = issued.user_id.clone();
    let api_key = issued.plaintext.clone();
    commit_auth(&state, command).await?;
    Ok(Json(CreateUserResponse {
        id,
        name: req.name,
        api_key,
    }))
}

async fn list_users(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
) -> Result<Json<Vec<UserResponse>>, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "user.list")?;
    let users = state.auth.list_users().map_err(auth_status)?;
    Ok(Json(users.into_iter().map(UserResponse::from).collect()))
}

async fn get_user(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path(id): Path<String>,
) -> Result<Json<UserResponse>, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "user.list")?;
    let user = state
        .auth
        .get_user(&id)
        .map_err(auth_status)?
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({ "error": "user not found" })),
            )
        })?;
    Ok(Json(UserResponse::from(user)))
}

async fn delete_user(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path(id): Path<String>,
) -> Result<StatusCode, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "user.delete")?;
    commit_auth(&state, AuthCommand::DeleteUser { user_id: id }).await?;
    Ok(StatusCode::OK)
}

async fn create_api_key(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path(user_id): Path<String>,
    Json(req): Json<CreateKeyRequest>,
) -> Result<Json<CreateKeyResponse>, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "user.manage_keys")?;
    if req.name.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "key name must not be empty" })),
        ));
    }
    // A key for a user that does not exist can never apply. Check before
    // proposing, so the answer is a 404 rather than a committed no-op.
    ensure_user_exists(&state, &user_id).await?;
    let (command, issued) = state
        .auth
        .prepare_key(&user_id, &req.name, req.expires_at_ms)
        .map_err(auth_status)?;
    commit_auth(&state, command).await?;
    let hash = hash_api_key_with_pepper(&issued.plaintext, &state.pepper);
    let hex = hash.iter().map(|b| format!("{b:02x}")).collect::<String>();
    Ok(Json(CreateKeyResponse {
        key_id: issued.key_id,
        api_key: issued.plaintext,
        key_hash_hex: hex,
        expires_at_ms: issued.expires_at_ms,
    }))
}

async fn delete_api_key(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path((user_id, hash_hex)): Path<(String, String)>,
) -> Result<StatusCode, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "user.manage_keys")?;
    let hash = hex_to_hash(&hash_hex)?;
    commit_auth(
        &state,
        AuthCommand::DeleteKeyByHash {
            user_id,
            key_hash: hash,
        },
    )
    .await?;
    Ok(StatusCode::OK)
}

fn hex_to_hash(s: &str) -> Result<[u8; 32], (StatusCode, Json<serde_json::Value>)> {
    if s.len() != 64 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "key hash must be 64 hex chars" })),
        ));
    }
    let mut out = [0u8; 32];
    for (i, chunk) in s.as_bytes().chunks(2).enumerate() {
        let hex = std::str::from_utf8(chunk).map_err(|_| {
            (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": "invalid hex" })),
            )
        })?;
        out[i] = u8::from_str_radix(hex, 16).map_err(|_| {
            (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": "invalid hex" })),
            )
        })?;
    }
    Ok(out)
}

async fn list_user_keys(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path(user_id): Path<String>,
) -> Result<Json<Vec<KeyResponse>>, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "user.manage_keys")?;
    let keys = state.auth.list_keys(&user_id).map_err(auth_status)?;
    Ok(Json(keys.into_iter().map(KeyResponse::from_meta).collect()))
}

// ---------------------------------------------------------------------------
// Handlers — Roles
// ---------------------------------------------------------------------------

async fn create_role(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Json(req): Json<CreateRoleRequest>,
) -> Result<Json<RoleResponse>, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "role.create")?;
    if req.name.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "role name must not be empty" })),
        ));
    }
    // Same reasoning as `create_user`: a duplicate name only fails at apply
    // time in a cluster, so check it here.
    if state
        .auth
        .list_roles()
        .map_err(auth_status)?
        .iter()
        .any(|r| r.name == req.name)
    {
        return Err(conflict(format!("role `{}` already exists", req.name)));
    }
    let command = state
        .auth
        .prepare_role(&req.name, req.description.as_deref().unwrap_or_default())
        .map_err(auth_status)?;
    let role = match &command {
        AuthCommand::CreateRole { role } => role.clone(),
        _ => unreachable!("prepare_role returns CreateRole"),
    };
    commit_auth(&state, command).await?;
    Ok(Json(RoleResponse::from(role)))
}

async fn list_roles(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
) -> Result<Json<Vec<RoleResponse>>, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "role.assign")?;
    let roles = state.auth.list_roles().map_err(auth_status)?;
    Ok(Json(roles.into_iter().map(RoleResponse::from).collect()))
}

async fn delete_role(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path(id): Path<String>,
) -> Result<StatusCode, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "role.delete")?;
    // Built-in roles are the ones the permission model is defined against;
    // removing one would leave every assignment to it dangling. The catalog
    // refuses it, but only at apply time in a cluster, which would commit a
    // no-op. Refuse it here where the client can see it.
    let role = ensure_role_exists(&state, &id).await?;
    if role.built_in {
        return Err(conflict(format!(
            "role `{}` is built in and cannot be deleted",
            role.name
        )));
    }
    commit_auth(&state, AuthCommand::DeleteRole { role_id: id }).await?;
    Ok(StatusCode::OK)
}

async fn add_permission(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path(role_id): Path<String>,
    Json(req): Json<AddPermissionRequest>,
) -> Result<Json<Permission>, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "role.manage_permissions")?;
    if req.action.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "action must not be empty" })),
        ));
    }
    ensure_role_exists(&state, &role_id).await?;
    let perm = Permission {
        id: uuid::Uuid::new_v4().to_string(),
        action: req.action,
        tenant: req.tenant,
        database: req.database,
    };
    commit_auth(
        &state,
        AuthCommand::AddPermission {
            role_id: role_id.clone(),
            permission: perm.clone(),
        },
    )
    .await?;
    Ok(Json(perm))
}

async fn remove_permission(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path((role_id, perm_id)): Path<(String, String)>,
) -> Result<StatusCode, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "role.manage_permissions")?;
    commit_auth(
        &state,
        AuthCommand::RemovePermission {
            role_id,
            permission_id: perm_id,
        },
    )
    .await?;
    Ok(StatusCode::OK)
}

async fn get_role_permissions(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path(role_id): Path<String>,
) -> Result<Json<Vec<Permission>>, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "role.assign")?;
    let perms = state
        .auth
        .get_role_permissions(&role_id)
        .map_err(auth_status)?;
    Ok(Json(perms))
}

// ---------------------------------------------------------------------------
// Handlers — Assignments
// ---------------------------------------------------------------------------

async fn assign_role(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path(user_id): Path<String>,
    Json(req): Json<AssignRoleRequest>,
) -> Result<StatusCode, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "role.assign")?;
    ensure_user_exists(&state, &user_id).await?;
    ensure_role_exists(&state, &req.role_id).await?;
    let assignment = rekha_core::auth::RoleAssignment {
        user_id: user_id.clone(),
        role_id: req.role_id.clone(),
        assigned_at_ms: rekha_auth::now_ms(),
        assigned_by: auth.user_id.clone(),
    };
    commit_auth(&state, AuthCommand::AssignRole { assignment }).await?;
    Ok(StatusCode::OK)
}

async fn unassign_role(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path((user_id, role_id)): Path<(String, String)>,
) -> Result<StatusCode, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "role.assign")?;
    commit_auth(&state, AuthCommand::UnassignRole { user_id, role_id }).await?;
    Ok(StatusCode::OK)
}

async fn get_user_roles(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
    Path(user_id): Path<String>,
) -> Result<Json<Vec<RoleRecord>>, (StatusCode, Json<serde_json::Value>)> {
    require(&auth, "user.list")?;
    let roles = state.auth.get_user_roles(&user_id).map_err(auth_status)?;
    Ok(Json(roles.into_iter().map(|(r, _)| r).collect()))
}

// ---------------------------------------------------------------------------
// Whoami
// ---------------------------------------------------------------------------

async fn whoami(
    State(state): State<Arc<AppState>>,
    Extension(auth): Extension<AuthContext>,
) -> Json<serde_json::Value> {
    // Return current user + permissions
    let user = state.auth.get_user(&auth.user_id).ok().flatten();
    Json(serde_json::json!({
        "user_id": auth.user_id,
        "user_name": auth.user_name,
        "key_id": auth.key_id,
        "enabled": user.map(|u| u.enabled).unwrap_or(true),
        "permissions": auth.permissions,
    }))
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

pub fn auth_router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/v2/auth/users", post(create_user).get(list_users))
        .route("/api/v2/auth/users/{id}", get(get_user).delete(delete_user))
        .route(
            "/api/v2/auth/users/{id}/keys",
            post(create_api_key).get(list_user_keys),
        )
        .route(
            "/api/v2/auth/users/{id}/keys/{hash}",
            delete(delete_api_key),
        )
        .route(
            "/api/v2/auth/users/{id}/roles",
            get(get_user_roles).post(assign_role),
        )
        .route(
            "/api/v2/auth/users/{id}/roles/{role_id}",
            delete(unassign_role),
        )
        .route("/api/v2/auth/roles", post(create_role).get(list_roles))
        .route("/api/v2/auth/roles/{id}", delete(delete_role))
        .route(
            "/api/v2/auth/roles/{id}/permissions",
            post(add_permission).get(get_role_permissions),
        )
        .route(
            "/api/v2/auth/roles/{id}/permissions/{perm_id}",
            delete(remove_permission),
        )
        .route("/api/v2/auth/whoami", get(whoami))
}
