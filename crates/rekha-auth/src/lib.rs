//! RekhaDB authentication and authorization.
//!
//! This crate is the single owner of users, API keys, roles, permissions and
//! their replication. Auth state lives in its own `auth.redb`, separate from
//! collection metadata, and every mutation is an [`AuthCommand`] applied
//! through the metadata Raft group.

#![deny(clippy::unwrap_used, clippy::expect_used)]

pub mod bootstrap;
pub mod command;
pub mod error;
pub mod model;
pub mod service;
pub mod store;

pub use command::AuthCommand;
pub use error::{AuthError, AuthResult};
pub use model::{
    AuthContext, BUILTIN_ROLES, KeyMeta, KeyStatus, Permission, ROLE_READER, ROLE_SUPERADMIN,
    ROLE_TENANT_ADMIN, ROLE_WRITER, RoleAssignment, RoleRecord, RouteAction, UserRecord,
    builtin_permissions, builtin_role_id, generate_api_key, has_permission,
    hash_api_key_with_pepper, permission_matches, route_action,
};
pub use service::{AuthService, BootstrapAdmin, IssuedKey};
pub use store::{AuthSnapshot, AuthStore, now_ms};
