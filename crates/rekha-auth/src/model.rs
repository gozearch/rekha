//! Shared auth records and the authenticated request context.
//!
//! The records themselves are part of the workspace vocabulary and stay in
//! `rekha-core`; this module re-exports them so the auth crate is the one
//! import surface for authentication and authorization.

pub use rekha_core::auth::*;

/// The authenticated principal attached to a request.
#[derive(Debug, Clone)]
pub struct AuthContext {
    pub user_id: String,
    pub user_name: String,
    pub key_id: Option<String>,
    pub permissions: Vec<Permission>,
}
