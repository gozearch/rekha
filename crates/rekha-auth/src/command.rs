//! The replicated mutation type for auth state.
//!
//! Every change to users, keys, roles or permissions is one `AuthCommand`.
//! The metadata leader builds it, the Raft log orders it, and every node
//! applies it through `AuthService::apply`. Nothing writes the auth store
//! outside this path.

use serde::{Deserialize, Serialize};

use crate::model::{KeyMeta, Permission, RoleAssignment, RoleRecord, UserRecord};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthCommand {
    CreateUser {
        user: UserRecord,
    },
    /// Create a user and issue its first key in one entry.
    ///
    /// Separate from `CreateUser` + `CreateKey` because a user that exists but
    /// has no key is a window in which the client has a 200 and a credential
    /// that cannot authenticate.
    CreateUserWithKey {
        user: UserRecord,
        key: KeyMeta,
    },
    SetUserEnabled {
        user_id: String,
        enabled: bool,
    },
    DeleteUser {
        user_id: String,
    },
    CreateKey {
        user_id: String,
        key: KeyMeta,
    },
    RevokeKey {
        key_id: String,
        revoked_at_ms: u64,
    },
    DeleteKey {
        key_id: String,
    },
    /// Delete a key by its owner and hash, for callers that predate key ids.
    DeleteKeyByHash {
        user_id: String,
        key_hash: [u8; 32],
    },
    BootstrapAdmin {
        user: UserRecord,
        key: KeyMeta,
        role_id: String,
    },
    CreateRole {
        role: RoleRecord,
    },
    DeleteRole {
        role_id: String,
    },
    AddPermission {
        role_id: String,
        permission: Permission,
    },
    RemovePermission {
        role_id: String,
        permission_id: String,
    },
    AssignRole {
        assignment: RoleAssignment,
    },
    UnassignRole {
        user_id: String,
        role_id: String,
    },
    PruneExpired {
        before_ms: u64,
    },
}
