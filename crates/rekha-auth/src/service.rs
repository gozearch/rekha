//! Authentication and authorization operations over the auth store.
//!
//! Mutations are prepared here (ids, hashes and timestamps are generated on
//! the leader) and returned as [`AuthCommand`]s. The caller proposes the
//! command through the metadata log; every node applies it with [`AuthService::apply`].

use std::sync::Arc;

use crate::command::AuthCommand;
use crate::error::{AuthError, AuthResult};
use crate::model::{
    self, AuthContext, KeyMeta, KeyStatus, Permission, ROLE_SUPERADMIN, RoleAssignment, RoleRecord,
    UserRecord, builtin_permissions, builtin_role_id, generate_api_key, hash_api_key_with_pepper,
};
use crate::store::{AuthSnapshot, AuthStore, now_ms};

/// A key returned to the caller exactly once, in plaintext.
#[derive(Debug, Clone)]
pub struct IssuedKey {
    pub key_id: String,
    pub user_id: String,
    pub plaintext: String,
    pub label: String,
    pub expires_at_ms: Option<u64>,
}

/// The records needed to create the first admin, before they are committed.
#[derive(Debug, Clone)]
pub struct BootstrapAdmin {
    pub command: AuthCommand,
    pub issued: IssuedKey,
}

/// Auth operations shared by the API, the cluster state machine and the CLI.
#[derive(Clone)]
pub struct AuthService {
    store: Arc<AuthStore>,
    pepper: Vec<u8>,
}

impl AuthService {
    pub fn new(store: Arc<AuthStore>, pepper: Vec<u8>) -> Self {
        Self { store, pepper }
    }

    /// An in-memory service, for tests that do not need durable auth state.
    pub fn in_memory(pepper: Vec<u8>) -> Self {
        Self {
            store: Arc::new(AuthStore::in_memory()),
            pepper,
        }
    }

    pub fn store(&self) -> &Arc<AuthStore> {
        &self.store
    }

    /// Verify a bearer token and resolve the caller.
    pub fn authenticate(&self, token: &str) -> AuthResult<AuthContext> {
        let hash = hash_api_key_with_pepper(token, &self.pepper);
        let Some((user_id, meta)) = self.store.lookup_api_key(&hash)? else {
            return Err(AuthError::UnknownKey);
        };
        match meta.status(now_ms()) {
            KeyStatus::Revoked => return Err(AuthError::RevokedKey),
            KeyStatus::Expired => return Err(AuthError::ExpiredKey),
            KeyStatus::Active => {}
        }
        let user = self
            .store
            .get_user(&user_id)?
            .ok_or(AuthError::UserNotFound)?;
        if !user.enabled {
            return Err(AuthError::UserDisabled);
        }
        let permissions = self.store.get_user_permissions(&user_id)?;
        let key_id = (!meta.id.is_empty()).then_some(meta.id);
        Ok(AuthContext {
            user_id: user.id.clone(),
            user_name: user.name,
            key_id,
            permissions,
        })
    }

    pub fn has_users(&self) -> AuthResult<bool> {
        self.store.has_users()
    }

    pub fn list_users(&self) -> AuthResult<Vec<UserRecord>> {
        self.store.list_users()
    }

    pub fn get_user(&self, id: &str) -> AuthResult<Option<UserRecord>> {
        self.store.get_user(id)
    }

    pub fn get_user_by_name(&self, name: &str) -> AuthResult<Option<UserRecord>> {
        self.store.get_user_by_name(name)
    }

    pub fn list_roles(&self) -> AuthResult<Vec<RoleRecord>> {
        self.store.list_roles()
    }

    pub fn get_role(&self, id: &str) -> AuthResult<Option<RoleRecord>> {
        self.store.get_role(id)
    }

    pub fn get_role_by_name(&self, name: &str) -> AuthResult<Option<RoleRecord>> {
        self.store.get_role_by_name(name)
    }

    pub fn get_role_permissions(&self, role_id: &str) -> AuthResult<Vec<Permission>> {
        self.store.get_role_permissions(role_id)
    }

    pub fn get_user_roles(&self, user_id: &str) -> AuthResult<Vec<(RoleRecord, Vec<Permission>)>> {
        self.store.get_user_roles(user_id)
    }

    pub fn list_assignments(&self) -> AuthResult<Vec<RoleAssignment>> {
        self.store.list_assignments()
    }

    pub fn list_keys(&self, user_id: &str) -> AuthResult<Vec<KeyMeta>> {
        self.store.list_user_keys(user_id)
    }

    /// Create every built-in role and its default permissions.
    ///
    /// Deterministic ids mean this is safe to run on every node without a log
    /// entry: the same role is the same row everywhere.
    pub fn ensure_builtin_roles(&self) -> AuthResult<()> {
        for name in model::BUILTIN_ROLES {
            let role = RoleRecord {
                id: builtin_role_id(name),
                name: (*name).to_string(),
                description: format!("Built-in {name} role"),
                built_in: true,
            };
            match self.store.create_role(&role) {
                Ok(()) | Err(AuthError::AlreadyExists) => {}
                Err(e) => return Err(e),
            }
            for perm in builtin_permissions(name, None, None) {
                match self.store.add_permission(&role.id, &perm) {
                    Ok(()) | Err(AuthError::AlreadyExists) => {}
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(())
    }

    /// Prepare a new key for `user_id`. The caller proposes the command.
    pub fn prepare_key(
        &self,
        user_id: &str,
        label: &str,
        expires_at_ms: Option<u64>,
    ) -> AuthResult<(AuthCommand, IssuedKey)> {
        if label.trim().is_empty() {
            return Err(AuthError::InvalidArgument("key label is empty".into()));
        }
        if self.store.get_user(user_id)?.is_none() {
            return Err(AuthError::UserNotFound);
        }
        let plaintext = generate_api_key();
        let hash = hash_api_key_with_pepper(&plaintext, &self.pepper);
        let meta = KeyMeta {
            id: uuid::Uuid::new_v4().to_string(),
            name: label.trim().to_string(),
            key_hash: hash,
            created_at_ms: now_ms(),
            expires_at_ms,
            revoked_at_ms: None,
            last_used_ms: None,
        };
        let issued = IssuedKey {
            key_id: meta.id.clone(),
            user_id: user_id.to_string(),
            plaintext,
            label: meta.name.clone(),
            expires_at_ms,
        };
        Ok((
            AuthCommand::CreateKey {
                user_id: user_id.to_string(),
                key: meta,
            },
            issued,
        ))
    }

    pub fn revoke_key(&self, key_id: &str) -> AuthCommand {
        AuthCommand::RevokeKey {
            key_id: key_id.to_string(),
            revoked_at_ms: now_ms(),
        }
    }

    pub fn delete_key(&self, key_id: &str) -> AuthCommand {
        AuthCommand::DeleteKey {
            key_id: key_id.to_string(),
        }
    }

    pub fn prune_expired(&self, before_ms: u64) -> AuthCommand {
        AuthCommand::PruneExpired { before_ms }
    }

    /// Prepare a user and its first key in one command.
    pub fn prepare_user_with_key(
        &self,
        name: &str,
        label: &str,
        expires_at_ms: Option<u64>,
    ) -> AuthResult<(AuthCommand, IssuedKey)> {
        if name.trim().is_empty() {
            return Err(AuthError::InvalidArgument("user name is empty".into()));
        }
        let now = now_ms();
        let user = UserRecord {
            id: uuid::Uuid::new_v4().to_string(),
            name: name.trim().to_string(),
            enabled: true,
            created_at_ms: now,
        };
        let plaintext = generate_api_key();
        let hash = hash_api_key_with_pepper(&plaintext, &self.pepper);
        let key = KeyMeta {
            id: uuid::Uuid::new_v4().to_string(),
            name: label.to_string(),
            key_hash: hash,
            created_at_ms: now,
            expires_at_ms,
            revoked_at_ms: None,
            last_used_ms: None,
        };
        let issued = IssuedKey {
            key_id: key.id.clone(),
            user_id: user.id.clone(),
            plaintext,
            label: label.to_string(),
            expires_at_ms,
        };
        Ok((AuthCommand::CreateUserWithKey { user, key }, issued))
    }

    pub fn prepare_role(&self, name: &str, description: &str) -> AuthResult<AuthCommand> {
        if name.trim().is_empty() {
            return Err(AuthError::InvalidArgument("role name is empty".into()));
        }
        Ok(AuthCommand::CreateRole {
            role: RoleRecord {
                id: uuid::Uuid::new_v4().to_string(),
                name: name.trim().to_string(),
                description: description.to_string(),
                built_in: false,
            },
        })
    }

    /// Prepare the first admin, if the cluster has no users yet.
    ///
    /// The returned command must be committed through the log; the plaintext
    /// key is returned exactly once and should be written to a `0600` file by
    /// the caller.
    pub fn prepare_bootstrap_admin(
        &self,
        supplied_key: Option<String>,
        ttl_ms: Option<u64>,
    ) -> AuthResult<Option<BootstrapAdmin>> {
        if self.store.has_users()? {
            return Ok(None);
        }
        self.ensure_builtin_roles()?;
        let plaintext = supplied_key.unwrap_or_else(generate_api_key);
        let hash = hash_api_key_with_pepper(&plaintext, &self.pepper);
        let now = now_ms();
        let expires_at_ms = ttl_ms.map(|ttl| now.saturating_add(ttl));
        let user = UserRecord {
            id: uuid::Uuid::new_v4().to_string(),
            name: "admin".to_string(),
            enabled: true,
            created_at_ms: now,
        };
        let meta = KeyMeta {
            id: uuid::Uuid::new_v4().to_string(),
            name: "bootstrap".to_string(),
            key_hash: hash,
            created_at_ms: now,
            expires_at_ms,
            revoked_at_ms: None,
            last_used_ms: None,
        };
        let role_id = builtin_role_id(ROLE_SUPERADMIN);
        let issued = IssuedKey {
            key_id: meta.id.clone(),
            user_id: user.id.clone(),
            plaintext,
            label: meta.name.clone(),
            expires_at_ms,
        };
        Ok(Some(BootstrapAdmin {
            command: AuthCommand::BootstrapAdmin {
                user,
                key: meta,
                role_id,
            },
            issued,
        }))
    }

    pub fn snapshot(&self) -> AuthResult<AuthSnapshot> {
        self.store.snapshot()
    }

    pub fn restore(&self, snapshot: &AuthSnapshot) -> AuthResult<()> {
        self.store.restore(snapshot)
    }

    /// Apply one committed command. Called by the cluster state machine and by
    /// single-node tests.
    pub fn apply(&self, command: &AuthCommand) -> AuthResult<()> {
        match command {
            AuthCommand::CreateUser { user } => self.store.create_user(user),
            AuthCommand::CreateUserWithKey { user, key } => {
                self.store.create_user(user)?;
                self.store.insert_key(&user.id, key).map(|_| ())
            }
            AuthCommand::SetUserEnabled { user_id, enabled } => {
                self.store.set_user_enabled(user_id, *enabled)
            }
            AuthCommand::DeleteUser { user_id } => self.store.delete_user(user_id),
            AuthCommand::CreateKey { user_id, key } => {
                self.store.insert_key(user_id, key).map(|_| ())
            }
            AuthCommand::RevokeKey {
                key_id,
                revoked_at_ms,
            } => self.store.revoke_key(key_id, *revoked_at_ms),
            AuthCommand::DeleteKey { key_id } => self.store.delete_key_by_id(key_id),
            AuthCommand::DeleteKeyByHash { user_id, key_hash } => {
                self.store.delete_api_key(user_id, key_hash)
            }
            AuthCommand::BootstrapAdmin { user, key, role_id } => {
                self.store.create_user(user)?;
                self.store.insert_key(&user.id, key)?;
                self.store
                    .assign_role(&user.id, role_id, &user.id, now_ms())
            }
            AuthCommand::CreateRole { role } => self.store.create_role(role),
            AuthCommand::DeleteRole { role_id } => self.store.delete_role(role_id),
            AuthCommand::AddPermission {
                role_id,
                permission,
            } => self.store.add_permission(role_id, permission),
            AuthCommand::RemovePermission {
                role_id,
                permission_id,
            } => self.store.remove_permission(role_id, permission_id),
            AuthCommand::AssignRole { assignment } => self.store.assign_role(
                &assignment.user_id,
                &assignment.role_id,
                &assignment.assigned_by,
                assignment.assigned_at_ms,
            ),
            AuthCommand::UnassignRole { user_id, role_id } => {
                self.store.unassign_role(user_id, role_id)
            }
            AuthCommand::PruneExpired { before_ms } => {
                self.store.prune_expired(*before_ms).map(|_| ())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn service_with_admin() -> (AuthService, String) {
        let service = AuthService::in_memory(Vec::new());
        let bootstrap = service
            .prepare_bootstrap_admin(Some("admin-key-0123456789abcdef0123456789".into()), None)
            .expect("prepare")
            .expect("fresh store");
        service.apply(&bootstrap.command).expect("apply");
        (service, bootstrap.issued.plaintext)
    }

    #[test]
    fn the_bootstrap_admin_authenticates_and_owns_the_superadmin_role() {
        let (service, key) = service_with_admin();
        let ctx = service.authenticate(&key).expect("authenticate");
        assert_eq!(ctx.user_name, "admin");
        assert!(
            ctx.permissions.iter().any(|p| p.action == "*"),
            "the bootstrap admin must hold the superadmin permission"
        );
    }

    #[test]
    fn an_expired_key_is_rejected_and_shows_as_expired() {
        let (service, admin) = service_with_admin();
        let user = service.authenticate(&admin).unwrap().user_id;
        let (command, issued) = service
            .prepare_key(&user, "short", Some(1))
            .expect("prepare");
        service.apply(&command).expect("apply");

        assert!(matches!(
            service.authenticate(&issued.plaintext),
            Err(AuthError::ExpiredKey)
        ));
        let listed = service.list_keys(&user).expect("list");
        let key = listed.iter().find(|k| k.id == issued.key_id).unwrap();
        assert_eq!(key.status(now_ms()), KeyStatus::Expired);
    }

    #[test]
    fn a_revoked_key_is_rejected_immediately() {
        let (service, admin) = service_with_admin();
        let user = service.authenticate(&admin).unwrap().user_id;
        let (command, issued) = service.prepare_key(&user, "ci", None).expect("prepare");
        service.apply(&command).expect("apply");
        assert!(service.authenticate(&issued.plaintext).is_ok());

        let revoke = service.revoke_key(&issued.key_id);
        service.apply(&revoke).expect("revoke");
        assert!(matches!(
            service.authenticate(&issued.plaintext),
            Err(AuthError::RevokedKey)
        ));
    }

    #[test]
    fn a_deleted_key_can_no_longer_authenticate() {
        let (service, admin) = service_with_admin();
        let user = service.authenticate(&admin).unwrap().user_id;
        let (command, issued) = service.prepare_key(&user, "ci", None).expect("prepare");
        service.apply(&command).expect("apply");

        service
            .apply(&service.delete_key(&issued.key_id))
            .expect("delete");
        assert!(matches!(
            service.authenticate(&issued.plaintext),
            Err(AuthError::UnknownKey)
        ));
        assert!(
            service
                .list_keys(&user)
                .unwrap()
                .iter()
                .all(|k| k.id != issued.key_id)
        );
    }

    #[test]
    fn pruning_removes_expired_keys() {
        let (service, admin) = service_with_admin();
        let user = service.authenticate(&admin).unwrap().user_id;
        let (command, _) = service
            .prepare_key(&user, "short", Some(1))
            .expect("prepare");
        service.apply(&command).expect("apply");
        let pruned = service.prune_expired(now_ms());
        service.apply(&pruned).expect("prune");
        assert!(
            service.list_keys(&user).unwrap().len() == 1,
            "only the admin key remains"
        );
    }
}
