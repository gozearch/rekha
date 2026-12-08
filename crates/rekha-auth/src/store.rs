//! The durable authentication store.
//!
//! Auth state lives in its own `auth.redb`, not in the collection catalog.
//! That keeps user/key/role rows out of collection metadata and gives the auth
//! module a single owner for every mutation.

use std::path::Path;

use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::error::{AuthError, AuthResult};
use crate::model::{KeyMeta, Permission, RoleAssignment, RoleRecord, UserRecord};

const USERS: TableDefinition<&str, &[u8]> = TableDefinition::new("auth_users");
const USER_BY_NAME: TableDefinition<&str, &[u8]> = TableDefinition::new("auth_user_by_name");
const USER_KEYS: TableDefinition<(&str, &[u8]), &[u8]> = TableDefinition::new("auth_user_keys");
const KEY_INDEX: TableDefinition<&[u8], &[u8]> = TableDefinition::new("auth_key_index");
const KEY_BY_ID: TableDefinition<&str, &[u8]> = TableDefinition::new("auth_key_by_id");
const ROLES: TableDefinition<&str, &[u8]> = TableDefinition::new("auth_roles");
const ROLE_BY_NAME: TableDefinition<&str, &[u8]> = TableDefinition::new("auth_role_by_name");
const PERMS: TableDefinition<(&str, &str), &[u8]> = TableDefinition::new("auth_perms");
const ASSIGNMENTS: TableDefinition<(&str, &str), &[u8]> = TableDefinition::new("auth_assignments");

/// Every row the auth store owns, in a form a snapshot can carry.
#[derive(Debug, Clone, Default, Serialize, serde::Deserialize)]
pub struct AuthSnapshot {
    pub users: Vec<UserRecord>,
    pub keys: Vec<(String, KeyMeta)>,
    pub roles: Vec<RoleRecord>,
    pub permissions: Vec<(String, Vec<Permission>)>,
    pub assignments: Vec<RoleAssignment>,
}

/// A redb-backed auth store.
pub struct AuthStore {
    db: Database,
}

impl AuthStore {
    /// Open or create the auth store at `path`.
    pub fn open(path: impl AsRef<Path>) -> AuthResult<Self> {
        let db = Database::create(path.as_ref())?;
        Self::ensure_tables(&db)?;
        Ok(Self { db })
    }

    /// An in-memory store, for tests and for handles that never touch disk.
    ///
    /// The only failure mode is allocating the backend, which is treated as a
    /// process-level failure rather than an auth error.
    pub fn in_memory() -> Self {
        match Self::try_in_memory() {
            Ok(store) => store,
            Err(e) => panic!("cannot create the in-memory auth store: {e}"),
        }
    }

    fn try_in_memory() -> AuthResult<Self> {
        let backend = redb::backends::InMemoryBackend::new();
        let db = Database::builder().create_with_backend(backend)?;
        Self::ensure_tables(&db)?;
        Ok(Self { db })
    }

    fn ensure_tables(db: &Database) -> AuthResult<()> {
        let write_txn = db.begin_write()?;
        {
            write_txn.open_table(USERS)?;
            write_txn.open_table(USER_BY_NAME)?;
            write_txn.open_table(USER_KEYS)?;
            write_txn.open_table(KEY_INDEX)?;
            write_txn.open_table(KEY_BY_ID)?;
            write_txn.open_table(ROLES)?;
            write_txn.open_table(ROLE_BY_NAME)?;
            write_txn.open_table(PERMS)?;
            write_txn.open_table(ASSIGNMENTS)?;
        }
        write_txn.commit()?;
        Ok(())
    }

    fn encode<T: Serialize>(value: &T) -> AuthResult<Vec<u8>> {
        bincode::serialize(value).map_err(|e| AuthError::Store(e.to_string()))
    }

    fn decode<T: DeserializeOwned>(bytes: &[u8]) -> AuthResult<T> {
        bincode::deserialize(bytes).map_err(|e| AuthError::Store(e.to_string()))
    }

    // ------------------------------------------------------------------
    // Users
    // ------------------------------------------------------------------

    pub fn create_user(&self, user: &UserRecord) -> AuthResult<()> {
        if user.id.is_empty() || user.name.is_empty() {
            return Err(AuthError::InvalidArgument(
                "user id and name must not be empty".into(),
            ));
        }
        let bytes = Self::encode(user)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut users = write_txn.open_table(USERS)?;
            if users.get(user.id.as_str())?.is_some() {
                return Err(AuthError::AlreadyExists);
            }
            let mut by_name = write_txn.open_table(USER_BY_NAME)?;
            if by_name.get(user.name.as_str())?.is_some() {
                return Err(AuthError::AlreadyExists);
            }
            users.insert(user.id.as_str(), bytes.as_slice())?;
            let id_bytes = Self::encode(&user.id)?;
            by_name.insert(user.name.as_str(), id_bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_user(&self, id: &str) -> AuthResult<Option<UserRecord>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(USERS)?;
        match table.get(id)? {
            Some(g) => Ok(Some(Self::decode(g.value())?)),
            None => Ok(None),
        }
    }

    pub fn get_user_by_name(&self, name: &str) -> AuthResult<Option<UserRecord>> {
        let read_txn = self.db.begin_read()?;
        let by_name = read_txn.open_table(USER_BY_NAME)?;
        let id_bytes = match by_name.get(name)? {
            Some(g) => g.value().to_vec(),
            None => return Ok(None),
        };
        let id: String = Self::decode(&id_bytes)?;
        self.get_user(&id)
    }

    pub fn list_users(&self) -> AuthResult<Vec<UserRecord>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(USERS)?;
        let mut out = Vec::new();
        for entry in table.iter()? {
            let (_, v) = entry?;
            out.push(Self::decode(v.value())?);
        }
        Ok(out)
    }

    pub fn has_users(&self) -> AuthResult<bool> {
        Ok(!self.list_users()?.is_empty())
    }

    pub fn set_user_enabled(&self, id: &str, enabled: bool) -> AuthResult<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut users = write_txn.open_table(USERS)?;
            let raw = match users.get(id)? {
                Some(g) => g.value().to_vec(),
                None => return Err(AuthError::UserNotFound),
            };
            let mut user: UserRecord = Self::decode(&raw)?;
            user.enabled = enabled;
            let bytes = Self::encode(&user)?;
            users.insert(id, bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn delete_user(&self, id: &str) -> AuthResult<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut users = write_txn.open_table(USERS)?;
            let raw = match users.get(id)? {
                Some(g) => g.value().to_vec(),
                None => return Err(AuthError::UserNotFound),
            };
            let user: UserRecord = Self::decode(&raw)?;
            users.remove(id)?;

            let mut by_name = write_txn.open_table(USER_BY_NAME)?;
            by_name.remove(user.name.as_str())?;

            let mut user_keys = write_txn.open_table(USER_KEYS)?;
            let mut key_index = write_txn.open_table(KEY_INDEX)?;
            let mut key_by_id = write_txn.open_table(KEY_BY_ID)?;
            let mut to_delete: Vec<(String, Vec<u8>, String)> = Vec::new();
            for entry in user_keys.iter()? {
                let (k, v) = entry?;
                if k.value().0 == id {
                    let meta: KeyMeta = Self::decode(v.value())?;
                    to_delete.push((
                        k.value().0.to_owned(),
                        k.value().1.to_vec(),
                        meta.id.clone(),
                    ));
                }
            }
            for (uid, hash, key_id) in to_delete {
                user_keys.remove((uid.as_str(), hash.as_slice()))?;
                key_index.remove(hash.as_slice())?;
                if !key_id.is_empty() {
                    key_by_id.remove(key_id.as_str())?;
                }
            }

            let mut assignments = write_txn.open_table(ASSIGNMENTS)?;
            let mut assign_to_delete: Vec<(String, String)> = Vec::new();
            for entry in assignments.iter()? {
                let (k, _) = entry?;
                if k.value().0 == id {
                    assign_to_delete.push((k.value().0.to_owned(), k.value().1.to_owned()));
                }
            }
            for (uid, rid) in assign_to_delete {
                assignments.remove((uid.as_str(), rid.as_str()))?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // API keys
    // ------------------------------------------------------------------

    /// Store a key hash under `user_id`, generating a stable key id.
    pub fn create_api_key(
        &self,
        user_id: &str,
        key_hash: &[u8; 32],
        label: &str,
    ) -> AuthResult<KeyMeta> {
        self.create_api_key_with(user_id, key_hash, label, None)
    }

    /// Store a key hash with an optional absolute expiry.
    pub fn create_api_key_with(
        &self,
        user_id: &str,
        key_hash: &[u8; 32],
        label: &str,
        expires_at_ms: Option<u64>,
    ) -> AuthResult<KeyMeta> {
        if label.is_empty() {
            return Err(AuthError::InvalidArgument(
                "key label must not be empty".into(),
            ));
        }
        let meta = KeyMeta {
            id: uuid::Uuid::new_v4().to_string(),
            name: label.to_owned(),
            key_hash: *key_hash,
            created_at_ms: now_ms(),
            expires_at_ms,
            revoked_at_ms: None,
            last_used_ms: None,
        };
        self.insert_key(user_id, &meta)?;
        Ok(meta)
    }

    pub(crate) fn insert_key(&self, user_id: &str, meta: &KeyMeta) -> AuthResult<()> {
        let meta_bytes = Self::encode(meta)?;
        let write_txn = self.db.begin_write()?;
        {
            let users = write_txn.open_table(USERS)?;
            if users.get(user_id)?.is_none() {
                return Err(AuthError::UserNotFound);
            }
            let mut key_index = write_txn.open_table(KEY_INDEX)?;
            if key_index.get(meta.key_hash.as_slice())?.is_some() {
                return Err(AuthError::AlreadyExists);
            }
            let mut user_keys = write_txn.open_table(USER_KEYS)?;
            user_keys.insert((user_id, meta.key_hash.as_slice()), meta_bytes.as_slice())?;
            let user_id_bytes = Self::encode(&user_id.to_owned())?;
            key_index.insert(meta.key_hash.as_slice(), user_id_bytes.as_slice())?;
            if !meta.id.is_empty() {
                let mut key_by_id = write_txn.open_table(KEY_BY_ID)?;
                key_by_id.insert(meta.id.as_str(), meta_bytes.as_slice())?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn lookup_api_key(&self, key_hash: &[u8; 32]) -> AuthResult<Option<(String, KeyMeta)>> {
        let read_txn = self.db.begin_read()?;
        let key_index = read_txn.open_table(KEY_INDEX)?;
        let user_id_bytes = match key_index.get(key_hash.as_slice())? {
            Some(g) => g.value().to_vec(),
            None => return Ok(None),
        };
        let user_id: String = Self::decode(&user_id_bytes)?;
        let user_keys = read_txn.open_table(USER_KEYS)?;
        match user_keys.get((user_id.as_str(), key_hash.as_slice()))? {
            Some(g) => Ok(Some((user_id, Self::decode(g.value())?))),
            None => Ok(None),
        }
    }

    pub fn key_by_id(&self, key_id: &str) -> AuthResult<Option<(String, KeyMeta)>> {
        let read_txn = self.db.begin_read()?;
        let key_by_id = read_txn.open_table(KEY_BY_ID)?;
        let raw = match key_by_id.get(key_id)? {
            Some(g) => g.value().to_vec(),
            None => return Ok(None),
        };
        let meta: KeyMeta = Self::decode(&raw)?;
        let key_index = read_txn.open_table(KEY_INDEX)?;
        let user_id = match key_index.get(meta.key_hash.as_slice())? {
            Some(g) => {
                let bytes = g.value().to_vec();
                Self::decode(&bytes)?
            }
            None => return Ok(None),
        };
        Ok(Some((user_id, meta)))
    }

    pub fn list_user_keys(&self, user_id: &str) -> AuthResult<Vec<KeyMeta>> {
        let read_txn = self.db.begin_read()?;
        let users = read_txn.open_table(USERS)?;
        if users.get(user_id)?.is_none() {
            return Err(AuthError::UserNotFound);
        }
        let user_keys = read_txn.open_table(USER_KEYS)?;
        let mut out = Vec::new();
        for entry in user_keys.iter()? {
            let (k, v) = entry?;
            if k.value().0 == user_id {
                out.push(Self::decode(v.value())?);
            }
        }
        Ok(out)
    }

    pub fn delete_api_key(&self, user_id: &str, key_hash: &[u8; 32]) -> AuthResult<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut user_keys = write_txn.open_table(USER_KEYS)?;
            let raw = match user_keys.get((user_id, key_hash.as_slice()))? {
                Some(g) => g.value().to_vec(),
                None => return Err(AuthError::KeyNotFound),
            };
            let meta: KeyMeta = Self::decode(&raw)?;
            user_keys.remove((user_id, key_hash.as_slice()))?;
            let mut key_index = write_txn.open_table(KEY_INDEX)?;
            key_index.remove(key_hash.as_slice())?;
            if !meta.id.is_empty() {
                let mut key_by_id = write_txn.open_table(KEY_BY_ID)?;
                key_by_id.remove(meta.id.as_str())?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn delete_key_by_id(&self, key_id: &str) -> AuthResult<()> {
        let Some((user_id, meta)) = self.key_by_id(key_id)? else {
            return Err(AuthError::KeyNotFound);
        };
        self.delete_api_key(&user_id, &meta.key_hash)
    }

    pub fn revoke_key(&self, key_id: &str, revoked_at_ms: u64) -> AuthResult<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut key_by_id = write_txn.open_table(KEY_BY_ID)?;
            let raw = match key_by_id.get(key_id)? {
                Some(g) => g.value().to_vec(),
                None => return Err(AuthError::KeyNotFound),
            };
            let mut meta: KeyMeta = Self::decode(&raw)?;
            meta.revoked_at_ms = Some(revoked_at_ms);
            let bytes = Self::encode(&meta)?;
            key_by_id.insert(key_id, bytes.as_slice())?;
            // Keep the per-user row in sync.
            let key_index = write_txn.open_table(KEY_INDEX)?;
            if let Some(user_id_bytes) = key_index.get(meta.key_hash.as_slice())? {
                let user_id: String = Self::decode(user_id_bytes.value())?;
                let mut user_keys = write_txn.open_table(USER_KEYS)?;
                user_keys.insert(
                    (user_id.as_str(), meta.key_hash.as_slice()),
                    bytes.as_slice(),
                )?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    /// Delete expired and revoked keys older than `before_ms`.
    ///
    /// Returns the number of rows removed.
    pub fn prune_expired(&self, before_ms: u64) -> AuthResult<usize> {
        let mut candidates: Vec<(String, KeyMeta)> = Vec::new();
        {
            let read_txn = self.db.begin_read()?;
            let key_by_id = read_txn.open_table(KEY_BY_ID)?;
            for entry in key_by_id.iter()? {
                let (_, v) = entry?;
                let meta: KeyMeta = Self::decode(v.value())?;
                let stale = meta
                    .expires_at_ms
                    .is_some_and(|expires| expires <= before_ms)
                    || meta
                        .revoked_at_ms
                        .is_some_and(|revoked| revoked <= before_ms);
                if stale && !meta.id.is_empty() {
                    candidates.push((meta.id.clone(), meta));
                }
            }
        }
        let mut removed = 0;
        for (key_id, meta) in candidates {
            let Some((user_id, _)) = self.key_by_id(&key_id)? else {
                continue;
            };
            let _ = self.delete_api_key(&user_id, &meta.key_hash);
            removed += 1;
        }
        Ok(removed)
    }

    // ------------------------------------------------------------------
    // Roles and permissions
    // ------------------------------------------------------------------

    pub fn create_role(&self, role: &RoleRecord) -> AuthResult<()> {
        if role.id.is_empty() || role.name.is_empty() {
            return Err(AuthError::InvalidArgument(
                "role id and name must not be empty".into(),
            ));
        }
        let bytes = Self::encode(role)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut roles = write_txn.open_table(ROLES)?;
            if roles.get(role.id.as_str())?.is_some() {
                return Err(AuthError::AlreadyExists);
            }
            let mut by_name = write_txn.open_table(ROLE_BY_NAME)?;
            if by_name.get(role.name.as_str())?.is_some() {
                return Err(AuthError::AlreadyExists);
            }
            roles.insert(role.id.as_str(), bytes.as_slice())?;
            let id_bytes = Self::encode(&role.id)?;
            by_name.insert(role.name.as_str(), id_bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_role(&self, id: &str) -> AuthResult<Option<RoleRecord>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(ROLES)?;
        match table.get(id)? {
            Some(g) => Ok(Some(Self::decode(g.value())?)),
            None => Ok(None),
        }
    }

    pub fn get_role_by_name(&self, name: &str) -> AuthResult<Option<RoleRecord>> {
        let read_txn = self.db.begin_read()?;
        let by_name = read_txn.open_table(ROLE_BY_NAME)?;
        let id_bytes = match by_name.get(name)? {
            Some(g) => g.value().to_vec(),
            None => return Ok(None),
        };
        let id: String = Self::decode(&id_bytes)?;
        self.get_role(&id)
    }

    pub fn list_roles(&self) -> AuthResult<Vec<RoleRecord>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(ROLES)?;
        let mut out = Vec::new();
        for entry in table.iter()? {
            let (_, v) = entry?;
            out.push(Self::decode(v.value())?);
        }
        Ok(out)
    }

    pub fn delete_role(&self, id: &str) -> AuthResult<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut roles = write_txn.open_table(ROLES)?;
            let raw = match roles.get(id)? {
                Some(g) => g.value().to_vec(),
                None => return Err(AuthError::RoleNotFound),
            };
            let role: RoleRecord = Self::decode(&raw)?;
            if role.built_in {
                return Err(AuthError::InvalidArgument(
                    "cannot delete built-in role".into(),
                ));
            }
            roles.remove(id)?;
            let mut by_name = write_txn.open_table(ROLE_BY_NAME)?;
            by_name.remove(role.name.as_str())?;

            let mut perms = write_txn.open_table(PERMS)?;
            let mut perms_to_delete: Vec<(String, String)> = Vec::new();
            for entry in perms.iter()? {
                let (k, _) = entry?;
                if k.value().0 == id {
                    perms_to_delete.push((k.value().0.to_owned(), k.value().1.to_owned()));
                }
            }
            for (rid, pid) in perms_to_delete {
                perms.remove((rid.as_str(), pid.as_str()))?;
            }

            let mut assignments = write_txn.open_table(ASSIGNMENTS)?;
            let mut assign_to_delete: Vec<(String, String)> = Vec::new();
            for entry in assignments.iter()? {
                let (k, _) = entry?;
                if k.value().1 == id {
                    assign_to_delete.push((k.value().0.to_owned(), k.value().1.to_owned()));
                }
            }
            for (uid, rid) in assign_to_delete {
                assignments.remove((uid.as_str(), rid.as_str()))?;
            }
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn add_permission(&self, role_id: &str, perm: &Permission) -> AuthResult<()> {
        if perm.id.is_empty() || perm.action.is_empty() {
            return Err(AuthError::InvalidArgument(
                "permission id and action must not be empty".into(),
            ));
        }
        let write_txn = self.db.begin_write()?;
        {
            let roles = write_txn.open_table(ROLES)?;
            if roles.get(role_id)?.is_none() {
                return Err(AuthError::RoleNotFound);
            }
            let mut perms = write_txn.open_table(PERMS)?;
            if perms.get((role_id, perm.id.as_str()))?.is_some() {
                return Err(AuthError::AlreadyExists);
            }
            let bytes = Self::encode(perm)?;
            perms.insert((role_id, perm.id.as_str()), bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn remove_permission(&self, role_id: &str, perm_id: &str) -> AuthResult<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut perms = write_txn.open_table(PERMS)?;
            if perms.get((role_id, perm_id))?.is_none() {
                return Err(AuthError::RoleNotFound);
            }
            perms.remove((role_id, perm_id))?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_role_permissions(&self, role_id: &str) -> AuthResult<Vec<Permission>> {
        let read_txn = self.db.begin_read()?;
        let roles = read_txn.open_table(ROLES)?;
        if roles.get(role_id)?.is_none() {
            return Err(AuthError::RoleNotFound);
        }
        let perms = read_txn.open_table(PERMS)?;
        let mut out = Vec::new();
        for entry in perms.iter()? {
            let (k, v) = entry?;
            if k.value().0 == role_id {
                out.push(Self::decode(v.value())?);
            }
        }
        Ok(out)
    }

    pub fn assign_role(
        &self,
        user_id: &str,
        role_id: &str,
        assigned_by: &str,
        assigned_at_ms: u64,
    ) -> AuthResult<()> {
        let write_txn = self.db.begin_write()?;
        {
            let users = write_txn.open_table(USERS)?;
            if users.get(user_id)?.is_none() {
                return Err(AuthError::UserNotFound);
            }
            let roles = write_txn.open_table(ROLES)?;
            if roles.get(role_id)?.is_none() {
                return Err(AuthError::RoleNotFound);
            }
            let mut assignments = write_txn.open_table(ASSIGNMENTS)?;
            if assignments.get((user_id, role_id))?.is_some() {
                return Ok(());
            }
            let assignment = RoleAssignment {
                user_id: user_id.to_owned(),
                role_id: role_id.to_owned(),
                assigned_at_ms,
                assigned_by: assigned_by.to_owned(),
            };
            let bytes = Self::encode(&assignment)?;
            assignments.insert((user_id, role_id), bytes.as_slice())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn unassign_role(&self, user_id: &str, role_id: &str) -> AuthResult<()> {
        let write_txn = self.db.begin_write()?;
        {
            let mut assignments = write_txn.open_table(ASSIGNMENTS)?;
            if assignments.get((user_id, role_id))?.is_none() {
                return Err(AuthError::RoleNotFound);
            }
            assignments.remove((user_id, role_id))?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_user_roles(&self, user_id: &str) -> AuthResult<Vec<(RoleRecord, Vec<Permission>)>> {
        let read_txn = self.db.begin_read()?;
        let users = read_txn.open_table(USERS)?;
        if users.get(user_id)?.is_none() {
            return Err(AuthError::UserNotFound);
        }
        let assignments = read_txn.open_table(ASSIGNMENTS)?;
        let roles_table = read_txn.open_table(ROLES)?;
        let perms_table = read_txn.open_table(PERMS)?;

        let mut out = Vec::new();
        for entry in assignments.iter()? {
            let (k, _) = entry?;
            if k.value().0 != user_id {
                continue;
            }
            let role_id = k.value().1;
            let role_raw = match roles_table.get(role_id)? {
                Some(g) => g.value().to_vec(),
                None => continue,
            };
            let role: RoleRecord = Self::decode(&role_raw)?;
            let mut perms = Vec::new();
            for p_entry in perms_table.iter()? {
                let (pk, pv) = p_entry?;
                if pk.value().0 == role_id {
                    perms.push(Self::decode(pv.value())?);
                }
            }
            out.push((role, perms));
        }
        Ok(out)
    }

    pub fn get_user_permissions(&self, user_id: &str) -> AuthResult<Vec<Permission>> {
        let roles = self.get_user_roles(user_id)?;
        let mut out = Vec::new();
        for (_, perms) in roles {
            out.extend(perms);
        }
        Ok(out)
    }

    pub fn list_assignments(&self) -> AuthResult<Vec<RoleAssignment>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(ASSIGNMENTS)?;
        let mut out = Vec::new();
        for entry in table.iter()? {
            let (_, v) = entry?;
            out.push(Self::decode(v.value())?);
        }
        Ok(out)
    }

    // ------------------------------------------------------------------
    // Snapshot / restore
    // ------------------------------------------------------------------

    pub fn snapshot(&self) -> AuthResult<AuthSnapshot> {
        let read_txn = self.db.begin_read()?;
        let users = read_txn.open_table(USERS)?;
        let mut user_rows = Vec::new();
        for entry in users.iter()? {
            let (_, v) = entry?;
            user_rows.push(Self::decode(v.value())?);
        }

        let user_keys = read_txn.open_table(USER_KEYS)?;
        let mut keys = Vec::new();
        for entry in user_keys.iter()? {
            let (k, v) = entry?;
            keys.push((k.value().0.to_owned(), Self::decode(v.value())?));
        }

        let roles = read_txn.open_table(ROLES)?;
        let mut role_rows = Vec::new();
        for entry in roles.iter()? {
            let (_, v) = entry?;
            role_rows.push(Self::decode(v.value())?);
        }

        let perms = read_txn.open_table(PERMS)?;
        let mut permission_rows: std::collections::BTreeMap<String, Vec<Permission>> =
            std::collections::BTreeMap::new();
        for entry in perms.iter()? {
            let (k, v) = entry?;
            permission_rows
                .entry(k.value().0.to_owned())
                .or_default()
                .push(Self::decode(v.value())?);
        }

        let assignments = read_txn.open_table(ASSIGNMENTS)?;
        let mut assignment_rows = Vec::new();
        for entry in assignments.iter()? {
            let (_, v) = entry?;
            assignment_rows.push(Self::decode(v.value())?);
        }

        Ok(AuthSnapshot {
            users: user_rows,
            keys,
            roles: role_rows,
            permissions: permission_rows.into_iter().collect(),
            assignments: assignment_rows,
        })
    }

    pub fn restore(&self, snapshot: &AuthSnapshot) -> AuthResult<()> {
        let write_txn = self.db.begin_write()?;
        {
            {
                let mut users = write_txn.open_table(USERS)?;
                let mut by_name = write_txn.open_table(USER_BY_NAME)?;
                for user in &snapshot.users {
                    let bytes = Self::encode(user)?;
                    users.insert(user.id.as_str(), bytes.as_slice())?;
                    let id_bytes = Self::encode(&user.id)?;
                    by_name.insert(user.name.as_str(), id_bytes.as_slice())?;
                }
            }
            {
                let mut user_keys = write_txn.open_table(USER_KEYS)?;
                let mut key_index = write_txn.open_table(KEY_INDEX)?;
                let mut key_by_id = write_txn.open_table(KEY_BY_ID)?;
                for (user_id, meta) in &snapshot.keys {
                    let bytes = Self::encode(meta)?;
                    user_keys.insert(
                        (user_id.as_str(), meta.key_hash.as_slice()),
                        bytes.as_slice(),
                    )?;
                    let uid = Self::encode(user_id)?;
                    key_index.insert(meta.key_hash.as_slice(), uid.as_slice())?;
                    if !meta.id.is_empty() {
                        key_by_id.insert(meta.id.as_str(), bytes.as_slice())?;
                    }
                }
            }
            {
                let mut roles = write_txn.open_table(ROLES)?;
                let mut by_name = write_txn.open_table(ROLE_BY_NAME)?;
                for role in &snapshot.roles {
                    let bytes = Self::encode(role)?;
                    roles.insert(role.id.as_str(), bytes.as_slice())?;
                    let id_bytes = Self::encode(&role.id)?;
                    by_name.insert(role.name.as_str(), id_bytes.as_slice())?;
                }
            }
            {
                let mut perms = write_txn.open_table(PERMS)?;
                for (role_id, permissions) in &snapshot.permissions {
                    for perm in permissions {
                        let bytes = Self::encode(perm)?;
                        perms.insert((role_id.as_str(), perm.id.as_str()), bytes.as_slice())?;
                    }
                }
            }
            {
                let mut assignments = write_txn.open_table(ASSIGNMENTS)?;
                for assignment in &snapshot.assignments {
                    let bytes = Self::encode(assignment)?;
                    assignments.insert(
                        (assignment.user_id.as_str(), assignment.role_id.as_str()),
                        bytes.as_slice(),
                    )?;
                }
            }
        }
        write_txn.commit()?;
        Ok(())
    }
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
