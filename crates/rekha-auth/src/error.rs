//! Errors from the authentication/authorization store and service.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AuthError {
    #[error("authentication store: {0}")]
    Store(String),

    #[error("user not found")]
    UserNotFound,

    #[error("role not found")]
    RoleNotFound,

    #[error("key not found")]
    KeyNotFound,

    #[error("a user or role with that name already exists")]
    AlreadyExists,

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("api key is not valid")]
    UnknownKey,

    #[error("api key has expired")]
    ExpiredKey,

    #[error("api key has been revoked")]
    RevokedKey,

    #[error("user is disabled")]
    UserDisabled,

    #[error("no user exists yet; run `rekha init` to create the bootstrap admin")]
    NoUsers,
}

impl From<redb::Error> for AuthError {
    fn from(e: redb::Error) -> Self {
        Self::Store(e.to_string())
    }
}

impl From<redb::DatabaseError> for AuthError {
    fn from(e: redb::DatabaseError) -> Self {
        Self::Store(e.to_string())
    }
}

impl From<redb::TransactionError> for AuthError {
    fn from(e: redb::TransactionError) -> Self {
        Self::Store(e.to_string())
    }
}

impl From<redb::TableError> for AuthError {
    fn from(e: redb::TableError) -> Self {
        Self::Store(e.to_string())
    }
}

impl From<redb::StorageError> for AuthError {
    fn from(e: redb::StorageError) -> Self {
        Self::Store(e.to_string())
    }
}

impl From<redb::CommitError> for AuthError {
    fn from(e: redb::CommitError) -> Self {
        Self::Store(e.to_string())
    }
}

pub type AuthResult<T> = Result<T, AuthError>;
