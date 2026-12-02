//! Node identity, signed pool membership, and transport-independent enrollment.

pub mod discovery;
mod identity;
pub mod link;
mod membership;
pub mod net;
pub mod node;
mod owner;
pub mod store;
mod token;

pub use identity::{ConnectProof, NodeId, NodeIdentity, Nonce, OwnerKey, PoolId, generate_nonce};
pub use membership::{
    Device, Member, Membership, SignedMembership, VerifiedMembership, validate_link_addr,
};
pub use owner::OwnerState;
pub use store::{PoolDir, default_config_dir};
pub use token::{JoinRequest, JoinRequestBody, JoinToken, TokenId, TokenRecord};

use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, PoolError>;

#[derive(Debug, thiserror::Error)]
pub enum PoolError {
    #[error("could not obtain secure random bytes: {0}")]
    Random(String),
    #[error("invalid {0}: expected fixed-length lowercase hex")]
    InvalidHex(&'static str),
    #[error("invalid Ed25519 public key")]
    InvalidPublicKey,
    #[error("invalid JSON for {document}: {source}")]
    Json {
        document: &'static str,
        source: serde_json::Error,
    },
    #[error("unsupported membership version {0}; expected version 1")]
    MembershipVersion(u32),
    #[error("membership signature does not verify")]
    MembershipSignature,
    #[error("expected pool {expected}, found pool {found}")]
    WrongPool { expected: PoolId, found: PoolId },
    #[error("expected membership owner key {expected}, found {found}")]
    WrongOwner { expected: OwnerKey, found: OwnerKey },
    #[error("membership generation {incoming} is older than the held generation {held}")]
    OlderGeneration { incoming: u64, held: u64 },
    #[error("different membership bodies have the same generation {0}")]
    GenerationConflict(u64),
    #[error("membership generation cannot be incremented")]
    GenerationOverflow,
    #[error("membership contains duplicate node {0}")]
    DuplicateMember(NodeId),
    #[error("membership nodes must be sorted by node ID")]
    UnsortedMembers,
    #[error("membership cannot contain more than 1024 members")]
    TooManyMembers,
    #[error("node {0} cannot have more than 64 devices")]
    TooManyDevices(NodeId),
    #[error("{0} name must be 1 to 64 bytes")]
    InvalidName(&'static str),
    #[error("membership names owner node {0}, which is not a member")]
    OwnerNodeNotMember(NodeId),
    #[error("node {node} is not a member of pool {pool} (generation {generation})")]
    NotMember {
        node: NodeId,
        pool: PoolId,
        generation: u64,
    },
    #[error("connection proof signature does not verify")]
    ConnectSignature,
    #[error("cannot revoke the pool owner's own node")]
    RevokeOwner,
    #[error("invalid join token: expected bucle-join- followed by base64url without padding")]
    InvalidTokenEncoding,
    #[error("invalid owner address; expected a host and port")]
    InvalidAddress,
    #[error("invalid link address {0}; expected a unicast IP address and a nonzero port")]
    InvalidLinkAddress(std::net::SocketAddr),
    #[error("join token lifetime and use count must both be positive")]
    InvalidTokenLimits,
    #[error("join token expiry is out of range")]
    TokenExpiryOverflow,
    #[error("join token {0} is unknown; request a new token from the pool owner")]
    UnknownToken(TokenId),
    #[error("join token {0} was revoked")]
    RevokedToken(TokenId),
    #[error("join token expired at {0}")]
    ExpiredToken(u64),
    #[error("join token already used")]
    UsedToken,
    #[error("join request nonce does not match the current challenge")]
    WrongNonce,
    #[error("join request MAC does not verify; check the join token")]
    JoinMac,
    #[error("join request signature does not verify for the enrolling node")]
    JoinSignature,
    #[error("cannot find the config directory; set BUCLE_CONFIG_DIR")]
    ConfigDirectory,
    #[error("could not {action} {path:?}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("secret key file {0:?} is accessible by group or others; restrict it to mode 0600")]
    KeyPermissions(PathBuf),
    #[error("node key file {0:?} must contain exactly 32 bytes")]
    NodeKeyLength(PathBuf),
    #[error("stored owner secret does not match the signing key in the membership")]
    StoredOwnerKey,
    #[error("stored owner state contains duplicate join token {0}")]
    DuplicateToken(TokenId),
    #[error("this machine is not the pool owner")]
    NotOwner,
    #[error("pool connection refused: {reason}")]
    Refused { reason: String },
    #[error("could not {action}: {source}")]
    Network {
        action: &'static str,
        source: std::io::Error,
    },
    #[error("mDNS discovery unavailable: {0}")]
    Discovery(String),
    #[error("pool message exceeds the 64 KiB line limit")]
    LineTooLong,
    #[error("pool protocol: expected {0}")]
    Protocol(&'static str),
    #[error("system clock is before the Unix epoch")]
    Clock,
}

fn json<T>(result: serde_json::Result<T>, document: &'static str) -> Result<T> {
    result.map_err(|source| PoolError::Json { document, source })
}

#[cfg(test)]
mod tests;
