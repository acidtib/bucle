use std::fmt::{self, Display, Formatter};
use std::net::SocketAddr;
use std::str::FromStr;

use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;

use crate::identity::{decode_hex, encode_hex};
use crate::{Device, NodeId, NodeIdentity, Nonce, OwnerKey, PoolError, PoolId, Result, json};

pub use crate::identity::TokenId;

const TOKEN_PREFIX: &str = "bucle-join-";
const JOIN_DOMAIN: &[u8] = b"bucle-join-v1\0";

#[derive(Clone, Deserialize, Eq, PartialEq, Serialize)]
pub struct JoinToken {
    pub pool: PoolId,
    pub owner: OwnerKey,
    pub addr: String,
    pub id: TokenId,
    pub secret: [u8; 32],
    pub expires_at: u64,
}

impl JoinToken {
    /// Encode the bearer token. Anyone with this string can attempt enrollment.
    pub fn encode(&self) -> Result<String> {
        let json = json(serde_json::to_vec(self), "join token")?;
        Ok(format!("{TOKEN_PREFIX}{}", URL_SAFE_NO_PAD.encode(json)))
    }
}

impl Display for JoinToken {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.encode().map_err(|_| fmt::Error)?)
    }
}

impl fmt::Debug for JoinToken {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("JoinToken")
            .field("pool", &self.pool)
            .field("owner", &self.owner)
            .field("addr", &self.addr)
            .field("id", &self.id)
            .field("expires_at", &self.expires_at)
            .finish_non_exhaustive()
    }
}

impl FromStr for JoinToken {
    type Err = PoolError;

    fn from_str(text: &str) -> Result<Self> {
        let payload = text
            .strip_prefix(TOKEN_PREFIX)
            .ok_or(PoolError::InvalidTokenEncoding)?;
        let bytes = URL_SAFE_NO_PAD
            .decode(payload)
            .map_err(|_| PoolError::InvalidTokenEncoding)?;
        let token: Self = json(serde_json::from_slice(&bytes), "join token")?;
        validate_address(&token.addr)?;
        Ok(token)
    }
}

pub(crate) fn validate_address(addr: &str) -> Result<()> {
    if let Ok(addr) = addr.parse::<SocketAddr>() {
        return crate::membership::validate_link_addr(addr);
    }
    let (host, port) = addr.rsplit_once(':').ok_or(PoolError::InvalidAddress)?;
    let port = port.parse::<u16>().map_err(|_| PoolError::InvalidAddress)?;
    if host.is_empty()
        || port == 0
        || !host
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_'))
    {
        return Err(PoolError::InvalidAddress);
    }
    Ok(())
}

#[derive(Clone, Deserialize, Serialize)]
pub struct TokenRecord {
    pub id: TokenId,
    pub secret: [u8; 32],
    pub expires_at: u64,
    pub uses_left: u32,
    pub revoked: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct JoinRequestBody {
    pub pool: PoolId,
    pub token: TokenId,
    pub nonce: Nonce,
    pub node: NodeId,
    pub name: String,
    pub devices: Vec<Device>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct JoinRequest {
    /// The exact JSON text covered by the MAC and signature.
    pub body: String,
    pub mac: String,
    pub signature: String,
}

impl JoinRequest {
    pub fn new(
        token: &JoinToken,
        nonce: Nonce,
        node: &NodeIdentity,
        name: impl Into<String>,
        devices: Vec<Device>,
    ) -> Result<Self> {
        let body = JoinRequestBody {
            pool: token.pool,
            token: token.id,
            nonce,
            node: node.id(),
            name: name.into(),
            devices,
        };
        let body = json(serde_json::to_string(&body), "join request body")?;
        let message = signed_message(&body);
        let mac = encode_hex(&join_mac(&token.secret, &message)?.finalize().into_bytes());
        let signature = encode_hex(&node.sign(&message));
        Ok(Self {
            body,
            mac,
            signature,
        })
    }

    pub(crate) fn parse_body(&self) -> Result<JoinRequestBody> {
        json(serde_json::from_str(&self.body), "join request body")
    }

    pub(crate) fn authenticate(&self, secret: &[u8; 32], node: NodeId) -> Result<()> {
        let message = signed_message(&self.body);
        let mac = decode_hex::<32>(&self.mac, "join MAC").map_err(|_| PoolError::JoinMac)?;
        join_mac(secret, &message)?
            .verify_slice(&mac)
            .map_err(|_| PoolError::JoinMac)?;
        if !node.verify_signature(&message, &self.signature) {
            return Err(PoolError::JoinSignature);
        }
        Ok(())
    }
}

fn signed_message(body: &str) -> Vec<u8> {
    [JOIN_DOMAIN, body.as_bytes()].concat()
}

fn join_mac(secret: &[u8; 32], message: &[u8]) -> Result<Hmac<Sha256>> {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret).map_err(|_| PoolError::JoinMac)?;
    mac.update(message);
    Ok(mac)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_address_rejects_port_zero_and_unspecified_ips() {
        for bad in [
            "192.168.1.5:0",
            "0.0.0.0:7741",
            "0.0.0.0:0",
            "224.0.0.1:7741",
            "239.255.255.250:7741",
            "255.255.255.255:7741",
            "myhost:0",
            "[::]:7741",
            "[ff02::1]:7741",
            "[::1]:0",
        ] {
            assert!(validate_address(bad).is_err(), "accepted {bad}");
        }
    }

    #[test]
    fn validate_address_accepts_unicast_addresses_and_hostnames() {
        for good in [
            "192.168.1.5:7741",
            "255.255.255.254:7741",
            "myhost:7741",
            "example.com:7741",
            "[::1]:7741",
            "[fe80::1]:7741",
            "[2001:db8::1]:7741",
        ] {
            assert!(validate_address(good).is_ok(), "rejected {good}");
        }
    }
}
