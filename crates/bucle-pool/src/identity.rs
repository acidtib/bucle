use std::fmt::{self, Display, Formatter};
use std::str::FromStr;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use rand_core::{OsRng, RngCore};
use serde::{Deserialize, Serialize};

use crate::{PoolError, Result};

pub type Nonce = [u8; 32];

/// Generate a fresh challenge for one connection or join attempt.
pub fn generate_nonce() -> Result<Nonce> {
    random_bytes()
}

pub(crate) fn random_bytes<const N: usize>() -> Result<[u8; N]> {
    let mut bytes = [0; N];
    OsRng
        .try_fill_bytes(&mut bytes)
        .map_err(|error| PoolError::Random(error.to_string()))?;
    Ok(bytes)
}

pub(crate) fn encode_hex(bytes: &[u8]) -> String {
    fn digit(nibble: u8) -> char {
        char::from(if nibble < 10 {
            b'0' + nibble
        } else {
            b'a' + nibble - 10
        })
    }

    let mut hex = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        hex.push(digit(byte >> 4));
        hex.push(digit(byte & 0x0f));
    }
    hex
}

pub(crate) fn decode_hex<const N: usize>(hex: &str, field: &'static str) -> Result<[u8; N]> {
    fn digit(byte: u8) -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            _ => None,
        }
    }

    if hex.len() != N * 2 {
        return Err(PoolError::InvalidHex(field));
    }
    let mut bytes = [0; N];
    let (pairs, _) = hex.as_bytes().as_chunks::<2>();
    for (byte, &[high, low]) in bytes.iter_mut().zip(pairs) {
        let high = digit(high).ok_or(PoolError::InvalidHex(field))?;
        let low = digit(low).ok_or(PoolError::InvalidHex(field))?;
        *byte = (high << 4) | low;
    }
    Ok(bytes)
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct NodeId([u8; 32]);

impl NodeId {
    pub fn from_bytes(bytes: [u8; 32]) -> Result<Self> {
        Self(bytes).verifying_key()?;
        Ok(Self(bytes))
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    fn verifying_key(&self) -> Result<VerifyingKey> {
        VerifyingKey::from_bytes(&self.0).map_err(|_| PoolError::InvalidPublicKey)
    }

    pub(crate) fn verify_signature(&self, message: &[u8], signature: &str) -> bool {
        let Ok(signature) = decode_hex(signature, "Ed25519 signature") else {
            return false;
        };
        self.verifying_key().is_ok_and(|key| {
            key.verify_strict(message, &Signature::from_bytes(&signature))
                .is_ok()
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct OwnerKey(NodeId);

impl OwnerKey {
    pub fn from_bytes(bytes: [u8; 32]) -> Result<Self> {
        NodeId::from_bytes(bytes).map(Self)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        self.0.as_bytes()
    }

    pub(crate) fn from_signing_key(key: &SigningKey) -> Self {
        Self(NodeId(key.verifying_key().to_bytes()))
    }

    pub(crate) fn verify_signature(&self, message: &[u8], signature: &str) -> bool {
        self.0.verify_signature(message, signature)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct PoolId([u8; 16]);

impl PoolId {
    pub fn generate() -> Result<Self> {
        random_bytes().map(Self)
    }

    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TokenId([u8; 16]);

impl TokenId {
    pub fn generate() -> Result<Self> {
        random_bytes().map(Self)
    }

    pub fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

macro_rules! hex_id {
    ($kind:ident, $field:literal, $parse:expr) => {
        impl Display for $kind {
            fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
                f.write_str(&encode_hex(self.as_bytes()))
            }
        }

        impl FromStr for $kind {
            type Err = PoolError;

            fn from_str(text: &str) -> Result<Self> {
                $parse(decode_hex(text, $field)?)
            }
        }

        impl Serialize for $kind {
            fn serialize<S: serde::Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                serializer.collect_str(self)
            }
        }

        impl<'de> Deserialize<'de> for $kind {
            fn deserialize<D: serde::Deserializer<'de>>(
                deserializer: D,
            ) -> std::result::Result<Self, D::Error> {
                String::deserialize(deserializer)?
                    .parse()
                    .map_err(serde::de::Error::custom)
            }
        }
    };
}

hex_id!(NodeId, "node ID", NodeId::from_bytes);
hex_id!(OwnerKey, "owner key", OwnerKey::from_bytes);
hex_id!(PoolId, "pool ID", |bytes| Ok(Self(bytes)));
hex_id!(TokenId, "token ID", |bytes| Ok(Self(bytes)));

pub struct NodeIdentity(SigningKey);

impl NodeIdentity {
    pub fn generate() -> Result<Self> {
        random_bytes().map(Self::from_secret)
    }

    pub fn id(&self) -> NodeId {
        NodeId(self.0.verifying_key().to_bytes())
    }

    pub fn sign(&self, message: &[u8]) -> [u8; 64] {
        self.0.sign(message).to_bytes()
    }

    pub fn connect_proof(&self, pool: PoolId, nonce: &Nonce) -> ConnectProof {
        let node = self.id();
        let signature = encode_hex(&self.sign(&connect_message(pool, nonce, node)));
        ConnectProof { node, signature }
    }

    pub(crate) fn from_secret(secret: [u8; 32]) -> Self {
        Self(SigningKey::from_bytes(&secret))
    }

    pub(crate) fn secret(&self) -> &[u8; 32] {
        self.0.as_bytes()
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ConnectProof {
    pub node: NodeId,
    pub signature: String,
}

pub(crate) fn connect_message(pool: PoolId, nonce: &Nonce, node: NodeId) -> Vec<u8> {
    [
        b"bucle-connect-v1\0".as_slice(),
        pool.as_bytes(),
        nonce,
        node.as_bytes(),
    ]
    .concat()
}
