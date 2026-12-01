use std::cmp::Ordering;
use std::net::SocketAddr;

use ed25519_dalek::{Signer, SigningKey};
use serde::{Deserialize, Serialize};

use crate::identity::{connect_message, encode_hex};
use crate::{ConnectProof, NodeId, Nonce, OwnerKey, PoolError, PoolId, Result, json};

const DOMAIN: &[u8] = b"bucle-membership-v1\0";

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Device {
    pub name: String,
    pub memory_bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Member {
    pub node: NodeId,
    pub name: String,
    pub devices: Vec<Device>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_addr: Option<SocketAddr>,
}

impl Member {
    fn validate(&self) -> Result<()> {
        validate_name(&self.name, "node")?;
        if self.devices.len() > 64 {
            return Err(PoolError::TooManyDevices(self.node));
        }
        for device in &self.devices {
            validate_name(&device.name, "device")?;
        }
        if let Some(addr) = self.link_addr {
            validate_link_addr(addr)?;
        }
        Ok(())
    }
}

pub fn validate_link_addr(addr: SocketAddr) -> Result<()> {
    let ip = addr.ip().to_canonical();
    if addr.port() == 0
        || ip.is_unspecified()
        || ip.is_multicast()
        || matches!(ip, std::net::IpAddr::V4(ip) if ip.is_broadcast())
    {
        return Err(PoolError::InvalidLinkAddress(addr));
    }
    Ok(())
}

fn validate_name(name: &str, kind: &'static str) -> Result<()> {
    if name.is_empty() || name.len() > 64 {
        return Err(PoolError::InvalidName(kind));
    }
    Ok(())
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Membership {
    pub version: u32,
    pub pool: PoolId,
    pub owner: OwnerKey,
    /// The node that holds the owner key; always a member.
    pub owner_node: NodeId,
    pub generation: u64,
    pub members: Vec<Member>,
}

impl Membership {
    fn validate(&self) -> Result<()> {
        if self.version != 1 {
            return Err(PoolError::MembershipVersion(self.version));
        }
        if self.members.len() > 1024 {
            return Err(PoolError::TooManyMembers);
        }
        for (left, right) in self.members.iter().zip(self.members.iter().skip(1)) {
            match left.node.cmp(&right.node) {
                Ordering::Less => {}
                Ordering::Equal => return Err(PoolError::DuplicateMember(left.node)),
                Ordering::Greater => return Err(PoolError::UnsortedMembers),
            }
        }
        for member in &self.members {
            member.validate()?;
        }
        if self
            .members
            .binary_search_by_key(&self.owner_node, |member| member.node)
            .is_err()
        {
            return Err(PoolError::OwnerNodeNotMember(self.owner_node));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SignedMembership {
    /// The exact JSON text covered by the signature.
    pub body: String,
    pub signature: String,
}

impl SignedMembership {
    pub(crate) fn sign(membership: &Membership, owner_key: &SigningKey) -> Result<Self> {
        let body = json(serde_json::to_string(membership), "membership body")?;
        let message = [DOMAIN, body.as_bytes()].concat();
        let signature = encode_hex(&owner_key.sign(&message).to_bytes());
        Ok(Self { body, signature })
    }

    /// Verify the signature against the owner named in this document.
    /// Use `verify_pinned` when an expected pool and owner are already known.
    pub fn verify(&self) -> Result<VerifiedMembership> {
        let membership: Membership = json(serde_json::from_str(&self.body), "membership body")?;
        let message = [DOMAIN, self.body.as_bytes()].concat();
        if !membership.owner.verify_signature(&message, &self.signature) {
            return Err(PoolError::MembershipSignature);
        }
        membership.validate()?;
        Ok(VerifiedMembership {
            membership,
            signed: self.clone(),
        })
    }

    pub fn verify_pinned(&self, pool: PoolId, owner: OwnerKey) -> Result<VerifiedMembership> {
        let verified = self.verify()?;
        require_pool(pool, verified.membership.pool)?;
        if verified.membership.owner != owner {
            return Err(PoolError::WrongOwner {
                expected: owner,
                found: verified.membership.owner,
            });
        }
        Ok(verified)
    }
}

pub(crate) fn require_pool(expected: PoolId, found: PoolId) -> Result<()> {
    if expected != found {
        return Err(PoolError::WrongPool { expected, found });
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct VerifiedMembership {
    membership: Membership,
    signed: SignedMembership,
}

impl VerifiedMembership {
    pub fn membership(&self) -> &Membership {
        &self.membership
    }

    pub fn signed(&self) -> &SignedMembership {
        &self.signed
    }

    pub fn member(&self, node: &NodeId) -> Option<&Member> {
        let members = &self.membership.members;
        let index = members
            .binary_search_by_key(node, |member| member.node)
            .ok()?;
        members.get(index)
    }

    pub fn authorize(&self, node: &NodeId) -> Result<&Member> {
        self.member(node).ok_or_else(|| self.not_member(node))
    }

    pub(crate) fn not_member(&self, node: &NodeId) -> PoolError {
        PoolError::NotMember {
            node: *node,
            pool: self.membership.pool,
            generation: self.membership.generation,
        }
    }

    pub fn authorize_connect(&self, proof: &ConnectProof, nonce: &Nonce) -> Result<&Member> {
        let message = connect_message(self.membership.pool, nonce, proof.node);
        if !proof.node.verify_signature(&message, &proof.signature) {
            return Err(PoolError::ConnectSignature);
        }
        self.authorize(&proof.node)
    }

    pub fn accept_update(&self, incoming: &SignedMembership) -> Result<Self> {
        let held = &self.membership;
        let verified = incoming.verify_pinned(held.pool, held.owner)?;
        match verified.membership.generation.cmp(&held.generation) {
            Ordering::Less => Err(PoolError::OlderGeneration {
                incoming: verified.membership.generation,
                held: held.generation,
            }),
            Ordering::Equal if incoming.body == self.signed.body => Ok(self.clone()),
            Ordering::Equal => Err(PoolError::GenerationConflict(held.generation)),
            Ordering::Greater => Ok(verified),
        }
    }
}
