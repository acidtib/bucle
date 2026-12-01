use std::collections::HashSet;
use std::net::SocketAddr;

use ed25519_dalek::SigningKey;
use serde::{Deserialize, Serialize};

use crate::identity::random_bytes;
use crate::membership::require_pool;
use crate::token::validate_address;
use crate::{
    Device, JoinRequest, JoinToken, Member, Membership, NodeId, NodeIdentity, Nonce, OwnerKey,
    PoolError, PoolId, Result, SignedMembership, TokenId, TokenRecord, VerifiedMembership, json,
};

pub struct OwnerState {
    owner_key: SigningKey,
    membership: VerifiedMembership,
    tokens: Vec<TokenRecord>,
    addr: String,
}

impl OwnerState {
    pub fn create(
        node: &NodeIdentity,
        name: impl Into<String>,
        devices: Vec<Device>,
        addr: impl Into<String>,
    ) -> Result<Self> {
        let addr = addr.into();
        validate_address(&addr)?;
        let owner_key = SigningKey::from_bytes(&random_bytes()?);
        let owner_node = node.id();
        let membership = Membership {
            version: 1,
            pool: PoolId::generate()?,
            owner: OwnerKey::from_signing_key(&owner_key),
            owner_node,
            generation: 1,
            members: vec![Member {
                node: owner_node,
                name: name.into(),
                devices,
                link_addr: None,
            }],
        };
        let membership = SignedMembership::sign(&membership, &owner_key)?.verify()?;
        Ok(Self {
            owner_key,
            membership,
            tokens: Vec::new(),
            addr,
        })
    }

    pub fn membership(&self) -> &VerifiedMembership {
        &self.membership
    }

    pub fn addr(&self) -> &str {
        &self.addr
    }

    fn owner_node(&self) -> NodeId {
        self.membership.membership().owner_node
    }

    pub fn issue_token(&mut self, now: u64, ttl_secs: u64, uses: u32) -> Result<JoinToken> {
        if ttl_secs == 0 || uses == 0 {
            return Err(PoolError::InvalidTokenLimits);
        }
        let expires_at = now
            .checked_add(ttl_secs)
            .ok_or(PoolError::TokenExpiryOverflow)?;
        let token = JoinToken {
            pool: self.membership.membership().pool,
            owner: self.membership.membership().owner,
            addr: self.addr.clone(),
            id: TokenId::generate()?,
            secret: random_bytes()?,
            expires_at,
        };
        self.tokens
            .retain(|record| record.uses_left > 0 && now < record.expires_at);
        self.tokens.push(TokenRecord {
            id: token.id,
            secret: token.secret,
            expires_at,
            uses_left: uses,
            revoked: false,
        });
        Ok(token)
    }

    pub fn revoke_token(&mut self, id: &TokenId) -> Result<()> {
        let record = self
            .tokens
            .iter_mut()
            .find(|record| record.id == *id)
            .ok_or(PoolError::UnknownToken(*id))?;
        record.revoked = true;
        Ok(())
    }

    /// Authenticate a request against a challenge issued for this attempt.
    /// The caller must generate a fresh nonce for each attempt and never reuse a challenge.
    pub fn admit(
        &mut self,
        request: &JoinRequest,
        expected_nonce: &Nonce,
        now: u64,
    ) -> Result<SignedMembership> {
        self.admit_with_node(request, expected_nonce, now)
            .map(|(membership, _)| membership)
    }

    pub(crate) fn admit_with_node(
        &mut self,
        request: &JoinRequest,
        expected_nonce: &Nonce,
        now: u64,
    ) -> Result<(SignedMembership, NodeId)> {
        let body = request.parse_body()?;
        require_pool(self.membership.membership().pool, body.pool)?;
        if body.nonce != *expected_nonce {
            return Err(PoolError::WrongNonce);
        }
        let record = self
            .tokens
            .iter_mut()
            .find(|record| record.id == body.token)
            .ok_or(PoolError::UnknownToken(body.token))?;
        if record.revoked {
            return Err(PoolError::RevokedToken(record.id));
        }
        if now >= record.expires_at {
            return Err(PoolError::ExpiredToken(record.expires_at));
        }
        if record.uses_left == 0 {
            return Err(PoolError::UsedToken);
        }
        request.authenticate(&record.secret, body.node)?;

        let mut member = Member {
            node: body.node,
            name: body.name,
            devices: body.devices,
            link_addr: None,
        };
        let mut membership = self.membership.membership().clone();
        if let Some(existing) = membership
            .members
            .iter_mut()
            .find(|old| old.node == member.node)
        {
            member.link_addr = existing.link_addr;
            *existing = member;
        } else {
            membership.members.push(member);
            membership
                .members
                .sort_unstable_by_key(|member| member.node);
        }
        let membership = sign_next(membership, &self.owner_key)?;

        record.uses_left -= 1;
        self.membership = membership;
        Ok((self.membership.signed().clone(), body.node))
    }

    pub fn revoke_member(&mut self, node: &NodeId) -> Result<SignedMembership> {
        if *node == self.owner_node() {
            return Err(PoolError::RevokeOwner);
        }
        self.membership.authorize(node)?;
        let mut membership = self.membership.membership().clone();
        membership.members.retain(|member| member.node != *node);
        self.membership = sign_next(membership, &self.owner_key)?;
        Ok(self.membership.signed().clone())
    }

    pub fn record_link_addr(&mut self, node: NodeId, addr: SocketAddr) -> Result<bool> {
        let current = self.membership.authorize(&node)?;
        if current.link_addr == Some(addr) {
            return Ok(false);
        }
        let mut membership = self.membership.membership().clone();
        let member = membership
            .members
            .iter_mut()
            .find(|member| member.node == node)
            .ok_or_else(|| self.membership.not_member(&node))?;
        member.link_addr = Some(addr);
        self.membership = sign_next(membership, &self.owner_key)?;
        Ok(true)
    }

    pub fn rename(&mut self, node: &NodeId, name: impl Into<String>) -> Result<SignedMembership> {
        let mut membership = self.membership.membership().clone();
        let Some(member) = membership
            .members
            .iter_mut()
            .find(|member| member.node == *node)
        else {
            return Err(self.membership.not_member(node));
        };
        member.name = name.into();
        self.membership = sign_next(membership, &self.owner_key)?;
        Ok(self.membership.signed().clone())
    }

    pub(crate) fn encode_for_store(&self) -> Result<Vec<u8>> {
        let file = OwnerFile {
            owner_secret: self.owner_key.to_bytes(),
            membership: self.membership.signed().clone(),
            tokens: self.tokens.clone(),
            addr: self.addr.clone(),
        };
        json(serde_json::to_vec(&file), "owner state")
    }

    pub(crate) fn decode_from_store(bytes: &[u8]) -> Result<Self> {
        let file: OwnerFile = json(serde_json::from_slice(bytes), "owner state")?;
        let membership = file.membership.verify()?;
        let owner_key = SigningKey::from_bytes(&file.owner_secret);
        if membership.membership().owner != OwnerKey::from_signing_key(&owner_key) {
            return Err(PoolError::StoredOwnerKey);
        }
        validate_address(&file.addr)?;
        let mut ids = HashSet::new();
        for token in &file.tokens {
            if !ids.insert(token.id) {
                return Err(PoolError::DuplicateToken(token.id));
            }
        }
        Ok(Self {
            owner_key,
            membership,
            tokens: file.tokens,
            addr: file.addr,
        })
    }
}

fn sign_next(mut membership: Membership, owner_key: &SigningKey) -> Result<VerifiedMembership> {
    membership.generation = membership
        .generation
        .checked_add(1)
        .ok_or(PoolError::GenerationOverflow)?;
    SignedMembership::sign(&membership, owner_key)?.verify()
}

#[derive(Deserialize, Serialize)]
struct OwnerFile {
    owner_secret: [u8; 32],
    membership: SignedMembership,
    tokens: Vec<TokenRecord>,
    addr: String,
}
