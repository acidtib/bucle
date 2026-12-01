use std::sync::Arc;

use ed25519_dalek::SigningKey;
use ed25519_dalek::pkcs8::EncodePrivateKey;
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use rustls::client::Resumption;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{WebPkiSupportedAlgorithms, verify_tls12_signature, verify_tls13_signature};
use rustls::pki_types::{CertificateDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
use rustls::{CertificateError, DigitallySignedStruct, DistinguishedName, Error, SignatureScheme};
use x509_parser::oid_registry::OID_SIG_ED25519;
use x509_parser::prelude::{FromDer, X509Certificate};

use super::{ALPN, LinkError, Result, SharedPool};
use crate::{NodeId, NodeIdentity};

pub(super) struct Credentials {
    pub(super) certificate: CertificateDer<'static>,
    key: PrivatePkcs8KeyDer<'static>,
}

impl Credentials {
    pub(super) fn new(identity: &NodeIdentity) -> Result<Self> {
        let encoded = SigningKey::from_bytes(identity.secret())
            .to_pkcs8_der()
            .map_err(LinkError::configuration)?;
        let key = PrivatePkcs8KeyDer::from(encoded.as_bytes().to_vec());
        let pair = rcgen::KeyPair::from_pkcs8_der_and_sign_algo(&key, &rcgen::PKCS_ED25519)
            .map_err(LinkError::configuration)?;
        let certificate = rcgen::CertificateParams::default()
            .self_signed(&pair)
            .map_err(LinkError::configuration)?;
        Ok(Self {
            certificate: certificate.der().clone(),
            key,
        })
    }

    pub(super) fn server_config(&self, pool: &SharedPool) -> Result<quinn::ServerConfig> {
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let verifier = Verifier {
            pool: pool.clone(),
            algorithms: provider.signature_verification_algorithms,
            expected: None,
        };
        let mut config = rustls::ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(LinkError::configuration)?
            .with_client_cert_verifier(Arc::new(verifier))
            .with_single_cert(vec![self.certificate.clone()], self.key.clone_key().into())
            .map_err(LinkError::configuration)?;
        config.alpn_protocols = vec![ALPN.to_vec()];
        config.send_tls13_tickets = 0;
        let config = QuicServerConfig::try_from(config).map_err(LinkError::configuration)?;
        Ok(quinn::ServerConfig::with_crypto(Arc::new(config)))
    }

    pub(super) fn client_config(
        &self,
        pool: &SharedPool,
        expected: NodeId,
    ) -> Result<quinn::ClientConfig> {
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let verifier = Verifier {
            pool: pool.clone(),
            algorithms: provider.signature_verification_algorithms,
            expected: Some(expected),
        };
        let mut config = rustls::ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(LinkError::configuration)?
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(verifier))
            .with_client_auth_cert(vec![self.certificate.clone()], self.key.clone_key().into())
            .map_err(LinkError::configuration)?;
        config.alpn_protocols = vec![ALPN.to_vec()];
        config.enable_sni = false;
        config.resumption = Resumption::disabled();
        let config = QuicClientConfig::try_from(config).map_err(LinkError::configuration)?;
        Ok(quinn::ClientConfig::new(Arc::new(config)))
    }
}

pub(super) fn peer_id(certificate: &CertificateDer<'_>) -> std::result::Result<NodeId, Error> {
    let (_, node) = parse_peer(certificate)?;
    Ok(node)
}

fn parse_peer<'a>(
    der: &'a CertificateDer<'_>,
) -> std::result::Result<(X509Certificate<'a>, NodeId), Error> {
    let invalid = || Error::InvalidCertificate(CertificateError::BadEncoding);
    let (remaining, certificate) =
        X509Certificate::from_der(der.as_ref()).map_err(|_| invalid())?;
    let public_key = certificate.public_key();
    if !remaining.is_empty()
        || public_key.algorithm.algorithm != OID_SIG_ED25519
        || public_key.algorithm.parameters.is_some()
        || public_key.subject_public_key.unused_bits != 0
    {
        return Err(invalid());
    }
    let bytes = public_key.subject_public_key.data.as_ref();
    let node =
        NodeId::from_bytes(bytes.try_into().map_err(|_| invalid())?).map_err(|_| invalid())?;
    Ok((certificate, node))
}

#[derive(Debug)]
struct Verifier {
    pool: SharedPool,
    algorithms: WebPkiSupportedAlgorithms,
    expected: Option<NodeId>,
}

impl Verifier {
    fn verify_certificate(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> std::result::Result<(), Error> {
        let (certificate, node) = parse_peer(end_entity)?;
        if !intermediates.is_empty()
            || certificate.issuer() != certificate.subject()
            || certificate.signature_algorithm.algorithm != OID_SIG_ED25519
            || certificate.signature_algorithm.parameters.is_some()
            || certificate.signature_algorithm != certificate.tbs_certificate.signature
            || certificate.signature_value.unused_bits != 0
        {
            return Err(Error::InvalidCertificate(CertificateError::BadEncoding));
        }
        let now = now.as_secs() as i64;
        let validity = certificate.validity();
        if now < validity.not_before.timestamp() {
            return Err(Error::InvalidCertificate(CertificateError::NotValidYet));
        }
        if now > validity.not_after.timestamp() {
            return Err(Error::InvalidCertificate(CertificateError::Expired));
        }
        certificate
            .verify_signature(None)
            .map_err(|_| Error::InvalidCertificate(CertificateError::BadSignature))?;
        if let Some(expected) = self.expected
            && node != expected
        {
            return Err(Error::General(format!(
                "expected node {expected}, found {node}"
            )));
        }
        self.pool
            .authorize(node)
            .map_err(|error| Error::General(error.to_string()))
    }
}

impl ServerCertVerifier for Verifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, Error> {
        self.verify_certificate(end_entity, intermediates, now)?;
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        certificate: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, Error> {
        verify_tls12_signature(message, certificate, signature, &self.algorithms)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        certificate: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, Error> {
        verify_tls13_signature(message, certificate, signature, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ED25519]
    }
}

impl ClientCertVerifier for Verifier {
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: UnixTime,
    ) -> std::result::Result<ClientCertVerified, Error> {
        self.verify_certificate(end_entity, intermediates, now)?;
        Ok(ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        certificate: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, Error> {
        ServerCertVerifier::verify_tls12_signature(self, message, certificate, signature)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        certificate: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, Error> {
        ServerCertVerifier::verify_tls13_signature(self, message, certificate, signature)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        ServerCertVerifier::supported_verify_schemes(self)
    }
}
