//! Loading the cluster CA and node identity, and building the TLS pieces the
//! server and peer client need.
//!
//! The public listener uses server authentication only. The internal listener
//! requires a client certificate signed by the cluster CA, so possession of the
//! CA-signed identity is the cluster credential. There is no shared secret.

use std::sync::Arc;

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};

/// The PEM material loaded from disk.
#[derive(Clone)]
pub struct TlsFiles {
    pub ca_pem: Vec<u8>,
    pub cert_pem: Vec<u8>,
    pub key_pem: Vec<u8>,
}

impl TlsFiles {
    /// Load `--tls-ca`, `--tls-cert` and `--tls-key`.
    pub fn load(
        ca: impl AsRef<std::path::Path>,
        cert: impl AsRef<std::path::Path>,
        key: impl AsRef<std::path::Path>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            ca_pem: std::fs::read(ca)?,
            cert_pem: std::fs::read(cert)?,
            key_pem: std::fs::read(key)?,
        })
    }

    /// A client that trusts the cluster CA and presents this node's identity.
    pub fn peer_client(&self) -> Result<reqwest::Client, reqwest::Error> {
        let identity =
            reqwest::Identity::from_pem(&[self.cert_pem.clone(), self.key_pem.clone()].concat())?;
        let ca = reqwest::Certificate::from_pem(&self.ca_pem)?;
        reqwest::Client::builder()
            .no_proxy()
            .use_rustls_tls()
            .tls_built_in_root_certs(false)
            .add_root_certificate(ca)
            .identity(identity)
            .build()
    }

    /// A server config. `require_client` adds the client-certificate verifier
    /// rooted at the cluster CA.
    pub fn server_config(
        &self,
        require_client: bool,
    ) -> Result<Arc<rustls::ServerConfig>, Box<dyn std::error::Error>> {
        let certs: Vec<CertificateDer<'static>> =
            CertificateDer::pem_slice_iter(self.cert_pem.as_slice()).collect::<Result<_, _>>()?;
        let key = PrivateKeyDer::from_pem_slice(self.key_pem.as_slice())?;

        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let builder = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()?;
        let builder = if require_client {
            let mut roots = rustls::RootCertStore::empty();
            for cert in CertificateDer::pem_slice_iter(self.ca_pem.as_slice()) {
                roots.add(cert?)?;
            }
            let verifier =
                rustls::server::WebPkiClientVerifier::builder(Arc::new(roots)).build()?;
            builder.with_client_cert_verifier(verifier)
        } else {
            builder.with_no_client_auth()
        };

        let mut config = builder.with_single_cert(certs, key)?;
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        Ok(Arc::new(config))
    }
}
