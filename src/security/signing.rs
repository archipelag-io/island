//! Cargo image signature verification (cosign format, checked in-process).
//!
//! A container Cargo is identified by its image digest, which the Coordinator
//! pins and the Island checks after the pull. A signature adds the question
//! of *who* approved those bytes: the image must carry a cosign signature,
//! made with a trusted key, over exactly that digest.
//!
//! The check runs in the Island itself, so no `cosign` binary is needed:
//!
//! 1. Fetch the signature manifest cosign stores next to the image, the tag
//!    `sha256-<hex>.sig` in the same repository.
//! 2. For each simple-signing layer, fetch the payload, check that its
//!    SHA-256 matches the layer digest, and that the payload names the
//!    expected image digest.
//! 3. Check the layer's ECDSA P-256 signature over the payload against each
//!    trusted key.
//!
//! This is the format `cosign sign --key ...` writes (with the new bundle
//! format turned off). Keyless (Fulcio certificate) signatures and Rekor
//! inclusion are not checked: trust comes from the keys alone.
//!
//! ## When a signature is required
//!
//! The Coordinator decides per Job (`signature_required` in the assignment).
//! An Island only advertises [`SIGNED_CONTAINER_RUNTIME`] when it has Docker,
//! verification is enabled and it holds at least one trusted key, so the
//! Coordinator never sends a signed Cargo to an Island that cannot check it.
//! An operator may also require signatures for every container Job with
//! `require_signature = true`.
//!
//! ## Trusted keys
//!
//! Keys come from the config file (`[[signing.trusted_keys]]`), from keys
//! compiled into this binary ([`BUNDLED_KEYS`]), and from the Coordinator's
//! `/api/v1/signing-keys` endpoint (or `keys_url`), fetched at startup.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::RwLock;
use std::time::Duration;

use anyhow::{Context, Result};
use base64::Engine;
use futures_util::StreamExt;
use oci_distribution::client::{ClientConfig, ClientProtocol};
use oci_distribution::secrets::RegistryAuth;
use oci_distribution::{Client, Reference, RegistryOperation};
use ring::signature::{UnparsedPublicKey, ECDSA_P256_SHA256_ASN1};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::fs;
use tracing::{debug, info, warn};

/// Runtime tag an Island advertises when it can verify signed container Cargos.
pub const SIGNED_CONTAINER_RUNTIME: &str = "container-signed";

/// Capability tag of Islands that pull a pinned container digest by digest.
pub const DIGEST_CONTAINER_RUNTIME: &str = "container-digest";

/// Prefix of the error an Island reports when a Cargo fails verification. The
/// Coordinator recognises it: the Cargo is at fault, not the Island.
pub const CARGO_VERIFICATION_FAILED: &str = "Cargo verification failed";

/// Public keys compiled into this binary, as `(key_id, PEM)`. A key here
/// cannot be swapped by whoever controls the Coordinator. Empty until the
/// Archipelag.io Cargo signing key is published.
const BUNDLED_KEYS: &[(&str, &str)] = &[];

const SIMPLESIGNING_MEDIA_TYPE: &str = "application/vnd.dev.cosign.simplesigning.v1+json";
const SIGNATURE_ANNOTATION: &str = "dev.cosignproject.cosign/signature";
const COSIGN_PAYLOAD_TYPE: &str = "cosign container image signature";

/// Signature layers looked at per image, and the largest payload accepted.
const MAX_SIGNATURE_LAYERS: usize = 16;
const MAX_PAYLOAD_BYTES: i64 = 64 * 1024;

/// How long fetching signatures may take, and fetching keys.
const FETCH_TIMEOUT: Duration = Duration::from_secs(30);
const KEY_FETCH_TIMEOUT: Duration = Duration::from_secs(10);

/// How often the Coordinator's keys are fetched again.
pub const KEY_REFRESH_INTERVAL: Duration = Duration::from_secs(3600);

/// DER prefix of a P-256 SubjectPublicKeyInfo, up to the 65-byte point.
const P256_SPKI_PREFIX: [u8; 26] = [
    0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x08, 0x2a,
    0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00,
];

/// Configuration for signature verification
#[derive(Debug, Clone, Deserialize)]
pub struct SigningConfig {
    /// Verify signatures when asked to, and offer to run signed Cargos
    /// (default: true)
    #[serde(default = "default_enabled")]
    pub enabled: bool,

    /// Require a valid signature for every container Job, not only the ones
    /// the Coordinator marks as signed
    #[serde(default)]
    pub require_signature: bool,

    /// Trusted public keys, in addition to the Coordinator's
    #[serde(default)]
    pub trusted_keys: Vec<TrustedKey>,

    /// Trust the keys the Coordinator publishes (default: true). Set to false
    /// to rely only on keys bundled with the Island and `trusted_keys`, so
    /// that a compromised Coordinator cannot add a key.
    #[serde(default = "default_enabled")]
    pub trust_coordinator_keys: bool,

    /// Where to fetch trusted keys (default: `<api_url>/api/v1/signing-keys`)
    pub keys_url: Option<String>,

    /// With `require_signature`, registries whose images may still run
    /// unsigned (development only). Never applies to a Job the Coordinator
    /// marks as signed.
    #[serde(default)]
    pub unsigned_allowed_registries: Vec<String>,

    /// File to cache the Coordinator's keys in, for starts while it is away
    /// (default: `~/.island/signing-keys.json`)
    pub key_cache_path: Option<PathBuf>,
}

impl Default for SigningConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            require_signature: false,
            trusted_keys: vec![],
            trust_coordinator_keys: true,
            keys_url: None,
            unsigned_allowed_registries: vec![],
            key_cache_path: None,
        }
    }
}

fn default_enabled() -> bool {
    true
}

/// A trusted public key for signature verification
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TrustedKey {
    /// Unique identifier for this key
    pub key_id: String,

    /// PEM-encoded public key
    pub public_key: String,

    /// Key algorithm; only `ecdsa-p256` (what `cosign generate-key-pair`
    /// makes) is supported
    #[serde(default = "default_algorithm")]
    pub algorithm: String,

    /// Key issuer (archipelag, github-actions, etc.)
    pub issuer: Option<String>,
}

fn default_algorithm() -> String {
    "ecdsa-p256".to_string()
}

/// A trusted key, decoded and ready to verify with.
#[derive(Debug, Clone)]
struct ParsedKey {
    key_id: String,
    issuer: Option<String>,
    /// Uncompressed SEC1 point (65 bytes)
    point: Vec<u8>,
}

impl ParsedKey {
    fn from_trusted(key: &TrustedKey) -> Result<Self> {
        if key.algorithm != "ecdsa-p256" {
            anyhow::bail!("unsupported algorithm {}", key.algorithm);
        }
        Ok(Self {
            key_id: key.key_id.clone(),
            issuer: key.issuer.clone(),
            point: parse_p256_public_key_pem(&key.public_key)?,
        })
    }
}

/// Decode a PEM `PUBLIC KEY` holding a P-256 key to its SEC1 point.
fn parse_p256_public_key_pem(pem: &str) -> Result<Vec<u8>> {
    // Keys may arrive with literal "\n" sequences (TOML or JSON written by hand)
    let pem = pem.replace("\\n", "\n");
    let body: String = pem
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("-----"))
        .collect();
    let der = base64::engine::general_purpose::STANDARD
        .decode(body.as_bytes())
        .context("public key is not valid base64")?;

    if der.len() != P256_SPKI_PREFIX.len() + 65
        || der[..P256_SPKI_PREFIX.len()] != P256_SPKI_PREFIX
        || der[P256_SPKI_PREFIX.len()] != 0x04
    {
        anyhow::bail!("public key is not an uncompressed ECDSA P-256 key");
    }
    Ok(der[P256_SPKI_PREFIX.len()..].to_vec())
}

/// Result of signature verification
#[derive(Debug, Clone)]
pub enum SignatureResult {
    /// Signature is valid
    Valid {
        /// Key ID that verified the signature
        key_id: String,
        /// Key issuer
        issuer: Option<String>,
    },
    /// No signature was required for this Job
    Skipped,
}

/// Signature verification errors
#[derive(Debug, thiserror::Error)]
pub enum SignatureError {
    #[error("signature verification is disabled on this Island")]
    Disabled,

    #[error("no trusted signing keys on this Island")]
    NoTrustedKeys,

    #[error("a signed Cargo needs a pinned image digest: {0}")]
    DigestRequired(String),

    #[error("invalid image digest: {0}")]
    InvalidDigest(String),

    #[error("invalid image reference: {0}")]
    InvalidImageRef(String),

    #[error("no signature found for {0}: {1}")]
    NotSigned(String, String),

    #[error("signature for {0} does not verify with any trusted key")]
    VerificationFailed(String),
}

/// One cosign simple-signing layer: the signed payload and its signature.
#[derive(Debug, Clone)]
pub struct SignatureLayer {
    pub payload: Vec<u8>,
    pub signature_b64: String,
}

#[derive(Deserialize)]
struct SimpleSigning {
    critical: Critical,
}

#[derive(Deserialize)]
struct Critical {
    image: CriticalImage,
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
struct CriticalImage {
    #[serde(rename = "docker-manifest-digest")]
    docker_manifest_digest: String,
}

/// Verifies container image signatures
pub struct SignatureVerifier {
    config: SigningConfig,
    /// Keys bundled with the binary or named in the config, by key_id
    static_keys: HashMap<String, ParsedKey>,
    /// The Coordinator's keys, replaced on every successful refresh so a key
    /// it revokes is dropped
    coordinator_keys: RwLock<HashMap<String, ParsedKey>>,
}

impl SignatureVerifier {
    /// Create a verifier with the bundled keys and the config's keys
    pub fn new(config: SigningConfig) -> Self {
        let mut verifier = Self {
            config,
            static_keys: HashMap::new(),
            coordinator_keys: RwLock::new(HashMap::new()),
        };

        for (key_id, pem) in BUNDLED_KEYS {
            verifier.add_key_logged(&TrustedKey {
                key_id: key_id.to_string(),
                public_key: pem.to_string(),
                algorithm: default_algorithm(),
                issuer: Some("archipelag".to_string()),
            });
        }
        for key in verifier.config.trusted_keys.clone() {
            verifier.add_key_logged(&key);
        }

        verifier
    }

    /// Create a verifier with verification disabled
    #[allow(dead_code)]
    pub fn disabled() -> Self {
        Self::new(SigningConfig {
            enabled: false,
            ..Default::default()
        })
    }

    /// Add a bundled or configured key. A key_id already in use is refused,
    /// so no source can replace another's key under the same name.
    pub fn add_key(&mut self, key: &TrustedKey) -> Result<()> {
        if self.static_keys.contains_key(&key.key_id) {
            anyhow::bail!("signing key {} is already trusted", key.key_id);
        }
        let parsed = ParsedKey::from_trusted(key)
            .with_context(|| format!("signing key {} not usable", key.key_id))?;
        self.static_keys.insert(parsed.key_id.clone(), parsed);
        Ok(())
    }

    fn add_key_logged(&mut self, key: &TrustedKey) {
        if let Err(e) = self.add_key(key) {
            warn!("Skipping trusted key: {:#}", e);
        }
    }

    /// Replace the Coordinator's keys. Keys whose id is taken by a bundled or
    /// configured key, repeated ids and unusable keys are skipped.
    fn set_coordinator_keys(&self, keys: &[TrustedKey]) -> usize {
        let mut map = HashMap::new();
        for key in keys {
            if self.static_keys.contains_key(&key.key_id) || map.contains_key(&key.key_id) {
                warn!(
                    "Skipping Coordinator signing key {}: id already trusted",
                    key.key_id
                );
                continue;
            }
            match ParsedKey::from_trusted(key) {
                Ok(parsed) => {
                    map.insert(parsed.key_id.clone(), parsed);
                }
                Err(e) => warn!("Skipping Coordinator signing key {}: {:#}", key.key_id, e),
            }
        }
        let count = map.len();
        *self
            .coordinator_keys
            .write()
            .unwrap_or_else(|e| e.into_inner()) = map;
        count
    }

    /// Whether keys from the Coordinator are trusted at all
    pub fn trusts_coordinator_keys(&self) -> bool {
        self.config.enabled && self.config.trust_coordinator_keys
    }

    /// Fetch the Coordinator's trusted keys from `keys_url`, or from
    /// `default_url` when the config names none, replace the ones held, and
    /// cache them. On failure the keys held stay.
    pub async fn load_keys_from_coordinator(&self, default_url: Option<&str>) -> Result<usize> {
        if !self.trusts_coordinator_keys() {
            return Ok(0);
        }
        let Some(url) = self
            .config
            .keys_url
            .clone()
            .or_else(|| default_url.map(str::to_string))
        else {
            debug!("No Coordinator to fetch signing keys from");
            return Ok(0);
        };

        debug!("Fetching trusted signing keys from {}", url);
        let client = reqwest::Client::builder()
            .timeout(KEY_FETCH_TIMEOUT)
            .user_agent(concat!("island/", env!("CARGO_PKG_VERSION")))
            .build()
            .context("Failed to build HTTP client")?;
        let response = client
            .get(&url)
            .send()
            .await
            .context("Failed to fetch signing keys")?;
        if !response.status().is_success() {
            anyhow::bail!("signing keys: HTTP {} from {}", response.status(), url);
        }
        let keys: Vec<TrustedKey> = response
            .json()
            .await
            .context("Failed to parse signing keys")?;

        let count = self.set_coordinator_keys(&keys);
        debug!("Holding {} signing keys from the Coordinator", count);

        // Cache only what the Coordinator sent, so a key it revoked does not
        // come back from the cache on the next offline start
        if let Some(cache_path) = self.cache_path() {
            if let Err(e) = cache_keys(&cache_path, &keys).await {
                warn!("Failed to cache signing keys: {}", e);
            }
        }

        Ok(count)
    }

    /// Load the Coordinator's keys from the cache (startup, before the first
    /// fetch)
    pub async fn load_keys_from_cache(&self) -> Result<usize> {
        if !self.trusts_coordinator_keys() {
            return Ok(0);
        }
        let Some(cache_path) = self.cache_path() else {
            return Ok(0);
        };
        if !cache_path.exists() {
            return Ok(0);
        }

        let json = fs::read_to_string(&cache_path).await?;
        let keys: Vec<TrustedKey> = serde_json::from_str(&json)?;
        let count = self.set_coordinator_keys(&keys);
        info!("Loaded {} cached signing keys from {:?}", count, cache_path);
        Ok(count)
    }

    /// `key_cache_path`, or `~/.island/signing-keys.json`
    fn cache_path(&self) -> Option<PathBuf> {
        self.config
            .key_cache_path
            .clone()
            .or_else(|| dirs::home_dir().map(|home| home.join(".island").join("signing-keys.json")))
    }

    /// All keys trusted right now
    fn trusted_keys(&self) -> Vec<ParsedKey> {
        let coordinator = self
            .coordinator_keys
            .read()
            .unwrap_or_else(|e| e.into_inner());
        self.static_keys
            .values()
            .chain(coordinator.values())
            .cloned()
            .collect()
    }

    /// Verify the signature of a container image, when one is required.
    ///
    /// A signature is required when the Coordinator asks for it
    /// (`required_by_coordinator`) or the operator set `require_signature`.
    /// The signature must cover `digest` (normalized, see
    /// [`normalize_digest`]), the digest the image is then pulled and run by.
    pub async fn verify(
        &self,
        image: &str,
        digest: Option<&str>,
        required_by_coordinator: bool,
    ) -> Result<SignatureResult, SignatureError> {
        if !self.is_required(image, required_by_coordinator) {
            return Ok(SignatureResult::Skipped);
        }
        if !self.config.enabled {
            return Err(SignatureError::Disabled);
        }
        let digest = digest
            .filter(|d| !d.is_empty())
            .ok_or_else(|| SignatureError::DigestRequired(image.to_string()))?;
        let digest = normalize_digest(digest)?;
        let keys = self.trusted_keys();
        if keys.is_empty() {
            return Err(SignatureError::NoTrustedKeys);
        }

        let layers = tokio::time::timeout(FETCH_TIMEOUT, fetch_signature_layers(image, &digest))
            .await
            .map_err(|_| {
                SignatureError::NotSigned(image.to_string(), "registry timed out".to_string())
            })??;

        let refs: Vec<&ParsedKey> = keys.iter().collect();
        let key = verify_layers(&layers, &digest, &refs)
            .ok_or_else(|| SignatureError::VerificationFailed(image.to_string()))?;

        Ok(SignatureResult::Valid {
            key_id: key.key_id.clone(),
            issuer: key.issuer.clone(),
        })
    }

    fn is_required(&self, image: &str, required_by_coordinator: bool) -> bool {
        required_by_coordinator
            || (self.config.require_signature && !self.is_allowed_unsigned(image))
    }

    /// Whether an image is from a registry (or repository prefix) allowed to
    /// run unsigned. Matches whole path segments: `localhost:5000` covers
    /// `localhost:5000/x` but not `localhost:50001/x`.
    fn is_allowed_unsigned(&self, image_ref: &str) -> bool {
        self.config
            .unsigned_allowed_registries
            .iter()
            .map(|r| r.trim_end_matches('/'))
            .filter(|r| !r.is_empty())
            .any(|registry| {
                image_ref
                    .strip_prefix(registry)
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with(['/', ':', '@']))
            })
    }

    /// Whether this Island can verify signed Cargos, and so may advertise
    /// [`SIGNED_CONTAINER_RUNTIME`]
    pub fn can_verify(&self) -> bool {
        self.config.enabled && self.key_count() > 0
    }

    /// Get the number of trusted keys
    pub fn key_count(&self) -> usize {
        self.static_keys.len()
            + self
                .coordinator_keys
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .len()
    }

    /// Check if verification is enabled
    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }
}

async fn cache_keys(path: &PathBuf, keys: &[TrustedKey]) -> Result<()> {
    let json = serde_json::to_string_pretty(keys)?;
    fs::write(path, json).await?;
    debug!("Cached {} signing keys to {:?}", keys.len(), path);
    Ok(())
}

/// `sha256:<64 hex>`, lower case; a bare hex digest gets the prefix.
pub fn normalize_digest(digest: &str) -> Result<String, SignatureError> {
    let hex_part = digest.strip_prefix("sha256:").unwrap_or(digest);
    if hex_part.len() != 64 || !hex_part.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(SignatureError::InvalidDigest(digest.to_string()));
    }
    Ok(format!("sha256:{}", hex_part.to_ascii_lowercase()))
}

/// The first key that verifies a layer naming `digest`, if any.
fn verify_layers<'a>(
    layers: &[SignatureLayer],
    digest: &str,
    keys: &[&'a ParsedKey],
) -> Option<&'a ParsedKey> {
    for layer in layers {
        let Ok(payload) = serde_json::from_slice::<SimpleSigning>(&layer.payload) else {
            debug!("Skipping signature layer: payload is not simple signing");
            continue;
        };
        if payload.critical.kind != COSIGN_PAYLOAD_TYPE
            || !payload
                .critical
                .image
                .docker_manifest_digest
                .eq_ignore_ascii_case(digest)
        {
            debug!("Skipping signature layer for another image or type");
            continue;
        }
        let Ok(signature) =
            base64::engine::general_purpose::STANDARD.decode(layer.signature_b64.trim())
        else {
            debug!("Skipping signature layer: signature is not base64");
            continue;
        };
        for key in keys {
            let public_key = UnparsedPublicKey::new(&ECDSA_P256_SHA256_ASN1, &key.point);
            if public_key.verify(&layer.payload, &signature).is_ok() {
                return Some(key);
            }
        }
    }
    None
}

/// Fetch the cosign signature layers stored for `image` at `digest`.
async fn fetch_signature_layers(
    image: &str,
    digest: &str,
) -> Result<Vec<SignatureLayer>, SignatureError> {
    fetch_signature_layers_with(image, digest, ClientProtocol::Https).await
}

async fn fetch_signature_layers_with(
    image: &str,
    digest: &str,
    protocol: ClientProtocol,
) -> Result<Vec<SignatureLayer>, SignatureError> {
    let reference: Reference = image
        .parse()
        .map_err(|e| SignatureError::InvalidImageRef(format!("{}: {}", image, e)))?;
    let sig_ref = Reference::with_tag(
        reference.registry().to_string(),
        reference.repository().to_string(),
        format!("{}.sig", digest.replace(':', "-")),
    );
    let not_signed = |e: &dyn std::fmt::Display| {
        SignatureError::NotSigned(format!("{}@{}", image, digest), e.to_string())
    };

    let client = Client::new(ClientConfig {
        protocol,
        ..Default::default()
    });
    let auth = RegistryAuth::Anonymous;
    // Registries such as GHCR hand out anonymous pull tokens; others need none
    if let Err(e) = client.auth(&sig_ref, &auth, RegistryOperation::Pull).await {
        debug!("Anonymous registry auth for {}: {}", sig_ref, e);
    }

    let (manifest, _) = client
        .pull_image_manifest(&sig_ref, &auth)
        .await
        .map_err(|e| not_signed(&e))?;

    let mut layers = Vec::new();
    for descriptor in manifest
        .layers
        .iter()
        .filter(|l| l.media_type == SIMPLESIGNING_MEDIA_TYPE)
        .take(MAX_SIGNATURE_LAYERS)
    {
        let Some(signature_b64) = descriptor
            .annotations
            .as_ref()
            .and_then(|a| a.get(SIGNATURE_ANNOTATION))
        else {
            continue;
        };
        if descriptor.size > MAX_PAYLOAD_BYTES {
            debug!(
                "Skipping oversized signature payload ({} bytes)",
                descriptor.size
            );
            continue;
        }

        // The registry could send more than the manifest declared: stop early
        let mut payload = Vec::new();
        let mut stream = client
            .pull_blob_stream(&sig_ref, descriptor)
            .await
            .map_err(|e| not_signed(&e))?;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| not_signed(&e))?;
            if payload.len() + chunk.len() > MAX_PAYLOAD_BYTES as usize {
                return Err(not_signed(&"signature payload larger than declared"));
            }
            payload.extend_from_slice(&chunk);
        }
        let actual = format!("sha256:{}", hex::encode(Sha256::digest(&payload)));
        if actual != descriptor.digest {
            warn!(
                "Signature payload digest mismatch for {}: expected {}, got {}",
                image, descriptor.digest, actual
            );
            continue;
        }

        layers.push(SignatureLayer {
            payload,
            signature_b64: signature_b64.clone(),
        });
    }

    if layers.is_empty() {
        return Err(not_signed(&"no cosign signature layers"));
    }
    Ok(layers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::rand::SystemRandom;
    use ring::signature::{EcdsaKeyPair, KeyPair, ECDSA_P256_SHA256_ASN1_SIGNING};

    const DIGEST: &str = "sha256:6a7e7a1b7d4c03f1f1c0f4a0b2c5e3d9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3";

    struct TestKey {
        pair: EcdsaKeyPair,
        rng: SystemRandom,
    }

    impl TestKey {
        fn new() -> Self {
            let rng = SystemRandom::new();
            let pkcs8 =
                EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng).unwrap();
            let pair =
                EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref(), &rng)
                    .unwrap();
            Self { pair, rng }
        }

        fn pem(&self) -> String {
            let mut der = P256_SPKI_PREFIX.to_vec();
            der.extend_from_slice(self.pair.public_key().as_ref());
            let b64 = base64::engine::general_purpose::STANDARD.encode(der);
            format!(
                "-----BEGIN PUBLIC KEY-----\n{}\n{}\n-----END PUBLIC KEY-----\n",
                &b64[..64],
                &b64[64..]
            )
        }

        fn trusted(&self, key_id: &str) -> TrustedKey {
            TrustedKey {
                key_id: key_id.to_string(),
                public_key: self.pem(),
                algorithm: "ecdsa-p256".to_string(),
                issuer: Some("test".to_string()),
            }
        }

        fn sign(&self, payload: &[u8]) -> String {
            let sig = self.pair.sign(&self.rng, payload).unwrap();
            base64::engine::general_purpose::STANDARD.encode(sig.as_ref())
        }
    }

    fn payload(digest: &str) -> Vec<u8> {
        serde_json::json!({
            "critical": {
                "identity": {"docker-reference": "ghcr.io/archipelag-io/resize"},
                "image": {"docker-manifest-digest": digest},
                "type": "cosign container image signature"
            },
            "optional": null
        })
        .to_string()
        .into_bytes()
    }

    fn layer(key: &TestKey, payload: Vec<u8>) -> SignatureLayer {
        let signature_b64 = key.sign(&payload);
        SignatureLayer {
            payload,
            signature_b64,
        }
    }

    fn parsed(key: &TestKey, id: &str) -> ParsedKey {
        ParsedKey::from_trusted(&key.trusted(id)).unwrap()
    }

    #[test]
    fn parses_cosign_public_key_pem() {
        let key = TestKey::new();
        let point = parse_p256_public_key_pem(&key.pem()).unwrap();
        assert_eq!(point, key.pair.public_key().as_ref());
    }

    #[test]
    fn parses_pem_with_escaped_newlines() {
        let key = TestKey::new();
        let escaped = key.pem().replace('\n', "\\n");
        assert!(parse_p256_public_key_pem(&escaped).is_ok());
    }

    #[test]
    fn rejects_keys_that_are_not_p256() {
        assert!(parse_p256_public_key_pem(
            "-----BEGIN PUBLIC KEY-----\nAAAA\n-----END PUBLIC KEY-----"
        )
        .is_err());
        assert!(parse_p256_public_key_pem("not a key").is_err());

        let key = TestKey::new();
        let mut rsa = key.trusted("rsa");
        rsa.algorithm = "rsa-4096".to_string();
        assert!(ParsedKey::from_trusted(&rsa).is_err());
    }

    #[test]
    fn verifies_a_signature_over_the_digest() {
        let key = TestKey::new();
        let trusted = parsed(&key, "official");
        let layers = vec![layer(&key, payload(DIGEST))];
        let found = verify_layers(&layers, DIGEST, &[&trusted]).unwrap();
        assert_eq!(found.key_id, "official");
    }

    #[test]
    fn rejects_a_signature_by_an_untrusted_key() {
        let signer = TestKey::new();
        let trusted = parsed(&TestKey::new(), "official");
        let layers = vec![layer(&signer, payload(DIGEST))];
        assert!(verify_layers(&layers, DIGEST, &[&trusted]).is_none());
    }

    #[test]
    fn rejects_a_signature_for_another_digest() {
        let key = TestKey::new();
        let trusted = parsed(&key, "official");
        let other = DIGEST.replace("6a7e", "0000");
        let layers = vec![layer(&key, payload(&other))];
        assert!(verify_layers(&layers, DIGEST, &[&trusted]).is_none());
    }

    #[test]
    fn rejects_a_tampered_payload() {
        let key = TestKey::new();
        let trusted = parsed(&key, "official");
        let mut l = layer(&key, payload(DIGEST));
        l.payload = String::from_utf8(l.payload)
            .unwrap()
            .replace("\"optional\":null", "\"optional\":{\"x\":1}")
            .into_bytes();
        assert!(verify_layers(&[l], DIGEST, &[&trusted]).is_none());
    }

    #[test]
    fn rejects_payloads_of_another_type() {
        let key = TestKey::new();
        let trusted = parsed(&key, "official");
        let p = String::from_utf8(payload(DIGEST))
            .unwrap()
            .replace("cosign container image signature", "something else")
            .into_bytes();
        assert!(verify_layers(&[layer(&key, p)], DIGEST, &[&trusted]).is_none());
    }

    #[test]
    fn any_layer_and_any_key_may_verify() {
        let key = TestKey::new();
        let unrelated = TestKey::new();
        let keys = [parsed(&unrelated, "a"), parsed(&key, "b")];
        let layers = vec![
            layer(&unrelated, payload(&DIGEST.replace("6a7e", "1111"))),
            layer(&key, payload(DIGEST)),
        ];
        let found = verify_layers(&layers, DIGEST, &[&keys[0], &keys[1]]).unwrap();
        assert_eq!(found.key_id, "b");
    }

    #[test]
    fn normalizes_digests() {
        let hex = &DIGEST["sha256:".len()..];
        assert_eq!(normalize_digest(hex).unwrap(), DIGEST);
        assert_eq!(
            normalize_digest(&DIGEST.to_uppercase().replace("SHA256", "sha256")).unwrap(),
            DIGEST
        );
        assert!(normalize_digest("sha256:abc").is_err());
        assert!(normalize_digest("latest").is_err());
    }

    #[test]
    fn can_verify_needs_keys_and_enabled() {
        let key = TestKey::new();
        let mut verifier = SignatureVerifier::new(SigningConfig::default());
        assert!(!verifier.can_verify());
        verifier.add_key(&key.trusted("k")).unwrap();
        assert!(verifier.can_verify());

        let disabled = SignatureVerifier::new(SigningConfig {
            enabled: false,
            trusted_keys: vec![key.trusted("k")],
            ..Default::default()
        });
        assert!(!disabled.can_verify());
    }

    #[test]
    fn config_keys_are_loaded() {
        let key = TestKey::new();
        let verifier = SignatureVerifier::new(SigningConfig {
            trusted_keys: vec![key.trusted("k"), {
                let mut bad = key.trusted("bad");
                bad.public_key = "nope".to_string();
                bad
            }],
            ..Default::default()
        });
        assert_eq!(verifier.key_count(), 1);
    }

    /// Interop with real cosign output. Sign an image in a local registry,
    /// then run with the image, its digest and the public key file:
    ///
    /// ```text
    /// docker run -d -p 5055:5000 registry:2
    /// docker tag alpine:3.20 localhost:5055/test/alpine:1 && docker push localhost:5055/test/alpine:1
    /// cosign generate-key-pair
    /// cosign sign --yes --key cosign.key --tlog-upload=false --allow-insecure-registry \
    ///   localhost:5055/test/alpine@sha256:...
    /// SIGTEST_IMAGE=localhost:5055/test/alpine SIGTEST_DIGEST=sha256:... \
    ///   SIGTEST_PUBKEY=cosign.pub cargo test --features gguf cosign_interop -- --ignored
    /// ```
    #[tokio::test]
    #[ignore]
    async fn cosign_interop() {
        let image = std::env::var("SIGTEST_IMAGE").unwrap();
        let digest = std::env::var("SIGTEST_DIGEST").unwrap();
        let pem = std::fs::read_to_string(std::env::var("SIGTEST_PUBKEY").unwrap()).unwrap();
        let registry = image.split('/').next().unwrap().to_string();

        let key = ParsedKey::from_trusted(&TrustedKey {
            key_id: "interop".to_string(),
            public_key: pem,
            algorithm: default_algorithm(),
            issuer: None,
        })
        .unwrap();
        let layers = fetch_signature_layers_with(
            &image,
            &digest,
            ClientProtocol::HttpsExcept(vec![registry]),
        )
        .await
        .unwrap();
        assert!(verify_layers(&layers, &digest, &[&key]).is_some());

        let other = TestKey::new();
        let other = parsed(&other, "other");
        assert!(verify_layers(&layers, &digest, &[&other]).is_none());
        let wrong = format!("sha256:{}", "0".repeat(64));
        assert!(verify_layers(&layers, &wrong, &[&key]).is_none());
    }

    #[test]
    fn a_key_id_cannot_be_replaced() {
        let first = TestKey::new();
        let second = TestKey::new();
        let mut verifier = SignatureVerifier::new(SigningConfig::default());
        verifier.add_key(&first.trusted("official")).unwrap();
        assert!(verifier.add_key(&second.trusted("official")).is_err());
        assert_eq!(verifier.key_count(), 1);

        // Nor by the Coordinator
        assert_eq!(
            verifier.set_coordinator_keys(&[second.trusted("official"), second.trusted("other")]),
            1
        );
        let trusted = verifier.trusted_keys();
        let official = trusted.iter().find(|k| k.key_id == "official").unwrap();
        assert_eq!(official.point, first.pair.public_key().as_ref());
    }

    #[test]
    fn a_refresh_drops_revoked_coordinator_keys() {
        let a = TestKey::new();
        let b = TestKey::new();
        let verifier = SignatureVerifier::new(SigningConfig::default());
        verifier.set_coordinator_keys(&[a.trusted("a"), b.trusted("b")]);
        assert_eq!(verifier.key_count(), 2);
        verifier.set_coordinator_keys(&[b.trusted("b")]);
        assert_eq!(verifier.key_count(), 1);
        verifier.set_coordinator_keys(&[]);
        assert!(!verifier.can_verify());
    }

    #[tokio::test]
    async fn coordinator_keys_can_be_distrusted() {
        let verifier = SignatureVerifier::new(SigningConfig {
            trust_coordinator_keys: false,
            keys_url: Some("http://127.0.0.1:9/never".to_string()),
            ..Default::default()
        });
        assert!(!verifier.trusts_coordinator_keys());
        assert_eq!(verifier.load_keys_from_coordinator(None).await.unwrap(), 0);
        assert_eq!(verifier.load_keys_from_cache().await.unwrap(), 0);
    }

    #[test]
    fn unsigned_registries_match_whole_segments() {
        let verifier = SignatureVerifier::new(SigningConfig {
            unsigned_allowed_registries: vec![
                "localhost:5000".to_string(),
                "ghcr.io/dev/".to_string(),
            ],
            ..Default::default()
        });
        assert!(verifier.is_allowed_unsigned("localhost:5000/x:1"));
        assert!(verifier.is_allowed_unsigned("ghcr.io/dev/tool@sha256:abc"));
        assert!(!verifier.is_allowed_unsigned("localhost:50001/x:1"));
        assert!(!verifier.is_allowed_unsigned("ghcr.io/developer/tool"));
    }

    #[tokio::test]
    async fn unsigned_jobs_are_skipped_unless_required() {
        let verifier = SignatureVerifier::new(SigningConfig::default());
        assert!(matches!(
            verifier
                .verify("ghcr.io/archipelag-io/resize:latest", None, false)
                .await,
            Ok(SignatureResult::Skipped)
        ));
    }

    #[tokio::test]
    async fn required_jobs_fail_without_digest_or_keys() {
        let verifier = SignatureVerifier::new(SigningConfig::default());
        assert!(matches!(
            verifier
                .verify("ghcr.io/archipelag-io/resize:latest", None, true)
                .await,
            Err(SignatureError::DigestRequired(_))
        ));
        assert!(matches!(
            verifier
                .verify("ghcr.io/archipelag-io/resize", Some(DIGEST), true)
                .await,
            Err(SignatureError::NoTrustedKeys)
        ));

        let disabled = SignatureVerifier::disabled();
        assert!(matches!(
            disabled
                .verify("ghcr.io/archipelag-io/resize", Some(DIGEST), true)
                .await,
            Err(SignatureError::Disabled)
        ));
    }

    #[tokio::test]
    async fn operator_requirement_respects_unsigned_registries() {
        let verifier = SignatureVerifier::new(SigningConfig {
            require_signature: true,
            unsigned_allowed_registries: vec!["localhost:5000".to_string()],
            ..Default::default()
        });
        assert!(matches!(
            verifier
                .verify("localhost:5000/test:latest", None, false)
                .await,
            Ok(SignatureResult::Skipped)
        ));
        assert!(matches!(
            verifier
                .verify("ghcr.io/archipelag-io/resize:latest", None, false)
                .await,
            Err(SignatureError::DigestRequired(_))
        ));
        // A Job the Coordinator marks as signed is never let through unsigned
        assert!(matches!(
            verifier
                .verify("localhost:5000/test:latest", None, true)
                .await,
            Err(SignatureError::DigestRequired(_))
        ));
    }
}
