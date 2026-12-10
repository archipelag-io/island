//! Agent auto-update system.
//!
//! This module handles checking for updates, downloading new binaries,
//! verifying signatures, and gracefully restarting the agent.
//!
//! ## Security
//!
//! - All binaries are signed with Ed25519
//! - SHA256 checksum verification
//! - Multiple public keys supported for key rotation
//!
//! ## Update Flow
//!
//! 1. Check the latest GitHub release for a new version (every 30 min);
//!    today the Island only announces it, steps 2-5 are not wired up yet
//! 2. Download new binary to temp location
//! 3. Verify signature and checksum
//! 4. Wait for active jobs to complete
//! 5. exec() the new binary

mod download;
mod restart;
pub mod unlocks;
mod verify;

pub use verify::VerifyError;

use semver::Version;
use serde::Deserialize;
use std::time::{Duration, Instant};
use tracing::debug;

/// Default interval between update checks (30 minutes)
const DEFAULT_CHECK_INTERVAL: Duration = Duration::from_secs(30 * 60);

/// Jitter range for update checks (±5 minutes)
const CHECK_JITTER: Duration = Duration::from_secs(5 * 60);

/// Update information from coordinator
#[derive(Debug, Clone, Deserialize)]
pub struct UpdateInfo {
    pub update_available: bool,
    pub current_version: String,
    #[serde(default)]
    pub latest_version: Option<String>,
    #[serde(default)]
    pub is_critical: bool,
    #[serde(default)]
    pub download_url: Option<String>,
    #[serde(default)]
    pub signature: Option<String>,
    #[serde(default)]
    pub checksum_sha256: Option<String>,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    #[serde(default)]
    pub release_notes: Option<String>,
}

/// Where the Island looks for new versions: the latest published (non-draft,
/// non-prerelease) GitHub release. A release can be held back by marking it
/// as a prerelease.
const LATEST_RELEASE_URL: &str =
    "https://api.github.com/repos/archipelag-io/island/releases/latest";

/// What the operator runs to update, shown with the update notice.
#[cfg(windows)]
pub const UPDATE_COMMAND: &str = "irm https://archipelag.io/install.ps1 | iex";
#[cfg(not(windows))]
pub const UPDATE_COMMAND: &str = "curl -fsSL https://archipelag.io/install.sh | sh";

/// Update checker that polls GitHub for new versions
pub struct UpdateChecker {
    current_version: Version,
    platform: String,
    check_interval: Duration,
    last_check: Option<Instant>,
    /// The newest version already announced, so each one is logged once
    announced: Option<Version>,
    http_client: reqwest::Client,
}

impl UpdateChecker {
    /// Create a new update checker
    pub fn new() -> Result<Self, UpdateError> {
        let current_version = Version::parse(env!("CARGO_PKG_VERSION"))
            .map_err(|e| UpdateError::VersionParse(e.to_string()))?;

        let platform = Self::detect_platform();

        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            // GitHub's API refuses requests without a User-Agent
            .user_agent(concat!("island/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|e| UpdateError::HttpClient(e.to_string()))?;

        Ok(Self {
            current_version,
            platform,
            check_interval: DEFAULT_CHECK_INTERVAL,
            last_check: None,
            announced: None,
            http_client,
        })
    }

    /// Detect the current platform
    fn detect_platform() -> String {
        let os = std::env::consts::OS;
        let arch = std::env::consts::ARCH;

        match (os, arch) {
            // The CUDA build updates to the CUDA build, not to the CPU one.
            ("linux", "x86_64") if cfg!(feature = "cuda") => "linux-x86_64-cuda".to_string(),
            ("linux", "x86_64") => "linux-x86_64".to_string(),
            ("linux", "aarch64") => "linux-aarch64".to_string(),
            ("macos", "x86_64") => "darwin-x86_64".to_string(),
            ("macos", "aarch64") => "darwin-aarch64".to_string(),
            ("windows", "x86_64") => "windows-x86_64".to_string(),
            _ => format!("{}-{}", os, arch),
        }
    }

    /// Check if enough time has passed since last check
    fn should_check(&self) -> bool {
        match self.last_check {
            None => true,
            Some(last) => {
                // Add jitter to prevent thundering herd
                let jitter = rand::random::<u64>() % CHECK_JITTER.as_secs();
                let interval = self.check_interval + Duration::from_secs(jitter);
                last.elapsed() >= interval
            }
        }
    }

    /// Check GitHub for a newer release. Returns it once per new version.
    pub async fn check_for_update(&mut self) -> Result<Option<UpdateInfo>, UpdateError> {
        if !self.should_check() {
            debug!("Skipping update check (too soon)");
            return Ok(None);
        }

        self.last_check = Some(Instant::now());

        let response = self
            .http_client
            .get(LATEST_RELEASE_URL)
            .header("Accept", "application/vnd.github+json")
            .send()
            .await
            .map_err(|e| UpdateError::Request(e.to_string()))?;

        if !response.status().is_success() {
            return Err(UpdateError::Request(format!(
                "Server returned {}",
                response.status()
            )));
        }

        let body = response
            .text()
            .await
            .map_err(|e| UpdateError::Request(e.to_string()))?;
        let latest = newer_release(&body, &self.current_version)?;

        match latest {
            Some(version) if self.announced.as_ref() != Some(&version) => {
                self.announced = Some(version.clone());
                Ok(Some(UpdateInfo {
                    update_available: true,
                    current_version: self.current_version.to_string(),
                    latest_version: Some(version.to_string()),
                    is_critical: false,
                    download_url: None,
                    signature: None,
                    checksum_sha256: None,
                    size_bytes: None,
                    release_notes: None,
                }))
            }
            _ => {
                debug!("No new update");
                Ok(None)
            }
        }
    }

    /// Get the current version
    pub fn current_version(&self) -> &Version {
        &self.current_version
    }

    /// Get the platform
    pub fn platform(&self) -> &str {
        &self.platform
    }

    /// Force an immediate check (ignore interval)
    pub fn force_check(&mut self) {
        self.last_check = None;
    }
}

#[derive(Deserialize)]
struct GithubRelease {
    tag_name: String,
}

/// The version in a GitHub "latest release" response, if newer than `current`.
fn newer_release(body: &str, current: &Version) -> Result<Option<Version>, UpdateError> {
    let release: GithubRelease =
        serde_json::from_str(body).map_err(|e| UpdateError::Parse(e.to_string()))?;
    let version = Version::parse(release.tag_name.trim_start_matches('v'))
        .map_err(|e| UpdateError::VersionParse(e.to_string()))?;
    Ok((version > *current).then_some(version))
}

/// Errors that can occur during update checking
#[derive(Debug, thiserror::Error)]
pub enum UpdateError {
    #[error("Failed to parse version: {0}")]
    VersionParse(String),

    #[error("HTTP client error: {0}")]
    HttpClient(String),

    #[error("Request failed: {0}")]
    Request(String),

    #[error("Failed to parse response: {0}")]
    Parse(String),

    #[error("Missing required field: {0}")]
    MissingField(String),

    #[error("Verification failed: {0}")]
    Verification(#[from] VerifyError),

    #[error("Download failed: {0}")]
    Download(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_platform() {
        let platform = UpdateChecker::detect_platform();
        // Should be one of the known platforms
        assert!(
            platform.contains("-"),
            "Platform should contain a hyphen: {}",
            platform
        );
    }

    #[test]
    fn newer_release_compares_versions() {
        let current = Version::parse("0.6.3").unwrap();
        let body = |tag: &str| format!(r#"{{"tag_name":"{tag}","name":"x","draft":false}}"#);
        assert_eq!(
            newer_release(&body("v0.6.4"), &current).unwrap(),
            Some(Version::parse("0.6.4").unwrap())
        );
        assert_eq!(newer_release(&body("v0.6.3"), &current).unwrap(), None);
        assert_eq!(newer_release(&body("v0.6.2"), &current).unwrap(), None);
        assert_eq!(
            newer_release(&body("0.7.0"), &current).unwrap(),
            Some(Version::parse("0.7.0").unwrap())
        );
        assert!(newer_release("{}", &current).is_err());
    }
}
