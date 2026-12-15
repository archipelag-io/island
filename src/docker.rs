//! Docker container management
//!
//! Provides functions to run containers with streaming output,
//! timeout handling, cleanup, and signature verification.

use anyhow::{Context, Result};
use bollard::container::{
    Config, CreateContainerOptions, KillContainerOptions, LogOutput, RemoveContainerOptions,
    StartContainerOptions, WaitContainerOptions,
};
use bollard::models::{DeviceRequest, HostConfig};
use bollard::Docker;
use futures_util::StreamExt;
use std::collections::HashMap;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tracing::{debug, info, warn};

/// Connect to the Docker daemon
pub async fn connect() -> Result<Docker> {
    let docker =
        Docker::connect_with_local_defaults().context("Failed to connect to Docker daemon")?;

    // Verify connection
    let version = docker
        .version()
        .await
        .context("Failed to get Docker version")?;
    info!(
        "Docker version: {}",
        version.version.unwrap_or_else(|| "unknown".to_string())
    );

    Ok(docker)
}

/// Verify that an image's digest matches the expected digest.
///
/// The digest should be in the format "sha256:<hash>" or just "<hash>".
/// Returns Ok(()) if verification passes, Err if it fails or can't be verified.
pub async fn verify_image_digest(
    docker: &Docker,
    image: &str,
    expected_digest: &str,
) -> Result<()> {
    // Normalize expected digest (ensure it has sha256: prefix)
    let expected = if expected_digest.starts_with("sha256:") {
        expected_digest.to_string()
    } else {
        format!("sha256:{}", expected_digest)
    };

    // Inspect the image to get its digest
    let inspect = docker
        .inspect_image(image)
        .await
        .context("Failed to inspect image for digest verification")?;

    // Get the image ID (which is the digest)
    let image_id = inspect.id.unwrap_or_default();

    // Image ID format is "sha256:<hash>"
    if image_id == expected {
        info!(
            "Image digest verified: {}",
            &expected[..20.min(expected.len())]
        );
        return Ok(());
    }

    // Also check RepoDigests for images pulled with a tag
    if let Some(repo_digests) = inspect.repo_digests {
        for repo_digest in &repo_digests {
            // RepoDigests are in format "repo@sha256:<hash>"
            if let Some(digest_part) = repo_digest.split('@').nth(1) {
                if digest_part == expected {
                    info!(
                        "Image digest verified via repo digest: {}",
                        &expected[..20.min(expected.len())]
                    );
                    return Ok(());
                }
            }
        }
    }

    // Digest mismatch - this is a security violation
    warn!(
        "Image digest mismatch! Expected: {}, Got ID: {}",
        expected, image_id
    );
    anyhow::bail!(
        "Image digest verification failed: expected {}, got {}",
        expected,
        image_id
    )
}

/// Container configuration for a workload
#[derive(Debug, Clone, PartialEq)]
pub struct ContainerConfig {
    pub image: String,
    pub input: String,
    pub gpu_devices: Option<Vec<String>>,
    /// Timeout in seconds (default: 300 = 5 minutes)
    pub timeout_seconds: u64,
    /// Expected image digest (sha256:...) for verification
    /// If provided, the agent will verify the pulled image matches this digest
    pub expected_digest: Option<String>,
    /// Memory limit in bytes (default: 8GB)
    pub memory_bytes: Option<i64>,
    /// Enable read-only root filesystem (default: true)
    pub read_only_rootfs: bool,
    /// Tmpfs mounts (e.g., {"/tmp": "rw,noexec,nosuid,size=256m"})
    pub tmpfs_mounts: Option<HashMap<String, String>>,
    /// CPU quota in microseconds per 100ms period (100000 = 1 CPU)
    /// None = no limit
    pub cpu_quota: Option<i64>,
    /// Disable network access for the container (default: true for security)
    /// When true, container runs with network_mode: "none"
    pub network_disabled: bool,
    /// Sandbox tier for trust-level-based resource limits
    /// Values: "restricted", "standard", "elevated"
    pub sandbox_tier: Option<String>,
    /// Maximum number of processes and threads in the container
    pub pids_limit: i64,
}

impl Default for ContainerConfig {
    fn default() -> Self {
        Self {
            image: String::new(),
            input: String::new(),
            gpu_devices: None,
            timeout_seconds: 300, // 5 minutes default
            expected_digest: None,
            memory_bytes: Some(8 * 1024 * 1024 * 1024), // 8GB default
            read_only_rootfs: true,
            tmpfs_mounts: None,
            cpu_quota: None,
            network_disabled: true, // Secure by default: no network access
            sandbox_tier: Some("standard".to_string()),
            pids_limit: DEFAULT_PIDS_LIMIT,
        }
    }
}

/// Process and thread limit for a container without a sandbox tier.
pub const DEFAULT_PIDS_LIMIT: i64 = 512;

/// The limits of one sandbox tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SandboxTier {
    pub name: &'static str,
    /// Most memory a Cargo of this tier may ask for (its `required_ram_mb`
    /// plus headroom is capped here). The Island's own `memory_mb` applies
    /// when it is lower.
    pub max_memory_mb: i64,
    /// Memory for a Cargo that states no `required_ram_mb` (the limit every
    /// Cargo of the tier got before Islands sized containers per Cargo)
    pub default_memory_mb: i64,
    pub timeout_seconds: u64,
    /// CPU quota in microseconds per 100ms period (100000 = 1 CPU)
    pub cpu_quota: i64,
    pub pids_limit: i64,
    pub network: bool,
    pub gpu: bool,
}

impl SandboxTier {
    pub const RESTRICTED: Self = Self {
        name: "restricted",
        max_memory_mb: 4 * 1024,
        default_memory_mb: 256,
        timeout_seconds: 60,
        cpu_quota: 100_000,
        pids_limit: 256,
        network: false,
        gpu: false,
    };
    pub const STANDARD: Self = Self {
        name: "standard",
        max_memory_mb: 8 * 1024,
        default_memory_mb: 1024,
        timeout_seconds: 300,
        cpu_quota: 200_000,
        pids_limit: 512,
        network: false,
        gpu: true,
    };
    pub const ELEVATED: Self = Self {
        name: "elevated",
        max_memory_mb: 16 * 1024,
        default_memory_mb: 8 * 1024,
        timeout_seconds: 600,
        cpu_quota: 400_000,
        pids_limit: 1024,
        network: true,
        gpu: true,
    };

    /// The tier with this name. An unknown name gets the most restrictive
    /// tier, never a looser one.
    pub fn named(name: &str) -> Self {
        match name {
            "restricted" => Self::RESTRICTED,
            "standard" => Self::STANDARD,
            "elevated" => Self::ELEVATED,
            other => {
                warn!("Unknown sandbox tier {:?}, using restricted", other);
                Self::RESTRICTED
            }
        }
    }
}

/// Least memory added on top of a Cargo's `required_ram_mb`: the `/tmp`
/// tmpfs (256 MB by default) and the page cache count against a
/// container's memory limit too.
pub const MIN_MEMORY_HEADROOM_MB: u64 = 256;

/// Why a container Job is refused before its image is pulled: the Cargo
/// needs more memory than its sandbox tier or this Island allows. The
/// Coordinator only places a Cargo on an Island that advertises enough
/// container memory, so this means the two disagree; it does not cost the
/// Island Karma.
pub const NOT_ENOUGH_MEMORY: &str = "Not enough memory for this Cargo";

/// Memory limit in MB for a container Job.
///
/// With a `required_ram_mb` from the Coordinator:
/// `min(required + max(256 MB, required / 4), tier ceiling, Island limit)`.
/// A Cargo that needs more than the lower of its tier's ceiling and the
/// Island's `resource_limits.memory_mb` is refused, rather than started and
/// killed for running out of memory.
///
/// Without one (older Coordinators, Cargos that state none) the tier's
/// default applies, capped by the Island's limit, as before. Without a tier,
/// the Island's limit is the ceiling.
pub fn container_memory_mb(
    required_mb: Option<u64>,
    tier: Option<&SandboxTier>,
    island_limit_mb: u64,
) -> std::result::Result<u64, String> {
    let tier_max = tier.map_or(island_limit_mb, |t| t.max_memory_mb.max(0) as u64);
    let ceiling = tier_max.min(island_limit_mb);
    match required_mb.filter(|&mb| mb > 0) {
        Some(required) if required > ceiling => Err(format!(
            "{}: it needs {} MB, but this Island allows a {} container at most {} MB (sandbox tier ceiling {} MB, resource_limits.memory_mb {} MB)",
            NOT_ENOUGH_MEMORY,
            required,
            tier.map_or("container", |t| t.name),
            ceiling,
            tier_max,
            island_limit_mb
        )),
        Some(required) => {
            let headroom = (required / 4).max(MIN_MEMORY_HEADROOM_MB);
            Ok((required + headroom).min(ceiling))
        }
        None => Ok(tier.map_or(ceiling, |t| (t.default_memory_mb.max(0) as u64).min(ceiling))),
    }
}

/// Whether a container of this tier runs without network.
///
/// The Island owner's setting (`resource_limits.network_disabled`, true by
/// default) is a ceiling: a tier may remove network, never add it. Network
/// is on only when the owner allows it and the tier allows it.
pub fn effective_network_disabled(operator_disabled: bool, tier: &SandboxTier) -> bool {
    operator_disabled || !tier.network
}

impl ContainerConfig {
    /// Apply the sandbox tier's limits.
    ///
    /// | Tier | Memory (default / ceiling) | Timeout | CPUs | Processes | Network | GPU |
    /// |------|----------------------------|---------|------|-----------|---------|-----|
    /// | restricted | 256 MB / 4 GB | 60 s | 1 | 256 | none | no |
    /// | standard | 1 GB / 8 GB | 300 s | 2 | 512 | none | if configured |
    /// | elevated | 8 GB / 16 GB | 600 s | 4 | 1024 | if configured | if configured |
    ///
    /// The Island owner's `resource_limits.network_disabled` is a ceiling: a
    /// tier can take network away, never grant it (see
    /// [`effective_network_disabled`]).
    ///
    /// The container's memory is sized for the Cargo beforehand (see
    /// [`container_memory_mb`]); here it is only capped at the tier's
    /// ceiling, so a tier never gives a container more than that, nor more
    /// than the Island owner allows (`resource_limits.memory_mb`). Every
    /// tier runs under Docker's default seccomp profile with all
    /// capabilities dropped (see [`container_host_config`]).
    pub fn apply_sandbox_tier(&mut self) {
        let Some(name) = self.sandbox_tier.as_deref() else {
            return;
        };
        let tier = SandboxTier::named(name);
        let tier_max = tier.max_memory_mb * 1024 * 1024;
        self.memory_bytes = Some(self.memory_bytes.map_or(tier_max, |m| m.min(tier_max)));
        self.timeout_seconds = tier.timeout_seconds;
        self.cpu_quota = Some(tier.cpu_quota);
        self.pids_limit = tier.pids_limit;
        if tier.network && self.network_disabled {
            info!(
                "Sandbox tier {:?} allows network, but this Island disables container network (resource_limits.network_disabled); the Job runs without network",
                tier.name
            );
        }
        self.network_disabled = effective_network_disabled(self.network_disabled, &tier);
        if !tier.gpu {
            self.gpu_devices = None;
        }
    }
}

/// Docker host settings for a Cargo's container.
///
/// Every container gets this hardening, whatever its tier:
/// - Docker's default seccomp profile. No custom profile is passed, so the
///   daemon's built-in one applies; it is never disabled.
/// - All Linux capabilities dropped. Docker's default profile only allows the
///   syscalls that need a capability (mount, unshare, setns, bpf and the like) when
///   the container holds that capability, so they stay blocked too.
/// - `no-new-privileges`: setuid binaries cannot raise privileges.
/// - Process, memory (no extra swap) and CPU limits; network `none` unless
///   both the Island owner and the tier allow it; read-only root filesystem
///   when configured.
pub(crate) fn container_host_config(config: &ContainerConfig) -> HostConfig {
    // GPU access (only if devices are actually specified)
    let device_requests = config.gpu_devices.as_ref().and_then(|devices| {
        if devices.is_empty() {
            None
        } else {
            Some(vec![DeviceRequest {
                driver: Some("nvidia".to_string()),
                device_ids: Some(devices.clone()),
                capabilities: Some(vec![vec!["gpu".to_string()]]),
                ..Default::default()
            }])
        }
    });

    HostConfig {
        device_requests,
        memory: config.memory_bytes,
        // Same as memory: no swap on top of the memory limit
        memory_swap: config.memory_bytes,
        pids_limit: Some(config.pids_limit),
        readonly_rootfs: Some(config.read_only_rootfs),
        // Tmpfs mounts (e.g., /tmp for writable temp space when rootfs is read-only)
        tmpfs: config.tmpfs_mounts.clone(),
        cpu_quota: config.cpu_quota,
        network_mode: if config.network_disabled {
            Some("none".to_string())
        } else {
            None
        },
        cap_drop: Some(vec!["ALL".to_string()]),
        security_opt: Some(vec!["no-new-privileges:true".to_string()]),
        ..Default::default()
    }
}

/// Decodes a byte stream as UTF-8 across frame boundaries: a character split
/// between two frames is held back until the rest arrives. Invalid bytes
/// become U+FFFD instead of losing the whole frame.
#[derive(Default)]
pub(crate) struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub(crate) fn decode(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut rest: &[u8] = &self.pending;
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    out.push_str(text);
                    rest = &[];
                    break;
                }
                Err(e) => {
                    let (valid, after) = rest.split_at(e.valid_up_to());
                    out.push_str(std::str::from_utf8(valid).unwrap_or_default());
                    match e.error_len() {
                        Some(n) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            rest = &after[n..];
                        }
                        // Incomplete character at the end: wait for more
                        None => {
                            rest = after;
                            break;
                        }
                    }
                }
            }
        }
        self.pending = rest.to_vec();
        out
    }

    /// Whatever is left when the stream ends (an incomplete character).
    pub(crate) fn finish(&mut self) -> Option<String> {
        let rest = std::mem::take(&mut self.pending);
        (!rest.is_empty()).then(|| String::from_utf8_lossy(&rest).into_owned())
    }
}

/// Output chunk from container
#[derive(Debug)]
pub enum ContainerOutput {
    Stdout(String),
    Stderr(String),
    Exit(i64),
    /// Container was killed due to timeout
    Timeout,
    /// Container was killed due to OOM (out of memory)
    OomKilled,
    /// Container crashed with an error
    Crashed {
        exit_code: i64,
        reason: String,
    },
}

/// Run a container with digest verification and sandbox limits, and stream
/// its output.
///
/// This function performs:
/// 1. Sandbox tier resource limits (if sandbox_tier is specified)
/// 2. Digest verification (if expected_digest is provided)
/// 3. Container execution with timeout
///
/// Signatures are checked before the image is pulled, in the Job runner
/// (`SignatureVerifier::verify`).
///
/// Returns the exit code (or -1 for timeout).
pub async fn run_verified_container(
    docker: &Docker,
    mut config: ContainerConfig,
    output_tx: mpsc::Sender<ContainerOutput>,
) -> Result<i64> {
    // Step 1: Apply sandbox tier resource limits
    if config.sandbox_tier.is_some() {
        config.apply_sandbox_tier();
        debug!(
            "Applied sandbox tier {:?}: memory={:?}MB, timeout={}s, network={}",
            config.sandbox_tier,
            config.memory_bytes.map(|b| b / 1024 / 1024),
            config.timeout_seconds,
            !config.network_disabled
        );
    }

    // Step 2 and 3: verify the digest, then run the container
    run_container_streaming(docker, config, output_tx).await
}

/// The image reference pinned to `digest`: `repo@sha256:...`. A digest from
/// the Coordinator replaces any tag or digest the image name carries.
pub(crate) fn build_image_reference(image: &str, digest: Option<&str>) -> String {
    let Some(d) = digest.filter(|d| !d.is_empty()) else {
        return image.to_string();
    };
    let d = if d.starts_with("sha256:") {
        d.to_string()
    } else {
        format!("sha256:{}", d)
    };

    // Drop an existing digest, then a tag (a colon after the last slash, so a
    // registry port such as localhost:5000 stays)
    let repo = image.split('@').next().unwrap_or(image);
    let name_start = repo.rfind('/').map_or(0, |i| i + 1);
    let repo = match repo[name_start..].find(':') {
        Some(i) => &repo[..name_start + i],
        None => repo,
    };
    format!("{}@{}", repo, d)
}

/// Run a container and stream its output through a channel.
///
/// The container will be killed if it exceeds the configured timeout.
/// Returns the exit code (or -1 for timeout).
///
/// Note: Prefer `run_verified_container` which includes signature verification.
pub async fn run_container_streaming(
    docker: &Docker,
    config: ContainerConfig,
    output_tx: mpsc::Sender<ContainerOutput>,
) -> Result<i64> {
    let container_name = format!("archipelag-job-{}", uuid::Uuid::new_v4());

    // Verify image digest if one was specified
    if let Some(ref expected_digest) = config.expected_digest {
        verify_image_digest(docker, &config.image, expected_digest)
            .await
            .context("Image digest verification failed - refusing to execute")?;
    } else {
        debug!(
            "No expected digest provided, skipping verification for image: {}",
            config.image
        );
    }

    let host_config = container_host_config(&config);

    if config.read_only_rootfs {
        debug!(
            "Container will use read-only rootfs{}",
            if config.tmpfs_mounts.is_some() {
                " with tmpfs mounts"
            } else {
                ""
            }
        );
    }

    if config.network_disabled {
        debug!("Container network access disabled (network_mode: none)");
    }

    let container_config = Config {
        image: Some(config.image.clone()),
        host_config: Some(host_config),
        open_stdin: Some(true),
        stdin_once: Some(true), // Close stdin after first detach
        attach_stdin: Some(true),
        attach_stdout: Some(true),
        attach_stderr: Some(true),
        tty: Some(false),
        ..Default::default()
    };

    let create_options = CreateContainerOptions {
        name: &container_name,
        platform: None,
    };

    debug!(
        "Creating container: {} (timeout: {}s)",
        container_name, config.timeout_seconds
    );
    let container = docker
        .create_container(Some(create_options), container_config)
        .await
        .context("Failed to create container")?;

    let container_id = container.id.clone();

    let result =
        run_created_container(docker, &config, &container_name, &container_id, output_tx).await;

    // Remove the container whether or not it ran: one that failed to attach
    // or start would otherwise be left behind
    let remove_options = RemoveContainerOptions {
        force: true,
        ..Default::default()
    };
    if let Err(e) = docker
        .remove_container(&container_id, Some(remove_options))
        .await
    {
        warn!("Failed to remove container: {}", e);
    }

    let exit_code = result?;
    debug!(
        "Container {} finished with exit code {}",
        container_name, exit_code
    );
    Ok(exit_code)
}

/// Attach to a created container, send its input, start it and stream its
/// output until it exits or times out. The caller removes the container.
async fn run_created_container(
    docker: &Docker,
    config: &ContainerConfig,
    container_name: &str,
    container_id: &str,
    output_tx: mpsc::Sender<ContainerOutput>,
) -> Result<i64> {
    let timeout_duration = Duration::from_secs(config.timeout_seconds);

    // Attach to container for stdin/stdout
    let attach_options = bollard::container::AttachContainerOptions::<String> {
        stdin: Some(true),
        stdout: Some(true),
        stderr: Some(true),
        stream: Some(true),
        ..Default::default()
    };

    let attached = docker
        .attach_container(container_id, Some(attach_options))
        .await
        .context("Failed to attach to container")?;

    // Write the input to stdin while the container runs. Docker holds stdin
    // only in socket buffers (a few hundred KB) until the container starts,
    // so writing all of a large input (a tool Cargo's files, several MB)
    // before starting it would never finish. The writer starts first, so a
    // small input is already waiting when the process starts reading.
    let input = config.input.clone();
    let mut stdin = attached.input;
    let writer = tokio::spawn(async move {
        use tokio::io::AsyncWriteExt;
        stdin.write_all(input.as_bytes()).await?;
        stdin.write_all(b"\n").await?;
        stdin.shutdown().await
    });
    debug!("Sending input to container: {} bytes", config.input.len());

    // Start container
    debug!("Starting container: {}", container_name);
    if let Err(e) = docker
        .start_container(container_id, None::<StartContainerOptions<String>>)
        .await
    {
        writer.abort();
        return Err(e).context("Failed to start container");
    }
    let mut attached_output = attached.output;

    // Run container with timeout
    let run_result = timeout(timeout_duration, async {
        // Read output and send to channel. Docker frames can split a UTF-8
        // character, so each stream keeps an incomplete one for the next frame
        // (dropping such a frame would cut a result line in two).
        let mut stdout_text = Utf8Stream::default();
        let mut stderr_text = Utf8Stream::default();
        while let Some(output) = attached_output.next().await {
            match output {
                Ok(LogOutput::StdOut { message }) => {
                    let text = stdout_text.decode(&message);
                    if !text.is_empty() {
                        let _ = output_tx.send(ContainerOutput::Stdout(text)).await;
                    }
                }
                Ok(LogOutput::StdErr { message }) => {
                    let text = stderr_text.decode(&message);
                    if !text.is_empty() {
                        debug!("Container stderr: {}", text);
                        let _ = output_tx.send(ContainerOutput::Stderr(text)).await;
                    }
                }
                Err(e) => {
                    debug!("Error reading container output: {}", e);
                }
                _ => {}
            }
        }
        if let Some(text) = stdout_text.finish() {
            let _ = output_tx.send(ContainerOutput::Stdout(text)).await;
        }
        if let Some(text) = stderr_text.finish() {
            let _ = output_tx.send(ContainerOutput::Stderr(text)).await;
        }

        // Wait for container to finish
        let wait_options = WaitContainerOptions {
            condition: "not-running",
        };

        let mut wait_stream = docker.wait_container(container_id, Some(wait_options));
        if let Some(result) = wait_stream.next().await {
            match result {
                Ok(r) => r.status_code,
                Err(e) => {
                    warn!("Failed to wait for container: {}", e);
                    -1
                }
            }
        } else {
            -1
        }
    })
    .await;

    // The container has exited or timed out: its stdin is of no more use. A
    // Cargo that exits without reading all of it fails the write, which is
    // not an error of its own (the exit code says what happened).
    if writer.is_finished() {
        match writer.await {
            Ok(Ok(())) => debug!("Input sent and stdin closed"),
            Ok(Err(e)) => debug!("Container did not read all of its input: {}", e),
            Err(e) => debug!("Input writer stopped: {}", e),
        }
    } else {
        writer.abort();
    }

    let exit_code = match run_result {
        Ok(code) => {
            // Inspect container to get detailed exit info
            let (final_code, oom_killed) = inspect_container_exit(docker, container_id).await;
            let code = final_code.unwrap_or(code);

            if oom_killed {
                warn!("Container {} was OOM killed", container_name);
                let _ = output_tx.send(ContainerOutput::OomKilled).await;
            } else if code != 0 {
                // Non-zero exit - determine crash reason
                let reason = interpret_exit_code(code);
                warn!(
                    "Container {} crashed with exit code {}: {}",
                    container_name, code, reason
                );
                let _ = output_tx
                    .send(ContainerOutput::Crashed {
                        exit_code: code,
                        reason,
                    })
                    .await;
            } else {
                // Normal completion
                let _ = output_tx.send(ContainerOutput::Exit(code)).await;
            }
            code
        }
        Err(_) => {
            // Timeout - kill the container
            warn!(
                "Container {} exceeded timeout ({}s), killing...",
                container_name, config.timeout_seconds
            );
            let _ = output_tx.send(ContainerOutput::Timeout).await;

            // Kill the container
            if let Err(e) = kill_container(docker, container_id).await {
                warn!("Failed to kill container: {}", e);
            }

            -1 // Return -1 for timeout
        }
    };

    Ok(exit_code)
}

/// Kill a running container
pub async fn kill_container(docker: &Docker, container_id: &str) -> Result<()> {
    let kill_options = KillContainerOptions { signal: "SIGKILL" };

    docker
        .kill_container(container_id, Some(kill_options))
        .await
        .context("Failed to kill container")?;

    info!("Killed container {}", container_id);
    Ok(())
}

/// Run a container with a sync callback (for backwards compatibility)
pub async fn run_container<F>(
    docker: &Docker,
    config: ContainerConfig,
    mut on_output: F,
) -> Result<i64>
where
    F: FnMut(String),
{
    let (tx, mut rx) = mpsc::channel(256);

    // Spawn the container runner
    let docker_clone = docker.clone();
    let runner =
        tokio::spawn(async move { run_container_streaming(&docker_clone, config, tx).await });

    // Process output
    while let Some(output) = rx.recv().await {
        match output {
            ContainerOutput::Stdout(text) => on_output(text),
            ContainerOutput::Stderr(_) => {}
            ContainerOutput::Exit(_)
            | ContainerOutput::Timeout
            | ContainerOutput::OomKilled
            | ContainerOutput::Crashed { .. } => break,
        }
    }

    runner.await?
}

/// Inspect a container to get detailed exit information
async fn inspect_container_exit(docker: &Docker, container_id: &str) -> (Option<i64>, bool) {
    match docker.inspect_container(container_id, None).await {
        Ok(info) => {
            let state = info.state.unwrap_or_default();
            let exit_code = state.exit_code;
            let oom_killed = state.oom_killed.unwrap_or(false);

            debug!(
                "Container exit inspection: code={:?}, oom_killed={}",
                exit_code, oom_killed
            );

            (exit_code, oom_killed)
        }
        Err(e) => {
            debug!("Failed to inspect container: {}", e);
            (None, false)
        }
    }
}

/// Interpret container exit code to human-readable reason
pub(crate) fn interpret_exit_code(code: i64) -> String {
    match code {
        1 => "General error (application failure)".to_string(),
        2 => "Misuse of shell command or incorrect arguments".to_string(),
        126 => "Command not executable (permission denied or not a binary)".to_string(),
        127 => "Command not found".to_string(),
        128 => "Invalid exit argument".to_string(),
        // Signals: 128 + signal number
        129 => "SIGHUP (hangup)".to_string(),
        130 => "SIGINT (interrupt from keyboard, Ctrl+C)".to_string(),
        131 => "SIGQUIT (quit from keyboard)".to_string(),
        132 => "SIGILL (illegal instruction)".to_string(),
        133 => "SIGTRAP (trace/breakpoint trap)".to_string(),
        134 => "SIGABRT (abort signal)".to_string(),
        135 => "SIGBUS (bus error)".to_string(),
        136 => "SIGFPE (floating-point exception)".to_string(),
        137 => "SIGKILL (killed, possibly by OOM killer or external signal)".to_string(),
        139 => "SIGSEGV (segmentation fault)".to_string(),
        141 => "SIGPIPE (broken pipe)".to_string(),
        143 => "SIGTERM (terminated)".to_string(),
        // Common application exit codes
        255 => "Exit status out of range or SSH error".to_string(),
        _ if code > 128 && code < 192 => {
            format!(
                "Killed by signal {} ({})",
                code - 128,
                signal_name(code - 128)
            )
        }
        _ => format!("Unknown error (code {})", code),
    }
}

/// Get signal name from number
pub(crate) fn signal_name(signal: i64) -> &'static str {
    match signal {
        1 => "SIGHUP",
        2 => "SIGINT",
        3 => "SIGQUIT",
        4 => "SIGILL",
        5 => "SIGTRAP",
        6 => "SIGABRT",
        7 => "SIGBUS",
        8 => "SIGFPE",
        9 => "SIGKILL",
        10 => "SIGUSR1",
        11 => "SIGSEGV",
        12 => "SIGUSR2",
        13 => "SIGPIPE",
        14 => "SIGALRM",
        15 => "SIGTERM",
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_stream_joins_split_characters() {
        let text = "Grüße 日本語";
        let bytes = text.as_bytes();
        let mut stream = Utf8Stream::default();
        let mut out = String::new();
        // One byte at a time splits every multi-byte character
        for b in bytes {
            out.push_str(&stream.decode(std::slice::from_ref(b)));
        }
        assert_eq!(out, text);
        assert_eq!(stream.finish(), None);
    }

    #[test]
    fn utf8_stream_replaces_invalid_bytes() {
        let mut stream = Utf8Stream::default();
        assert_eq!(stream.decode(b"a\xffb"), "a\u{fffd}b");
        // An incomplete character left at the end
        assert_eq!(stream.decode(b"c\xe6\x97"), "c");
        assert_eq!(stream.finish().as_deref(), Some("\u{fffd}"));
    }

    // ── build_image_reference ──────────────────────────────────────

    #[test]
    fn build_image_reference_without_digest() {
        let result = build_image_reference("myregistry/myimage:latest", None);
        assert_eq!(result, "myregistry/myimage:latest");
    }

    #[test]
    fn build_image_reference_with_empty_digest() {
        let result = build_image_reference("myregistry/myimage:latest", Some(""));
        assert_eq!(result, "myregistry/myimage:latest");
    }

    #[test]
    fn build_image_reference_with_sha256_prefixed_digest() {
        let result =
            build_image_reference("myregistry/myimage:latest", Some("sha256:abcdef1234567890"));
        assert_eq!(result, "myregistry/myimage@sha256:abcdef1234567890");
    }

    #[test]
    fn build_image_reference_with_bare_hex_digest() {
        let result = build_image_reference("myregistry/myimage:latest", Some("abcdef1234567890"));
        assert_eq!(result, "myregistry/myimage@sha256:abcdef1234567890");
    }

    #[test]
    fn build_image_reference_digest_from_coordinator_wins() {
        let image = "myregistry/myimage@sha256:existingdigest";
        let result = build_image_reference(image, Some("sha256:otherdigest"));
        assert_eq!(result, "myregistry/myimage@sha256:otherdigest");
    }

    #[test]
    fn build_image_reference_keeps_registry_port() {
        let result = build_image_reference("localhost:5000/myimage:v1", Some("sha256:abc"));
        assert_eq!(result, "localhost:5000/myimage@sha256:abc");
        let result = build_image_reference("localhost:5000/myimage", Some("sha256:abc"));
        assert_eq!(result, "localhost:5000/myimage@sha256:abc");
    }

    // ── interpret_exit_code ────────────────────────────────────────

    #[test]
    fn interpret_exit_code_zero_is_unknown() {
        // Exit code 0 is not explicitly handled (it means success, not a crash)
        let result = interpret_exit_code(0);
        assert!(result.contains("Unknown error"));
    }

    #[test]
    fn interpret_exit_code_known_codes() {
        assert!(interpret_exit_code(1).contains("General error"));
        assert!(interpret_exit_code(2).contains("Misuse of shell"));
        assert!(interpret_exit_code(126).contains("not executable"));
        assert!(interpret_exit_code(127).contains("not found"));
        assert!(interpret_exit_code(128).contains("Invalid exit"));
    }

    #[test]
    fn interpret_exit_code_signal_137_sigkill() {
        let result = interpret_exit_code(137);
        assert!(result.contains("SIGKILL"));
        assert!(result.contains("OOM"));
    }

    #[test]
    fn interpret_exit_code_signal_139_sigsegv() {
        let result = interpret_exit_code(139);
        assert!(result.contains("SIGSEGV"));
    }

    #[test]
    fn interpret_exit_code_signal_143_sigterm() {
        let result = interpret_exit_code(143);
        assert!(result.contains("SIGTERM"));
    }

    #[test]
    fn interpret_exit_code_unknown_signal_range() {
        // Code 138 = 128 + 10 = SIGUSR1, falls through to the range match
        let result = interpret_exit_code(138);
        assert!(result.contains("signal 10"));
        assert!(result.contains("SIGUSR1"));
    }

    #[test]
    fn interpret_exit_code_unknown_code() {
        let result = interpret_exit_code(42);
        assert!(result.contains("Unknown error"));
        assert!(result.contains("42"));
    }

    // ── signal_name ────────────────────────────────────────────────

    #[test]
    fn signal_name_known_signals() {
        assert_eq!(signal_name(1), "SIGHUP");
        assert_eq!(signal_name(2), "SIGINT");
        assert_eq!(signal_name(9), "SIGKILL");
        assert_eq!(signal_name(11), "SIGSEGV");
        assert_eq!(signal_name(15), "SIGTERM");
    }

    #[test]
    fn signal_name_unknown_signal() {
        assert_eq!(signal_name(99), "unknown");
        assert_eq!(signal_name(0), "unknown");
    }

    // ── ContainerConfig defaults ───────────────────────────────────

    #[test]
    fn container_config_defaults_are_security_sane() {
        let config = ContainerConfig::default();

        assert!(
            config.network_disabled,
            "network should be disabled by default"
        );
        assert!(
            config.read_only_rootfs,
            "rootfs should be read-only by default"
        );
        assert_eq!(config.timeout_seconds, 300);
        assert_eq!(config.memory_bytes, Some(8 * 1024 * 1024 * 1024)); // 8GB
        assert!(config.gpu_devices.is_none(), "no GPU by default");
        assert!(config.expected_digest.is_none());
        assert_eq!(config.sandbox_tier, Some("standard".to_string()));
        assert_eq!(config.pids_limit, DEFAULT_PIDS_LIMIT);
    }

    // ── apply_sandbox_tier ─────────────────────────────────────────

    const MB: i64 = 1024 * 1024;

    fn tiered(tier: &str) -> ContainerConfig {
        let mut config = ContainerConfig {
            sandbox_tier: Some(tier.to_string()),
            gpu_devices: Some(vec!["0".to_string()]),
            ..Default::default()
        };
        config.apply_sandbox_tier();
        config
    }

    #[test]
    fn apply_sandbox_tier_restricted() {
        // The default config carries the Island's 8 GB: capped at the ceiling
        let config = tiered("restricted");
        assert_eq!(config.memory_bytes, Some(4 * 1024 * MB));
        assert_eq!(config.timeout_seconds, 60);
        assert!(config.network_disabled);
        assert!(config.gpu_devices.is_none(), "restricted tier strips GPU");
        assert_eq!(config.cpu_quota, Some(100_000));
        assert_eq!(config.pids_limit, 256);
    }

    #[test]
    fn apply_sandbox_tier_standard() {
        let config = tiered("standard");
        assert_eq!(config.memory_bytes, Some(8 * 1024 * MB));
        assert_eq!(config.timeout_seconds, 300);
        assert!(config.network_disabled);
        assert!(config.gpu_devices.is_some());
        assert_eq!(config.cpu_quota, Some(200_000));
        assert_eq!(config.pids_limit, 512);
    }

    #[test]
    fn apply_sandbox_tier_elevated() {
        let config = tiered("elevated");
        assert_eq!(config.memory_bytes, Some(8 * 1024 * MB));
        assert_eq!(config.timeout_seconds, 600);
        assert!(
            config.network_disabled,
            "the Island's default disables network, whatever the tier"
        );
        assert!(config.gpu_devices.is_some());
        assert_eq!(config.cpu_quota, Some(400_000));
        assert_eq!(config.pids_limit, 1024);
    }

    #[test]
    fn apply_sandbox_tier_never_raises_the_islands_memory_limit() {
        let mut config = ContainerConfig {
            sandbox_tier: Some("elevated".to_string()),
            memory_bytes: Some(2048 * MB),
            ..Default::default()
        };
        config.apply_sandbox_tier();
        assert_eq!(config.memory_bytes, Some(2048 * MB));

        // Without a limit the tier's ceiling applies
        let mut config = ContainerConfig {
            sandbox_tier: Some("standard".to_string()),
            memory_bytes: None,
            ..Default::default()
        };
        config.apply_sandbox_tier();
        assert_eq!(config.memory_bytes, Some(8 * 1024 * MB));
    }

    // ── container_memory_mb ────────────────────────────────────────

    #[test]
    fn memory_is_the_cargos_need_plus_headroom() {
        let restricted = SandboxTier::RESTRICTED;
        // At least 256 MB of headroom
        assert_eq!(
            container_memory_mb(Some(512), Some(&restricted), 8192),
            Ok(768)
        );
        assert_eq!(
            container_memory_mb(Some(256), Some(&restricted), 8192),
            Ok(512)
        );
        // A quarter for larger Cargos (ocr: 2048 MB)
        assert_eq!(
            container_memory_mb(Some(2048), Some(&restricted), 8192),
            Ok(2560)
        );
        // Capped at the tier's ceiling (video Cargos: 4096 MB)
        assert_eq!(
            container_memory_mb(Some(4096), Some(&restricted), 8192),
            Ok(4096)
        );
        let elevated = SandboxTier::ELEVATED;
        assert_eq!(
            container_memory_mb(Some(8192), Some(&elevated), 32768),
            Ok(10240)
        );
    }

    #[test]
    fn memory_never_exceeds_the_islands_limit() {
        let elevated = SandboxTier::ELEVATED;
        assert_eq!(
            container_memory_mb(Some(3000), Some(&elevated), 3072),
            Ok(3072)
        );
        assert_eq!(container_memory_mb(None, Some(&elevated), 2048), Ok(2048));
        assert_eq!(container_memory_mb(Some(1000), None, 1100), Ok(1100));
    }

    #[test]
    fn a_cargo_needing_more_than_allowed_is_refused() {
        let restricted = SandboxTier::RESTRICTED;
        let err = container_memory_mb(Some(6144), Some(&restricted), 16384).unwrap_err();
        assert!(err.starts_with(NOT_ENOUGH_MEMORY), "{err}");
        assert!(err.contains("6144 MB"), "{err}");
        assert!(err.contains("restricted"), "{err}");
        assert!(err.contains("4096 MB"), "{err}");

        // The Island owner's limit is lower than the tier's ceiling
        let err = container_memory_mb(Some(4096), Some(&restricted), 2048).unwrap_err();
        assert!(err.contains("at most 2048 MB"), "{err}");
        assert!(container_memory_mb(Some(9000), None, 8192).is_err());
    }

    #[test]
    fn without_a_need_the_tier_default_applies() {
        // Older Coordinators send no required_ram_mb: limits as before
        assert_eq!(
            container_memory_mb(None, Some(&SandboxTier::RESTRICTED), 8192),
            Ok(256)
        );
        assert_eq!(
            container_memory_mb(None, Some(&SandboxTier::STANDARD), 8192),
            Ok(1024)
        );
        assert_eq!(
            container_memory_mb(None, Some(&SandboxTier::ELEVATED), 8192),
            Ok(8192)
        );
        assert_eq!(
            container_memory_mb(Some(0), Some(&SandboxTier::STANDARD), 8192),
            Ok(1024)
        );
        assert_eq!(container_memory_mb(None, None, 8192), Ok(8192));
    }

    #[test]
    fn tier_ceilings_cover_their_defaults() {
        for tier in [
            SandboxTier::RESTRICTED,
            SandboxTier::STANDARD,
            SandboxTier::ELEVATED,
        ] {
            assert!(
                tier.default_memory_mb <= tier.max_memory_mb,
                "{}",
                tier.name
            );
            assert_eq!(SandboxTier::named(tier.name), tier);
        }
    }

    #[test]
    fn apply_sandbox_tier_unknown_is_restricted() {
        let unknown = ContainerConfig {
            sandbox_tier: Some("restricted".to_string()),
            ..tiered("unknown_tier")
        };
        assert_eq!(unknown, tiered("restricted"));
        assert_eq!(SandboxTier::named(""), SandboxTier::RESTRICTED);
    }

    #[test]
    fn apply_sandbox_tier_without_tier_keeps_the_islands_limits() {
        let mut config = ContainerConfig {
            sandbox_tier: None,
            network_disabled: false,
            ..Default::default()
        };
        config.apply_sandbox_tier();
        assert_eq!(config.memory_bytes, Some(8 * 1024 * MB));
        assert_eq!(config.timeout_seconds, 300);
        assert!(!config.network_disabled);
    }

    // ── container_host_config ──────────────────────────────────────

    #[test]
    fn every_tier_is_hardened_on_top_of_dockers_default_seccomp() {
        for tier in ["restricted", "standard", "elevated", "unknown"] {
            let config = tiered(tier);
            let host = container_host_config(&config);
            assert_eq!(host.cap_drop, Some(vec!["ALL".to_string()]), "{tier}");
            assert_eq!(host.cap_add, None, "{tier}");
            // No custom seccomp profile (Docker's default applies), never
            // unconfined, and no-new-privileges
            assert_eq!(
                host.security_opt,
                Some(vec!["no-new-privileges:true".to_string()]),
                "{tier}"
            );
            assert_ne!(host.privileged, Some(true), "{tier}");
            assert_eq!(host.pids_limit, Some(config.pids_limit), "{tier}");
            assert_eq!(host.memory, config.memory_bytes, "{tier}");
            assert_eq!(host.memory_swap, config.memory_bytes, "{tier}");
            assert_eq!(host.cpu_quota, config.cpu_quota, "{tier}");
            assert_eq!(host.readonly_rootfs, Some(true), "{tier}");
        }
    }

    /// A config as the Island builds it, with the owner's network setting,
    /// after the tier is applied.
    fn tiered_with_network(tier: &str, operator_disabled: bool) -> ContainerConfig {
        let mut config = ContainerConfig {
            sandbox_tier: Some(tier.to_string()),
            network_disabled: operator_disabled,
            ..Default::default()
        };
        config.apply_sandbox_tier();
        config
    }

    #[test]
    fn the_islands_network_setting_is_a_ceiling_for_every_tier() {
        // (tier, operator network_disabled, effective network_disabled)
        let matrix = [
            ("restricted", true, true),
            ("restricted", false, true),
            ("standard", true, true),
            ("standard", false, true),
            ("elevated", true, true),
            ("elevated", false, false),
            ("unknown", true, true),
            ("unknown", false, true),
        ];
        for (tier, operator_disabled, expected) in matrix {
            let config = tiered_with_network(tier, operator_disabled);
            assert_eq!(
                config.network_disabled, expected,
                "tier {tier}, operator network_disabled {operator_disabled}"
            );
            assert_eq!(
                effective_network_disabled(operator_disabled, &SandboxTier::named(tier)),
                expected,
                "tier {tier}, operator network_disabled {operator_disabled}"
            );
        }
    }

    #[test]
    fn a_disabled_network_is_network_mode_none() {
        for tier in ["restricted", "standard", "elevated", "unknown"] {
            for operator_disabled in [true, false] {
                let config = tiered_with_network(tier, operator_disabled);
                let mode = container_host_config(&config).network_mode;
                if config.network_disabled {
                    assert_eq!(
                        mode,
                        Some("none".to_string()),
                        "tier {tier}, operator network_disabled {operator_disabled}"
                    );
                } else {
                    assert_eq!(mode, None, "tier {tier}");
                }
            }
        }
        // Without a tier the owner's setting applies as is
        for operator_disabled in [true, false] {
            let config = ContainerConfig {
                sandbox_tier: None,
                network_disabled: operator_disabled,
                ..Default::default()
            };
            assert_eq!(
                container_host_config(&config).network_mode.is_some(),
                operator_disabled
            );
        }
    }

    #[test]
    fn only_the_elevated_tier_has_network_and_only_when_the_island_allows_it() {
        assert_eq!(
            container_host_config(&tiered_with_network("elevated", false)).network_mode,
            None
        );
        assert_eq!(
            container_host_config(&tiered("elevated")).network_mode,
            Some("none".to_string()),
            "the Island's default (network_disabled = true) wins over the tier"
        );
    }

    #[test]
    fn gpu_devices_become_a_device_request() {
        let host = container_host_config(&tiered("elevated"));
        let requests = host.device_requests.expect("device request");
        assert_eq!(requests[0].device_ids, Some(vec!["0".to_string()]));
        assert!(container_host_config(&tiered("restricted"))
            .device_requests
            .is_none());
    }
}

/// Needs Docker (`cargo test --features gguf -- --ignored large_input`):
/// an input of several MB reaches the container whole.
#[cfg(test)]
mod large_input_tests {
    use super::*;

    #[tokio::test]
    #[ignore = "needs a Docker daemon"]
    async fn large_input_reaches_the_container() {
        let docker = connect().await.unwrap();
        let image = "alpine:3.20";
        let mut pull = docker.create_image(
            Some(bollard::image::CreateImageOptions {
                from_image: image,
                ..Default::default()
            }),
            None,
            None,
        );
        while let Some(step) = pull.next().await {
            step.unwrap();
        }
        // alpine's shell reads its script from stdin: a 6 MB comment line,
        // then a command that prints a line
        let input = format!("#{}\necho done", "A".repeat(6 * 1024 * 1024));
        let config = ContainerConfig {
            image: image.into(),
            input,
            timeout_seconds: 60,
            memory_bytes: Some(256 * 1024 * 1024),
            ..Default::default()
        };
        let (tx, mut rx) = mpsc::channel(100);
        let code = run_container_streaming(&docker, config, tx).await.unwrap();
        let mut stdout = String::new();
        while let Ok(output) = rx.try_recv() {
            if let ContainerOutput::Stdout(text) = output {
                stdout.push_str(&text);
            }
        }
        assert_eq!(code, 0);
        assert_eq!(stdout.trim(), "done");
    }
}
