//! Main agent logic
//!
//! Coordinates NATS connection, job execution, and heartbeats.

use crate::cache::CacheManager;
use crate::config::{AgentConfig, CapabilityOverrides};
use crate::container_output::{ContainerJobOutput, Publish};
use crate::docker::{self, ContainerConfig, ContainerOutput};
use crate::messages::{
    LARGE_INPUT_CONTAINER_RUNTIME, MEMORY_CONTAINER_RUNTIME, RESULT_CONTAINER_RUNTIME,
};
use crate::metrics::collect_system_metrics;
use crate::metrics::gpu::bandwidth_for_gpu;
use crate::metrics::gpu::GpuMetricsCollector;
use crate::nats::{
    self, AssignJob, CacheMetricsSnapshot, CancelJob, GpuMetricsSnapshot, HostCapabilities,
    JobSubscription, NatsAgent, PerformanceEstimates, PreloadRecommendation,
    RecommendationsResponse, SystemMetricsSnapshot,
};
use crate::progress::JobActivity;
use crate::security::registry::RegistryAllowlist;
use crate::security::signing::{
    normalize_digest, SignatureResult, SignatureVerifier, CARGO_VERIFICATION_FAILED,
    DIGEST_CONTAINER_RUNTIME, KEY_REFRESH_INTERVAL, SIGNED_CONTAINER_RUNTIME,
};
use crate::state::StateManager;
use crate::update::{unlocks, UpdateChecker};
use crate::wasm::{WasmConfig, WasmExecutor, WasmOutput};
use anyhow::{Context, Result};
use bollard::Docker;
use dashmap::DashMap;
use futures_util::StreamExt;
use rand::Rng;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;
use sysinfo::System;
use tokio::select;
use tokio::sync::{mpsc, watch, RwLock};
use tracing::{debug, error, info, instrument, warn};

/// Maximum backoff delay for reconnection attempts (30 seconds)
const MAX_BACKOFF_SECS: u64 = 30;
/// Initial backoff delay (1 second)
const INITIAL_BACKOFF_SECS: u64 = 1;
/// Jitter range for backoff (±25%)
const JITTER_MIN: f64 = 0.75;
const JITTER_MAX: f64 = 1.25;

/// The main agent that coordinates all activity
pub struct Agent {
    config: AgentConfig,
    docker: Option<Docker>,
    nats: NatsAgent,
    state: Arc<RwLock<StateManager>>,
    cache: Arc<CacheManager>,
    /// Signature verifier for workload images
    signature_verifier: Arc<SignatureVerifier>,
    /// Registry allowlist for container image validation
    registry_allowlist: Arc<RegistryAllowlist>,
    active_jobs: Arc<AtomicU32>,
    shutdown: Arc<AtomicBool>,
    /// Map of job_id -> cancel sender for running jobs
    job_cancellers: Arc<DashMap<String, watch::Sender<bool>>>,
}

impl Agent {
    /// Create a new agent
    pub async fn new(config: AgentConfig, docker: Option<Docker>) -> Result<Self> {
        // Load persistent state
        let mut state = StateManager::new().await?;

        // Use config host_id if set, otherwise get/create a stable one from state
        let host_id = if let Some(ref id) = config.host_id {
            id.clone()
        } else {
            state.get_or_create_host_id().await?
        };

        info!("Island ID: {}", host_id);
        info!("State loaded (paired: {})", state.is_paired());

        // Initialize cache manager for cold-start optimization (requires Docker)
        let cache = match docker {
            Some(ref d) => CacheManager::new(d.clone(), config.cache.clone()),
            None => CacheManager::new_without_docker(config.cache.clone()),
        };

        // Initialize signature verifier: bundled and configured keys now,
        // the Coordinator's from the cache; fresh ones arrive from the
        // background refresh started in `run` (no wait at startup).
        let signature_verifier = SignatureVerifier::new(config.signing.clone());
        if signature_verifier.is_enabled() {
            if let Err(e) = signature_verifier.load_keys_from_cache().await {
                debug!("Failed to load cached signing keys: {}", e);
            }
            info!(
                "Cargo signature verification enabled ({} trusted keys so far)",
                signature_verifier.key_count()
            );
        } else {
            info!("Cargo signature verification disabled");
        }

        // Initialize registry allowlist
        let registry_allowlist = if !config.registry.enabled {
            info!("Registry allowlist disabled");
            RegistryAllowlist::disabled()
        } else if config.registry.allowed.is_empty() {
            let allowlist =
                RegistryAllowlist::new().with_require_digest(config.registry.require_digest);
            info!(
                "Registry allowlist enabled with defaults (require_digest: {})",
                config.registry.require_digest
            );
            allowlist
        } else {
            let allowlist = RegistryAllowlist::with_registries(config.registry.allowed.clone())
                .with_require_digest(config.registry.require_digest);
            info!(
                "Registry allowlist enabled: {} registries (require_digest: {})",
                config.registry.allowed.len(),
                config.registry.require_digest
            );
            allowlist
        };

        // Initialize model cache for GGUF/ONNX/diffusers models
        let model_cache = Arc::new(
            crate::model_cache::ModelCache::new(&config.model_cache)
                .context("Failed to initialize model cache")?,
        );
        model_cache.init().await?;
        state.set_model_cache(model_cache);

        // Connect to NATS, with this Island's own login when it has one
        let login = island_login(&config, &host_id, &mut state, None).await;
        let had_login = login.is_some();
        let mut nats =
            NatsAgent::connect(&config.coordinator.nats_url, host_id.clone(), login).await?;

        // The server refused the stored token: revoked, or replaced by another
        // claim for this id before it was confirmed. Ask for a new one.
        if had_login && !nats.has_own_login() {
            let refused = state.island_token().map(str::to_string);
            if let Some(login) = island_login(&config, &host_id, &mut state, refused).await {
                nats =
                    NatsAgent::connect(&config.coordinator.nats_url, host_id, Some(login)).await?;
            }
        }

        Ok(Self {
            config,
            docker,
            nats,
            state: Arc::new(RwLock::new(state)),
            cache: Arc::new(cache),
            signature_verifier: Arc::new(signature_verifier),
            registry_allowlist: Arc::new(registry_allowlist),
            active_jobs: Arc::new(AtomicU32::new(0)),
            shutdown: Arc::new(AtomicBool::new(false)),
            job_cancellers: Arc::new(DashMap::new()),
        })
    }

    /// Run the agent
    pub async fn run(&self) -> Result<()> {
        // Refresh the Coordinator's signing keys now and every hour; the next
        // heartbeat advertises (or drops) container-signed accordingly
        if self.signature_verifier.trusts_coordinator_keys() {
            let verifier = self.signature_verifier.clone();
            let keys_url = crate::credentials::api_url_for(
                self.config.coordinator.api_url.as_deref(),
                &self.config.coordinator.nats_url,
            )
            .map(|url| format!("{}/api/v1/signing-keys", url));
            tokio::spawn(async move {
                let mut interval = tokio::time::interval(KEY_REFRESH_INTERVAL);
                loop {
                    interval.tick().await;
                    let before = verifier.can_verify();
                    match verifier
                        .load_keys_from_coordinator(keys_url.as_deref())
                        .await
                    {
                        Ok(_) => {
                            let after = verifier.can_verify();
                            if after != before {
                                info!(
                                    "Cargo signing keys: {} trusted; signed container Cargos {}",
                                    verifier.key_count(),
                                    if after {
                                        "offered"
                                    } else {
                                        "no longer offered"
                                    }
                                );
                            }
                        }
                        Err(e) => warn!("Could not refresh Cargo signing keys: {:#}", e),
                    }
                }
            });
        }

        // Initialize cache (pre-pull configured images)
        if let Err(e) = self.cache.init().await {
            warn!("Cache initialization failed (non-fatal): {}", e);
        }

        // Detect capabilities once at startup
        let capabilities = self.detect_capabilities();

        // Preload starter models based on hardware (background task)
        {
            let starter_models = crate::preload::select_starter_models(
                capabilities.ram_mb,
                capabilities.gpu_vram_mb,
                &self.config.preload,
            );
            if !starter_models.is_empty() {
                let state = self.state.clone();
                tokio::spawn(async move {
                    let st = state.read().await;
                    if let Some(cache) = st.model_cache() {
                        crate::preload::preload_models(cache, starter_models).await;
                    }
                });
            }
        }

        // Initial registration
        self.register_and_setup(&capabilities).await?;

        // Request pairing if needed
        self.check_and_request_pairing().await;

        // Create channel for job completion notifications
        let (job_done_tx, mut job_done_rx) = mpsc::channel::<String>(32);

        // Subscribe to job assignments (JetStream with core NATS fallback)
        let mut job_subscriber = self.nats.subscribe_jobs().await?;
        info!("Job subscription established");

        // Subscribe to cancel requests
        let mut cancel_subscriber = self.nats.subscribe_cancel().await?;

        // Subscribe to peer probe requests (for peer-to-peer RTT measurement)
        let mut probe_subscriber = self.nats.subscribe_probes().await?;

        // Subscribe to preload recommendations from coordinator
        let mut preload_subscriber = self.nats.subscribe_preload().await?;

        // Subscribe to control messages (the Coordinator announces approval here)
        let mut control_subscriber = self.nats.subscribe_control().await?;

        let mut consecutive_failures: u32 = 0;

        // GPU metrics collector
        let mut gpu_collector = GpuMetricsCollector::new();

        // Cache cleanup interval (every 5 minutes)
        let mut cache_cleanup_interval = tokio::time::interval(Duration::from_secs(300));
        cache_cleanup_interval.tick().await; // consume first immediate tick

        // Update checker (30 min interval; has internal rate limiting with jitter)
        let mut update_checker = match UpdateChecker::new() {
            Ok(checker) => Some(checker),
            Err(e) => {
                warn!("Failed to initialize update checker: {}", e);
                None
            }
        };
        let mut update_check_interval = tokio::time::interval(Duration::from_secs(1800));
        update_check_interval.tick().await; // consume first immediate tick

        // Recommendation polling interval (every 15 minutes)
        let mut recommendation_tick = tokio::time::interval(Duration::from_secs(900));
        recommendation_tick.tick().await; // consume first immediate tick

        // Taken once: a heartbeat must not wait for the state lock
        let model_cache = self.state.read().await.model_cache().cloned();

        // Heartbeat interval
        let mut heartbeat_interval = tokio::time::interval(Duration::from_secs(10));

        info!("Agent running. Waiting for jobs...");

        loop {
            select! {
                // Heartbeat tick
                _ = heartbeat_interval.tick() => {
                    let active = self.active_jobs.load(Ordering::Relaxed);

                    let gpu_metrics = gpu_collector.collect().map(|gpus| {
                        gpus.into_iter().map(|g| GpuMetricsSnapshot {
                            index: g.index,
                            utilization_percent: g.utilization_percent,
                            memory_used_mb: g.memory_used_mb,
                            memory_total_mb: g.memory_total_mb,
                            temperature_c: g.temperature_c,
                            power_draw_w: g.power_draw_w,
                        }).collect()
                    });

                    let sys = collect_system_metrics();
                    let system_snapshot = Some(SystemMetricsSnapshot {
                        cpu_percent: sys.cpu_percent,
                        memory_used_mb: sys.memory_used_mb,
                        memory_total_mb: sys.memory_total_mb,
                        disk_used_gb: sys.disk_used_gb,
                        disk_total_gb: sys.disk_total_gb,
                    });

                    let cache_stats = self.cache.get_stats().await;
                    let cache_snapshot = Some(CacheMetricsSnapshot {
                        cached_image_count: cache_stats.cached_image_count,
                        cached_size_mb: cache_stats.cached_size_mb,
                        warm_workload_count: cache_stats.warm_workload_count,
                        warm_workload_ids: cache_stats.warm_workload_ids,
                    });

                    let mut perf_estimates = self.compute_performance_estimates(&capabilities);

                    if let Some(model_cache) = &model_cache {
                        perf_estimates.cached_models = Some(model_cache.cached_models().await);
                    }

                    // Measure NATS RTT for pipeline formation scoring
                    perf_estimates.nats_rtt_ms = self.nats.measure_rtt().await;

                    // Discover public address via STUN (for QUIC direct transport)
                    #[cfg(feature = "pipeline")]
                    if perf_estimates.public_addr.is_none() {
                        match crate::stun::discover_public_addr().await {
                            Ok(result) => {
                                perf_estimates.public_addr = Some(result.public_addr.to_string());
                            }
                            Err(e) => {
                                debug!("STUN discovery failed: {}", e);
                            }
                        }
                    }

                    // Build asking prices map from config
                    let asking_prices = {
                        let pricing = &self.config.pricing;
                        if pricing.default_price.is_none() && pricing.workloads.is_empty() {
                            None
                        } else {
                            let mut prices = pricing.workloads.clone();
                            if let Some(ref default_price) = pricing.default_price {
                                prices.insert("_default".to_string(), default_price.clone());
                            }
                            Some(prices)
                        }
                    };

                    if let Err(e) = self.nats.send_enhanced_heartbeat(
                        active, system_snapshot, gpu_metrics, None, cache_snapshot, Some(perf_estimates), asking_prices
                    ).await {
                        warn!("Failed to send heartbeat: {}", e);
                        consecutive_failures += 1;

                        // If heartbeats are failing, subscription might be stale
                        if consecutive_failures >= 3 {
                            warn!("Multiple heartbeat failures, attempting to resubscribe...");
                            let mut core_sub = match self.nats.subscribe_jobs_core().await {
                                Ok(sub) => sub,
                                Err(e) => {
                                    error!("Failed to create recovery subscriber: {}", e);
                                    continue;
                                }
                            };
                            match self.recover_subscription(&capabilities, &mut core_sub).await {
                                Ok(()) => {
                                    job_subscriber = JobSubscription::Core(core_sub);
                                    consecutive_failures = 0;
                                    info!("Successfully recovered subscription");
                                }
                                Err(e) => {
                                    error!("Failed to recover subscription: {}", e);
                                }
                            }
                        }
                    } else {
                        consecutive_failures = 0;
                    }
                }

                // Job assignment received (or subscription closed)
                msg = job_subscriber.next() => {
                    match msg {
                        Some(msg) => {
                            match nats::parse_job_assignment(&msg) {
                                Ok(job) => {
                                    info!("Received job assignment: {}", job.job_id);
                                    self.spawn_job(job, job_done_tx.clone());
                                }
                                Err(e) => {
                                    error!("Failed to parse job assignment: {}", e);
                                }
                            }
                        }
                        None => {
                            // Subscription closed - need to recover with core NATS
                            warn!("Job subscription closed, attempting to recover...");
                            // Recover into a core NATS subscriber
                            let mut core_sub = match self.nats.subscribe_jobs_core().await {
                                Ok(sub) => sub,
                                Err(e) => {
                                    error!("Failed initial recovery: {}", e);
                                    continue;
                                }
                            };
                            match self.recover_subscription(&capabilities, &mut core_sub).await {
                                Ok(()) => {
                                    job_subscriber = JobSubscription::Core(core_sub);
                                    info!("Successfully recovered subscription (core NATS)");
                                }
                                Err(e) => {
                                    error!("Failed to recover subscription after retries: {}", e);
                                }
                            }
                        }
                    }
                }

                // Job completed
                Some(job_id) = job_done_rx.recv() => {
                    self.active_jobs.fetch_sub(1, Ordering::Relaxed);
                    // Clean up canceller
                    self.job_cancellers.remove(&job_id);
                    info!("Job {} completed", job_id);
                }

                // Cancel request received
                msg = cancel_subscriber.next() => {
                    if let Some(msg) = msg {
                        if let Ok(cancel) = serde_json::from_slice::<CancelJob>(&msg.payload) {
                            info!("Received cancel request for job {}", cancel.job_id);
                            // Signal cancellation to the running job
                            if let Some(sender) = self.job_cancellers.get(&cancel.job_id) {
                                let _ = sender.send(true);
                                info!("Signaled cancellation for job {}", cancel.job_id);
                            } else {
                                debug!("Job {} not found in active jobs (may have already completed)", cancel.job_id);
                            }
                        }
                    }
                }

                // Control message from the Coordinator
                msg = control_subscriber.next() => {
                    if let Some(msg) = msg {
                        if let Some(notice) = crate::nats::control_notice(&msg.payload) {
                            info!("{}", notice);
                        }
                        // With its own login the Island's permissions are set when it
                        // connects, so reconnect to get the approved ones and pick up Jobs.
                        if crate::nats::is_approval(&msg.payload) && self.nats.has_own_login() {
                            // Also sent when the owner confirms this Island's login
                            if let Err(e) = self.state.write().await.set_login_confirmation(None).await {
                                debug!("Could not clear the login confirmation code: {}", e);
                            }
                            match self.nats.reconnect().await {
                                Ok(()) => match self.nats.subscribe_jobs().await {
                                    Ok(sub) => {
                                        job_subscriber = sub;
                                        info!("Reconnected with the approved permissions");
                                    }
                                    Err(e) => warn!("Could not subscribe to Jobs after approval: {}", e),
                                },
                                Err(e) => warn!("Could not reconnect after approval: {}. Restart the Island to receive Jobs.", e),
                            }
                        }
                    }
                }

                // Peer probe request — respond immediately for RTT measurement
                msg = probe_subscriber.next() => {
                    if let Some(msg) = msg {
                        if let Some(reply) = msg.reply {
                            let _ = self.nats.client().publish(reply, "pong".into()).await;
                        }
                    }
                }

                // Preload recommendation from coordinator (via NATS push)
                msg = preload_subscriber.next() => {
                    if let Some(msg) = msg {
                        match serde_json::from_slice::<PreloadRecommendation>(&msg.payload) {
                            Ok(rec) => {
                                info!("Preload recommendation: {} (demand: {:?})", rec.workload_slug, rec.queued_demand);
                                // Downloads need the owner's consent, as in fetch_recommendations
                                if self.config.preload.enabled {
                                    let state = self.state.clone();
                                    tokio::spawn(async move {
                                        let model_cache = state.read().await.model_cache().cloned();
                                        if let Some(model_cache) = model_cache {
                                            preload_recommended(&model_cache, &rec).await;
                                        }
                                    });
                                }
                            }
                            Err(e) => {
                                warn!("Failed to parse preload recommendation: {}", e);
                            }
                        }
                    }
                }

                // Periodic recommendation polling (every 15 minutes via HTTP API)
                _ = recommendation_tick.tick() => {
                    self.fetch_recommendations().await;
                }

                // Cache cleanup (every 5 minutes)
                _ = cache_cleanup_interval.tick() => {
                    self.cache.cleanup_stale().await;
                    let evicted = self.cache.evict_lru().await;
                    if evicted > 0 {
                        info!(evicted_count = evicted, "Cache LRU eviction completed");
                    }
                }

                // Update check (every 30 minutes)
                _ = update_check_interval.tick() => {
                    if let Some(ref mut checker) = update_checker {
                        match checker.check_for_update().await {
                            Ok(Some(info)) => {
                                // Announce only; installing it is the operator's call.
                                warn!(
                                    "Island {} is available (this Island runs {}). To update, stop the Island and run: {}",
                                    info.latest_version.as_deref().unwrap_or("?"),
                                    checker.current_version(),
                                    crate::update::UPDATE_COMMAND,
                                );
                                // Name the catalog models the update would add, without
                                // holding up the notice or the loop; skipped on any error.
                                let api_url = crate::credentials::api_url_for(
                                    self.config.coordinator.api_url.as_deref(),
                                    &self.config.coordinator.nats_url,
                                )
                                .unwrap_or_else(|| unlocks::DEFAULT_API_URL.to_string());
                                let advertised = self
                                    .compute_performance_estimates(&capabilities)
                                    .supported_runtimes;
                                let ram_mb = capabilities.ram_mb;
                                tokio::spawn(async move {
                                    let line =
                                        unlocks::fetch_unlocks_line(&api_url, &advertised, ram_mb);
                                    if let Some(line) = line.await {
                                        warn!("{}", line);
                                    }
                                });
                            }
                            Ok(None) => {} // No update or rate-limited
                            Err(e) => debug!(error = %e, "Update check failed"),
                        }
                    }
                }

                // Shutdown signal
                _ = tokio::signal::ctrl_c() => {
                    info!("Received shutdown signal");
                    self.shutdown.store(true, Ordering::Relaxed);
                    break;
                }
            }
        }

        // Wait for active jobs to complete (with timeout)
        let active = self.active_jobs.load(Ordering::Relaxed);
        if active > 0 {
            info!("Waiting for {} active job(s) to complete...", active);
            tokio::time::sleep(Duration::from_secs(30)).await;
        }

        // Free the cached llama.cpp model before the GPU backend tears down
        #[cfg(feature = "gguf")]
        crate::gguf::unload_model();

        info!("Agent shutdown complete");
        Ok(())
    }

    /// Register with coordinator
    async fn register_and_setup(&self, capabilities: &HostCapabilities) -> Result<()> {
        self.nats
            .register(capabilities.clone(), self.config.host.name.clone())
            .await?;
        Ok(())
    }

    /// Recover subscription with exponential backoff
    async fn recover_subscription(
        &self,
        capabilities: &HostCapabilities,
        subscriber: &mut async_nats::Subscriber,
    ) -> Result<()> {
        let mut backoff = Duration::from_secs(INITIAL_BACKOFF_SECS);
        let max_backoff = Duration::from_secs(MAX_BACKOFF_SECS);
        let mut attempts = 0;
        const MAX_ATTEMPTS: u32 = 10;

        while attempts < MAX_ATTEMPTS {
            attempts += 1;

            // Apply jitter to prevent thundering herd
            let jitter = rand::thread_rng().gen_range(JITTER_MIN..JITTER_MAX);
            let backoff_with_jitter = backoff.mul_f64(jitter);

            info!(
                "Attempting to recover subscription (attempt {}/{}, backoff {:?})",
                attempts, MAX_ATTEMPTS, backoff_with_jitter
            );

            // Wait with jittered backoff
            tokio::time::sleep(backoff_with_jitter).await;

            // Try to re-register first (in case coordinator lost our state)
            if let Err(e) = self
                .nats
                .register(capabilities.clone(), self.config.host.name.clone())
                .await
            {
                warn!("Failed to re-register: {}", e);
                backoff = std::cmp::min(backoff * 2, max_backoff);
                continue;
            }

            // Try to resubscribe (core NATS for recovery)
            match self.nats.subscribe_jobs_core().await {
                Ok(new_subscriber) => {
                    *subscriber = new_subscriber;
                    info!(
                        "Subscription recovered successfully after {} attempts",
                        attempts
                    );
                    return Ok(());
                }
                Err(e) => {
                    warn!("Failed to resubscribe: {}", e);
                    backoff = std::cmp::min(backoff * 2, max_backoff);
                }
            }
        }

        anyhow::bail!(
            "Failed to recover subscription after {} attempts",
            MAX_ATTEMPTS
        )
    }

    /// Fetch preload recommendations from the coordinator HTTP API
    async fn fetch_recommendations(&self) {
        // Downloads on the operator's behalf need their consent ([preload] enabled).
        if !self.config.preload.enabled {
            return;
        }
        let api_url = match &self.config.coordinator.api_url {
            Some(url) => url,
            None => return, // no API URL configured, skip
        };

        let host_id = self.nats.host_id();
        let url = format!(
            "{}/api/v1/island/recommendations?host_id={}",
            api_url, host_id
        );

        let client = reqwest::Client::new();
        let body = match client.get(&url).send().await {
            Ok(resp) if resp.status().is_success() => {
                match resp.json::<RecommendationsResponse>().await {
                    Ok(body) => body,
                    Err(e) => {
                        warn!("Failed to parse recommendations: {}", e);
                        return;
                    }
                }
            }
            Ok(resp) => {
                warn!("Recommendations API returned {}", resp.status());
                return;
            }
            Err(e) => {
                warn!("Failed to fetch recommendations: {}", e);
                return;
            }
        };

        let wanted = models_to_preload(body.recommendations);
        if wanted.is_empty() {
            return;
        }
        // One round at a time: a large download can outlast the 15-minute tick.
        let Some(running) = PreloadRound::start() else {
            debug!("Previous recommendation preload still running; skipping this round");
            return;
        };
        let state = self.state.clone();
        tokio::spawn(async move {
            let _running = running;
            let st = state.read().await;
            let Some(model_cache) = st.model_cache().cloned() else {
                return;
            };
            drop(st);
            // One download at a time, most wanted first.
            for rec in wanted {
                preload_recommended(&model_cache, &rec).await;
            }
        });
    }

    /// Detect Island capabilities
    fn detect_capabilities(&self) -> HostCapabilities {
        // Detect RAM using sysinfo
        let mut sys = System::new_all();
        sys.refresh_memory();
        let ram_mb = (sys.total_memory() / 1024 / 1024) as u32;

        // Detect GPU using nvidia-smi
        let (gpu_model, gpu_vram_mb) = detect_nvidia_gpu();

        let capabilities = apply_capability_overrides(
            HostCapabilities {
                gpu_model,
                gpu_vram_mb,
                cpu_cores: num_cpus::get() as u32,
                ram_mb,
                region: effective_region(self.config.host.region.as_deref()),
            },
            &self.config.host.capability_overrides,
        );

        info!(
            "Detected capabilities: {} CPU cores, {} MB RAM, GPU: {:?} ({:?} MB VRAM)",
            capabilities.cpu_cores,
            capabilities.ram_mb,
            capabilities.gpu_model,
            capabilities.gpu_vram_mb
        );

        capabilities
    }

    /// Compute performance estimates from hardware capabilities.
    /// These are sent with each heartbeat so the coordinator can rank Islands.
    fn compute_performance_estimates(
        &self,
        capabilities: &HostCapabilities,
    ) -> PerformanceEstimates {
        let mut estimates =
            compute_performance_estimates_from_capabilities(capabilities, self.docker.is_some());
        advertise_container_capabilities(
            &mut estimates.supported_runtimes,
            self.docker.is_some(),
            self.signature_verifier.can_verify(),
            self.config.signing.require_signature,
        );
        if self.docker.is_some() {
            estimates.container_memory_mb = Some(self.config.workload.resource_limits.memory_mb);
        }

        debug!(
            "Performance estimates: bandwidth={:?} GB/s, llm_tok_s={:?}, max_containers={:?}, wasm_mem={:?}MB",
            estimates.gpu_bandwidth_gb_s,
            estimates.estimated_llm_tok_s,
            estimates.max_concurrent_containers,
            estimates.wasm_memory_limit_mb
        );

        estimates
    }

    /// Check if this Island needs pairing and request a pairing code if so
    async fn check_and_request_pairing(&self) {
        // Check if already paired locally
        {
            let state = self.state.read().await;
            if state.is_paired() {
                info!("Island is already paired (from local state)");
                return;
            }
        }

        match self.nats.request_pairing().await {
            Ok(response) => {
                if response.success {
                    if let Some(code) = response.code {
                        info!("========================================");
                        info!("       ISLAND PAIRING CODE: {}", code);
                        info!("========================================");
                        if let Some(url) = response.pair_url {
                            info!("Sign in and enter the code at {}", url);
                        }
                        info!("After pairing, the team approves the Island. It receives Jobs once approved.");
                        if let Some(expires) = response.expires_in_seconds {
                            info!("Code expires in {} minutes", expires / 60);
                        }
                        info!("========================================");
                    }
                } else if let Some(error) = response.error {
                    if error.contains("already paired") {
                        info!("Island is already paired to an account");
                        // Mark as paired in local state
                        let mut state = self.state.write().await;
                        if let Err(e) = state.set_paired(None).await {
                            warn!("Failed to save pairing state: {}", e);
                        }
                    } else {
                        warn!("Pairing request failed: {}", error);
                    }
                }
            }
            Err(e) => {
                // Don't fail startup if pairing request fails
                // This can happen if coordinator doesn't support pairing yet
                warn!(
                    "Could not get a pairing code: {:#}. Restart the Island to try again.",
                    e
                );
            }
        }
    }

    /// Spawn a job execution task
    fn spawn_job(&self, job: AssignJob, done_tx: mpsc::Sender<String>) {
        self.active_jobs.fetch_add(1, Ordering::Relaxed);

        // Create cancel channel for this job
        let (cancel_tx, cancel_rx) = watch::channel(false);
        self.job_cancellers.insert(job.job_id.clone(), cancel_tx);

        let docker = self.docker.clone();
        let nats = self.nats.clone();
        let config = self.config.clone();
        let shutdown = self.shutdown.clone();
        let state = self.state.clone();
        let cache = self.cache.clone();
        let signature_verifier = self.signature_verifier.clone();
        let registry_allowlist = self.registry_allowlist.clone();

        tokio::spawn(async move {
            let job_id = job.job_id.clone();
            let workload_id = job.workload_id.clone();
            let image = job
                .container_image
                .clone()
                .unwrap_or_else(|| config.workload.llm_chat_image.clone());

            let result = execute_job(
                &docker,
                &nats,
                &config,
                &state,
                &cache,
                &signature_verifier,
                &registry_allowlist,
                job,
                shutdown,
                cancel_rx,
            )
            .await;

            match &result {
                Ok(()) => {
                    // Record successful workload run for cache warmth tracking
                    if let Some(ref wid) = workload_id {
                        cache.record_workload_run(wid, &image).await;
                    }
                }
                Err(e) => {
                    error!("Job {} failed: {}", job_id, e);
                    let _ = nats
                        .publish_status(&job_id, "failed", Some(e.to_string()))
                        .await;
                }
            }

            let _ = done_tx.send(job_id).await;
        });
    }
}

/// Execute a single job (routes to container or WASM executor)
#[allow(clippy::too_many_arguments)]
#[instrument(
    // `job` holds the Consumer's prompt and must never reach the log
    skip(docker, nats, config, state, cache, signature_verifier, registry_allowlist, job, _shutdown, cancel_rx),
    fields(
        job_id = %job.job_id,
        workload_id = ?job.workload_id,
        runtime_type = %job.runtime_type,
    )
)]
async fn execute_job(
    docker: &Option<Docker>,
    nats: &NatsAgent,
    config: &AgentConfig,
    state: &Arc<RwLock<StateManager>>,
    cache: &Arc<CacheManager>,
    signature_verifier: &Arc<SignatureVerifier>,
    registry_allowlist: &Arc<RegistryAllowlist>,
    job: AssignJob,
    _shutdown: Arc<AtomicBool>,
    cancel_rx: watch::Receiver<bool>,
) -> Result<()> {
    let job_id = &job.job_id;

    // Check if already cancelled before starting
    if *cancel_rx.borrow() {
        nats.publish_status(job_id, "cancelled", None).await?;
        return Ok(());
    }

    // Notify started
    nats.publish_status(job_id, "started", None).await?;

    let progress = Arc::new(JobActivity::default());

    // Every runtime runs under one lease keeper: a Job whose lease runs out is
    // failed by the Coordinator ("Island stopped responding")
    keep_renewing(
        Box::pin(run_job(
            docker,
            nats,
            config,
            state,
            cache,
            signature_verifier,
            registry_allowlist,
            &job,
            &progress,
            cancel_rx,
        )),
        Duration::from_secs(LEASE_RENEWAL_INTERVAL_SECS),
        || async {
            if let Err(e) = nats
                .renew_lease(job_id, LEASE_EXTENSION_SECS, &progress)
                .await
            {
                // The Job goes on; the Coordinator handles an expired lease
                warn!("Failed to renew lease for job {}: {}", job_id, e);
            }
        },
    )
    .await
}

/// Runs `work` to its end, calling `renew` every `interval` until then.
async fn keep_renewing<W, R, F>(mut work: W, interval: Duration, renew: R) -> W::Output
where
    W: std::future::Future + Unpin,
    R: Fn() -> F,
    F: std::future::Future<Output = ()>,
{
    let mut ticks = tokio::time::interval(interval);
    ticks.tick().await; // The first tick is immediate; the lease is fresh
    loop {
        select! {
            result = &mut work => return result,
            _ = ticks.tick() => renew().await,
        }
    }
}

/// Runs a started Job with the runtime it asks for
#[allow(clippy::too_many_arguments)]
async fn run_job(
    docker: &Option<Docker>,
    nats: &NatsAgent,
    config: &AgentConfig,
    state: &Arc<RwLock<StateManager>>,
    cache: &Arc<CacheManager>,
    signature_verifier: &Arc<SignatureVerifier>,
    registry_allowlist: &Arc<RegistryAllowlist>,
    job: &AssignJob,
    #[allow(unused_variables)] progress: &Arc<JobActivity>,
    cancel_rx: watch::Receiver<bool>,
) -> Result<()> {
    let job_id = &job.job_id;

    // Check for pipeline config first — pipeline jobs bypass normal runtime dispatch
    #[cfg(feature = "pipeline")]
    if let Some(ref pc_value) = job.pipeline_config {
        match serde_json::from_value::<crate::pipeline::PipelineConfig>(pc_value.clone()) {
            Ok(pipeline_config) => {
                return crate::pipeline::execute_pipeline_job(
                    nats,
                    state,
                    job,
                    pipeline_config,
                    cancel_rx,
                )
                .await;
            }
            Err(e) => {
                tracing::error!(
                    "Failed to parse pipeline_config: {}, falling back to normal dispatch",
                    e
                );
            }
        }
    }

    // Check for expert config — MoE jobs bypass normal runtime dispatch
    #[cfg(feature = "pipeline")]
    if let Some(ref ec_value) = job.expert_config {
        match serde_json::from_value::<crate::expert::ExpertConfig>(ec_value.clone()) {
            Ok(expert_config) => {
                return crate::expert::execute_expert_job(
                    nats,
                    state,
                    job,
                    expert_config,
                    cancel_rx,
                )
                .await;
            }
            Err(e) => {
                tracing::error!(
                    "Failed to parse expert_config: {}, falling back to normal dispatch",
                    e
                );
            }
        }
    }

    // Check for speculative config — draft/verify jobs bypass normal dispatch
    #[cfg(feature = "pipeline")]
    if let Some(ref sc_value) = job.speculative_config {
        match serde_json::from_value::<crate::speculative::SpeculativeConfig>(sc_value.clone()) {
            Ok(spec_config) => {
                return crate::speculative::execute_speculative_job(
                    nats,
                    state,
                    job,
                    spec_config,
                    cancel_rx,
                )
                .await;
            }
            Err(e) => {
                tracing::error!(
                    "Failed to parse speculative_config: {}, falling back to normal dispatch",
                    e
                );
            }
        }
    }

    // Check for training config — federated training jobs
    #[cfg(feature = "pipeline")]
    if let Some(ref tc_value) = job.training_config {
        match serde_json::from_value::<crate::training::TrainingConfig>(tc_value.clone()) {
            Ok(training_config) => {
                return crate::training::execute_training_job(
                    nats,
                    state,
                    job,
                    training_config,
                    cancel_rx,
                )
                .await;
            }
            Err(e) => {
                tracing::error!(
                    "Failed to parse training_config: {}, falling back to normal dispatch",
                    e
                );
            }
        }
    }

    // Check for exo config — multi-Island Exo cluster jobs bypass normal dispatch
    #[cfg(feature = "exo")]
    if let Some(ref exo_value) = job.exo_config {
        match serde_json::from_value::<crate::exo::ExoConfig>(exo_value.clone()) {
            Ok(exo_config) => {
                return crate::exo::execute_exo_job(nats, state, job, exo_config, cancel_rx).await;
            }
            Err(e) => {
                tracing::error!(
                    "Failed to parse exo_config: {}, falling back to normal dispatch",
                    e
                );
            }
        }
    }

    // Route based on runtime type
    match job.runtime_type.as_str() {
        "wasm" => execute_wasm_job(nats, state, job, cancel_rx).await,
        #[cfg(feature = "onnx")]
        "onnx" => crate::onnx::execute_onnx_job(nats, state, job, cancel_rx).await,
        #[cfg(feature = "gguf")]
        "llmcpp" => {
            crate::gguf::execute_gguf_job(nats, state, config, job, progress, cancel_rx).await
        }
        #[cfg(feature = "diffusers")]
        "diffusers" => {
            crate::diffusers::execute_diffusers_job(nats, state, config, job, progress, cancel_rx)
                .await
        }
        _ => {
            let docker = docker.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "Job {} requires Docker but Docker is not available. Install Docker to run container workloads.",
                    job_id
                )
            })?;
            execute_container_job(
                docker,
                nats,
                config,
                cache,
                signature_verifier,
                registry_allowlist,
                job,
                cancel_rx,
            )
            .await
        }
    }
}

/// Execute a WASM workload
async fn execute_wasm_job(
    nats: &NatsAgent,
    state: &Arc<RwLock<StateManager>>,
    job: &AssignJob,
    mut cancel_rx: watch::Receiver<bool>,
) -> Result<()> {
    let job_id = &job.job_id;

    let wasm_url = job
        .wasm_url
        .as_ref()
        .context("WASM workload missing wasm_url")?;

    info!("Executing WASM workload: {}", wasm_url);

    // Get WASM module path (download and cache if URL, or use directly if local path)
    let wasm_path = if wasm_url.starts_with("http://") || wasm_url.starts_with("https://") {
        // Download and cache the WASM module
        let state_guard = state.read().await;
        let cached_path = state_guard
            .get_wasm_module(wasm_url, job.wasm_hash.as_deref())
            .await
            .context("Failed to download/cache WASM module")?;
        cached_path.to_string_lossy().to_string()
    } else {
        // Assume it's a local path
        wasm_url.clone()
    };

    // Prepare input
    let input_json = serde_json::to_string(&job.input).context("Failed to serialize job input")?;

    let wasm_config = WasmConfig {
        module_path: wasm_path,
        input: input_json,
        timeout_seconds: DEFAULT_WASM_TIMEOUT_SECS,
        expected_hash: job.wasm_hash.clone(),
        ..Default::default()
    };

    // Create WASM executor
    let executor = WasmExecutor::new()?;

    // Create channel for WASM output
    let (output_tx, mut output_rx) = mpsc::channel::<WasmOutput>(256);

    // Spawn WASM runner
    let wasm_handle = tokio::spawn(async move { executor.run(wasm_config, output_tx).await });

    // The same output handling as for containers: a Cargo's own error fails the
    // Job, and results are delivered before the Job may succeed.
    let mut output = ContainerJobOutput::new();
    let mut results = ResultSender::start(nats.clone(), job_id.clone(), job.result_ack);
    let mut exit_code: i32 = 0;
    let mut timed_out = false;
    let mut cancelled = false;

    loop {
        select! {
            next = output_rx.recv() => {
                let Some(next) = next else { break };
                match next {
                    WasmOutput::Stdout(text) => {
                        for message in output.stdout(&text) {
                            publish_container_output(nats, job_id, message, &results).await?;
                        }
                    }
                    WasmOutput::Stderr(text) => output.stderr(&text),
                    WasmOutput::Failed(reason) => output.fail(reason),
                    WasmOutput::Exit(code) => {
                        debug!("WASM exited with code: {}", code);
                        exit_code = code;
                    }
                    WasmOutput::Timeout => {
                        warn!("WASM timed out after {}s", DEFAULT_WASM_TIMEOUT_SECS);
                        timed_out = true;
                    }
                }
            }
            _ = cancel_rx.changed() => {
                if *cancel_rx.borrow() {
                    info!("WASM job {} cancelled", job_id);
                    cancelled = true;
                    wasm_handle.abort();
                    break;
                }
            }
        }
    }

    let mut delivery: std::result::Result<usize, String> = Ok(0);
    if !cancelled {
        // A module that could not be loaded or started ends here with an
        // error, without any output
        wasm_handle.await.context("WASM task failed")??;

        // A last line without a newline
        for message in output.finish() {
            publish_container_output(nats, job_id, message, &results).await?;
        }

        // Every result delivered before the Job may succeed
        let finished = results.finish();
        tokio::pin!(finished);
        delivery = loop {
            select! {
                delivered = &mut finished => break delivered,
                _ = cancel_rx.changed() => {
                    if *cancel_rx.borrow() {
                        info!("WASM job {} cancelled while its results were delivered", job_id);
                        cancelled = true;
                        break Ok(0);
                    }
                }
            }
        };
    }

    // Send final status
    if cancelled {
        nats.publish_status(job_id, "cancelled", None).await?;
    } else if let Some(reason) =
        wasm_failure_reason(&output, timed_out, exit_code).or(delivery.as_ref().err().cloned())
    {
        warn!("WASM job {} failed: {}", job_id, reason);
        nats.publish_status(job_id, "failed", Some(reason)).await?;
    } else {
        nats.publish_output(job_id, output.final_seq(), "", true)
            .await?;
        let delivered = delivery.unwrap_or_default();
        if job.result_ack {
            // Tells the Coordinator every result is already stored
            nats.publish_succeeded_with_results(job_id, delivered)
                .await?;
        } else {
            nats.publish_status(job_id, "succeeded", None).await?;
        }
        info!(
            "WASM job {} succeeded: {} tokens, {} of {} result(s) delivered",
            job_id,
            output.token_count(),
            delivered,
            output.result_count()
        );
    }

    Ok(())
}

/// Why a WASM Job failed, if it did. An error the Cargo reported is the
/// reason whatever its exit code: many modules report one and exit normally.
fn wasm_failure_reason(
    output: &ContainerJobOutput,
    timed_out: bool,
    exit_code: i32,
) -> Option<String> {
    let timeout =
        timed_out.then(|| format!("Timeout: job exceeded {}s limit", DEFAULT_WASM_TIMEOUT_SECS));
    output
        .failure_reason(timeout)
        .or_else(|| (exit_code != 0).then(|| format!("Exit code: {}", exit_code)))
}

/// Default timeout for WASM workloads (60 seconds)
const DEFAULT_WASM_TIMEOUT_SECS: u64 = 60;

/// Default timeout for container workloads (5 minutes)
const DEFAULT_CONTAINER_TIMEOUT_SECS: u64 = 300;

/// Lease renewal interval (30 seconds)
const LEASE_RENEWAL_INTERVAL_SECS: u64 = 30;

/// Lease extension duration (60 seconds)
const LEASE_EXTENSION_SECS: u64 = 60;

/// Execute a container workload
#[allow(clippy::too_many_arguments)]
async fn execute_container_job(
    docker: &Docker,
    nats: &NatsAgent,
    config: &AgentConfig,
    cache: &Arc<CacheManager>,
    signature_verifier: &Arc<SignatureVerifier>,
    registry_allowlist: &Arc<RegistryAllowlist>,
    job: &AssignJob,
    mut cancel_rx: watch::Receiver<bool>,
) -> Result<()> {
    let job_id = &job.job_id;

    // Use image from job assignment, fall back to config
    let image = job
        .container_image
        .clone()
        .unwrap_or_else(|| config.workload.llm_chat_image.clone());

    // Enforce registry allowlist before pulling or running the image
    if let Err(e) = registry_allowlist.check(&image) {
        error!("Registry allowlist rejected image {}: {}", image, e);
        anyhow::bail!("Image not allowed: {}", e);
    }

    // Size the container's memory for this Cargo before pulling anything: a
    // Cargo that needs more than its tier or this Island allows is refused
    // now instead of being killed for running out of memory later
    let limits = &config.workload.resource_limits;
    let tier = job.sandbox_tier.as_deref().map(docker::SandboxTier::named);
    let memory_mb =
        docker::container_memory_mb(job.required_ram_mb, tier.as_ref(), limits.memory_mb).map_err(
            |reason| {
                error!("Job {} refused: {}", job_id, reason);
                anyhow::anyhow!(reason)
            },
        )?;
    info!(
        "Container memory for job {}: {} MB (Cargo needs {:?} MB, tier {:?})",
        job_id, memory_mb, job.required_ram_mb, job.sandbox_tier
    );

    // One normalized digest for the signature check, the pull and the
    // post-pull digest check
    let digest = match job.image_digest.as_deref().filter(|d| !d.is_empty()) {
        Some(d) => Some(
            normalize_digest(d)
                .map_err(|e| anyhow::anyhow!("{}: {}", CARGO_VERIFICATION_FAILED, e))?,
        ),
        None => None,
    };

    // Check the signature before pulling
    match signature_verifier
        .verify(&image, digest.as_deref(), job.signature_required)
        .await
    {
        Ok(SignatureResult::Valid { key_id, issuer }) => {
            info!(
                "Signature verified for {} with key {} (issuer: {:?})",
                image, key_id, issuer
            );
        }
        Ok(SignatureResult::Skipped) => {}
        Err(e) => {
            error!("Signature verification failed for {}: {}", image, e);
            anyhow::bail!("{}: {}", CARGO_VERIFICATION_FAILED, e);
        }
    }

    // With a pinned digest, pull and run exactly that digest (the signed
    // one), not whatever the tag points to now
    let image = docker::build_image_reference(&image, digest.as_deref());

    info!("Executing container workload: {}", image);

    // Ensure image is available (pre-pull if not cached)
    let needed_pull = cache
        .ensure_image(&image)
        .await
        .context("Failed to ensure container image")?;
    if needed_pull {
        info!("Image {} was pulled (cold start)", image);
    } else {
        debug!("Image {} was already cached (warm start)", image);
    }

    // Prepare container config
    let input_json = serde_json::to_string(&job.input).context("Failed to serialize job input")?;

    // Memory sized above; the sandbox tier caps it again at its ceiling
    let memory_bytes = Some((memory_mb * 1024 * 1024) as i64);

    // Set up tmpfs mounts if read-only rootfs is enabled
    let tmpfs_mounts = if limits.read_only_rootfs {
        let mut mounts = std::collections::HashMap::new();
        mounts.insert(
            "/tmp".to_string(),
            format!("rw,noexec,nosuid,size={}m", limits.tmpfs_size_mb),
        );
        Some(mounts)
    } else {
        None
    };

    // Convert CPU percentage to quota (100% = 100000 microseconds per period)
    let cpu_quota = limits.cpu_percent.map(|percent| (percent * 1000) as i64);

    // Get sandbox tier from job assignment (trust-level-based limits)
    let sandbox_tier = job.sandbox_tier.clone();

    let container_config = ContainerConfig {
        image,
        input: input_json,
        gpu_devices: config.workload.gpu_devices.clone(),
        timeout_seconds: DEFAULT_CONTAINER_TIMEOUT_SECS,
        expected_digest: digest.clone(),
        memory_bytes,
        read_only_rootfs: limits.read_only_rootfs,
        tmpfs_mounts,
        cpu_quota,
        network_disabled: limits.network_disabled,
        sandbox_tier,
        pids_limit: docker::DEFAULT_PIDS_LIMIT,
    };

    // Create channel for container output
    let (output_tx, mut output_rx) = mpsc::channel::<ContainerOutput>(256);

    // Spawn container runner (digest check and sandbox limits)
    let docker_clone = docker.clone();
    let container_handle = tokio::spawn(async move {
        docker::run_verified_container(&docker_clone, container_config, output_tx).await
    });

    // Track output. Results go to the Coordinator in the background, so
    // waiting for its acknowledgements never stalls reading the container.
    let mut output = ContainerJobOutput::new();
    let mut results = ResultSender::start(nats.clone(), job_id.clone(), job.result_ack);
    let mut container_failure: Option<String> = None;
    let mut cancelled = false;

    // Process container output and forward to NATS, with cancellation
    loop {
        select! {
            next = output_rx.recv() => {
                let Some(next) = next else { break };
                match next {
                    ContainerOutput::Stdout(chunk) => {
                        for message in output.stdout(&chunk) {
                            publish_container_output(nats, job_id, message, &results).await?;
                        }
                    }
                    ContainerOutput::Stderr(text) => output.stderr(&text),
                    ContainerOutput::Exit(code) => {
                        debug!("Container exited with code: {}", code);
                        break;
                    }
                    ContainerOutput::Timeout => {
                        warn!("Container timed out after {}s", DEFAULT_CONTAINER_TIMEOUT_SECS);
                        container_failure = Some(format!(
                            "Timeout: job exceeded {}s limit",
                            DEFAULT_CONTAINER_TIMEOUT_SECS
                        ));
                        break;
                    }
                    ContainerOutput::OomKilled => {
                        error!("Container was killed due to out-of-memory");
                        container_failure = Some("Out of memory: container exceeded memory limit".to_string());
                        break;
                    }
                    ContainerOutput::Crashed { exit_code, reason } => {
                        error!("Container crashed: {} (exit code {})", reason, exit_code);
                        container_failure = Some(format!("Container crash: {}", reason));
                        break;
                    }
                }
            }
            _ = cancel_rx.changed() => {
                if *cancel_rx.borrow() {
                    info!("Container job {} cancelled", job_id);
                    cancelled = true;
                    container_handle.abort();
                    break;
                }
            }
        }
    }

    // Wait for container to fully finish (if not aborted)
    if !cancelled {
        // The runner fails without an exit event when the container could
        // not be created or started; without this the Job would succeed
        // with empty output
        match container_handle.await {
            Ok(Err(e)) if container_failure.is_none() => {
                error!("Container for job {} did not run: {:#}", job_id, e);
                container_failure = Some(format!("Container did not run: {:#}", e));
            }
            Err(e) if container_failure.is_none() => {
                container_failure = Some(format!("Container runner failed: {}", e));
            }
            _ => {}
        }
        // A last line without a newline
        for message in output.finish() {
            publish_container_output(nats, job_id, message, &results).await?;
        }
    }

    // Every result delivered (and, when the Coordinator acknowledges them,
    // stored) before the Job may succeed.
    let mut delivery: std::result::Result<usize, String> = Ok(0);
    if !cancelled {
        let finished = results.finish();
        tokio::pin!(finished);
        delivery = loop {
            select! {
                delivered = &mut finished => break delivered,
                _ = cancel_rx.changed() => {
                    if *cancel_rx.borrow() {
                        info!("Container job {} cancelled while its results were delivered", job_id);
                        cancelled = true;
                        break Ok(0);
                    }
                }
            }
        };
    }

    // Send final status
    if cancelled {
        nats.publish_status(job_id, "cancelled", None).await?;
    } else if let Some(reason) = output
        .failure_reason(container_failure)
        .or(delivery.as_ref().err().cloned())
    {
        nats.publish_status(job_id, "failed", Some(reason.clone()))
            .await?;
        warn!("Job {} failed: {}", job_id, reason);
    } else {
        nats.publish_output(job_id, output.final_seq(), "", true)
            .await?;
        let delivered = delivery.unwrap_or_default();
        if job.result_ack {
            // Tells the Coordinator every result is already stored
            nats.publish_succeeded_with_results(job_id, delivered)
                .await?;
        } else {
            nats.publish_status(job_id, "succeeded", None).await?;
        }
        info!(
            "Job {} succeeded: {} tokens, {} of {} result(s) delivered{}",
            job_id,
            output.token_count(),
            delivered,
            output.result_count(),
            if job.result_ack {
                " and acknowledged"
            } else {
                ""
            }
        );
    }

    Ok(())
}

/// Delivers a container Job's results in the background, one at a time and
/// in the order the Cargo wrote them (see [`NatsAgent::deliver_result`]).
/// The first result that cannot be delivered ends delivery; later ones are
/// dropped and the Job fails with that result's error.
struct ResultSender {
    tx: Option<mpsc::Sender<(u64, crate::messages::JsonObject)>>,
    task: Option<tokio::task::JoinHandle<std::result::Result<usize, String>>>,
}

impl ResultSender {
    fn start(nats: NatsAgent, job_id: String, acknowledged: bool) -> Self {
        // A few results may wait; beyond that the Cargo's output waits
        let (tx, mut rx) = mpsc::channel::<(u64, crate::messages::JsonObject)>(4);
        let task = tokio::spawn(async move {
            let mut delivered = 0;
            while let Some((seq, object)) = rx.recv().await {
                nats.deliver_result(&job_id, seq, &object, acknowledged)
                    .await
                    .inspect_err(|e| {
                        error!("Could not deliver the result of job {}: {}", job_id, e)
                    })?;
                delivered += 1;
            }
            Ok(delivered)
        });
        Self {
            tx: Some(tx),
            task: Some(task),
        }
    }

    /// Queue a result. Once delivery has failed, results are dropped.
    async fn send(&self, seq: u64, object: crate::messages::JsonObject) {
        if let Some(tx) = &self.tx {
            if tx.send((seq, object)).await.is_err() {
                debug!("Result {} dropped: delivery already failed", seq);
            }
        }
    }

    /// Wait until every queued result is delivered: how many were, or why
    /// one was not. The task stays owned here while waiting, so dropping
    /// the sender (a cancelled Job) still stops delivery.
    async fn finish(&mut self) -> std::result::Result<usize, String> {
        self.tx = None;
        let delivered = match self.task.as_mut() {
            Some(task) => task
                .await
                .unwrap_or_else(|e| Err(format!("Result delivery failed: {}", e))),
            None => Ok(0),
        };
        self.task = None;
        delivered
    }
}

impl Drop for ResultSender {
    /// A cancelled Job's results are not delivered any more
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

/// Publish one message of a container Job. Results are handed to the
/// [`ResultSender`]; one that cannot be delivered fails the Job at the end
/// instead of ending it early, so the container's remaining output is still
/// read and it is cleaned up.
async fn publish_container_output(
    nats: &NatsAgent,
    job_id: &str,
    message: Publish,
    results: &ResultSender,
) -> Result<()> {
    match message {
        Publish::Streaming => nats.publish_status(job_id, "streaming", None).await,
        Publish::Token { seq, content } => nats.publish_output(job_id, seq, &content, false).await,
        Publish::Progress { step, total } => nats.publish_progress(job_id, step, total).await,
        Publish::Image {
            data,
            format,
            width,
            height,
        } => {
            nats.publish_image(job_id, &data, &format, width, height, None)
                .await
        }
        Publish::Result { seq, object } => {
            results.send(seq, object).await;
            Ok(())
        }
    }
}

/// Detect NVIDIA GPU using nvidia-smi command
fn detect_nvidia_gpu() -> (Option<String>, Option<u32>) {
    // Try to run nvidia-smi to get GPU info
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output();

    match output {
        Ok(output) if output.status.success() => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            parse_nvidia_smi_output(&stdout)
        }
        Ok(_) => {
            debug!("nvidia-smi returned non-zero exit code");
            (None, None)
        }
        Err(e) => {
            debug!("nvidia-smi not available: {}", e);
            (None, None)
        }
    }
}

/// Parse nvidia-smi CSV output into (gpu_model, gpu_vram_mb).
///
/// Expects format: "NVIDIA GeForce RTX 3080, 10240\n"
pub(crate) fn parse_nvidia_smi_output(stdout: &str) -> (Option<String>, Option<u32>) {
    let line = stdout.lines().next().unwrap_or("");
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() >= 2 {
        let gpu_model = Some(parts[0].to_string());
        let gpu_vram_mb = parts[1].parse::<u32>().ok();
        (gpu_model, gpu_vram_mb)
    } else {
        (None, None)
    }
}

/// The region to report. "auto" is what installers wrote before v0.6.1; nothing
/// resolves it, so it is treated as no region instead of a region of that name.
fn effective_region(configured: Option<&str>) -> Option<String> {
    match configured.map(str::trim) {
        None | Some("") => None,
        Some(r) if r.eq_ignore_ascii_case("auto") => {
            warn!("host.region is \"auto\", which is not a region. Set one such as \"eu-central\" in config.toml to be preferred for nearby Jobs.");
            None
        }
        Some(r) => Some(r.to_string()),
    }
}

/// Apply config-declared capability overrides on top of detected hardware.
///
/// Advertised capabilities are self-reported and unverified either way, so
/// this adds no new trust exposure — but it is meant for lab/staging setups
/// (e.g. simulating a datacenter-tier Island), so it warns loudly.
pub(crate) fn apply_capability_overrides(
    mut capabilities: HostCapabilities,
    overrides: &CapabilityOverrides,
) -> HostCapabilities {
    if !overrides.any() {
        return capabilities;
    }

    warn!(
        "Capability overrides active: advertised hardware will NOT match detected hardware ({:?})",
        overrides
    );

    if let Some(ram_mb) = overrides.ram_mb {
        capabilities.ram_mb = ram_mb;
    }
    if let Some(cpu_cores) = overrides.cpu_cores {
        capabilities.cpu_cores = cpu_cores;
    }
    if let Some(gpu_model) = &overrides.gpu_model {
        capabilities.gpu_model = Some(gpu_model.clone());
    }
    if let Some(gpu_vram_mb) = overrides.gpu_vram_mb {
        capabilities.gpu_vram_mb = Some(gpu_vram_mb);
    }

    capabilities
}

/// Container capabilities beyond plain `container`:
/// - `container-digest`: with Docker, this Island pulls a pinned digest by
///   digest, so the Coordinator may send it one (older Islands pull the tag
///   and fail when it has moved).
/// - `container-signed`: with Docker and a trusted key it checks signatures.
///   Without the tag the Coordinator sends it no signed Cargo, so none can
///   fail here.
/// - `container-result`: with Docker, it forwards a Cargo's
///   `{"type":"result"}` lines. Older Islands drop them, so the Coordinator
///   sends Cargos that report results this way only to Islands with the tag.
/// - `container-memory`: with Docker, it sizes a container's memory from the
///   Cargo's `required_ram_mb` (up to the tier's ceiling and the Island's
///   `container_memory_mb`). Older Islands give a whole tier one limit, so
///   the Coordinator sends a Cargo that needs more than that only here.
/// - `container-large-input`: with Docker, it writes a container's input
///   while the container runs, so inputs of several MB (a tool Cargo's files)
///   arrive whole. Older Islands hang on an input over a few hundred KB, so
///   the Coordinator sends a Job with an input over 256 KB only here.
///
/// An Island that requires signatures on every container Job
/// (`require_signature`) stops advertising plain `container`, so it is not
/// sent unsigned Cargos it would refuse.
fn advertise_container_capabilities(
    runtimes: &mut Vec<String>,
    docker_available: bool,
    can_verify: bool,
    require_signature: bool,
) {
    if require_signature {
        runtimes.retain(|r| r != "container");
    }
    if docker_available {
        runtimes.push(DIGEST_CONTAINER_RUNTIME.to_string());
        runtimes.push(RESULT_CONTAINER_RUNTIME.to_string());
        runtimes.push(MEMORY_CONTAINER_RUNTIME.to_string());
        runtimes.push(LARGE_INPUT_CONTAINER_RUNTIME.to_string());
    }
    if docker_available && can_verify {
        runtimes.push(SIGNED_CONTAINER_RUNTIME.to_string());
    }
}

/// Compute performance estimates from hardware capabilities (pure logic).
///
/// This is the testable core of `Agent::compute_performance_estimates`.
pub(crate) fn compute_performance_estimates_from_capabilities(
    capabilities: &HostCapabilities,
    docker_available: bool,
) -> PerformanceEstimates {
    let gpu_bw = capabilities
        .gpu_model
        .as_deref()
        .map(|model| bandwidth_for_gpu(Some(model), capabilities.gpu_vram_mb));

    // Estimate LLM tok/s for a reference 7B Q4_K_M model (~4.5 GB)
    let reference_model_size_gb: f32 = 4.5;
    let estimated_llm_tok_s = gpu_bw.map(|bw| {
        let efficiency = 0.55;
        let mode_factor = match capabilities.gpu_vram_mb {
            Some(vram) if vram >= (reference_model_size_gb * 1024.0) as u32 => 1.0_f32,
            Some(_) => 0.5,
            None => 0.3,
        };
        (bw / reference_model_size_gb * efficiency * mode_factor).round()
    });

    // Max concurrent containers: min(CPU / 2, RAM / 2048) — each container gets at least 2 cores and 2 GB
    let max_containers =
        std::cmp::min(capabilities.cpu_cores / 2, capabilities.ram_mb / 2048).max(1);

    // WASM memory: allow up to 75% of RAM for WASM linear memory
    let wasm_mem = capabilities.ram_mb * 3 / 4;

    // Supported runtimes. WASM is built in; containers only when Docker answered
    // at startup, or the Coordinator sends Jobs this Island can only fail.
    let mut runtimes = vec![
        "wasm".to_string(),
        crate::messages::RESULT_WASM_RUNTIME.to_string(),
    ];
    if docker_available {
        runtimes.push("container".to_string());
    }
    #[cfg(feature = "onnx")]
    runtimes.push("onnx".to_string());
    #[cfg(feature = "gguf")]
    {
        runtimes.extend(crate::gguf::llama_cpp_runtime_tags());
    }
    #[cfg(feature = "diffusers")]
    if crate::diffusers_advertised() {
        runtimes.push(crate::diffusers::ADVERTISED_RUNTIME.to_string());
    }

    // Quantization formats this binary can actually execute. Only `gguf`
    // (stock llama.cpp, gated on the `gguf` feature) is advertised today —
    // this agent links neither PrismML's `q1_0` fork, Microsoft's `bitnet.cpp`,
    // nor an AWQ/EXL2 runtime, so advertising those would route jobs it cannot
    // run. They get added here as those executors land.
    let quantization_formats: Vec<String> = if cfg!(feature = "gguf") {
        vec!["gguf".to_string()]
    } else {
        Vec::new()
    };

    PerformanceEstimates {
        gpu_bandwidth_gb_s: gpu_bw,
        estimated_llm_tok_s,
        max_concurrent_containers: Some(max_containers),
        wasm_memory_limit_mb: Some(wasm_mem),
        // Set by the agent, which knows the configured limit
        container_memory_mb: None,
        supported_runtimes: runtimes,
        supported_quantization_formats: quantization_formats,
        nats_rtt_ms: None,
        public_addr: None,
        cached_models: None,
    }
}

/// This Island's own NATS login: the stored token, or a new one from the
/// Coordinator. `None` means "use the login in `nats_url`".
/// Shows the code that confirms this Island's own login.
fn show_login_confirmation(confirmation: &crate::credentials::Confirmation) {
    info!("========================================");
    info!("   CONFIRM THIS ISLAND'S LOGIN: {}", confirmation.code);
    info!("========================================");
    info!(
        "Sign in with the account this Island belongs to and enter the code at {}",
        confirmation.url
    );
    info!("Until then this Island receives no Jobs. If you already entered the code, ignore this.");
    info!("========================================");
}

/// This Island's own NATS login: the stored token, or a new one from the
/// Coordinator. `refused` is a stored token the NATS server refused; it is
/// sent along so the Coordinator can issue a new one.
async fn island_login(
    config: &AgentConfig,
    host_id: &str,
    state: &mut StateManager,
    refused: Option<String>,
) -> Option<crate::credentials::IslandLogin> {
    use crate::credentials::{self, IslandLogin, TokenReply};

    if refused.is_none() {
        if let Some(token) = state.island_token() {
            let login = IslandLogin::new(host_id, token);
            if let Some(confirmation) = state.login_confirmation() {
                show_login_confirmation(confirmation);
            }
            return Some(login);
        }
    }

    let api_url = credentials::api_url_for(
        config.coordinator.api_url.as_deref(),
        &config.coordinator.nats_url,
    )?;

    match credentials::request_token(&api_url, host_id, refused.as_deref()).await {
        Ok(TokenReply::Issued {
            token,
            confirmation,
        }) => {
            if let Err(e) = state.set_island_token(token.clone()).await {
                // Without saving it the token is lost at the next start, and the
                // Coordinator will not issue another one for this id.
                warn!(
                    "Could not save this Island's token ({}); using the shared login",
                    e
                );
                return None;
            }
            if let Err(e) = state.set_login_confirmation(confirmation.clone()).await {
                warn!("Could not save the login confirmation code: {}", e);
            }
            match confirmation {
                Some(ref c) => {
                    info!("This Island has its own login now; its owner has to confirm it");
                    show_login_confirmation(c);
                }
                None => info!("This Island now has its own login"),
            }
            Some(IslandLogin::new(host_id, &token))
        }
        Ok(TokenReply::NotOffered) => {
            debug!("The Coordinator does not issue Island tokens yet; using the shared login");
            None
        }
        Ok(TokenReply::AlreadyRegistered) => {
            warn!(
                "The Coordinator already issued a token for Island {} that this machine does not have. \
                 If this Island was moved or reinstalled, copy ~/.island/state.json from the old machine; \
                 otherwise tell the Archipelag.io team, since someone else may have claimed this Island's id. \
                 Using the shared login for now.",
                host_id
            );
            None
        }
        Ok(TokenReply::Suspended) => {
            warn!("This Island is suspended or rejected, so it gets no login of its own");
            None
        }
        Ok(TokenReply::Failed(reason)) => {
            warn!(
                "Could not get this Island's own login ({}); using the shared login until the next start",
                reason
            );
            None
        }
        Err(e) => {
            warn!(
                "Could not get this Island's own login ({}); using the shared login",
                e
            );
            None
        }
    }
}

/// Download the model of a recommendation if it is new and fits in free space.
async fn preload_recommended(
    model_cache: &crate::model_cache::ModelCache,
    rec: &PreloadRecommendation,
) {
    use crate::model_cache::Preload;

    let Some(url) = rec.model_url.as_deref() else {
        return;
    };
    let slug = &rec.workload_slug;
    match model_cache
        .preload_if_room(url, rec.model_hash.as_deref())
        .await
    {
        Ok(Preload::Cached) => {}
        Ok(Preload::Downloaded(path)) => {
            info!("Preloaded recommended model {} -> {}", slug, path.display())
        }
        Ok(Preload::NoRoom { needed, free }) => debug!(
            "Not preloading {}: needs {} MB, {} MB free in the model cache",
            slug,
            needed / 1_048_576,
            free / 1_048_576
        ),
        Ok(Preload::UnknownSize) => debug!("Not preloading {}: size unknown", slug),
        Err(e) => warn!("Preload failed for {}: {}", slug, e),
    }
}

/// Recommendations worth preloading: those with a model file, most wanted first.
fn models_to_preload(
    mut recs: Vec<crate::nats::PreloadRecommendation>,
) -> Vec<crate::nats::PreloadRecommendation> {
    recs.retain(|r| r.model_url.as_deref().is_some_and(|u| !u.is_empty()));
    recs.sort_by(|a, b| {
        b.demand_score
            .unwrap_or(0.0)
            .total_cmp(&a.demand_score.unwrap_or(0.0))
    });
    recs
}

static PRELOAD_ROUND_RUNNING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Marks a recommendation preload round as running until dropped.
struct PreloadRound;

impl PreloadRound {
    fn start() -> Option<Self> {
        use std::sync::atomic::Ordering;
        PRELOAD_ROUND_RUNNING
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| PreloadRound)
    }
}

impl Drop for PreloadRound {
    fn drop(&mut self) {
        PRELOAD_ROUND_RUNNING.store(false, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Job's error for a module that wrote `stdout` and ended this way.
    fn wasm_reason(stdout: &str, timed_out: bool, exit_code: i32) -> Option<String> {
        let mut output = ContainerJobOutput::new();
        output.stdout(stdout);
        output.finish();
        wasm_failure_reason(&output, timed_out, exit_code)
    }

    #[test]
    fn a_wasm_cargo_that_reports_an_error_fails_its_job() {
        let error = r#"{"type":"error","error":"Invalid cron expression"}"#;
        let reason = Some("Cargo error: Invalid cron expression".to_string());
        // The exit code does not matter, nor does a missing last newline
        assert_eq!(wasm_reason(&format!("{error}\n"), false, 0), reason);
        assert_eq!(wasm_reason(error, false, 1), reason);
        // Also when a result came first
        let both = format!("{{\"type\":\"result\",\"n\":1}}\n{error}\n");
        assert_eq!(wasm_reason(&both, false, 0), reason);
    }

    #[test]
    fn a_wasm_job_without_a_reported_error_goes_by_exit_code_and_timeout() {
        let result = "{\"type\":\"result\",\"n\":1}\n{\"type\":\"done\"}\n";
        assert_eq!(wasm_reason(result, false, 0), None);
        assert_eq!(wasm_reason("", false, 1).as_deref(), Some("Exit code: 1"));
        assert_eq!(
            wasm_reason("", true, 0).as_deref(),
            Some("Timeout: job exceeded 60s limit")
        );
    }

    #[test]
    fn a_wasm_module_over_a_limit_gives_that_reason() {
        let mut output = ContainerJobOutput::new();
        output.fail("Cargo error: Needs more than 256 MB of memory".to_string());
        assert_eq!(
            wasm_failure_reason(&output, false, 1).as_deref(),
            Some("Cargo error: Needs more than 256 MB of memory")
        );
    }

    /// Renewals made while a Job of `secs` runs, with a 30 s interval
    async fn renewals_during(secs: u64) -> u32 {
        let count = std::cell::Cell::new(0);
        let work = Box::pin(tokio::time::sleep(Duration::from_secs(secs)));
        keep_renewing(work, Duration::from_secs(30), || async {
            count.set(count.get() + 1)
        })
        .await;
        count.get()
    }

    #[tokio::test(start_paused = true)]
    async fn the_lease_is_renewed_until_the_job_ends() {
        assert_eq!(renewals_during(10).await, 0);
        assert_eq!(renewals_during(100).await, 3);
    }

    // --- parse_nvidia_smi_output tests ---

    #[test]
    fn test_effective_region_drops_auto() {
        assert_eq!(effective_region(Some("auto")), None);
        assert_eq!(effective_region(Some(" ")), None);
        assert_eq!(effective_region(None), None);
        assert_eq!(
            effective_region(Some("eu-central")).as_deref(),
            Some("eu-central")
        );
    }

    #[test]
    fn parse_nvidia_smi_normal_output() {
        let (model, vram) = parse_nvidia_smi_output("NVIDIA GeForce RTX 3080, 10240\n");
        assert_eq!(model.as_deref(), Some("NVIDIA GeForce RTX 3080"));
        assert_eq!(vram, Some(10240));
    }

    #[test]
    fn parse_nvidia_smi_empty_output() {
        let (model, vram) = parse_nvidia_smi_output("");
        assert_eq!(model, None);
        assert_eq!(vram, None);
    }

    #[test]
    fn parse_nvidia_smi_malformed_no_comma() {
        let (model, vram) = parse_nvidia_smi_output("NVIDIA GeForce RTX 3080");
        assert_eq!(model, None);
        assert_eq!(vram, None);
    }

    #[test]
    fn parse_nvidia_smi_vram_not_a_number() {
        let (model, vram) = parse_nvidia_smi_output("NVIDIA A100, notanumber\n");
        assert_eq!(model.as_deref(), Some("NVIDIA A100"));
        assert_eq!(vram, None);
    }

    #[test]
    fn parse_nvidia_smi_extra_fields() {
        // nvidia-smi with extra CSV columns should still work
        let (model, vram) = parse_nvidia_smi_output("Tesla V100, 16384, 250\n");
        assert_eq!(model.as_deref(), Some("Tesla V100"));
        assert_eq!(vram, Some(16384));
    }

    // --- apply_capability_overrides tests ---

    fn detected_caps() -> HostCapabilities {
        HostCapabilities {
            gpu_model: None,
            gpu_vram_mb: None,
            cpu_cores: 8,
            ram_mb: 16384,
            region: Some("eu-central".to_string()),
        }
    }

    #[test]
    fn overrides_empty_leaves_capabilities_unchanged() {
        let caps = apply_capability_overrides(detected_caps(), &CapabilityOverrides::default());
        assert_eq!(caps.cpu_cores, 8);
        assert_eq!(caps.ram_mb, 16384);
        assert_eq!(caps.gpu_model, None);
        assert_eq!(caps.gpu_vram_mb, None);
        assert_eq!(caps.region.as_deref(), Some("eu-central"));
    }

    #[test]
    fn overrides_replace_detected_values() {
        let overrides = CapabilityOverrides {
            ram_mb: Some(1_572_864),
            cpu_cores: Some(128),
            gpu_model: Some("NVIDIA H100".to_string()),
            gpu_vram_mb: Some(655_360),
        };
        let caps = apply_capability_overrides(detected_caps(), &overrides);
        assert_eq!(caps.ram_mb, 1_572_864);
        assert_eq!(caps.cpu_cores, 128);
        assert_eq!(caps.gpu_model.as_deref(), Some("NVIDIA H100"));
        assert_eq!(caps.gpu_vram_mb, Some(655_360));
        // Region is config-driven already and never overridden here
        assert_eq!(caps.region.as_deref(), Some("eu-central"));
    }

    #[test]
    fn overrides_partial_keeps_detected_for_unset_fields() {
        let overrides = CapabilityOverrides {
            ram_mb: Some(1_048_576),
            ..Default::default()
        };
        let caps = apply_capability_overrides(detected_caps(), &overrides);
        assert_eq!(caps.ram_mb, 1_048_576);
        assert_eq!(caps.cpu_cores, 8);
        assert_eq!(caps.gpu_model, None);
    }

    // --- compute_performance_estimates_from_capabilities tests ---

    #[test]
    fn perf_estimates_no_gpu() {
        let caps = HostCapabilities {
            gpu_model: None,
            gpu_vram_mb: None,
            cpu_cores: 8,
            ram_mb: 16384,
            region: None,
        };
        let est = compute_performance_estimates_from_capabilities(&caps, true);
        assert!(est.gpu_bandwidth_gb_s.is_none());
        assert!(est.estimated_llm_tok_s.is_none());
        // max_containers = min(8/2, 16384/2048) = min(4, 8) = 4
        assert_eq!(est.max_concurrent_containers, Some(4));
        // wasm_mem = 16384 * 3 / 4 = 12288
        assert_eq!(est.wasm_memory_limit_mb, Some(12288));
        assert!(est.supported_runtimes.contains(&"container".to_string()));
        assert!(est.supported_runtimes.contains(&"wasm".to_string()));
    }

    #[test]
    fn container_runtime_needs_docker() {
        let caps = HostCapabilities {
            gpu_model: None,
            gpu_vram_mb: None,
            cpu_cores: 8,
            ram_mb: 16384,
            region: None,
        };
        let without = compute_performance_estimates_from_capabilities(&caps, false);
        assert!(!without
            .supported_runtimes
            .contains(&"container".to_string()));
        assert!(without.supported_runtimes.contains(&"wasm".to_string()));
        let with = compute_performance_estimates_from_capabilities(&caps, true);
        assert!(with.supported_runtimes.contains(&"container".to_string()));
    }

    #[test]
    fn signed_containers_need_docker_and_a_key() {
        let advertised = |docker, verify, require| {
            let mut runtimes = vec!["wasm".to_string(), "container".to_string()];
            advertise_container_capabilities(&mut runtimes, docker, verify, require);
            runtimes
        };
        assert_eq!(
            advertised(true, true, false),
            [
                "wasm",
                "container",
                "container-digest",
                "container-result",
                "container-memory",
                "container-large-input",
                "container-signed"
            ]
        );
        assert_eq!(
            advertised(true, false, false),
            [
                "wasm",
                "container",
                "container-digest",
                "container-result",
                "container-memory",
                "container-large-input"
            ]
        );
        assert_eq!(advertised(false, true, false), ["wasm", "container"]);
        // Requiring signatures on every Job drops plain containers
        assert_eq!(
            advertised(true, true, true),
            [
                "wasm",
                "container-digest",
                "container-result",
                "container-memory",
                "container-large-input",
                "container-signed"
            ]
        );
        assert_eq!(
            advertised(true, false, true),
            [
                "wasm",
                "container-digest",
                "container-result",
                "container-memory",
                "container-large-input"
            ]
        );
    }

    #[test]
    fn image_runtime_is_advertised_as_sd15_only() {
        let caps = HostCapabilities {
            gpu_model: None,
            gpu_vram_mb: None,
            cpu_cores: 8,
            ram_mb: 16384,
            region: None,
        };
        let est = compute_performance_estimates_from_capabilities(&caps, true);
        // A generic "diffusers" would let the Coordinator send this Island
        // image Cargos it cannot run (FLUX, SD 3.5, video models).
        assert!(!est.supported_runtimes.contains(&"diffusers".to_string()));
        #[cfg(feature = "diffusers")]
        assert_eq!(
            est.supported_runtimes
                .contains(&"diffusers-sd15".to_string()),
            crate::diffusers_advertised()
        );
    }

    #[test]
    fn perf_estimates_name_the_llama_cpp_generation() {
        let caps = HostCapabilities {
            gpu_model: None,
            gpu_vram_mb: None,
            cpu_cores: 8,
            ram_mb: 16384,
            region: None,
        };
        let est = compute_performance_estimates_from_capabilities(&caps, false);
        // Plain "llmcpp" keeps older Cargos placeable; the generation tag lets
        // the Coordinator send models that need a newer llama.cpp only here.
        assert_eq!(
            est.supported_runtimes.contains(&"llmcpp".to_string()),
            cfg!(feature = "gguf")
        );
        // Generations are cumulative: a newer llama.cpp still loads the
        // models an older one could
        // Each also in its split-GGUF form, so Cargos whose model spans
        // several files reach only Islands that download them all
        for generation in [
            "llmcpp-2604",
            "llmcpp-2611",
            "llmcpp-split",
            "llmcpp-2604-split",
            "llmcpp-2611-split",
        ] {
            assert_eq!(
                est.supported_runtimes.contains(&generation.to_string()),
                cfg!(feature = "gguf"),
                "{generation}"
            );
        }
    }

    #[test]
    fn perf_estimates_quantization_formats_track_gguf_feature() {
        let caps = HostCapabilities {
            gpu_model: None,
            gpu_vram_mb: None,
            cpu_cores: 8,
            ram_mb: 16384,
            region: None,
        };
        let est = compute_performance_estimates_from_capabilities(&caps, true);

        // `gguf` is advertised iff the runtime is actually linked.
        if cfg!(feature = "gguf") {
            assert!(est
                .supported_quantization_formats
                .contains(&"gguf".to_string()));
        } else {
            assert!(est.supported_quantization_formats.is_empty());
        }

        // Never advertise a format whose runtime this agent doesn't link —
        // doing so would route jobs the Island cannot execute.
        for fmt in &est.supported_quantization_formats {
            assert_eq!(fmt, "gguf", "unexpected advertised quantization format");
        }
    }

    #[test]
    fn perf_estimates_with_gpu() {
        let caps = HostCapabilities {
            gpu_model: Some("RTX 3080".to_string()),
            gpu_vram_mb: Some(10240),
            cpu_cores: 16,
            ram_mb: 65536,
            region: Some("us-west".to_string()),
        };
        let est = compute_performance_estimates_from_capabilities(&caps, true);
        // Should have GPU bandwidth from the lookup table
        assert!(est.gpu_bandwidth_gb_s.is_some());
        assert!(est.estimated_llm_tok_s.is_some());
        // LLM tok/s should be positive
        assert!(est.estimated_llm_tok_s.unwrap() > 0.0);
    }

    #[test]
    fn perf_estimates_max_containers_minimum_is_one() {
        // A tiny host with 1 core and 1024 MB RAM
        let caps = HostCapabilities {
            gpu_model: None,
            gpu_vram_mb: None,
            cpu_cores: 1,
            ram_mb: 1024,
            region: None,
        };
        let est = compute_performance_estimates_from_capabilities(&caps, true);
        // min(1/2, 1024/2048) = min(0, 0) = 0, clamped to 1
        assert_eq!(est.max_concurrent_containers, Some(1));
    }

    #[test]
    fn perf_estimates_wasm_memory_is_75_percent_of_ram() {
        let caps = HostCapabilities {
            gpu_model: None,
            gpu_vram_mb: None,
            cpu_cores: 4,
            ram_mb: 8192,
            region: None,
        };
        let est = compute_performance_estimates_from_capabilities(&caps, true);
        assert_eq!(est.wasm_memory_limit_mb, Some(8192 * 3 / 4));
    }

    fn rec(
        slug: &str,
        url: Option<&str>,
        score: Option<f64>,
    ) -> crate::nats::PreloadRecommendation {
        serde_json::from_value(serde_json::json!({
            "workload_slug": slug, "model_url": url, "runtime_type": "llmcpp", "demand_score": score
        }))
        .unwrap()
    }

    #[test]
    fn recommendations_from_the_coordinator_parse() {
        // Shape of GET /api/v1/island/recommendations (demand_score is a float).
        let body = r#"{"host_id":"x","recommendations":[{"runtime_type":"llmcpp",
            "model_url":"https://huggingface.co/a/b/resolve/main/m.gguf",
            "demand":{"last_1h":0,"last_24h":0,"last_7d":1,"last_30d":3},
            "model_hash":"sha256:00","workload_slug":"gguf-gemma-3-1b",
            "estimated_earnings_per_job":"0.10000000","queued_demand":0,"demand_score":0.8},
            {"runtime_type":"llmcpp","model_url":null,"model_hash":null,"workload_slug":"x",
            "estimated_earnings_per_job":"0","queued_demand":0,"demand_score":0.0,"demand":{}}]}"#;
        let parsed: crate::nats::RecommendationsResponse = serde_json::from_str(body).unwrap();
        assert_eq!(parsed.recommendations.len(), 2);
        assert_eq!(parsed.recommendations[0].demand_score, Some(0.8));
    }

    #[test]
    fn preloads_only_models_most_wanted_first() {
        let wanted = models_to_preload(vec![
            rec("low", Some("https://x/l.gguf"), Some(0.1)),
            rec("none", None, Some(0.9)),
            rec("empty", Some(""), Some(0.9)),
            rec("high", Some("https://x/h.gguf"), Some(0.8)),
            rec("unscored", Some("https://x/u.gguf"), None),
        ]);
        let slugs: Vec<_> = wanted.iter().map(|r| r.workload_slug.as_str()).collect();
        assert_eq!(slugs, ["high", "low", "unscored"]);
    }

    #[test]
    fn one_preload_round_at_a_time() {
        let first = PreloadRound::start().expect("first round starts");
        assert!(PreloadRound::start().is_none());
        drop(first);
        assert!(PreloadRound::start().is_some());
    }
}
