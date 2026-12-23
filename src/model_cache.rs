//! Model cache for downloaded ML models (GGUF, ONNX, diffusers)
//!
//! Downloads models from URLs or HuggingFace repo IDs, verifies SHA256
//! hashes, and manages disk usage with LRU eviction.
//!
//! ## URL schemes
//!
//! - `hf://repo_id` — resolves to HuggingFace Hub, auto-discovers model file
//! - `hf://repo_id:filename` — resolves to a specific file in the HF repo
//! - `https://...` — direct download URL
//!
//! ## Split GGUFs
//!
//! llama.cpp can split one model across several files named
//! `<name>-00001-of-0000N.gguf`. A Cargo names the first shard; the cache
//! downloads every shard into the same directory under its standard name,
//! where llama.cpp finds them when given the first. The expected hash is then
//! a comma-separated list with one `sha256:` per shard, in shard order, so
//! every file is checked against the hash the Coordinator pinned.

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::SystemTime;
use tokio::io::AsyncWriteExt;
use tokio::sync::RwLock;
use tracing::{debug, info};

use crate::config::ModelCacheConfig;

/// One lock per cache entry, so a Job and a preload asking for the same
/// model share one download instead of racing on the same file.
static DOWNLOAD_LOCKS: LazyLock<Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn download_lock(cache_key: &str) -> Arc<tokio::sync::Mutex<()>> {
    let mut locks = DOWNLOAD_LOCKS.lock().unwrap_or_else(|e| e.into_inner());
    locks.entry(cache_key.to_string()).or_default().clone()
}

/// The file that holds the URI a model was downloaded from, as the name of its
/// directory is only a hash. It lies beside the directory, because any other
/// file inside counts as part of the model.
fn source_file(model_dir: &Path) -> PathBuf {
    model_dir.with_extension("source")
}

/// Metadata for a cached model file
#[allow(dead_code)]
#[derive(Debug, Clone)]
struct CachedModel {
    path: PathBuf,
    size_bytes: u64,
    last_used: SystemTime,
    url: String,
}

impl CachedModel {
    /// Keep `uri` for `cached_models`, also after a restart
    fn remember_source(&mut self, uri: &str) {
        if self.url == uri {
            return;
        }
        self.url = uri.to_string();
        if let Some(dir) = self.path.parent() {
            if let Err(e) = std::fs::write(source_file(dir), uri) {
                debug!("Could not note the source of {}: {}", uri, e);
            }
        }
    }
}

/// Model cache manager
#[allow(dead_code)]
pub struct ModelCache {
    cache_dir: PathBuf,
    max_cache_bytes: u64,
    hf_token: Option<String>,
    entries: RwLock<HashMap<String, CachedModel>>,
    /// See [`DOWNLOAD_IDLE_LIMIT`]; shorter in tests
    idle_limit: std::time::Duration,
}

#[allow(dead_code)]
impl ModelCache {
    /// Create a new model cache
    pub fn new(config: &ModelCacheConfig) -> Result<Self> {
        let cache_dir = match &config.cache_dir {
            Some(dir) => PathBuf::from(dir),
            None => {
                let home = dirs::home_dir().context("Cannot determine home directory")?;
                home.join(".island").join("model-cache")
            }
        };

        std::fs::create_dir_all(&cache_dir).with_context(|| {
            format!("Failed to create model cache dir: {}", cache_dir.display())
        })?;

        let max_cache_bytes = config.max_cache_gb * 1024 * 1024 * 1024;

        // HF token: prefer config, fall back to HF_TOKEN env var
        let hf_token = config
            .hf_token
            .clone()
            .or_else(|| std::env::var("HF_TOKEN").ok());

        let cache = Self {
            cache_dir,
            max_cache_bytes,
            hf_token,
            entries: RwLock::new(HashMap::new()),
            idle_limit: DOWNLOAD_IDLE_LIMIT,
        };

        Ok(cache)
    }

    /// Initialize the cache by scanning existing files
    pub async fn init(&self) -> Result<()> {
        let mut entries = self.entries.write().await;

        if let Ok(read_dir) = std::fs::read_dir(&self.cache_dir) {
            for entry in read_dir.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    if let Ok(metadata) = std::fs::metadata(&path) {
                        if let Some((model_file, size)) = scan_model_dir(&path) {
                            let key = path
                                .file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .to_string();
                            entries.insert(
                                key,
                                CachedModel {
                                    path: model_file,
                                    size_bytes: size,
                                    last_used: metadata
                                        .modified()
                                        .unwrap_or(SystemTime::UNIX_EPOCH),
                                    url: std::fs::read_to_string(source_file(&path))
                                        .unwrap_or_default(),
                                },
                            );
                        }
                    }
                }
            }
        }

        info!(
            "Model cache initialized: {} models in {}",
            entries.len(),
            self.cache_dir.display()
        );
        Ok(())
    }

    /// Downloads `uri` for later use, but only if it is not cached yet and fits
    /// in the cache's free space. Unlike `download_model`, a preload never
    /// evicts another model: recommendations arrive every few minutes, and
    /// evicting for them would download the same models over and over.
    pub async fn preload_if_room(&self, uri: &str, expected_hash: Option<&str>) -> Result<Preload> {
        let resolved = resolve_uri(uri, self.hf_token.as_deref()).await?;
        let parts = model_parts(&resolved, expected_hash)?;
        let cache_key = url_to_cache_key(&resolved.url);
        {
            let mut entries = self.entries.write().await;
            if let Some(entry) = entries
                .get_mut(&cache_key)
                .filter(|e| model_files_present(&e.path))
            {
                entry.remember_source(uri);
                return Ok(Preload::Cached);
            }
        }

        // A split model fits only if all of its shards do
        let mut size = 0;
        for part in &parts {
            let Some(part_size) = remote_size(&part.url, self.hf_token.as_deref()).await else {
                return Ok(Preload::UnknownSize);
            };
            size += part_size;
        }
        let free = self.free_bytes().await;
        if size > free {
            return Ok(Preload::NoRoom { needed: size, free });
        }
        self.download_model(uri, expected_hash)
            .await
            .map(Preload::Downloaded)
    }

    /// URIs of the models that are on disk, as the Cargos name them. A model
    /// cached by an Island version before 0.15 is listed from its next use on.
    pub async fn cached_models(&self) -> Vec<String> {
        let mut uris: Vec<String> = self
            .entries
            .read()
            .await
            .values()
            .filter(|e| !e.url.is_empty() && model_files_present(&e.path))
            .map(|e| e.url.clone())
            .collect();
        uris.sort();
        uris
    }

    /// Cache space not yet used, in bytes.
    pub async fn free_bytes(&self) -> u64 {
        let used: u64 = self
            .entries
            .read()
            .await
            .values()
            .map(|e| e.size_bytes)
            .sum();
        self.max_cache_bytes.saturating_sub(used)
    }

    /// Download a model if not cached, verify hash, return local path.
    ///
    /// Accepts either a direct URL (`https://...`) or a HuggingFace URI
    /// (`hf://repo_id` or `hf://repo_id:filename`). For a split GGUF the URI
    /// names the first shard, `expected_hash` lists one hash per shard, and
    /// the returned path is the first shard's, with the others beside it.
    pub async fn download_model(&self, uri: &str, expected_hash: Option<&str>) -> Result<PathBuf> {
        let resolved = resolve_uri(uri, self.hf_token.as_deref()).await?;
        let parts = model_parts(&resolved, expected_hash)?;
        let display_name = &resolved.display_name;

        let cache_key = url_to_cache_key(&resolved.url);
        let model_dir = self.cache_dir.join(&cache_key);
        let model_path = model_dir.join(&parts[0].filename);

        // Wait for any download of this model already in progress
        let lock = download_lock(&cache_key);
        let _guard = lock.lock().await;

        // Check if already cached
        {
            let mut entries = self.entries.write().await;
            if let Some(entry) = entries.get_mut(&cache_key) {
                if model_files_present(&entry.path) {
                    entry.remember_source(uri);
                    entry.last_used = SystemTime::now();
                    let _ = filetime::set_file_mtime(&model_dir, filetime::FileTime::now());
                    info!("Model cache hit: {}", display_name);
                    return Ok(entry.path.clone());
                }
            }
            // Incomplete (a split download cut short): forget it, so eviction
            // cannot delete the directory being filled
            entries.remove(&cache_key);
        }

        // A split model is checked as a whole up front, so a model that can
        // never fit fails before its first shard pushes out anything
        if parts.len() > 1 {
            let mut size = 0;
            for part in &parts {
                size += remote_size(&part.url, self.hf_token.as_deref())
                    .await
                    .unwrap_or(0);
            }
            self.check_fits(size, display_name)?;
        }

        std::fs::create_dir_all(&model_dir)
            .with_context(|| format!("Failed to create model dir: {}", model_dir.display()))?;

        // Fetch each file not already on disk. A file a download before us
        // finished (or an interrupted split download left) is kept when it
        // matches its hash, so a retry fetches only the missing shards.
        let mut total: u64 = 0;
        for (i, part) in parts.iter().enumerate() {
            let label = if parts.len() > 1 {
                format!("{} (shard {}/{})", display_name, i + 1, parts.len())
            } else {
                display_name.clone()
            };
            let path = model_dir.join(&part.filename);
            if let Some(size) = reuse_existing(&path, part.hash.as_deref()).await? {
                info!("Model file already on disk: {}", label);
                total += size;
                continue;
            }
            total += self.fetch_part(part, &path, total, &label).await?;
        }

        // Register in cache
        {
            let mut entries = self.entries.write().await;
            let mut entry = CachedModel {
                path: model_path.clone(),
                size_bytes: total,
                last_used: SystemTime::now(),
                url: String::new(),
            };
            entry.remember_source(uri);
            entries.insert(cache_key, entry);
        }

        Ok(model_path)
    }

    /// Download one model file to `path`, checking its hash. `already` is
    /// what this model has on disk so far, so eviction makes room for all of
    /// it. Returns the file's size.
    async fn fetch_part(
        &self,
        part: &ModelPart,
        path: &Path,
        already: u64,
        label: &str,
    ) -> Result<u64> {
        let download_url = &part.url;
        info!("Downloading model: {} ({})", label, download_url);

        let model_dir = path.parent().context("model file has no directory")?;
        // A unique temp name, so an interrupted or overlapping download can
        // never truncate another one's file
        let tmp_path = model_dir.join(format!(
            "{}.{:016x}.tmp",
            part.filename,
            rand::random::<u64>()
        ));

        // Streaming download (with optional HF auth for gated models)
        let client = download_client(self.idle_limit)?;
        let mut request = client.get(download_url);
        if let Some(token) = &self.hf_token {
            request = request.header("Authorization", format!("Bearer {}", token));
        }
        let mut response = request
            .send()
            .await
            .with_context(|| format!("Failed to download model from {}", download_url))?;
        // With an outdated token HuggingFace answers 401 for public files too
        if response.status() == reqwest::StatusCode::UNAUTHORIZED && self.hf_token.is_some() {
            tracing::warn!("HuggingFace refused the token; trying {} without it", label);
            response = client
                .get(download_url)
                .send()
                .await
                .with_context(|| format!("Failed to download model from {}", download_url))?;
        }

        if !response.status().is_success() {
            anyhow::bail!(
                "Model download failed: HTTP {} from {}",
                response.status(),
                download_url
            );
        }

        let total_size = response.content_length();
        if let Some(size) = total_size {
            info!("Model size: {:.1} MB", size as f64 / 1_048_576.0);
        }

        // Ensure we have space for this file and the ones before it
        self.check_fits(already + total_size.unwrap_or(0), label)?;
        self.evict_if_needed(already + total_size.unwrap_or(0))
            .await?;

        let mut file = tokio::fs::File::create(&tmp_path)
            .await
            .with_context(|| format!("Failed to create temp file: {}", tmp_path.display()))?;

        let mut hasher = Sha256::new();
        let mut downloaded: u64 = 0;
        let mut stream = response.bytes_stream();

        use futures_util::StreamExt;
        while let Some(chunk) = stream.next().await {
            let chunk = match chunk {
                Ok(chunk) => chunk,
                Err(e) => {
                    let _ = tokio::fs::remove_file(&tmp_path).await;
                    if e.is_timeout() {
                        anyhow::bail!(
                            "Model download stopped: nothing received for {} s",
                            self.idle_limit.as_secs()
                        );
                    }
                    return Err(anyhow::Error::new(e).context("Error reading download stream"));
                }
            };
            file.write_all(&chunk).await?;
            hasher.update(&chunk);
            downloaded += chunk.len() as u64;

            // Log progress every 100MB
            if downloaded % (100 * 1024 * 1024) < chunk.len() as u64 {
                if let Some(total) = total_size {
                    info!(
                        "Download progress: {:.0}%",
                        downloaded as f64 / total as f64 * 100.0
                    );
                }
            }
        }

        file.flush().await?;
        drop(file);

        // Verify hash if provided
        let computed_hash = format!("sha256:{}", hex::encode(hasher.finalize()));
        if let Some(expected) = part.hash.as_deref() {
            if computed_hash != expected {
                let _ = tokio::fs::remove_file(&tmp_path).await;
                anyhow::bail!(
                    "Model hash mismatch for {}: expected {}, got {}",
                    label,
                    expected,
                    computed_hash
                );
            }
        }

        // Rename tmp to final
        tokio::fs::rename(&tmp_path, path).await.with_context(|| {
            format!(
                "Failed to rename {} to {}",
                tmp_path.display(),
                path.display()
            )
        })?;

        info!(
            "Model downloaded: {} ({:.1} MB)",
            label,
            downloaded as f64 / 1_048_576.0
        );
        Ok(downloaded)
    }

    /// Refuse a model larger than the whole cache: making room for it would
    /// push out every other model, and it would still not fit.
    fn check_fits(&self, size_bytes: u64, label: &str) -> Result<()> {
        if size_bytes > self.max_cache_bytes {
            anyhow::bail!(
                "{} needs {:.1} GB, more than the model cache may hold ({} GB). \
                 Raise model_cache.max_cache_gb to run it",
                label,
                size_bytes as f64 / 1_073_741_824.0,
                self.max_cache_bytes / 1_073_741_824
            );
        }
        Ok(())
    }

    /// Evict least-recently-used models until we're under the size limit
    async fn evict_if_needed(&self, additional_bytes: u64) -> Result<()> {
        let mut entries = self.entries.write().await;

        let total_size: u64 = entries.values().map(|e| e.size_bytes).sum();
        if total_size + additional_bytes <= self.max_cache_bytes {
            return Ok(());
        }

        let target = self.max_cache_bytes.saturating_sub(additional_bytes);
        let mut by_time: Vec<_> = entries
            .iter()
            .map(|(k, v)| (k.clone(), v.last_used, v.size_bytes))
            .collect();
        by_time.sort_by_key(|(_, t, _)| *t);

        let mut current_size = total_size;
        for (key, _, size) in by_time {
            if current_size <= target {
                break;
            }
            if let Some(entry) = entries.remove(&key) {
                let dir = entry.path.parent().unwrap_or(Path::new(""));
                if dir.starts_with(&self.cache_dir) {
                    let _ = std::fs::remove_dir_all(dir);
                    let _ = std::fs::remove_file(source_file(dir));
                    info!("Evicted cached model: {}", entry.url);
                }
                current_size = current_size.saturating_sub(size);
            }
        }

        Ok(())
    }
}

// ============================================================================
// HuggingFace URI resolution
// ============================================================================

/// What `ModelCache::preload_if_room` did.
#[derive(Debug, PartialEq, Eq)]
pub enum Preload {
    /// Already in the cache; nothing downloaded.
    Cached,
    Downloaded(PathBuf),
    /// Skipped: the model would not fit without evicting another one.
    NoRoom {
        needed: u64,
        free: u64,
    },
    /// Skipped: the server did not say how large the file is.
    UnknownSize,
}

/// How long a download may go without receiving anything. A connection can die
/// without a word (the network changed, the computer slept); without a limit
/// the Job, and every later Job for the same model, would wait for it forever.
pub(crate) const DOWNLOAD_IDLE_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

/// HTTP client for downloads of any length: limited by silence, not in total
pub(crate) fn download_client(idle_limit: std::time::Duration) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .read_timeout(idle_limit)
        .build()
        .context("Failed to create the download client")
}

/// The size of the file at `url`, from a HEAD request (redirects followed).
/// `Content-Length` of the final answer, or HuggingFace's `X-Linked-Size`.
async fn remote_size(url: &str, hf_token: Option<&str>) -> Option<u64> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .ok()?;
    let mut request = client.head(url);
    if let Some(token) = hf_token {
        request = request.header("Authorization", format!("Bearer {}", token));
    }
    let response = request.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    // Read the header itself: for a HEAD answer reqwest's content_length()
    // reports the (empty) body.
    let header = |name: &str| {
        response
            .headers()
            .get(name)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|n| *n > 0)
    };
    header("x-linked-size").or_else(|| header("content-length"))
}

/// Resolved download information
struct ResolvedUri {
    /// Direct download URL
    url: String,
    /// Human-readable name for logging
    display_name: String,
    /// Filename to save as
    filename: String,
}

/// Resolve a URI to a direct download URL.
///
/// Supported schemes:
/// - `hf://repo_id` — auto-discover the main model file via HF Hub API
/// - `hf://repo_id:filename` — specific file in the repo
/// - `https://...` — pass through as-is
async fn resolve_uri(uri: &str, hf_token: Option<&str>) -> Result<ResolvedUri> {
    if let Some(hf_ref) = uri.strip_prefix("hf://") {
        resolve_huggingface(hf_ref, hf_token).await
    } else {
        // Direct URL: the file name is the last path segment, without any
        // query string or fragment
        let path = uri.split(['?', '#']).next().unwrap_or(uri);
        let filename = path.rsplit('/').next().unwrap_or("model.bin").to_string();
        Ok(ResolvedUri {
            url: uri.to_string(),
            display_name: filename.clone(),
            filename,
        })
    }
}

/// Resolve a HuggingFace reference to a download URL.
///
/// Format: `repo_id` or `repo_id:filename`
/// Examples:
///   - `distilbert-base-uncased-finetuned-sst-2-english`
///   - `TheBloke/Mistral-7B-Instruct-v0.2-GGUF:mistral-7b-instruct-v0.2.Q4_K_M.gguf`
///   - `runwayml/stable-diffusion-v1-5`
async fn resolve_huggingface(hf_ref: &str, hf_token: Option<&str>) -> Result<ResolvedUri> {
    let (repo_id, explicit_filename) = match hf_ref.split_once(':') {
        Some((repo, file)) => (repo, Some(file)),
        None => (hf_ref, None),
    };

    if let Some(filename) = explicit_filename {
        // Explicit filename — construct direct download URL
        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            repo_id, filename
        );
        Ok(ResolvedUri {
            display_name: format!("hf://{}/{}", repo_id, filename),
            filename: filename.to_string(),
            url,
        })
    } else {
        // No filename — query the HF Hub API to find the model file
        let api_url = format!("https://huggingface.co/api/models/{}", repo_id);
        info!("Querying HuggingFace Hub: {}", api_url);

        let client = download_client(DOWNLOAD_IDLE_LIMIT)?;
        let mut request = client
            .get(&api_url)
            .header("User-Agent", "archipelag-island/0.4");
        if let Some(token) = hf_token {
            request = request.header("Authorization", format!("Bearer {}", token));
        }
        let response = request
            .send()
            .await
            .with_context(|| format!("Failed to query HF Hub for {}", repo_id))?;

        if !response.status().is_success() {
            anyhow::bail!(
                "HuggingFace API returned HTTP {} for repo {}",
                response.status(),
                repo_id
            );
        }

        let body: serde_json::Value = response
            .json()
            .await
            .context("Failed to parse HF Hub API response")?;

        // Extract siblings (file list) from the API response
        let filename = find_model_filename_from_api(&body, repo_id)?;

        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            repo_id, filename
        );

        Ok(ResolvedUri {
            display_name: format!("hf://{}/{}", repo_id, filename),
            filename,
            url,
        })
    }
}

/// Discover the primary model file from a HuggingFace API response.
///
/// Looks for files in priority order:
/// 1. `.gguf` files (GGUF models)
/// 2. `model.onnx` or `*.onnx` (ONNX models)
/// 3. `model.safetensors` or `diffusion_pytorch_model.safetensors` (diffusers/transformers)
/// 4. `pytorch_model.bin` (legacy PyTorch)
fn find_model_filename_from_api(body: &serde_json::Value, repo_id: &str) -> Result<String> {
    let siblings = body
        .get("siblings")
        .and_then(|s| s.as_array())
        .context("HF API response missing 'siblings' file list")?;

    let filenames: Vec<&str> = siblings
        .iter()
        .filter_map(|s| s.get("rfilename").and_then(|f| f.as_str()))
        .collect();

    if filenames.is_empty() {
        anyhow::bail!("HF repo {} has no files", repo_id);
    }

    // Priority 1: GGUF files (prefer Q4_K_M quantization)
    let gguf_files: Vec<&&str> = filenames.iter().filter(|f| f.ends_with(".gguf")).collect();
    if !gguf_files.is_empty() {
        // Prefer Q4_K_M, then Q4_K_S, then any
        for pattern in &["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q8_0"] {
            if let Some(f) = gguf_files.iter().find(|f| f.contains(pattern)) {
                return Ok(f.to_string());
            }
        }
        return Ok(gguf_files[0].to_string());
    }

    // Priority 2: ONNX model
    if let Some(f) = filenames.iter().find(|f| **f == "model.onnx") {
        return Ok(f.to_string());
    }
    if let Some(f) = filenames.iter().find(|f| **f == "onnx/model.onnx") {
        return Ok(f.to_string());
    }
    if let Some(f) = filenames.iter().find(|f| f.ends_with(".onnx")) {
        return Ok(f.to_string());
    }

    // Priority 3: Safetensors (diffusers / transformers)
    if let Some(f) = filenames.iter().find(|f| **f == "model.safetensors") {
        return Ok(f.to_string());
    }
    if let Some(f) = filenames
        .iter()
        .find(|f| **f == "diffusion_pytorch_model.safetensors")
    {
        return Ok(f.to_string());
    }

    // Priority 4: Legacy PyTorch
    if let Some(f) = filenames.iter().find(|f| **f == "pytorch_model.bin") {
        return Ok(f.to_string());
    }

    // Fallback: first non-config, non-tokenizer file that looks like a model
    let model_extensions = [".bin", ".safetensors", ".onnx", ".gguf", ".pt"];
    if let Some(f) = filenames
        .iter()
        .find(|f| model_extensions.iter().any(|ext| f.ends_with(ext)))
    {
        return Ok(f.to_string());
    }

    anyhow::bail!(
        "Could not find a model file in HF repo {}. Files: {:?}",
        repo_id,
        &filenames[..filenames.len().min(10)]
    )
}

// ============================================================================
// Utilities
// ============================================================================

/// Hash a URL to a cache directory key
#[allow(dead_code)]
fn url_to_cache_key(url: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(url.as_bytes());
    hex::encode(hasher.finalize())
}

/// One file of a model: where to fetch it, what to call it on disk, and the
/// hash it must have (`None` when the Cargo pins none).
#[derive(Debug, PartialEq, Eq)]
struct ModelPart {
    url: String,
    filename: String,
    hash: Option<String>,
}

/// Shard numbering of a split GGUF, read from a file name in llama.cpp's
/// `<prefix>-00001-of-00003.gguf` form.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SplitName<'a> {
    pub prefix: &'a str,
    pub index: u32,
    pub count: u32,
}

/// The shard numbering in `filename`, if it names one shard of a split GGUF.
pub(crate) fn split_name(filename: &str) -> Option<SplitName<'_>> {
    let stem = filename.strip_suffix(".gguf")?;
    // "-00001-of-00003": 15 ASCII bytes at the end
    let tail_start = stem.len().checked_sub(15)?;
    let (prefix, tail) = (stem.get(..tail_start)?, stem.get(tail_start..)?);
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    let index = tail.strip_prefix('-')?.get(..5).filter(|s| digits(s))?;
    let count = tail.get(6..)?.strip_prefix("-of-")?;
    if prefix.is_empty() || !digits(count) {
        return None;
    }
    let (index, count) = (index.parse::<u32>().ok()?, count.parse::<u32>().ok()?);
    (index >= 1 && index <= count).then_some(SplitName {
        prefix,
        index,
        count,
    })
}

/// File name of shard `index` (1-based) of `count`, as llama.cpp looks for it.
pub(crate) fn shard_filename(prefix: &str, index: u32, count: u32) -> String {
    format!("{prefix}-{index:05}-of-{count:05}.gguf")
}

/// The expected hash of each of `count` files. No hash (or the old
/// placeholder) leaves every file unchecked; otherwise there must be exactly
/// one `sha256:` per file, comma-separated, in shard order.
fn expected_hashes(expected: Option<&str>, count: usize) -> Result<Vec<Option<String>>> {
    let expected = expected.map(str::trim).unwrap_or("");
    if expected.is_empty() || expected == "sha256:placeholder" {
        return Ok(vec![None; count]);
    }
    let hashes: Vec<Option<String>> = expected
        .split(',')
        .map(|h| Some(h.trim().to_string()))
        .collect();
    if hashes.len() != count || hashes.iter().flatten().any(|h| h.is_empty()) {
        anyhow::bail!(
            "Model has {} file(s) but the Cargo pins {} hash(es)",
            count,
            hashes.len()
        );
    }
    Ok(hashes)
}

/// The files to download for `resolved`: one, or every shard of a split GGUF.
/// Files are stored under their base name, so a file in a repo subdirectory
/// lands directly in the model's cache directory.
fn model_parts(resolved: &ResolvedUri, expected_hash: Option<&str>) -> Result<Vec<ModelPart>> {
    check_file_name(&resolved.filename)?;
    let filename = resolved
        .filename
        .rsplit('/')
        .next()
        .unwrap_or(&resolved.filename);

    let Some(split) = split_name(filename) else {
        let hash = expected_hashes(expected_hash, 1)?.remove(0);
        return Ok(vec![ModelPart {
            url: resolved.url.clone(),
            filename: filename.to_string(),
            hash,
        }]);
    };

    if split.index != 1 {
        anyhow::bail!(
            "{} is shard {} of {} of a split model; the Cargo must name the first shard",
            resolved.display_name,
            split.index,
            split.count
        );
    }
    let (path, query) = match resolved.url.split_once('?') {
        Some((path, query)) => (path, format!("?{query}")),
        None => (resolved.url.as_str(), String::new()),
    };
    let base = path
        .strip_suffix(filename)
        .with_context(|| format!("URL {} does not end in {}", resolved.url, filename))?;
    let hashes = expected_hashes(expected_hash, split.count as usize)?;
    Ok((1..=split.count)
        .zip(hashes)
        .map(|(i, hash)| {
            let name = shard_filename(split.prefix, i, split.count);
            ModelPart {
                url: format!("{base}{name}{query}"),
                filename: name,
                hash,
            }
        })
        .collect())
}

/// Refuses a model file name that could land outside the model's cache
/// directory: empty, a `.` or `..` component, or a `\` or `:` (a Windows
/// path separator or drive). `/` separates repo subdirectories, which are
/// dropped when the file is saved.
fn check_file_name(name: &str) -> Result<()> {
    let bad = name.is_empty()
        || name.contains(['\\', ':'])
        || name
            .split('/')
            .any(|c| c.is_empty() || c == "." || c == "..");
    if bad {
        anyhow::bail!("Unsafe model file name: {:?}", name);
    }
    Ok(())
}

/// Whether the model at `path` is complete on disk: the file itself and, for
/// the first shard of a split GGUF, every other shard beside it.
fn model_files_present(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    match (split_name(name), path.parent()) {
        (Some(split), Some(dir)) => (1..=split.count).all(|i| {
            dir.join(shard_filename(split.prefix, i, split.count))
                .is_file()
        }),
        _ => path.is_file(),
    }
}

/// Size of the file at `path` if it can be used as is: present, and matching
/// `hash` when one is given. A file that does not match is removed.
async fn reuse_existing(path: &Path, hash: Option<&str>) -> Result<Option<u64>> {
    let Ok(meta) = tokio::fs::metadata(path).await else {
        return Ok(None);
    };
    if !meta.is_file() {
        return Ok(None);
    }
    let Some(expected) = hash else {
        return Ok(Some(meta.len()));
    };
    let owned = path.to_path_buf();
    let computed = tokio::task::spawn_blocking(move || sha256_file(&owned)).await??;
    if computed == expected {
        Ok(Some(meta.len()))
    } else {
        let _ = tokio::fs::remove_file(path).await;
        Ok(None)
    }
}

/// `sha256:<hex>` of a file's contents
fn sha256_file(path: &Path) -> Result<String> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    Ok(format!("sha256:{}", hex::encode(hasher.finalize())))
}

/// The model file in a cache directory and the size of everything in it.
/// For a split GGUF that is the first shard and all shards together.
fn scan_model_dir(dir: &Path) -> Option<(PathBuf, u64)> {
    let files: Vec<(PathBuf, u64)> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let meta = entry.metadata().ok()?;
            (meta.is_file() && path.extension().is_none_or(|e| e != "tmp"))
                .then_some((path, meta.len()))
        })
        .collect();
    let first_shard = files.iter().find(|(path, _)| {
        path.file_name()
            .and_then(|n| n.to_str())
            .and_then(split_name)
            .is_some_and(|s| s.index == 1)
    });
    let model = first_shard.or(files.first())?.0.clone();
    Some((model, files.iter().map(|(_, size)| size).sum()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_url_to_cache_key() {
        let key = url_to_cache_key("https://example.com/model.gguf");
        assert_eq!(key.len(), 64); // SHA256 hex
        assert_eq!(key, url_to_cache_key("https://example.com/model.gguf"));
        assert_ne!(key, url_to_cache_key("https://example.com/other.gguf"));
    }

    /// Serves `body` over HTTP, slowly, counting requests
    async fn slow_server(body: Vec<u8>) -> (String, Arc<std::sync::atomic::AtomicUsize>) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::AsyncReadExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let counter = hits.clone();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                counter.fetch_add(1, Ordering::SeqCst);
                let body = body.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let _ = socket.read(&mut buf).await;
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    socket.write_all(head.as_bytes()).await.unwrap();
                    for chunk in body.chunks(body.len() / 4 + 1) {
                        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                        socket.write_all(chunk).await.unwrap();
                    }
                });
            }
        });
        (format!("http://{}/tiny.gguf", addr), hits)
    }

    #[tokio::test]
    async fn concurrent_downloads_of_one_model_share_a_single_download() {
        let dir = tempfile::tempdir().unwrap();
        let config = ModelCacheConfig {
            max_cache_gb: 1,
            cache_dir: Some(dir.path().to_string_lossy().to_string()),
            hf_token: None,
        };
        let cache = ModelCache::new(&config).unwrap();
        cache.init().await.unwrap();

        let body: Vec<u8> = (0..64 * 1024).map(|i| (i % 251) as u8).collect();
        let (url, hits) = slow_server(body.clone()).await;

        // A preload and a Job asking for the same model at the same time
        let (a, b) = tokio::join!(
            cache.download_model(&url, None),
            cache.download_model(&url, None)
        );
        let (a, b) = (a.unwrap(), b.unwrap());

        assert_eq!(a, b);
        assert_eq!(std::fs::read(&a).unwrap(), body);
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);

        // No temp files left behind
        let leftovers: Vec<_> = std::fs::read_dir(a.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "tmp"))
            .collect();
        assert!(leftovers.is_empty());
    }

    /// Sends part of the first answer and then nothing, as a dead connection
    /// does; later requests get the whole file
    async fn stalling_server(body: Vec<u8>) -> String {
        use tokio::io::AsyncReadExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let mut first = true;
            let mut open = Vec::new();
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 1024];
                let _ = socket.read(&mut buf).await;
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                socket.write_all(head.as_bytes()).await.unwrap();
                let sent = if first { body.len() / 2 } else { body.len() };
                socket.write_all(&body[..sent]).await.unwrap();
                if first {
                    open.push(socket);
                }
                first = false;
            }
        });
        format!("http://{}/tiny.gguf", addr)
    }

    #[tokio::test]
    async fn a_stalled_download_fails_and_does_not_block_the_next() {
        let dir = tempfile::tempdir().unwrap();
        let mut cache = test_cache(&dir);
        cache.idle_limit = std::time::Duration::from_millis(300);
        cache.init().await.unwrap();
        let body: Vec<u8> = (0..64 * 1024).map(|i| (i % 251) as u8).collect();
        let url = stalling_server(body.clone()).await;

        // The second waits for the first one's lock
        let limit = std::time::Duration::from_secs(10);
        let (first, second) = tokio::time::timeout(limit, async {
            tokio::join!(
                cache.download_model(&url, None),
                cache.download_model(&url, None)
            )
        })
        .await
        .expect("a stalled download must not hang");

        let error = first.unwrap_err().to_string();
        assert!(error.contains("nothing received"), "{error}");
        let path = second.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
    }

    #[test]
    fn test_default_config() {
        let config = ModelCacheConfig::default();
        assert_eq!(config.max_cache_gb, 20);
        assert!(config.cache_dir.is_none());
    }

    #[tokio::test]
    async fn test_model_cache_init() {
        let dir = tempfile::tempdir().unwrap();
        let config = ModelCacheConfig {
            max_cache_gb: 1,
            cache_dir: Some(dir.path().to_string_lossy().to_string()),
            hf_token: None,
        };
        let cache = ModelCache::new(&config).unwrap();
        cache.init().await.unwrap();
    }

    #[tokio::test]
    async fn test_resolve_direct_url() {
        let resolved = resolve_uri("https://example.com/models/bert.onnx", None)
            .await
            .unwrap();
        assert_eq!(resolved.url, "https://example.com/models/bert.onnx");
        assert_eq!(resolved.filename, "bert.onnx");
    }

    #[tokio::test]
    async fn test_resolve_hf_with_filename() {
        let resolved = resolve_uri("hf://TheBloke/Mistral-7B-GGUF:mistral-7b.Q4_K_M.gguf", None)
            .await
            .unwrap();
        assert_eq!(
            resolved.url,
            "https://huggingface.co/TheBloke/Mistral-7B-GGUF/resolve/main/mistral-7b.Q4_K_M.gguf"
        );
        assert_eq!(resolved.filename, "mistral-7b.Q4_K_M.gguf");
    }

    #[test]
    fn test_find_model_filename_gguf() {
        let body = serde_json::json!({
            "siblings": [
                {"rfilename": "README.md"},
                {"rfilename": "config.json"},
                {"rfilename": "mistral-7b.Q4_K_M.gguf"},
                {"rfilename": "mistral-7b.Q8_0.gguf"}
            ]
        });
        let filename = find_model_filename_from_api(&body, "test/repo").unwrap();
        assert_eq!(filename, "mistral-7b.Q4_K_M.gguf");
    }

    #[test]
    fn test_find_model_filename_onnx() {
        let body = serde_json::json!({
            "siblings": [
                {"rfilename": "README.md"},
                {"rfilename": "config.json"},
                {"rfilename": "tokenizer.json"},
                {"rfilename": "model.onnx"}
            ]
        });
        let filename = find_model_filename_from_api(&body, "test/repo").unwrap();
        assert_eq!(filename, "model.onnx");
    }

    #[test]
    fn test_find_model_filename_safetensors() {
        let body = serde_json::json!({
            "siblings": [
                {"rfilename": "README.md"},
                {"rfilename": "model.safetensors"}
            ]
        });
        let filename = find_model_filename_from_api(&body, "test/repo").unwrap();
        assert_eq!(filename, "model.safetensors");
    }

    #[test]
    fn test_find_model_filename_prefers_q4_k_m() {
        let body = serde_json::json!({
            "siblings": [
                {"rfilename": "model.Q8_0.gguf"},
                {"rfilename": "model.Q4_K_M.gguf"},
                {"rfilename": "model.Q5_K_M.gguf"}
            ]
        });
        let filename = find_model_filename_from_api(&body, "test/repo").unwrap();
        assert_eq!(filename, "model.Q4_K_M.gguf");
    }

    #[test]
    fn test_find_model_filename_no_model_files() {
        let body = serde_json::json!({
            "siblings": [
                {"rfilename": "README.md"},
                {"rfilename": "config.json"}
            ]
        });
        assert!(find_model_filename_from_api(&body, "test/repo").is_err());
    }

    /// Answers every request with only headers: a file of `len` bytes.
    async fn size_only_server(len: u64) -> String {
        use tokio::io::AsyncReadExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 1024];
                let _ = socket.read(&mut buf).await;
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
                );
                let _ = socket.write_all(head.as_bytes()).await;
            }
        });
        format!("http://{}/huge.gguf", addr)
    }

    fn test_cache(dir: &tempfile::TempDir) -> ModelCache {
        ModelCache::new(&ModelCacheConfig {
            max_cache_gb: 1,
            cache_dir: Some(dir.path().to_string_lossy().to_string()),
            hf_token: None,
        })
        .unwrap()
    }

    #[tokio::test]
    async fn preload_downloads_once_then_reports_cached() {
        let dir = tempfile::tempdir().unwrap();
        let cache = test_cache(&dir);
        let (url, _hits) = slow_server(b"tiny model".to_vec()).await;

        assert!(matches!(
            cache.preload_if_room(&url, None).await.unwrap(),
            Preload::Downloaded(_)
        ));
        assert_eq!(
            cache.preload_if_room(&url, None).await.unwrap(),
            Preload::Cached
        );
        assert_eq!(cache.free_bytes().await, 1024 * 1024 * 1024 - 10);
    }

    #[tokio::test]
    async fn cached_models_are_listed_by_uri_also_after_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let cache = test_cache(&dir);
        let (url, _hits) = slow_server(b"tiny model".to_vec()).await;
        assert!(cache.cached_models().await.is_empty());
        let path = cache.download_model(&url, None).await.unwrap();
        assert_eq!(cache.cached_models().await, vec![url.clone()]);

        let restarted = test_cache(&dir);
        restarted.init().await.unwrap();
        assert_eq!(restarted.cached_models().await, vec![url.clone()]);
        // The note is neither taken for the model nor counted
        assert_eq!(restarted.free_bytes().await, 1024 * 1024 * 1024 - 10);
        assert_eq!(restarted.download_model(&url, None).await.unwrap(), path);

        // Cached by an older version, without the note: listed once used
        std::fs::remove_file(source_file(path.parent().unwrap())).unwrap();
        let older = test_cache(&dir);
        older.init().await.unwrap();
        assert!(older.cached_models().await.is_empty());
        older.download_model(&url, None).await.unwrap();
        assert_eq!(older.cached_models().await, vec![url]);
    }

    #[tokio::test]
    async fn preload_never_evicts_for_a_model_that_does_not_fit() {
        let dir = tempfile::tempdir().unwrap();
        let cache = test_cache(&dir);
        let (small, _hits) = slow_server(b"tiny model".to_vec()).await;
        cache.preload_if_room(&small, None).await.unwrap();

        // 2 GB does not fit in a 1 GB cache: skipped, nothing evicted.
        let huge = size_only_server(2 * 1024 * 1024 * 1024).await;
        assert_eq!(
            cache.preload_if_room(&huge, None).await.unwrap(),
            Preload::NoRoom {
                needed: 2 * 1024 * 1024 * 1024,
                free: 1024 * 1024 * 1024 - 10
            }
        );
        assert_eq!(
            cache.preload_if_room(&small, None).await.unwrap(),
            Preload::Cached
        );
    }

    #[tokio::test]
    async fn a_model_bigger_than_the_cache_is_refused_and_evicts_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let cache = test_cache(&dir);
        let (small, _hits) = slow_server(b"tiny model".to_vec()).await;
        cache.download_model(&small, None).await.unwrap();

        // 2 GB in a 1 GB cache
        let huge = size_only_server(2 * 1024 * 1024 * 1024).await;
        let err = cache.download_model(&huge, None).await.unwrap_err();
        assert!(err.to_string().contains("max_cache_gb"), "{err}");
        assert_eq!(cache.cached_models().await, vec![small]);
    }

    #[tokio::test]
    async fn preload_skips_a_file_of_unknown_size() {
        let dir = tempfile::tempdir().unwrap();
        let cache = test_cache(&dir);
        let url = size_only_server(0).await;
        assert_eq!(
            cache.preload_if_room(&url, None).await.unwrap(),
            Preload::UnknownSize
        );
    }

    // ------------------------------------------------------------------
    // Split GGUFs
    // ------------------------------------------------------------------

    #[test]
    fn split_name_reads_llama_cpp_shard_names() {
        assert_eq!(
            split_name("Kimi-K3-UD-Q2_K_XL-00001-of-00018.gguf"),
            Some(SplitName {
                prefix: "Kimi-K3-UD-Q2_K_XL",
                index: 1,
                count: 18
            })
        );
        assert_eq!(
            split_name("m-00003-of-00003.gguf").map(|s| (s.index, s.count)),
            Some((3, 3))
        );
        for not_split in [
            "mistral-7b.Q4_K_M.gguf",
            "-00001-of-00003.gguf",  // no prefix
            "m-00004-of-00003.gguf", // index past count
            "m-00000-of-00003.gguf", // shards count from 1
            "m-0001-of-00003.gguf",  // four digits
            "m-00001-of-00003.safetensors",
            "m-00001_of-00003.gguf",
            "m-0000a-of-00003.gguf",
            "m-00001-of-0000\u{e9}.gguf", // multibyte, no panic
            "",
        ] {
            assert_eq!(split_name(not_split), None, "{not_split}");
        }
        assert_eq!(shard_filename("M-Q4", 2, 12), "M-Q4-00002-of-00012.gguf");
    }

    fn resolved(url: &str, filename: &str) -> ResolvedUri {
        ResolvedUri {
            url: url.to_string(),
            display_name: filename.to_string(),
            filename: filename.to_string(),
        }
    }

    #[tokio::test]
    async fn a_split_model_downloads_every_shard_with_its_own_hash() {
        let r = resolved(
            "https://huggingface.co/o/r/resolve/main/Q2/M-00001-of-00003.gguf",
            "Q2/M-00001-of-00003.gguf",
        );
        let parts = model_parts(&r, Some("sha256:a, sha256:b,sha256:c")).unwrap();
        assert_eq!(
            parts,
            ["a", "b", "c"]
                .iter()
                .enumerate()
                .map(|(i, h)| ModelPart {
                    url: format!(
                        "https://huggingface.co/o/r/resolve/main/Q2/M-0000{}-of-00003.gguf",
                        i + 1
                    ),
                    filename: format!("M-0000{}-of-00003.gguf", i + 1),
                    hash: Some(format!("sha256:{h}")),
                })
                .collect::<Vec<_>>()
        );

        // Unpinned: every shard, none checked
        let parts = model_parts(&r, None).unwrap();
        assert_eq!(parts.len(), 3);
        assert!(parts.iter().all(|p| p.hash.is_none()));

        // A direct URL's query string is not part of the file name, and stays
        // on every shard's URL
        let q = resolve_uri("https://x/M-00001-of-00002.gguf?download=1", None)
            .await
            .unwrap();
        assert_eq!(q.filename, "M-00001-of-00002.gguf");
        let parts = model_parts(&q, None).unwrap();
        assert_eq!(parts[1].filename, "M-00002-of-00002.gguf");
        assert_eq!(parts[1].url, "https://x/M-00002-of-00002.gguf?download=1");
    }

    #[tokio::test]
    async fn an_outdated_token_does_not_block_a_public_file() {
        use tokio::io::AsyncReadExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 2048];
                let n = socket.read(&mut buf).await.unwrap();
                let request = String::from_utf8_lossy(&buf[..n]).to_lowercase();
                let answer = if request.contains("authorization:") {
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                } else {
                    "HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndata"
                };
                socket.write_all(answer.as_bytes()).await.unwrap();
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let mut cache = test_cache(&dir);
        cache.hf_token = Some("outdated".to_string());
        let url = format!("http://{addr}/unet.safetensors");
        let path = cache.download_model(&url, None).await.unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"data");
    }

    #[test]
    fn a_split_model_needs_one_hash_per_shard_and_its_first_shard() {
        let r = resolved("https://x/M-00001-of-00003.gguf", "M-00001-of-00003.gguf");
        // One hash cannot vouch for three files
        assert!(model_parts(&r, Some("sha256:a")).is_err());
        assert!(model_parts(&r, Some("sha256:a,sha256:b,sha256:c,sha256:d")).is_err());
        assert!(model_parts(&r, Some("sha256:a,,sha256:c")).is_err());

        let second = resolved("https://x/M-00002-of-00003.gguf", "M-00002-of-00003.gguf");
        let err = model_parts(&second, None).unwrap_err().to_string();
        assert!(err.contains("first shard"), "{err}");
    }

    #[tokio::test]
    async fn unsafe_file_names_are_refused_before_download() {
        for name in [
            "",
            "..\\x.gguf",
            "C:\\x.gguf",
            "C:x.gguf",
            "../x.gguf",
            "sub/../../x.gguf",
            "./x.gguf",
            "sub//x.gguf",
            "sub/",
            "..\\M-00001-of-00002.gguf",
        ] {
            assert!(
                model_parts(&resolved("https://x/y", name), None).is_err(),
                "{name:?}"
            );
        }
        // Through an hf:// URI, before any request is made
        let dir = tempfile::tempdir().unwrap();
        let cache = test_cache(&dir);
        let err = cache
            .download_model("hf://o/r:..\\..\\x.gguf", None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Unsafe"), "{err}");
        assert!(model_parts(&resolved("https://x/y", "dir/sub/m.gguf"), None).is_ok());
    }

    #[test]
    fn a_single_file_keeps_its_one_hash_and_base_name() {
        let r = resolved(
            "https://huggingface.co/o/r/resolve/main/sub/m.Q4_K_M.gguf",
            "sub/m.Q4_K_M.gguf",
        );
        let parts = model_parts(&r, Some("sha256:a")).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].filename, "m.Q4_K_M.gguf");
        assert_eq!(parts[0].hash.as_deref(), Some("sha256:a"));
        assert_eq!(
            model_parts(&r, Some("sha256:placeholder")).unwrap()[0].hash,
            None
        );
        assert!(model_parts(&r, Some("sha256:a,sha256:b")).is_err());
    }

    /// Serves a set of files by path (GET and HEAD), counting GETs per path.
    async fn files_server(
        files: Vec<(&'static str, Vec<u8>)>,
    ) -> (String, Arc<Mutex<HashMap<String, usize>>>) {
        use tokio::io::AsyncReadExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let files: Arc<HashMap<String, Vec<u8>>> = Arc::new(
            files
                .into_iter()
                .map(|(p, b)| (format!("/{p}"), b))
                .collect(),
        );
        let gets = Arc::new(Mutex::new(HashMap::new()));
        let counter = gets.clone();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let (files, counter) = (files.clone(), counter.clone());
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let request = String::from_utf8_lossy(&buf[..n]).to_string();
                    let mut words = request.split_whitespace();
                    let (method, path) = (words.next().unwrap_or(""), words.next().unwrap_or(""));
                    let Some(body) = files.get(path) else {
                        let _ = socket
                            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .await;
                        return;
                    };
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = socket.write_all(head.as_bytes()).await;
                    if method == "GET" {
                        *counter.lock().unwrap().entry(path.to_string()).or_default() += 1;
                        let _ = socket.write_all(body).await;
                    }
                });
            }
        });
        (format!("http://{addr}"), gets)
    }

    fn sha(body: &[u8]) -> String {
        format!("sha256:{}", hex::encode(Sha256::digest(body)))
    }

    fn shards() -> Vec<(&'static str, Vec<u8>)> {
        vec![
            ("q/M-00001-of-00003.gguf", vec![1u8; 300]),
            ("q/M-00002-of-00003.gguf", vec![2u8; 200]),
            ("q/M-00003-of-00003.gguf", vec![3u8; 100]),
        ]
    }

    fn hashes(files: &[(&str, Vec<u8>)]) -> String {
        files
            .iter()
            .map(|(_, b)| sha(b))
            .collect::<Vec<_>>()
            .join(",")
    }

    #[tokio::test]
    async fn downloads_verifies_and_accounts_for_every_shard() {
        let dir = tempfile::tempdir().unwrap();
        let cache = test_cache(&dir);
        let files = shards();
        let (base, gets) = files_server(files.clone()).await;
        let url = format!("{base}/q/M-00001-of-00003.gguf");

        let path = cache
            .download_model(&url, Some(&hashes(&files)))
            .await
            .unwrap();
        assert!(path.ends_with("M-00001-of-00003.gguf"));
        for (name, body) in &files {
            let local = path
                .parent()
                .unwrap()
                .join(name.rsplit('/').next().unwrap());
            assert_eq!(&std::fs::read(local).unwrap(), body);
        }
        // All three shards count against the cache
        assert_eq!(cache.free_bytes().await, 1024 * 1024 * 1024 - 600);

        // A second Job is a cache hit: nothing fetched again
        assert_eq!(
            cache
                .download_model(&url, Some(&hashes(&files)))
                .await
                .unwrap(),
            path
        );
        assert!(gets.lock().unwrap().values().all(|n| *n == 1));

        // After a restart the directory is one model of all three shards
        let restarted = test_cache(&dir);
        restarted.init().await.unwrap();
        assert_eq!(restarted.free_bytes().await, 1024 * 1024 * 1024 - 600);
        assert_eq!(restarted.download_model(&url, None).await.unwrap(), path);
        assert!(gets.lock().unwrap().values().all(|n| *n == 1));
    }

    #[tokio::test]
    async fn a_bad_shard_fails_the_download_and_a_retry_keeps_the_good_ones() {
        let dir = tempfile::tempdir().unwrap();
        let cache = test_cache(&dir);
        let files = shards();
        let (base, gets) = files_server(files.clone()).await;
        let url = format!("{base}/q/M-00001-of-00003.gguf");

        let mut wrong: Vec<String> = files.iter().map(|(_, b)| sha(b)).collect();
        wrong[1] = sha(b"something else");
        let err = cache
            .download_model(&url, Some(&wrong.join(",")))
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("shard 2/3"), "{err:#}");
        // Not registered, and the bad shard is not kept
        assert_eq!(cache.free_bytes().await, 1024 * 1024 * 1024);
        let model_dir = dir.path().join(url_to_cache_key(&url));
        assert!(!model_dir.join("M-00002-of-00003.gguf").exists());
        assert!(!model_files_present(
            &model_dir.join("M-00001-of-00003.gguf")
        ));

        // With the right hashes only the missing shards are fetched
        cache
            .download_model(&url, Some(&hashes(&files)))
            .await
            .unwrap();
        let gets = gets.lock().unwrap();
        assert_eq!(gets["/q/M-00001-of-00003.gguf"], 1);
        assert_eq!(gets["/q/M-00002-of-00003.gguf"], 2);
        assert_eq!(gets["/q/M-00003-of-00003.gguf"], 1);
    }

    #[tokio::test]
    async fn a_shard_on_disk_that_does_not_match_is_fetched_again() {
        let dir = tempfile::tempdir().unwrap();
        let cache = test_cache(&dir);
        let files = shards();
        let (base, gets) = files_server(files.clone()).await;
        let url = format!("{base}/q/M-00001-of-00003.gguf");
        let model_dir = dir.path().join(url_to_cache_key(&url));
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join("M-00001-of-00003.gguf"), b"corrupt").unwrap();

        // init registers the incomplete directory; the download repairs it
        cache.init().await.unwrap();
        cache
            .download_model(&url, Some(&hashes(&files)))
            .await
            .unwrap();
        assert_eq!(
            std::fs::read(model_dir.join("M-00001-of-00003.gguf")).unwrap(),
            files[0].1
        );
        assert_eq!(gets.lock().unwrap()["/q/M-00001-of-00003.gguf"], 1);
        assert_eq!(cache.free_bytes().await, 1024 * 1024 * 1024 - 600);
    }

    #[tokio::test]
    async fn preload_sizes_a_split_model_by_all_its_shards() {
        let dir = tempfile::tempdir().unwrap();
        let cache = ModelCache::new(&ModelCacheConfig {
            max_cache_gb: 0,
            cache_dir: Some(dir.path().to_string_lossy().to_string()),
            hf_token: None,
        })
        .unwrap();
        let (base, _gets) = files_server(shards()).await;
        let url = format!("{base}/q/M-00001-of-00003.gguf");
        assert_eq!(
            cache.preload_if_room(&url, None).await.unwrap(),
            Preload::NoRoom {
                needed: 600,
                free: 0
            }
        );

        // A missing shard leaves the size unknown
        let (base, _gets) = files_server(shards()[..2].to_vec()).await;
        let url = format!("{base}/q/M-00001-of-00003.gguf");
        assert_eq!(
            cache.preload_if_room(&url, None).await.unwrap(),
            Preload::UnknownSize
        );
    }

    #[test]
    fn scan_picks_the_first_shard_and_counts_them_all() {
        let dir = tempfile::tempdir().unwrap();
        for (name, size) in [
            ("M-00002-of-00002.gguf", 20),
            ("M-00001-of-00002.gguf", 10),
            ("M-00002-of-00002.gguf.0123456789abcdef.tmp", 5),
        ] {
            std::fs::write(dir.path().join(name), vec![0u8; size]).unwrap();
        }
        let (path, size) = scan_model_dir(dir.path()).unwrap();
        assert!(path.ends_with("M-00001-of-00002.gguf"));
        assert_eq!(size, 30);
        assert!(model_files_present(&path));
        std::fs::remove_file(dir.path().join("M-00002-of-00002.gguf")).unwrap();
        assert!(!model_files_present(&path));
    }
}
