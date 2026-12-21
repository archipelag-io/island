//! Native diffusers runtime for Stable Diffusion pipelines
//!
//! Uses candle-transformers for inference. Downloads model components from
//! HuggingFace Hub and runs the full text-to-image diffusion pipeline on CPU.
//!
//! The architecture is chosen from the Cargo's model URI (see
//! [`resolve_layout`]); repositories this runtime cannot run fail up front with
//! a clear message instead of a download error.
//!
//! Supported today: Stable Diffusion 1.5 in the diffusers layout
//! (`text_encoder/`, `unet/`, `vae/`, fp16 safetensors variants). The CLIP
//! tokenizer comes from `openai/clip-vit-base-patch32`, as in candle's own
//! stable-diffusion example, because SD repos only ship `tokenizer/vocab.json`
//! + `merges.txt` and no `tokenizer.json`.
//!
//! Not supported: FLUX (FLUX.1-schnell is gated on HuggingFace and needs a T5-XXL
//! text encoder plus a 12B flux transformer), SD 3.x, SDXL and other
//! transformer-based image models in the catalog.

use anyhow::{Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_transformers::models::stable_diffusion;
use hf_hub::api::sync::ApiBuilder;
use std::path::PathBuf;
use std::sync::Arc;
use tokenizers::Tokenizer;
use tokio::sync::{watch, RwLock};
use tracing::info;

use crate::config::AgentConfig;
use crate::nats::{AssignJob, NatsAgent};
use crate::progress::{JobActivity, Stage};
use crate::state::StateManager;

/// Model architectures this runtime can execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Architecture {
    /// Stable Diffusion 1.x (CLIP ViT-L/14 text encoder, 4-channel UNet, KL VAE).
    StableDiffusionV1_5,
}

/// Where each pipeline component lives on HuggingFace Hub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModelLayout {
    pub architecture: Architecture,
    /// Repository the weights are downloaded from.
    pub repo: String,
    /// Repository holding a `tokenizer.json` compatible with the text encoder.
    pub tokenizer_repo: &'static str,
    pub tokenizer_file: &'static str,
    pub clip_file: &'static str,
    pub vae_file: &'static str,
    pub unet_file: &'static str,
}

/// Repositories with the Stable Diffusion 1.5 diffusers layout and fp16 variants.
const SD15_REPOS: &[&str] = &["stable-diffusion-v1-5/stable-diffusion-v1-5"];

/// Repositories that were removed from HuggingFace and the mirror that replaced them.
const REPO_ALIASES: &[(&str, &str)] = &[(
    // runwayml deleted the original SD 1.5 repo in 2024.
    "runwayml/stable-diffusion-v1-5",
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
)];

/// Extract the HuggingFace repo id from a model URI.
///
/// Accepts `hf://owner/name`, `hf://owner/name:revision-or-file` and a bare
/// `owner/name`.
pub(crate) fn repo_id_from_uri(model_uri: &str) -> Result<String> {
    let trimmed = model_uri.trim();
    let without_scheme = trimmed.strip_prefix("hf://").unwrap_or(trimmed);
    let repo = without_scheme.split(':').next().unwrap_or("");
    let repo = repo.trim_end_matches('/');
    let parts: Vec<&str> = repo.split('/').collect();
    if parts.len() != 2 || parts.iter().any(|p| p.is_empty()) {
        anyhow::bail!(
            "Unsupported image model URI '{}': expected hf://<owner>/<repo>",
            model_uri
        );
    }
    Ok(repo.to_string())
}

/// Decide which architecture and file layout a model URI needs.
///
/// Returns an error naming the model family for repositories this runtime
/// cannot run, so the Job fails with an actionable message instead of a
/// "Failed to download tokenizer.json".
pub(crate) fn resolve_layout(model_uri: &str) -> Result<ModelLayout> {
    let requested = repo_id_from_uri(model_uri)?;
    let lower = requested.to_ascii_lowercase();

    let repo = REPO_ALIASES
        .iter()
        .find(|(old, _)| old.eq_ignore_ascii_case(&lower))
        .map(|(_, new)| new.to_string())
        .unwrap_or_else(|| requested.clone());

    if SD15_REPOS.iter().any(|r| r.eq_ignore_ascii_case(&repo)) {
        return Ok(ModelLayout {
            architecture: Architecture::StableDiffusionV1_5,
            repo,
            tokenizer_repo: "openai/clip-vit-base-patch32",
            tokenizer_file: "tokenizer.json",
            clip_file: "text_encoder/model.fp16.safetensors",
            vae_file: "vae/diffusion_pytorch_model.fp16.safetensors",
            unet_file: "unet/diffusion_pytorch_model.fp16.safetensors",
        });
    }

    let family = if lower.contains("flux") {
        Some("FLUX")
    } else if lower.contains("stable-diffusion-3") || lower.contains("sd3") {
        Some("Stable Diffusion 3")
    } else if lower.contains("xl") {
        Some("Stable Diffusion XL")
    } else if lower.contains("stable-diffusion-2") {
        Some("Stable Diffusion 2")
    } else {
        None
    };

    let supported = SD15_REPOS.join(", ");
    match family {
        Some(family) => anyhow::bail!(
            "Unsupported image model '{}': this Island's diffusers runtime cannot run {} models \
             (supported: {})",
            requested,
            family,
            supported
        ),
        None => anyhow::bail!(
            "Unsupported image model '{}': this Island's diffusers runtime only runs \
             Stable Diffusion 1.5 (supported: {})",
            requested,
            supported
        ),
    }
}

/// Model files needed for Stable Diffusion
pub(crate) struct ModelFiles {
    tokenizer: PathBuf,
    clip_weights: PathBuf,
    vae_weights: PathBuf,
    unet_weights: PathBuf,
}

/// Download (or reuse from the HuggingFace cache) every file a layout needs.
pub(crate) fn download_model_files(layout: &ModelLayout) -> Result<ModelFiles> {
    // `from_env` honours HF_HOME / HF_ENDPOINT (`Api::new()` ignores them).
    let api = ApiBuilder::from_env()
        .with_progress(false)
        .build()
        .context("Failed to create HuggingFace Hub API client")?;
    // Every repo used here is public. A stale token in the HF cache makes the Hub
    // answer 401 even for public files, so retry those downloads anonymously.
    let anonymous = ApiBuilder::from_env()
        .with_progress(false)
        .with_token(None)
        .build()
        .context("Failed to create HuggingFace Hub API client")?;

    info!(
        "Downloading {:?} components from {} (tokenizer from {})",
        layout.architecture, layout.repo, layout.tokenizer_repo
    );

    let get = |repo: &str, file: &str| -> Result<PathBuf> {
        match api.model(repo.to_string()).get(file) {
            Ok(path) => Ok(path),
            Err(e) if e.to_string().contains("status code 401") => {
                tracing::warn!(
                    "HuggingFace returned 401 for {}/{}; retrying without the cached token",
                    repo,
                    file
                );
                anonymous.model(repo.to_string()).get(file)
            }
            Err(e) => Err(e),
        }
        .with_context(|| format!("Failed to download {} from {}", file, repo))
    };

    let files = ModelFiles {
        tokenizer: get(layout.tokenizer_repo, layout.tokenizer_file)?,
        clip_weights: get(&layout.repo, layout.clip_file)?,
        vae_weights: get(&layout.repo, layout.vae_file)?,
        unet_weights: get(&layout.repo, layout.unet_file)?,
    };

    info!("All model components downloaded");
    Ok(files)
}

/// Generation parameters taken from the Job input.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GenerationParams {
    pub prompt: String,
    pub negative_prompt: String,
    pub num_steps: usize,
    pub guidance_scale: f64,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
}

/// Round an image dimension to what the UNet accepts: a multiple of 8 within 256..=1024.
fn clamp_dimension(v: u64) -> usize {
    let v = v.clamp(256, 1024) as usize;
    v - v % 8
}

impl GenerationParams {
    pub(crate) fn from_input(input: &serde_json::Value) -> Result<Self> {
        let prompt = input
            .get("prompt")
            .and_then(|v| v.as_str())
            .context("Diffusers workload requires 'prompt' in input")?
            .to_string();
        let negative_prompt = input
            .get("negative_prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let num_steps = input
            .get("num_steps")
            .or_else(|| input.get("steps"))
            .and_then(|v| v.as_u64())
            .unwrap_or(20)
            .clamp(1, 100) as usize;
        let guidance_scale = input
            .get("guidance_scale")
            .and_then(|v| v.as_f64())
            .unwrap_or(7.5);
        let width = clamp_dimension(input.get("width").and_then(|v| v.as_u64()).unwrap_or(512));
        let height = clamp_dimension(input.get("height").and_then(|v| v.as_u64()).unwrap_or(512));
        let seed = input.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
        Ok(Self {
            prompt,
            negative_prompt,
            num_steps,
            guidance_scale,
            width,
            height,
            seed,
        })
    }
}

/// Seeded standard-normal noise. candle cannot seed its CPU RNG, so the
/// initial latents are drawn here to make `seed` reproducible.
fn seeded_normal(seed: u64, len: usize) -> Vec<f32> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(len + 1);
    while out.len() < len {
        // Box-Muller
        let u1: f64 = rng.gen_range(f64::EPSILON..1.0);
        let u2: f64 = rng.gen();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        out.push((r * theta.sin()) as f32);
    }
    out.truncate(len);
    out
}

fn tokenize(tokenizer: &Tokenizer, text: &str, pad_id: u32, max_len: usize) -> Result<Vec<u32>> {
    let tokens = tokenizer
        .encode(text, true)
        .map_err(|e| anyhow::anyhow!("Failed to tokenize prompt: {}", e))?;
    let mut ids = tokens.get_ids().to_vec();
    ids.truncate(max_len);
    while ids.len() < max_len {
        ids.push(pad_id);
    }
    Ok(ids)
}

/// How the Island advertises this runtime: the Coordinator routes a
/// Stable Diffusion 1.5 Cargo only to Islands that list this exact value.
pub(crate) const ADVERTISED_RUNTIME: &str = "diffusers-sd15";

/// The fastest device this build can use: Metal on Apple GPUs and CUDA on
/// NVIDIA GPUs (when built with those features), in half precision; the CPU
/// in full precision otherwise. `ISLAND_DIFFUSERS_CPU=1` forces the CPU.
pub(crate) fn select_device() -> (Device, DType) {
    if std::env::var("ISLAND_DIFFUSERS_CPU").is_ok_and(|v| v == "1") {
        return (Device::Cpu, DType::F32);
    }
    #[cfg(feature = "metal")]
    match Device::new_metal(0) {
        Ok(device) => {
            info!("Image generation on the Apple GPU (Metal)");
            return (device, DType::F16);
        }
        Err(e) => tracing::warn!("Metal unavailable, using the CPU: {}", e),
    }
    #[cfg(feature = "cuda")]
    match Device::new_cuda(0).and_then(|device| cuda_probe(&device).map(|_| device)) {
        Ok(device) => {
            info!("Image generation on the NVIDIA GPU (CUDA)");
            return (device, DType::F16);
        }
        Err(e) => tracing::warn!("CUDA unavailable, using the CPU: {}", e),
    }
    (Device::Cpu, DType::F32)
}

/// Run one small F16 kernel. The release build's kernels target compute
/// capability 8.0; on older cards loading them fails here, at startup, instead
/// of on every image Job.
#[cfg(feature = "cuda")]
fn cuda_probe(device: &Device) -> candle_core::Result<()> {
    Tensor::ones((2, 2), DType::F16, device)?
        .affine(2.0, 1.0)?
        .to_dtype(DType::F32)?
        .sum_all()?
        .to_scalar::<f32>()
        .map(|_| ())
}

/// Run the text-to-image pipeline and return PNG bytes.
///
/// Blocking and compute-heavy: call from `spawn_blocking`. `on_step` is
/// called after every denoising step with (step, total); `cancelled` is
/// polled before each step.
pub(crate) fn generate_png(
    layout: &ModelLayout,
    files: &ModelFiles,
    params: &GenerationParams,
    mut on_step: impl FnMut(usize, usize),
    cancelled: impl Fn() -> bool,
) -> Result<Vec<u8>> {
    let (device, dtype) = select_device();
    let GenerationParams {
        prompt,
        negative_prompt,
        num_steps,
        guidance_scale,
        width,
        height,
        seed,
    } = params;
    let (num_steps, width, height, guidance_scale) = (*num_steps, *width, *height, *guidance_scale);

    let sd_config = match layout.architecture {
        Architecture::StableDiffusionV1_5 => {
            stable_diffusion::StableDiffusionConfig::v1_5(None, Some(height), Some(width))
        }
    };

    let tokenizer = Tokenizer::from_file(&files.tokenizer)
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;
    let pad_token = sd_config
        .clip
        .pad_with
        .clone()
        .unwrap_or_else(|| "<|endoftext|>".to_string());
    let pad_id = *tokenizer
        .get_vocab(true)
        .get(pad_token.as_str())
        .with_context(|| format!("Tokenizer has no pad token '{}'", pad_token))?;
    let max_len = sd_config.clip.max_position_embeddings;

    let use_guidance = guidance_scale > 1.0;
    let token_ids = tokenize(&tokenizer, prompt, pad_id, max_len)?;
    let token_ids = Tensor::new(token_ids.as_slice(), &device)?.unsqueeze(0)?;

    info!("Loading CLIP text encoder...");
    let text_model = stable_diffusion::build_clip_transformer(
        &sd_config.clip,
        &files.clip_weights,
        &device,
        dtype,
    )?;
    let text_embeddings = text_model.forward(&token_ids)?;
    let text_embeddings = if use_guidance {
        let uncond_ids = tokenize(&tokenizer, negative_prompt, pad_id, max_len)?;
        let uncond_ids = Tensor::new(uncond_ids.as_slice(), &device)?.unsqueeze(0)?;
        let uncond_embeddings = text_model.forward(&uncond_ids)?;
        Tensor::cat(&[uncond_embeddings, text_embeddings], 0)?
    } else {
        text_embeddings
    };
    drop(text_model);

    info!("Loading VAE...");
    let vae = sd_config.build_vae(&files.vae_weights, &device, dtype)?;
    info!("Loading UNet...");
    let unet = sd_config.build_unet(&files.unet_weights, &device, 4, false, dtype)?;

    let mut scheduler = sd_config.build_scheduler(num_steps)?;
    let timesteps = scheduler.timesteps().to_vec();

    let latent_shape = (1, 4, height / 8, width / 8);
    let noise = seeded_normal(*seed, 4 * (height / 8) * (width / 8));
    let mut latents = Tensor::from_vec(noise, latent_shape, &device)?.to_dtype(dtype)?;
    latents = (latents * scheduler.init_noise_sigma())?;

    info!("Starting diffusion ({} steps)...", timesteps.len());
    let total = timesteps.len();
    for (step_idx, &timestep) in timesteps.iter().enumerate() {
        if cancelled() {
            anyhow::bail!("Cancelled");
        }

        let latent_model_input = if use_guidance {
            Tensor::cat(&[&latents, &latents], 0)?
        } else {
            latents.clone()
        };
        let latent_model_input = scheduler.scale_model_input(latent_model_input, timestep)?;
        let noise_pred = unet.forward(&latent_model_input, timestep as f64, &text_embeddings)?;

        let noise_pred = if use_guidance {
            let chunks = noise_pred.chunk(2, 0)?;
            let (uncond, text) = (&chunks[0], &chunks[1]);
            (uncond + ((text - uncond)? * guidance_scale)?)?
        } else {
            noise_pred
        };

        latents = scheduler.step(&noise_pred, timestep, &latents)?;
        on_step(step_idx + 1, total);
    }

    info!("Decoding latents to image...");
    let vae_scale = 0.18215f64;
    let images = vae.decode(&(&latents / vae_scale)?)?.to_dtype(DType::F32)?;
    let images = ((images / 2.)? + 0.5)?;
    let images = (images.clamp(0f32, 1f32)? * 255.)?.to_dtype(DType::U8)?;

    // [batch, channels, height, width] -> HWC RGB bytes
    let image = images.get(0)?;
    let (_, img_h, img_w) = image.dims3()?;
    let rgb_data = image.permute((1, 2, 0))?.flatten_all()?.to_vec1::<u8>()?;

    let mut png_data = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(&mut png_data);
    image::ImageEncoder::write_image(
        encoder,
        &rgb_data,
        img_w as u32,
        img_h as u32,
        image::ExtendedColorType::Rgb8,
    )
    .context("Failed to encode PNG")?;

    Ok(png_data)
}

/// Execute a diffusers workload
pub async fn execute_diffusers_job(
    nats: &NatsAgent,
    _state: &Arc<RwLock<StateManager>>,
    _config: &AgentConfig,
    job: &AssignJob,
    progress: &Arc<JobActivity>,
    cancel_rx: watch::Receiver<bool>,
) -> Result<()> {
    let job_id = &job.job_id;

    let model_uri = job
        .model_url
        .as_ref()
        .context("Diffusers workload missing model_url")?;

    info!("Executing diffusers workload: {}", model_uri);

    let layout = match resolve_layout(model_uri) {
        Ok(layout) => layout,
        Err(e) => {
            nats.publish_status(job_id, "failed", Some(format!("Diffusers error: {}", e)))
                .await?;
            return Ok(());
        }
    };

    let params = GenerationParams::from_input(&job.input)?;
    info!(
        "Diffusion params: arch={:?}, steps={}, guidance={}, {}x{}, seed={}",
        layout.architecture,
        params.num_steps,
        params.guidance_scale,
        params.width,
        params.height,
        params.seed
    );

    if *cancel_rx.borrow() {
        nats.publish_status(job_id, "cancelled", None).await?;
        return Ok(());
    }

    nats.publish_progress(job_id, 0, params.num_steps as u32)
        .await?;

    // Download model files from HuggingFace (blocking)
    progress.advance(Stage::Downloading);
    let layout_clone = layout.clone();
    let model_files =
        match tokio::task::spawn_blocking(move || download_model_files(&layout_clone)).await? {
            Ok(files) => files,
            Err(e) => {
                nats.publish_status(job_id, "failed", Some(format!("Diffusers error: {:#}", e)))
                    .await?;
                return Ok(());
            }
        };

    if *cancel_rx.borrow() {
        nats.publish_status(job_id, "cancelled", None).await?;
        return Ok(());
    }

    // Run inference (blocking — heavy compute)
    let nats_clone = nats.clone();
    let job_id_clone = job_id.clone();
    let cancel = cancel_rx.clone();
    let gen_params = params.clone();
    let job_progress = progress.clone();
    progress.advance(Stage::Loading);

    let result = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
        let rt = tokio::runtime::Handle::current();
        generate_png(
            &layout,
            &model_files,
            &gen_params,
            |step, total| {
                job_progress.advance(Stage::Generating);
                // Fire-and-forget progress from the blocking thread
                let n = nats_clone.clone();
                let jid = job_id_clone.clone();
                rt.spawn(async move {
                    let _ = n.publish_progress(&jid, step as u32, total as u32).await;
                });
            },
            || *cancel.borrow(),
        )
    })
    .await?;
    // Sending the image may take a while when the connection is poor
    progress.clear();

    match result {
        Ok(png_data) => {
            let b64 = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &png_data);

            nats.publish_image(
                job_id,
                &b64,
                "png",
                params.width as u32,
                params.height as u32,
                Some(params.seed),
            )
            .await?;
            nats.publish_status(job_id, "succeeded", None).await?;
            info!(
                "Diffusers job {} completed: {}x{} PNG ({} bytes)",
                job_id,
                params.width,
                params.height,
                png_data.len()
            );
        }
        Err(e) => {
            let msg = format!("{}", e);
            if msg.contains("Cancelled") {
                nats.publish_status(job_id, "cancelled", None).await?;
            } else {
                nats.publish_status(job_id, "failed", Some(format!("Diffusers error: {}", e)))
                    .await?;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_id_parsing() {
        assert_eq!(
            repo_id_from_uri("hf://stable-diffusion-v1-5/stable-diffusion-v1-5").unwrap(),
            "stable-diffusion-v1-5/stable-diffusion-v1-5"
        );
        assert_eq!(
            repo_id_from_uri("hf://owner/repo:main").unwrap(),
            "owner/repo"
        );
        assert_eq!(repo_id_from_uri("owner/repo/").unwrap(), "owner/repo");
        assert!(repo_id_from_uri("hf://just-a-name").is_err());
        assert!(repo_id_from_uri("hf://a/b/c").is_err());
        assert!(repo_id_from_uri("").is_err());
    }

    #[test]
    fn sd15_layout_uses_clip_tokenizer_and_fp16_components() {
        let layout = resolve_layout("hf://stable-diffusion-v1-5/stable-diffusion-v1-5").unwrap();
        assert_eq!(layout.architecture, Architecture::StableDiffusionV1_5);
        assert_eq!(layout.repo, "stable-diffusion-v1-5/stable-diffusion-v1-5");
        assert_eq!(layout.tokenizer_repo, "openai/clip-vit-base-patch32");
        assert_eq!(layout.tokenizer_file, "tokenizer.json");
        assert_eq!(layout.clip_file, "text_encoder/model.fp16.safetensors");
        assert_eq!(
            layout.vae_file,
            "vae/diffusion_pytorch_model.fp16.safetensors"
        );
        assert_eq!(
            layout.unet_file,
            "unet/diffusion_pytorch_model.fp16.safetensors"
        );
    }

    #[test]
    fn removed_runwayml_repo_resolves_to_mirror() {
        let layout = resolve_layout("hf://runwayml/stable-diffusion-v1-5").unwrap();
        assert_eq!(layout.repo, "stable-diffusion-v1-5/stable-diffusion-v1-5");
        assert_eq!(layout.architecture, Architecture::StableDiffusionV1_5);
    }

    #[test]
    fn repo_match_is_case_insensitive() {
        let layout = resolve_layout("hf://Stable-Diffusion-V1-5/stable-diffusion-v1-5").unwrap();
        assert_eq!(layout.architecture, Architecture::StableDiffusionV1_5);
    }

    #[test]
    fn unsupported_families_fail_with_clear_message() {
        for (uri, family) in [
            ("hf://black-forest-labs/FLUX.1-schnell", "FLUX"),
            ("hf://black-forest-labs/FLUX.2-klein-4B", "FLUX"),
            (
                "hf://stabilityai/stable-diffusion-3.5-large",
                "Stable Diffusion 3",
            ),
            (
                "hf://stabilityai/stable-diffusion-xl-base-1.0",
                "Stable Diffusion XL",
            ),
            (
                "hf://stabilityai/stable-diffusion-2-1",
                "Stable Diffusion 2",
            ),
        ] {
            let err = resolve_layout(uri).unwrap_err().to_string();
            assert!(err.contains("Unsupported image model"), "{uri}: {err}");
            assert!(err.contains(family), "{uri}: {err}");
            assert!(!err.contains("download"), "{uri}: {err}");
        }
        let err = resolve_layout("hf://Tongyi-MAI/Z-Image-Turbo")
            .unwrap_err()
            .to_string();
        assert!(err.contains("only runs Stable Diffusion 1.5"), "{err}");
    }

    #[test]
    fn params_defaults_and_clamping() {
        let p = GenerationParams::from_input(&serde_json::json!({"prompt": "a cat"})).unwrap();
        assert_eq!((p.width, p.height, p.num_steps, p.seed), (512, 512, 20, 42));

        let p = GenerationParams::from_input(&serde_json::json!({
            "prompt": "a cat", "width": 515, "height": 4096, "steps": 1000
        }))
        .unwrap();
        assert_eq!((p.width, p.height, p.num_steps), (512, 1024, 100));

        assert!(GenerationParams::from_input(&serde_json::json!({})).is_err());
    }

    #[test]
    fn seeded_noise_is_reproducible_and_roughly_standard_normal() {
        let a = seeded_normal(7, 10_001);
        assert_eq!(a.len(), 10_001);
        assert_eq!(a, seeded_normal(7, 10_001));
        assert_ne!(a, seeded_normal(8, 10_001));
        let mean = a.iter().map(|&x| x as f64).sum::<f64>() / a.len() as f64;
        let var = a.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / a.len() as f64;
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((var - 1.0).abs() < 0.05, "var {var}");
    }

    /// Real end-to-end generation. Downloads ~2.2 GB on first run.
    ///
    /// `DIFFUSERS_E2E_OUT=/tmp/out.png cargo test --release --features diffusers \
    ///   diffusers::tests::sd15_end_to_end -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sd15_end_to_end() {
        let layout = resolve_layout("hf://stable-diffusion-v1-5/stable-diffusion-v1-5").unwrap();
        let files = download_model_files(&layout).unwrap();
        let params = GenerationParams::from_input(&serde_json::json!({
            "prompt": "a lighthouse on a small island at sunset, oil painting",
            "steps": std::env::var("DIFFUSERS_E2E_STEPS").ok().and_then(|s| s.parse::<u64>().ok()).unwrap_or(20),
        }))
        .unwrap();
        let start = std::time::Instant::now();
        let png = generate_png(
            &layout,
            &files,
            &params,
            |s, t| eprintln!("step {s}/{t} at {:?}", start.elapsed()),
            || false,
        )
        .unwrap();
        assert!(png.starts_with(b"\x89PNG"));
        if let Ok(out) = std::env::var("DIFFUSERS_E2E_OUT") {
            std::fs::write(&out, &png).unwrap();
            eprintln!("wrote {} bytes to {out}", png.len());
        }
    }
}
