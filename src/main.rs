//! Archipelag.io Island
//!
//! The Island software runs on contributor machines and executes workloads
//! dispatched by the coordinator. It manages container lifecycle, streams
//! output, and reports health/status.

mod agent;
mod cache;
#[cfg_attr(not(feature = "gguf"), allow(dead_code))]
mod chat;
mod config;
mod container_output;
mod credentials;
#[cfg(feature = "diffusers")]
mod diffusers;

/// Whether this Island offers image generation to the network.
///
/// On when this build can use a GPU for it (Metal on Apple GPUs, CUDA on
/// NVIDIA): Stable Diffusion 1.5 then takes about a minute, against eight on
/// a CPU, which is over an image Job's time limit. `ISLAND_EXPERIMENTAL_DIFFUSERS=1`
/// turns it on regardless, `=0` turns it off.
///
/// The runtime runs only Stable Diffusion 1.5, so the Island advertises the
/// capability as `diffusers-sd15` (see `diffusers::ADVERTISED_RUNTIME`); the
/// Coordinator sends it only Cargos that need exactly that.
#[cfg(feature = "diffusers")]
pub(crate) fn diffusers_advertised() -> bool {
    static ADVERTISED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ADVERTISED.get_or_init(|| {
        match std::env::var("ISLAND_EXPERIMENTAL_DIFFUSERS").as_deref() {
            Ok("1") => return true,
            Ok("0") => return false,
            _ => {}
        }
        !diffusers::select_device().0.is_cpu()
    })
}
mod docker;
mod executor;
#[cfg(feature = "exo")]
mod exo;
#[cfg(feature = "pipeline")]
mod expert;
#[cfg(feature = "pipeline")]
mod gating;
#[cfg(feature = "gguf")]
mod gguf;
#[cfg_attr(not(feature = "pipeline"), allow(dead_code))]
mod gguf_format;
#[cfg(feature = "pipeline")]
#[allow(dead_code)]
mod layer_executor;
#[cfg(feature = "pipeline")]
#[allow(dead_code)]
mod layer_forward;
#[cfg(feature = "gguf")]
mod llama_chat;
#[cfg(feature = "pipeline")]
mod logits;
mod messages;
#[allow(dead_code)]
mod metrics;
mod model_cache;
mod nats;
#[cfg(target_os = "linux")]
mod oci;
#[cfg(feature = "onnx")]
mod onnx;
#[cfg(feature = "pipeline")]
mod pipeline;
mod preload;
#[cfg_attr(not(any(feature = "gguf", feature = "diffusers")), allow(dead_code))]
mod progress;
#[cfg(feature = "gguf")]
mod prompt_cache;
mod result_delivery;
#[allow(dead_code)]
mod security;
#[cfg(feature = "pipeline")]
mod shard_split;
#[cfg(feature = "pipeline")]
mod speculative;
mod state;
#[cfg(feature = "pipeline")]
mod stun;
#[cfg(feature = "pipeline")]
mod tee;
#[cfg(feature = "pipeline")]
mod training;
#[cfg(feature = "pipeline")]
#[allow(dead_code)]
mod transport;
#[allow(dead_code)]
mod update;
mod wasm;

use anyhow::Result;
use clap::Parser;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(name = "island", version)]
#[command(about = "Island software for the Archipelag.io distributed compute network")]
struct Args {
    /// Path to configuration file
    #[arg(short, long, default_value = "config.toml")]
    config: String,

    /// Run a single container job for testing (bypasses NATS)
    #[arg(long)]
    test_job: Option<String>,

    /// Run a WASM module for testing
    #[arg(long)]
    test_wasm: Option<String>,

    /// JSON input for WASM test (default: {})
    #[arg(long, default_value = "{}")]
    wasm_input: String,

    /// Run in Island mode (connect to NATS and wait for jobs)
    #[arg(long)]
    agent: bool,

    /// Split a GGUF model into N shards for pipeline parallelism
    #[cfg(feature = "pipeline")]
    #[arg(long)]
    split_model: Option<String>,

    /// Number of shards to split into (default: 2, used with --split-model)
    #[cfg(feature = "pipeline")]
    #[arg(long, default_value = "2")]
    shards: usize,

    /// Output directory for shards (default: ./shards, used with --split-model)
    #[cfg(feature = "pipeline")]
    #[arg(long, default_value = "shards")]
    output_dir: String,

    /// Use layer-aware GGUF splitting (parses tensor names, produces valid sub-GGUFs)
    #[cfg(feature = "pipeline")]
    #[arg(long)]
    layer_aware: bool,
}

/// async-nats logs every connection event itself at INFO before handing it to
/// the Island's event callback (`nats::log_event`), which picks the level and
/// wording. Keeping the library at WARN leaves the Island's line as the only one.
const DEFAULT_LOG_FILTER: &str = "info,async_nats=warn";

#[tokio::main]
async fn main() -> Result<()> {
    // Install rustls crypto provider for TLS connections (NATS, OCI registry)
    // rustls deprecates ring because it has no post-quantum key exchange
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    provider
        .install_default()
        .expect("Failed to install rustls crypto provider");

    // Initialize logging with RUST_LOG support (default: DEFAULT_LOG_FILTER)
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(DEFAULT_LOG_FILTER));

    if std::env::var("ARCHIPELAG_LOG_JSON").is_ok() {
        // JSON output for production log aggregation
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(true)
            .json()
            .init();
    } else {
        // Human-readable output for development
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(false)
            .init();
    }

    let args = Args::parse();

    info!("Starting island v{}", env!("CARGO_PKG_VERSION"));

    // Load configuration
    let config = config::load(&args.config)?;
    info!("Loaded configuration from {}", args.config);

    // If split-model mode, split a GGUF file into shards and exit
    #[cfg(feature = "pipeline")]
    if let Some(model_path) = args.split_model {
        let input = std::path::Path::new(&model_path);
        let output = std::path::Path::new(&args.output_dir);
        if args.layer_aware {
            info!(
                "Layer-aware split: {} into {} shards",
                model_path, args.shards
            );
            gguf_format::split_by_layers(input, args.shards, output)?;
        } else {
            info!(
                "Byte-range split: {} into {} shards",
                model_path, args.shards
            );
            shard_split::split_model(input, args.shards, output)?;
        }
        return Ok(());
    }

    // If WASM test mode, run a WASM module (no Docker needed)
    if let Some(wasm_path) = args.test_wasm {
        info!("Running WASM module: {}", wasm_path);
        return run_wasm_test(&wasm_path, &args.wasm_input).await;
    }

    // Connect to Docker (optional — only container Cargos need it)
    let docker = match docker::connect().await {
        Ok(d) => {
            info!("Connected to Docker daemon");
            Some(d)
        }
        Err(e) => {
            info!("Docker not available ({}). Cargos that need containers are skipped; models and WASM still run.", e);
            None
        }
    };

    // If container test mode, run a single job and exit
    if let Some(prompt) = args.test_job {
        let docker = docker.ok_or_else(|| {
            anyhow::anyhow!(
                "Docker is required for container test jobs. Install Docker and try again."
            )
        })?;
        info!("Running test job with prompt: {}", prompt);
        return executor::run_test_job(&docker, &config, &prompt).await;
    }

    // If agent mode, run the full Island loop
    if args.agent {
        info!("Starting Island mode");
        let agent = agent::Agent::new(config, docker).await?;
        return agent.run().await;
    }

    // Default: show help
    info!("Island ready. Options:");
    info!("  --test-job <PROMPT>   Run a container job with the given prompt");
    info!("  --test-wasm <PATH>    Run a WASM module");
    info!("  --wasm-input <JSON>   JSON input for WASM module");
    info!("  --agent               Run in Island mode (connect to NATS)");

    Ok(())
}

/// Run a WASM module for testing
async fn run_wasm_test(wasm_path: &str, input: &str) -> Result<()> {
    use tokio::sync::mpsc;
    use wasm::{WasmConfig, WasmExecutor, WasmOutput};

    let executor = WasmExecutor::new()?;

    // Validate the module first
    info!("Validating WASM module...");
    let module_info = executor.validate_module(std::path::Path::new(wasm_path))?;
    info!("  Exports: {:?}", module_info.exports);
    info!("  Has _start: {}", module_info.has_start);

    if !module_info.has_start {
        anyhow::bail!("Module must have a _start export (WASI entry point)");
    }

    // Run the module
    let config = WasmConfig {
        module_path: wasm_path.to_string(),
        input: input.to_string(),
        ..Default::default()
    };

    let (tx, mut rx) = mpsc::channel(32);

    info!("Executing WASM module with input: {}", input);

    let exit_code = executor.run(config, tx).await?;

    // Print output
    while let Some(output) = rx.recv().await {
        match output {
            WasmOutput::Stdout(s) => {
                for line in s.lines() {
                    println!("{}", line);
                }
            }
            WasmOutput::Stderr(s) => {
                for line in s.lines() {
                    eprintln!("stderr: {}", line);
                }
            }
            WasmOutput::Exit(code) => {
                info!("WASM exit code: {}", code);
            }
            WasmOutput::Failed(reason) => {
                error!("WASM execution failed: {}", reason);
            }
            WasmOutput::Timeout => {
                error!("WASM execution timed out");
            }
        }
    }

    info!("WASM execution complete, exit code: {}", exit_code);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_log_filter_parses_and_quiets_async_nats() {
        let filter = EnvFilter::try_new(DEFAULT_LOG_FILTER).expect("valid filter");
        assert!(filter.to_string().contains("async_nats=warn"));
    }
}
