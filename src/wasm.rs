//! WASM workload executor using wasmtime
//!
//! Provides sandboxed execution of WebAssembly modules with WASI support.
//! Workloads receive JSON input via stdin and produce JSON output via stdout.

use crate::messages::{CARGO_ERROR, MAX_RESULT_BYTES};
use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::timeout;
use tracing::{debug, info, warn};
use wasmtime::{Config, Engine, Linker, Module, ResourceLimiter, Store};
use wasmtime_wasi::p1::WasiP1Ctx;
use wasmtime_wasi::p2::pipe::{MemoryInputPipe, MemoryOutputPipe};
use wasmtime_wasi::WasiCtxBuilder;

/// Room on stdout for what a module writes besides its result (status lines).
const OTHER_OUTPUT_BYTES: usize = 1024 * 1024;

/// Stderr is only logged. A module that writes more gets a write error.
const MAX_STDERR_BYTES: usize = 1024 * 1024;

/// Host memory one table element takes (a pointer).
const TABLE_ELEMENT_BYTES: usize = 8;

/// Output from WASM execution
#[derive(Debug)]
pub enum WasmOutput {
    Stdout(String),
    Stderr(String),
    Exit(i32),
    /// The module went over a limit. The text is ready to use as the Job's
    /// error; the module's (incomplete) stdout is not sent.
    Failed(String),
    /// WASM execution timed out or exceeded fuel limit
    Timeout,
}

/// Configuration for WASM execution
#[derive(Debug, Clone)]
pub struct WasmConfig {
    /// Path to the WASM module file
    pub module_path: String,
    /// JSON input to pass via stdin
    pub input: String,
    /// Maximum memory in bytes, for all of the module's memories and tables
    /// together (default: 256MB)
    pub max_memory_bytes: usize,
    /// Maximum size of everything the module writes to stdout
    pub max_output_bytes: usize,
    /// Maximum fuel (instructions) - None for unlimited
    pub max_fuel: Option<u64>,
    /// Timeout in seconds (default: 60 seconds for WASM)
    pub timeout_seconds: u64,
    /// Expected SHA256 hash of the WASM module (hex string)
    /// If provided, the module will be verified before execution
    pub expected_hash: Option<String>,
}

impl Default for WasmConfig {
    fn default() -> Self {
        Self {
            module_path: String::new(),
            input: String::new(),
            max_memory_bytes: 256 * 1024 * 1024, // 256MB
            max_output_bytes: MAX_RESULT_BYTES + OTHER_OUTPUT_BYTES,
            max_fuel: Some(100_000_000_000), // 100 billion instructions
            timeout_seconds: 60,             // 1 minute timeout for WASM
            expected_hash: None,
        }
    }
}

/// Verify that a WASM module's hash matches the expected hash.
///
/// The hash should be in the format "sha256:<hash>" or just "<hash>" (64 hex chars).
/// Returns Ok(()) if verification passes, Err if it fails.
pub fn verify_wasm_hash(module_bytes: &[u8], expected_hash: &str) -> Result<()> {
    // Normalize expected hash (remove sha256: prefix if present)
    let expected = expected_hash
        .strip_prefix("sha256:")
        .unwrap_or(expected_hash);

    // Compute SHA256 hash of the module
    let mut hasher = Sha256::new();
    hasher.update(module_bytes);
    let actual_hash = hex::encode(hasher.finalize());

    if actual_hash == expected.to_lowercase() {
        info!(
            "WASM module hash verified: {}...{}",
            &actual_hash[..8],
            &actual_hash[actual_hash.len() - 8..]
        );
        Ok(())
    } else {
        warn!(
            "WASM hash mismatch! Expected: {}..., Got: {}...",
            &expected[..expected.len().min(16)],
            &actual_hash[..16]
        );
        anyhow::bail!(
            "WASM module hash verification failed: expected {}, got {}",
            expected,
            actual_hash
        )
    }
}

/// WASI context state for wasmtime preview1 modules
struct WasiState {
    wasi: WasiP1Ctx,
    memory: MemoryLimit,
}

/// Keeps a module's memories and tables together under one limit. A module
/// that asks for more is stopped, so that the Job can say why it failed.
struct MemoryLimit {
    max_bytes: usize,
    used_bytes: usize,
    exceeded: bool,
}

impl MemoryLimit {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            exceeded: false,
        }
    }

    fn grow(&mut self, added_bytes: usize) -> wasmtime::Result<bool> {
        let used = self.used_bytes.saturating_add(added_bytes);
        if used > self.max_bytes {
            self.exceeded = true;
            return Err(wasmtime::Error::msg("memory limit exceeded"));
        }
        self.used_bytes = used;
        Ok(true)
    }
}

impl ResourceLimiter for MemoryLimit {
    fn memory_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        // Past the module's own maximum: `memory.grow` returns -1 as usual
        if maximum.is_some_and(|max| desired > max) {
            return Ok(false);
        }
        self.grow(desired.saturating_sub(current))
    }

    fn table_growing(
        &mut self,
        current: usize,
        desired: usize,
        maximum: Option<usize>,
    ) -> wasmtime::Result<bool> {
        if maximum.is_some_and(|max| desired > max) {
            return Ok(false);
        }
        self.grow(
            desired
                .saturating_sub(current)
                .saturating_mul(TABLE_ELEMENT_BYTES),
        )
    }
}

/// WASM executor that runs modules in a sandboxed environment
pub struct WasmExecutor {
    engine: Engine,
}

impl WasmExecutor {
    /// Create a new WASM executor
    pub fn new() -> Result<Self> {
        let mut config = Config::new();

        // Enable fuel consumption for resource limiting
        config.consume_fuel(true);

        // wasmtime turns more WebAssembly proposals on by default with time.
        // Islands accept the same modules as before; allow a new one on purpose.
        config.wasm_memory64(false);
        config.wasm_exceptions(false);
        config.wasm_gc(false);
        config.wasm_function_references(false);

        // Memory limits
        config.max_wasm_stack(512 * 1024); // 512KB stack

        let engine = Engine::new(&config)
            .map_err(anyhow::Error::from)
            .context("Failed to create WASM engine")?;

        info!("WASM executor initialized");

        Ok(Self { engine })
    }

    /// Run a WASM module with the given configuration.
    ///
    /// The execution will be terminated if it exceeds the configured timeout.
    pub async fn run(
        &self,
        config: WasmConfig,
        output_tx: mpsc::Sender<WasmOutput>,
    ) -> Result<i32> {
        let engine = self.engine.clone();
        let timeout_seconds = config.timeout_seconds;
        let timeout_duration = Duration::from_secs(timeout_seconds);

        // Run in blocking task since wasmtime operations are sync, with timeout
        let run_result = timeout(timeout_duration, async {
            tokio::task::spawn_blocking(move || Self::run_sync(&engine, &config))
                .await
                .context("WASM execution task failed")?
        })
        .await;

        match run_result {
            Ok(Ok(result)) => {
                // Normal completion
                if let Some(reason) = result.failure {
                    warn!("WASM module stopped: {}", reason);
                    let _ = output_tx.send(WasmOutput::Failed(reason)).await;
                } else if !result.stdout.is_empty() {
                    let _ = output_tx.send(WasmOutput::Stdout(result.stdout)).await;
                }
                if !result.stderr.is_empty() {
                    let _ = output_tx.send(WasmOutput::Stderr(result.stderr)).await;
                }
                let _ = output_tx.send(WasmOutput::Exit(result.exit_code)).await;
                Ok(result.exit_code)
            }
            Ok(Err(e)) => {
                // Execution error
                Err(e)
            }
            Err(_) => {
                // Timeout
                warn!("WASM execution exceeded timeout ({}s)", timeout_seconds);
                let _ = output_tx.send(WasmOutput::Timeout).await;
                Ok(-1)
            }
        }
    }

    /// Synchronous WASM execution for core modules (not components)
    fn run_sync(engine: &Engine, config: &WasmConfig) -> Result<ExecutionResult> {
        let module_path = &config.module_path;
        debug!("Loading WASM module: {}", module_path);

        // Read module bytes
        let module_bytes = std::fs::read(module_path)
            .with_context(|| format!("Failed to read WASM module: {}", module_path))?;

        // Verify hash if expected
        if let Some(hash) = config.expected_hash.as_deref() {
            verify_wasm_hash(&module_bytes, hash)
                .context("WASM hash verification failed - refusing to execute")?;
        } else {
            debug!("No expected hash provided, skipping verification for WASM module");
        }

        // Load the module from bytes
        let module = Module::new(engine, &module_bytes)
            .map_err(anyhow::Error::from)
            .context("Failed to load WASM module")?;

        // Create pipes for stdin/stdout/stderr
        let stdin = MemoryInputPipe::new(config.input.as_bytes().to_vec());
        let stdout = MemoryOutputPipe::new(config.max_output_bytes);
        let stderr = MemoryOutputPipe::new(MAX_STDERR_BYTES);

        let stdout_clone = stdout.clone();
        let stderr_clone = stderr.clone();

        // Build WASI context
        let wasi_ctx = WasiCtxBuilder::new()
            .stdin(stdin)
            .stdout(stdout)
            .stderr(stderr)
            .build_p1();

        let state = WasiState {
            wasi: wasi_ctx,
            memory: MemoryLimit::new(config.max_memory_bytes),
        };

        // Create store with state
        let mut store = Store::new(engine, state);
        store.limiter(|s| &mut s.memory);

        // Set fuel limit if configured
        if let Some(fuel) = config.max_fuel {
            store
                .set_fuel(fuel)
                .map_err(anyhow::Error::from)
                .context("Failed to set fuel")?;
        }

        // Create a linker and add WASI preview1 functions
        let mut linker = Linker::new(engine);
        wasmtime_wasi::p1::add_to_linker_sync(&mut linker, |s: &mut WasiState| &mut s.wasi)
            .map_err(anyhow::Error::from)
            .context("Failed to add WASI to linker")?;

        let started = Self::start(&linker, &mut store, &module);
        let memory_exceeded = store.data().memory.exceeded;

        // Drop the store to release references to the pipes
        drop(store);

        // Collect output - try_into_inner only succeeds if we have the last reference
        let stdout_bytes = stdout_clone.try_into_inner().unwrap_or_default();
        let stderr_bytes = stderr_clone.try_into_inner().unwrap_or_default();

        // A full pipe means that something was cut off
        let failure = if memory_exceeded {
            Some(format!(
                "{}: Needs more than {} MB of memory",
                CARGO_ERROR,
                config.max_memory_bytes / (1024 * 1024)
            ))
        } else if stdout_bytes.len() >= config.max_output_bytes {
            Some(format!(
                "{}: Result too large (limit {} MB)",
                CARGO_ERROR,
                MAX_RESULT_BYTES / (1024 * 1024)
            ))
        } else {
            None
        };
        let exit_code = match (started, &failure) {
            (Ok(0) | Err(_), Some(_)) => 1,
            (started, _) => started?,
        };

        let stdout_str = String::from_utf8_lossy(&stdout_bytes).to_string();
        let stderr_str = String::from_utf8_lossy(&stderr_bytes).to_string();

        debug!("WASM execution complete, exit code: {}", exit_code);

        Ok(ExecutionResult {
            exit_code,
            stdout: stdout_str,
            stderr: stderr_str,
            failure,
        })
    }

    /// Instantiate the module and run it to its end. Returns the exit code
    /// (1 when the module was stopped by an error of its own).
    fn start(
        linker: &Linker<WasiState>,
        store: &mut Store<WasiState>,
        module: &Module,
    ) -> Result<i32> {
        let instance = linker
            .instantiate(&mut *store, module)
            .map_err(anyhow::Error::from)
            .context("Failed to instantiate WASM module")?;

        // Get the _start function (WASI entry point)
        let start = instance
            .get_typed_func::<(), ()>(&mut *store, "_start")
            .map_err(anyhow::Error::from)
            .context("Module missing _start function")?;

        match start.call(&mut *store, ()) {
            Ok(()) => Ok(0),
            Err(e) => {
                // Check if it's a normal WASI exit
                if let Some(exit) = e.downcast_ref::<wasmtime_wasi::I32Exit>() {
                    Ok(exit.0)
                } else {
                    debug!("WASM execution error: {}", e);
                    Ok(1)
                }
            }
        }
    }

    /// Load and validate a WASM module without executing it
    pub fn validate_module(&self, path: &Path) -> Result<ModuleInfo> {
        let module = Module::from_file(&self.engine, path)
            .map_err(anyhow::Error::from)
            .context("Failed to load WASM module")?;

        let exports: Vec<String> = module.exports().map(|e| e.name().to_string()).collect();

        let imports: Vec<String> = module
            .imports()
            .map(|i| format!("{}::{}", i.module(), i.name()))
            .collect();

        let has_start = exports.iter().any(|e| e == "_start");

        Ok(ModuleInfo {
            exports,
            imports,
            has_start,
        })
    }
}

impl Default for WasmExecutor {
    fn default() -> Self {
        Self::new().expect("Failed to create default WASM executor")
    }
}

/// Result of WASM execution
struct ExecutionResult {
    exit_code: i32,
    stdout: String,
    stderr: String,
    /// Set when the module went over a limit
    failure: Option<String>,
}

/// Information about a WASM module
#[derive(Debug)]
pub struct ModuleInfo {
    pub exports: Vec<String>,
    #[allow(dead_code)]
    pub imports: Vec<String>,
    pub has_start: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[tokio::test]
    async fn test_executor_creation() {
        let executor = WasmExecutor::new();
        assert!(executor.is_ok());
    }

    // --- verify_wasm_hash tests ---

    fn compute_sha256(data: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(data);
        hex::encode(hasher.finalize())
    }

    #[test]
    fn test_verify_wasm_hash_correct_hash() {
        let data = b"hello wasm module";
        let hash = compute_sha256(data);
        assert!(verify_wasm_hash(data, &hash).is_ok());
    }

    #[test]
    fn test_verify_wasm_hash_with_sha256_prefix() {
        let data = b"hello wasm module";
        let hash = compute_sha256(data);
        let prefixed = format!("sha256:{}", hash);
        assert!(verify_wasm_hash(data, &prefixed).is_ok());
    }

    #[test]
    fn test_verify_wasm_hash_mismatch() {
        let data = b"hello wasm module";
        let wrong_hash = "0".repeat(64);
        let result = verify_wasm_hash(data, &wrong_hash);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("hash verification failed"));
    }

    #[test]
    fn test_verify_wasm_hash_case_insensitive() {
        let data = b"test module bytes";
        let hash = compute_sha256(data);
        let upper_hash = hash.to_uppercase();
        // The function lowercases the expected hash before comparing
        assert!(verify_wasm_hash(data, &upper_hash).is_ok());
    }

    #[test]
    fn test_verify_wasm_hash_empty_data() {
        let data = b"";
        let hash = compute_sha256(data);
        assert!(verify_wasm_hash(data, &hash).is_ok());
    }

    // --- WasmConfig::default() tests ---

    #[test]
    fn test_wasm_config_default_values() {
        let config = WasmConfig::default();
        assert_eq!(config.module_path, "");
        assert_eq!(config.input, "");
        assert_eq!(config.max_memory_bytes, 256 * 1024 * 1024);
        assert_eq!(config.max_fuel, Some(100_000_000_000));
        assert_eq!(config.timeout_seconds, 60);
        assert!(config.expected_hash.is_none());
    }

    // --- validate_module tests ---

    #[test]
    fn test_validate_module_invalid_bytes() {
        let executor = WasmExecutor::new().unwrap();
        let tmp = std::env::temp_dir().join("invalid_module.wasm");
        std::fs::write(&tmp, b"this is not valid wasm").unwrap();
        let result = executor.validate_module(&tmp);
        assert!(result.is_err());
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn test_validate_module_nonexistent_file() {
        let executor = WasmExecutor::new().unwrap();
        let result = executor.validate_module(Path::new("/nonexistent/module.wasm"));
        assert!(result.is_err());
    }

    // --- run tests ---

    /// Run a module written in the text format and collect what it sent.
    async fn run_wat(wat: &str, input: &str, max_fuel: u64) -> (i32, String) {
        let config = WasmConfig {
            input: input.to_string(),
            max_fuel: Some(max_fuel),
            ..WasmConfig::default()
        };
        let (code, stdout, failure) = run_wat_with(wat, config).await.unwrap();
        assert_eq!(failure, None);
        (code, stdout)
    }

    /// The same with other limits; also returns the text of a `Failed`.
    async fn run_wat_with(wat: &str, config: WasmConfig) -> Result<(i32, String, Option<String>)> {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), wat).unwrap();
        let config = WasmConfig {
            module_path: file.path().to_string_lossy().into_owned(),
            ..config
        };
        let (tx, mut rx) = mpsc::channel(8);
        let code = WasmExecutor::new().unwrap().run(config, tx).await?;
        let (mut stdout, mut failure) = (String::new(), None);
        while let Some(output) = rx.recv().await {
            match output {
                WasmOutput::Stdout(text) => stdout.push_str(&text),
                WasmOutput::Failed(reason) => failure = Some(reason),
                _ => {}
            }
        }
        Ok((code, stdout, failure))
    }

    /// Writes 100,000 zero bytes and exits normally, ignoring write errors.
    const WRITES_100_KB: &str = r#"(module
        (import "wasi_snapshot_preview1" "fd_write"
            (func $fd_write (param i32 i32 i32 i32) (result i32)))
        (memory (export "memory") 2)
        (global $left (mut i32) (i32.const 100000))
        (func (export "_start")
            (loop $again
                (i32.store (i32.const 0) (i32.const 16))
                (i32.store (i32.const 4) (global.get $left))
                (if (i32.eqz (call $fd_write (i32.const 1) (i32.const 0) (i32.const 1) (i32.const 8)))
                    (then
                        (global.set $left (i32.sub (global.get $left) (i32.load (i32.const 8))))
                        (br_if $again (global.get $left)))))))"#;

    #[tokio::test]
    async fn a_result_over_4_kb_arrives_whole() {
        let (code, stdout) = run_wat(WRITES_100_KB, "", 10_000_000).await;
        assert_eq!(code, 0);
        assert_eq!(stdout.len(), 100_000);
    }

    #[tokio::test]
    async fn output_over_the_limit_fails_the_job_even_if_the_module_exits_normally() {
        let config = WasmConfig {
            max_output_bytes: 50_000,
            ..WasmConfig::default()
        };
        let (code, stdout, failure) = run_wat_with(WRITES_100_KB, config).await.unwrap();
        assert_eq!(code, 1);
        assert_eq!(stdout, "");
        assert_eq!(
            failure.as_deref(),
            Some("Cargo error: Result too large (limit 32 MB)")
        );
    }

    /// 1 MB is 16 pages of 64 KB.
    async fn run_with_1_mb(wat: &str) -> (i32, Option<String>) {
        let config = WasmConfig {
            max_memory_bytes: 1024 * 1024,
            ..WasmConfig::default()
        };
        let (code, _, failure) = run_wat_with(wat, config).await.unwrap();
        (code, failure)
    }

    #[tokio::test]
    async fn a_module_may_use_memory_up_to_the_limit() {
        let grows = r#"(module (memory 1) (func (export "_start")
            (if (i32.ne (memory.grow (i32.const 15)) (i32.const 1)) (then unreachable))))"#;
        assert_eq!(run_with_1_mb(grows).await, (0, None));
    }

    #[tokio::test]
    async fn a_module_over_the_memory_limit_is_stopped() {
        let over = Some("Cargo error: Needs more than 1 MB of memory".to_string());
        for wat in [
            // Grows past it
            r#"(module (memory 1) (func (export "_start") (drop (memory.grow (i32.const 16)))))"#,
            // Asks for more from the start
            r#"(module (memory 17) (func (export "_start")))"#,
            // Two memories together
            r#"(module (memory 9) (memory 9) (func (export "_start")))"#,
            // A table counts too
            r#"(module (table 200000 funcref) (func (export "_start")))"#,
        ] {
            assert_eq!(run_with_1_mb(wat).await, (1, over.clone()), "{wat}");
        }
    }

    #[tokio::test]
    async fn growing_past_the_modules_own_maximum_is_not_an_error() {
        let own_max = r#"(module (memory 1 2) (func (export "_start")
            (if (i32.ne (memory.grow (i32.const 5)) (i32.const -1)) (then unreachable))))"#;
        assert_eq!(run_with_1_mb(own_max).await, (0, None));
    }

    #[tokio::test]
    async fn a_module_with_the_wrong_hash_is_an_error() {
        let config = WasmConfig {
            expected_hash: Some("0".repeat(64)),
            ..WasmConfig::default()
        };
        let result = run_wat_with(r#"(module (func (export "_start")))"#, config).await;
        assert!(format!("{:#}", result.unwrap_err()).contains("hash"));
    }

    #[tokio::test]
    async fn a_module_reads_stdin_writes_stdout_and_sets_the_exit_code() {
        let echo = r#"(module
            (import "wasi_snapshot_preview1" "fd_read"
                (func $fd_read (param i32 i32 i32 i32) (result i32)))
            (import "wasi_snapshot_preview1" "fd_write"
                (func $fd_write (param i32 i32 i32 i32) (result i32)))
            (import "wasi_snapshot_preview1" "proc_exit" (func $proc_exit (param i32)))
            (memory (export "memory") 1)
            (func (export "_start")
                (i32.store (i32.const 0) (i32.const 16))
                (i32.store (i32.const 4) (i32.const 1024))
                (drop (call $fd_read (i32.const 0) (i32.const 0) (i32.const 1) (i32.const 8)))
                (i32.store (i32.const 4) (i32.load (i32.const 8)))
                (drop (call $fd_write (i32.const 1) (i32.const 0) (i32.const 1) (i32.const 8)))
                (call $proc_exit (i32.const 3))))"#;
        let (code, stdout) = run_wat(echo, r#"{"n":1}"#, 1_000_000).await;
        assert_eq!(code, 3);
        assert_eq!(stdout, r#"{"n":1}"#);
    }

    #[tokio::test]
    async fn an_endless_module_stops_when_its_fuel_is_used_up() {
        let endless = r#"(module (func (export "_start") (loop (br 0))))"#;
        let (code, stdout) = run_wat(endless, "", 100_000).await;
        assert_eq!(code, 1);
        assert_eq!(stdout, "");
    }
}
