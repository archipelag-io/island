# Changelog

All notable changes to the Island software will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.4] - 2026-12-07

### Fixed
- Islands without Docker no longer tell the Coordinator they can run container Cargos. Those Jobs could only fail and cost the Island Karma
- The update check works: the Island asks GitHub for the latest release and logs once, with the command to update, when a newer version exists

## [0.6.3] - 2026-12-06

### Added
- Image generation runs Stable Diffusion 1.5 on the GPU: Metal on Apple Silicon (about a minute per image, against eight on the CPU) and CUDA when built with the `cuda` feature
- Islands with a usable GPU offer image generation again, advertised as `diffusers-sd15` so they only receive Stable Diffusion 1.5 Cargos
- A Linux NVIDIA build (`island-<version>-linux-x86_64-cuda`). It needs an RTX 30 series, A100 or newer GPU (compute capability 8.0). The installer picks it when it finds such a GPU and the CUDA 12 libraries (cuBLAS, cuRAND, NVRTC); `ARCHIPELAG_CUDA=0` keeps the regular build

### Fixed
- The macOS installer no longer installs Homebrew packages unasked, and no longer reports Docker as ready when Colima failed to start; Docker is optional and its absence is one plain line

## [0.6.2] - 2026-12-05

### Fixed
- Islands no longer offer image generation: the image runtime could not run the image Cargos in the catalog, so every image Job failed and cost Karma. `ISLAND_EXPERIMENTAL_DIFFUSERS=1` turns it back on for development

### Added
- The Island logs when the team approves it, so operators know Jobs can arrive

## [0.6.1] - 2026-12-05

### Added
- The installer verifies SHA-256 checksums and refuses unverified downloads
- The installer sets the region from the system time zone
- `--version`; MIT license file

### Changed
- Startup waits for a real connection and explains why one fails
- The pairing message says where to pair and that approval follows
- Exo clusters are driven through Exo's current API

### Fixed
- `region = "auto"` is no longer sent as if it were a region
- Consumers' prompts are no longer written to the log
- The config file, which holds a credential, is readable by its owner only

## [0.6.0] - 2026-10-18

### Added
- Chat Jobs use the model's own chat template, with OpenAI-style `tools`,
  `tool_choice` and `response_format`; tool calls are constrained by a lazy
  grammar and returned as `tool_calls` in the final event
- Streamed output carries a `delta` (content, reasoning or tool-call parts)
- Reasoning models: thinking is returned separately as `reasoning_content`
  (`enable_thinking` to turn it off)
- llama.cpp (GGUF) runtime in every native release build, including Linux ARM
- Exo multi-Island cluster runtime
- `[host.capability_overrides]` for lab and staging capability simulation
- Heartbeats advertise `supported_quantization_formats`

### Changed
- Prompts are decoded in batches and the loaded model is cached between Jobs

### Fixed
- Grammar-constrained sampling no longer accepts each token twice (crashed
  with `GGML_ASSERT(!stacks.empty())`)
- Concurrent downloads of the same model no longer corrupt each other
- The model is unloaded on shutdown, avoiding a Metal assert at exit

## [0.5.0] - 2026-03-19

### Added
- Modern GGUF runtime (llama-cpp-2 0.1.139), pipeline execution, market pricing
- PR template with Island-specific checklist items
- Issue templates (bug report, feature request, security vulnerability)

## [0.1.0] - 2026-02-19

Initial stabilization release. Compilation errors fixed, tests added, documentation rewritten.

### Added

#### Testing (Tier 1)
- 73 tests across messages, state, cache, config, security modules
- Inline `#[cfg(test)]` modules in source files
- Criterion benchmarks: message parsing (~85ns) and heartbeat serialization

#### Monitoring & Logging (Tier 2)
- `RUST_LOG` environment filter support
- `ARCHIPELAG_LOG_JSON` for JSON log output
- `#[instrument]` span on `execute_job` with job_id, workload_id, runtime_type

#### Security (Tier 3)
- Seccomp profiles mapped to sandbox tiers (restricted/standard/elevated)
- Registry allowlist enforcement in container execution path
- Container image signature verification (cosign)

#### Data Integrity (Tier 4)
- JetStream job subscription with `JobSubscription` enum (Core/JetStream with fallback)
- Ack-on-spawn for reliable job processing
- State persistence with serde serialization

#### Performance (Tier 6)
- Criterion benchmarks: `WorkloadOutput` deserialization, `EnhancedHeartbeat` serialization
- Message parsing optimized to ~85ns (from_bytes)

#### CI/CD
- GitHub Actions CI pipeline: fmt check, clippy (warnings-as-errors), test with coverage, release build
- `cargo-llvm-cov` for code coverage

### Fixed
- 6 compilation errors (cache type handling, ContainerConfig fields, Instant serialization)
- All clippy warnings resolved (`-D warnings` clean)
- Code formatting (`cargo fmt` clean)
- Dependency vulnerabilities: bytes 1.11.0 → 1.11.1, time 0.3.44 → 0.3.47

### Changed
- Cache module: `Instant` fields use `#[serde(skip)]` for proper serialization
- Enhanced heartbeat: GPU, system, and cache metrics wired into heartbeat payload
- UpdateChecker wired into main loop (30-minute check interval)
