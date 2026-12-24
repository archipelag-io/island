<a href="https://archipelag.io/earn/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.png">
    <img src=".github/assets/banner-light.png" alt="Archipelag.io banner: share your computer, run signed Cargos.">
  </picture>
</a>

The Island software runs on contributor machines and executes Cargos dispatched by the coordinator. It runs language models with llama.cpp, WASM modules and Docker containers, and reports hardware capabilities and metrics.

## Install

```bash
curl -fsSL https://archipelag.io/install.sh | sh
```

The [Island setup guide](https://docs.archipelag.io/getting-started/for-hosts/) covers Linux, macOS and Windows, pairing and running as a service. The sections below are for building from source.

## Features

- **Model execution** — GGUF models with llama.cpp in the Island itself, no Docker needed (`gguf` feature; other runtimes in [docs/runtimes.md](docs/runtimes.md))
- **Container execution** — Docker-based Cargos with GPU passthrough (NVIDIA)
- **WASM execution** — Wasmtime runtime with WASI, fuel metering, and timeout enforcement
- **NATS with JetStream** — Durable job subscriptions with ack-on-spawn, core NATS fallback
- **Heartbeat & metrics** — System, GPU, and cache metrics reported every 10 seconds
- **Security** — Cosign signature verification, registry allowlist, sandbox tiers on top of Docker's default seccomp profile with all capabilities dropped
- **Image caching** — LRU eviction, warm workload tracking, pre-pull on startup
- **Self-update** — Polls coordinator for new versions, Ed25519 signature verification
- **Persistent state** — Pairing status and WASM cache in `~/.island/`

## Requirements

| Tool | Version | Purpose |
|------|---------|---------|
| Rust | stable (via mise) | Build from source |
| Docker | 20.10+, optional | Container Cargos |
| NVIDIA drivers + Container Toolkit | Optional | GPU workloads |
| NATS | 2.10+ | Coordinator communication (via `infra/`) |

## Building

```bash
# Debug build
cargo build

# Release build (LTO + stripped)
cargo build --release

# With llama.cpp for GGUF models
cargo build --release --features gguf
# Binary: target/release/island
```

## Configuration

Copy and edit the example config:

```bash
cp config.example.toml config.toml
```

### Configuration Reference

```toml
[host]
name = "my-host"                        # Human-readable name
region = "us-east"                       # Geographic region

[coordinator]
nats_url = "nats://localhost:4222"       # NATS server URL

[docker]
# socket = "unix:///var/run/docker.sock" # Custom Docker socket (optional)

[workload]
llm_chat_image = "archipelag-llm-chat-mock:latest"
gpu_devices = []                         # GPU device IDs: ["0"], ["0","1"]

[workload.resource_limits]
memory_mb = 8192                         # Memory limit (default: 8GB)
read_only_rootfs = true                  # Read-only filesystem
tmpfs_size_mb = 256                      # /tmp writable size
cpu_percent = 200                        # CPU quota (optional)
network_disabled = true                  # No container network (default: true); a sandbox tier cannot override it

[cache]
enable_preload = false                   # Pre-pull images on startup
preload_images = ["llm-chat:latest"]
max_cached_images = 20                   # LRU eviction threshold
warm_ttl_seconds = 3600                  # Warm workload tracking TTL

[signing]
enabled = true                           # Check signed Cargos (cosign format, in-process)
require_signature = false                # Also require signatures on unmarked container Jobs
# keys_url = "http://coordinator:4000/api/v1/signing-keys"  # default: <api_url>/api/v1/signing-keys

[registry]
enabled = true                           # Enable registry allowlist
require_digest = false                   # Require image digest pinning
allowed = [                              # Allowed registries
  "ghcr.io/archipelag-io",
  "docker.io/archipelag"
]
```

## Usage

### Island Mode (production)

Connect to coordinator and accept jobs:

```bash
cargo run --features gguf -- --config config.toml --agent
```

### Test Modes

Run a single job without coordinator:

```bash
# Container test job
cargo run -- --test-job "What is the capital of France?"

# WASM test job
cargo run -- --test-wasm path/to/module.wasm --wasm-input '{"key":"value"}'
```

### Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `RUST_LOG` | `info` | Log level filter (e.g., `debug`, `archipelag_agent=trace`) |
| `ARCHIPELAG_LOG_JSON` | unset | Enable JSON structured logging |
| `RUST_BACKTRACE` | unset | Show panic backtraces (`1` or `full`) |

## Architecture

```
src/
├── main.rs                  # CLI entry point (clap)
├── agent.rs                 # Core orchestrator
│                            #   - Event loop (tokio::select!)
│                            #   - Job spawning & cancellation
│                            #   - Heartbeat, cache cleanup, update checks
├── config.rs                # TOML configuration loading
├── nats.rs                  # NATS/JetStream communication
│                            #   - Registration, heartbeat publishing
│                            #   - JetStream pull consumer (with core fallback)
│                            #   - JobSubscription enum
├── docker.rs                # Container management (Bollard)
│                            #   - Sandbox tiers: dropped capabilities, read-only rootfs, network isolation
│                            #   - GPU passthrough, resource limits
│                            #   - Real-time output streaming
├── executor.rs              # Test job execution helper
├── messages.rs              # Workload I/O protocol (JSON lines)
├── wasm.rs                  # WASM execution (Wasmtime + WASI)
│                            #   - Fuel metering, timeout, hash verification
├── cache.rs                 # Image & WASM module caching
│                            #   - LRU eviction, warm workload tracking
├── state.rs                 # Persistent state (~/.island/)
│                            #   - Pairing status, WASM cache
├── metrics/
│   ├── mod.rs               # Metrics aggregation (system, job)
│   ├── gpu.rs               # nvidia-smi GPU metrics collection
│   └── container.rs         # Docker stats API
├── security/
│   ├── mod.rs
│   ├── signing.rs           # Cosign signature verification (in-process)
│   ├── registry.rs          # Registry allowlist enforcement
│   └── tls.rs               # TLS certificate pinning (stubbed)
└── update/
    ├── mod.rs               # Update checker (30 min poll)
    ├── verify.rs            # Ed25519 binary verification
    ├── download.rs          # Resumable binary download
    └── restart.rs           # Graceful restart
```

The tree shows the main modules. `src/` holds about 30,000 lines of Rust in 52 files; the model runtimes (`gguf.rs`, `onnx.rs`, `diffusers.rs`) are described in [docs/runtimes.md](docs/runtimes.md).

## NATS Communication

### Subjects

| Subject | Direction | Purpose |
|---------|-----------|---------|
| `coordinator.hosts.register` | Island → Coordinator | Registration with capabilities |
| `coordinator.hosts.pairing` | Island → Coordinator | Pairing request (request/reply) |
| `host.{id}.heartbeat` | Island → Coordinator | Metrics snapshot (every 10s) |
| `host.{id}.lease` | Island → Coordinator | Lease renewal |
| `host.{id}.jobs` | Coordinator → Island | Job dispatch (**JetStream**) |
| `host.{id}.status` | Island → Coordinator | Job state updates (**JetStream**) |
| `host.{id}.output` | Island → Coordinator | Output streaming (**JetStream**) |
| `host.{id}.progress` | Island → Coordinator | Progress updates |
| `host.{id}.image` | Island → Coordinator | Generated images |
| `host.{id}.result` | Island → Coordinator | A container Cargo's result object (in parts when over `max_payload`); a request the Coordinator acknowledges when the Job asks for it (`result_ack`) |
| `host.{id}.cancel` | Coordinator → Island | Cancel running job |

### JetStream Subscription

The Island prefers JetStream pull consumers for reliable job delivery:
- Stream: `JOBS`, Consumer: `host-{host_id}`
- Ack policy: explicit (ack-on-spawn)
- Max deliver: 5, Ack wait: 60s
- Falls back to core NATS subscription if JetStream unavailable

## Security

### Sandbox Tiers

| Tier | Memory: default / ceiling | Timeout | CPUs | Processes | Network | GPU |
|------|---------------------------|---------|------|-----------|---------|-----|
| `restricted` | 256 MB / 4 GB | 60s | 1 | 256 | Disabled | No |
| `standard` | 1 GB / 8 GB | 300s | 2 | 512 | Disabled | Yes |
| `elevated` | 8 GB / 16 GB | 600s | 4 | 1024 | Only if `network_disabled = false` | Yes |

Network is off for every tier unless the Island owner sets `resource_limits.network_disabled = false` (the default is `true`). The owner's setting is a ceiling: a tier can take network away, never grant it. With network allowed, an `elevated` container uses Docker's default bridge with no egress filter, so leave it disabled unless you accept that. A Job whose tier asks for network on an Island that disallows it runs without network.

A container's memory is sized for its Cargo: the Cargo's `required_ram_mb` (sent by the Coordinator) plus headroom of a quarter, at least 256 MB (the `/tmp` tmpfs and the page cache count against the limit too), capped at the tier's ceiling and at the Island's own `resource_limits.memory_mb`:

```
memory = min(required_ram_mb + max(256, required_ram_mb / 4), tier ceiling, resource_limits.memory_mb)
```

A Cargo that needs more than the lower of the tier's ceiling and `resource_limits.memory_mb` is refused before its image is pulled ("Not enough memory for this Cargo: ..."), instead of being killed for running out of memory. The Island advertises `container-memory` and reports `resource_limits.memory_mb` as `container_memory_mb` in its heartbeat, so the Coordinator only places Cargos that fit. A Cargo without `required_ram_mb` (or a Job from an older Coordinator) gets the tier's default, as before. An unknown tier gets `restricted`.

A container's input (JSON on stdin; a tool Cargo's files are base64 inside it) is written while the container runs, so inputs of several MB arrive whole. The Island advertises `container-large-input` for this, and the Coordinator sends a container Job with an input over 256 KB only to Islands with the tag.

### Container Isolation

- Read-only root filesystem (tmpfs `/tmp` for writable space)
- Network mode `none` by default
- All Linux capabilities dropped, `no-new-privileges`
- Docker's default seccomp profile in every tier (with no capabilities, its capability-gated syscalls stay blocked too)
- Process, memory (no extra swap) and CPU limits
- Image digest verification
- Registry allowlist enforcement
- Cosign signature verification (optional)

## Development

```bash
mise run dev             # Debug build + run
mise run dev:release     # Release build + run
mise run test            # Run the tests
mise run test:verbose    # Tests with output
mise run fmt             # Format code
mise run fmt:check       # Check formatting
mise run clippy          # Lint (warnings = errors)
mise run ci              # All CI checks (fmt + clippy + test)
mise run bench           # Run Criterion benchmarks
mise run doc             # Generate and open docs
mise run clean           # Clean build artifacts
```

## Testing

About 570 tests in inline `#[cfg(test)]` modules, some behind feature flags. Among them:

| Module | Coverage |
|--------|----------|
| `messages.rs` | Token parsing, serialization, edge cases |
| `state.rs` | Persistence, WASM cache |
| `cache.rs` | LRU eviction, warm tracking |
| `config.rs` | TOML parsing, defaults, validation |
| `security/signing.rs` | Signature verification |
| `security/registry.rs` | Allowlist, digest checking |

## Benchmarks

Criterion 0.5 benchmarks in `benches/`:

| Benchmark | What it measures |
|-----------|-----------------|
| `message_parsing` | WorkloadOutput deserialization (hot path) — token, status, done, image payloads |
| `heartbeat_serialization` | EnhancedHeartbeat serialization — minimal vs full metrics |

Run with `mise run bench` or `cargo bench`.

**Note:** Benchmark types are duplicated from `src/` (binary crate limitation). Keep `messages.rs` and `nats.rs` types in sync with benchmark files.

## Troubleshooting

### Island can't connect to NATS
- Ensure NATS is running: `curl http://localhost:8222/varz`
- Check `nats_url` in `config.toml`
- Verify JetStream is enabled: `curl http://localhost:8222/jsz`

### Docker permission denied
- Add user to docker group: `sudo usermod -aG docker $USER`
- Or configure custom socket in `[docker]` config

### GPU not detected
- Verify NVIDIA drivers: `nvidia-smi`
- Install NVIDIA Container Toolkit
- Set `gpu_devices = ["0"]` in config
- Island gracefully falls back to CPU-only if nvidia-smi unavailable

### Image pull failures
- Check registry allowlist in `[registry]` config
- For local images, use `docker.io/library/` prefix or disable registry check

### High memory usage
- Reduce `max_cached_images` in `[cache]` config
- Lower `memory_mb` in `[workload.resource_limits]`

## Related

| Resource | Path |
|----------|------|
| [Documentation](https://docs.archipelag.io/architecture/node-agent/) | How the Island fits into the network |
| [Architecture](docs/ARCHITECTURE.md) | Internal Island architecture doc |
| [Example Config](config.example.toml) | Full configuration reference |

## License

MIT
