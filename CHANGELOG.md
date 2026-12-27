# Changelog

All notable changes to the Island software will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.16.0] - 2026-12-27

### Added
- A model no longer reads a whole conversation again for each Job. While it reads a prompt, the Island saves the model's state shortly before the answer starts, and the next Job that begins with the same text reads only what is new. This makes the later steps of a tool loop and longer chats start much sooner, most of all on a CPU
- States are shared only between Jobs of the same Consumer, for which the Coordinator sends an anonymous `cache_scope`. Without it nothing is saved. At most 4 states are kept, in at most 2 GB and a quarter of the free memory, and they are dropped after 30 minutes without use
- The result of a chat Job says how much of the prompt was reused (`usage.prompt_tokens_details.cached_tokens`)

## [0.15.3] - 2026-12-23

### Added
- The Island advertises `wasm-result`, so WASM Cargos can be sent only to Islands that return their whole result

### Fixed
- A WASM Cargo that reports an error fails its Job with that error, whatever its exit code. Before, the Job was reported as succeeded, without a result, when the module exited normally
- A WASM Job succeeds only once its results are delivered, like a container Job

## [0.15.2] - 2026-12-23

### Changed
- WASM Cargos run on wasmtime 48, a long-term support release, instead of wasmtime 27

### Fixed
- WASM Cargos can return results up to 32 MB, like container Cargos. Before, everything after the first 4 KB was cut off and the Job failed. A larger result fails with a message saying so
- A WASM Cargo that needs more than 256 MB of memory is stopped, and the Job says why. The limit was in the settings before but never applied
- A WASM Cargo that cannot be loaded, for example because its file does not match its hash, fails the Job with the reason. It was not run before either, but the Job was reported as succeeded, without a result

### Security
- Libraries with published security advisories are updated to patched versions, among them the TLS, QUIC, HTTP/2, archive and OpenSSL libraries

## [0.15.1] - 2026-12-23

### Fixed
- A model larger than `model_cache.max_cache_gb` is refused with a message saying so. Before, making room for it removed every other downloaded model, and it was downloaded anyway. A split model is checked as a whole before its first file

## [0.15.0] - 2026-12-21

### Added
- The Island tells the Coordinator which models it has on disk (`cached_models` in the heartbeat), so a request for any good model can go to one that is ready instead of waiting for a download. Models downloaded by an earlier version are listed from their next use on

### Changed
- A model the Coordinator recommends at once, not only one from the 15-minute list, is downloaded only with `preload.enabled` and only into free cache space. It never pushes out a model you already have

## [0.14.0] - 2026-12-21

### Added
- An answer that was cut off at the length limit can be carried on from its last character (`continue_final_message`, advertised as `llmcpp-continue`). The web chat's "Continue" uses it, so the parts fit together

### Fixed
- An image model whose download stalls no longer keeps the Job, and its place on the Island, for up to an hour. The files now go through the Island's model cache (`~/.island/model-cache`), where a download fails after 60 seconds without receiving anything. Files already in the Hugging Face cache are still used
- An outdated Hugging Face token no longer blocks the download of public models: the Island tries again without it

## [0.13.0] - 2026-12-21

### Added
- The Island tells the Coordinator what a model or image Job is doing (downloading, loading or generating) and how long ago it last got further, with every lease renewal. The Coordinator can then end a Job that hangs before its first output, instead of leaving it on the Island for up to an hour

## [0.12.6] - 2026-12-20

### Fixed
- A download whose connection dies no longer hangs the Job, and every later Job for the same model, for up to an hour. A model, WASM or other file download fails after 60 seconds without receiving anything, and an image pull after 10 minutes without progress; the next Job for the model starts the download again

## [0.12.5] - 2026-12-20

### Changed
- The Island sends the name from its config file (`[host] name`) when it registers, so you can tell your Islands apart in your Islands list. Only you and the Archipelag.io team see it. The installers set it to the computer's name; change it in `~/.island/config.toml` and restart the Island to use another, or remove the line to send none

## [0.12.4] - 2026-12-20

### Fixed
- Model Jobs that take longer than a minute are no longer failed by the Coordinator with "Island stopped responding" while the Island is still working. Only WASM and container Jobs renewed their lease; now every Job does, including while its model downloads
- Model Jobs are many times faster on Islands with fewer than 4 cores, or when several run at once. Each Job always used 4 threads, and more threads than cores slow each other down. Threads are now the cores shared by the running Jobs, at most 4 each. On a 2-core Linux Island, a 49-token answer took 124 s before and a similar one 3.5 s now

## [0.12.3] - 2026-12-19

### Changed
- The starter model on Islands with more than 2 GB of RAM is Qwen3.5-0.8B (530 MB) instead of TinyLlama (670 MB). Only mobile and browser Cargos use TinyLlama, so the downloaded file was never used for a Job. An existing Island with `preload.enabled` downloads the new model at its next start after the update; the old file is removed when the cache needs the space

## [0.12.2] - 2026-12-19

### Fixed
- The regular Linux x86_64 build starts on Ubuntu 22.04 and Debian 12 again. It was built on a newer Ubuntu and needed glibc 2.38; it is now built on 22.04 (glibc 2.35), like the aarch64 build, and the release fails if a Linux binary needs more
- The installer no longer says "Docker: ready" on Linux when Docker is missing, and no longer downloads `crun`, which the Island does not use. Without Docker, container Cargos are skipped, and the installer now says so. When the binary does not start, it prints the reason

## [0.12.1] - 2026-12-15

### Security
- `resource_limits.network_disabled` is now a ceiling that a Job's sandbox tier cannot lift. Before, a Job with the `elevated` tier ran with Docker's default bridge network (no egress filter) even on an Island whose owner had disabled container network, which is the default. Now a container has network only when the Island owner set `network_disabled = false` and the tier allows it; a tier can take network away, never grant it. A Job whose tier asks for network on an Island that disallows it still runs, without network, and the Island logs it. The default is unchanged (`network_disabled = true`, no container network), so Islands on the default config never give a container network. Tool Cargos run on `restricted` (no network) and are unaffected

## [0.12.0] - 2026-12-14

### Added
- With Docker, the Island advertises `container-large-input`: it writes a container's input while the container runs (see Fixed), so the Coordinator sends it container Jobs with inputs over 256 KB (tool Cargos' files, up to 6 MB). Islands without the tag only get smaller inputs

### Fixed
- A container Cargo's input of more than a few hundred KB (a tool Cargo's files, base64 in the input) no longer hangs the Job until it times out. The Island wrote all of the input to the container's stdin before starting the container, but Docker only buffers a few hundred KB for a container that has not started; the input is now written while the container runs

## [0.11.0] - 2026-12-12

### Added
- A container Cargo's memory is sized for the Cargo: the Coordinator sends the Cargo's `required_ram_mb` with the Job, and the container gets that plus a quarter (at least 256 MB) as headroom, capped at the sandbox tier's ceiling and the Island's `resource_limits.memory_mb`. A Cargo that needs more than that is refused before its image is pulled ("Not enough memory for this Cargo: ..."), instead of being killed for running out of memory. Jobs from older Coordinators, and Cargos that state no need, get the tier's previous limit
- With Docker, the Island advertises `container-memory` and reports its container memory limit (`resource_limits.memory_mb`) as `container_memory_mb` in its heartbeat, so the Coordinator only sends it Cargos that fit
- Acknowledged results: when the Coordinator asks for it (`result_ack` in the Job), each result message is a NATS request, and the Island reports "succeeded" only after the Coordinator replied that every result is stored. The status then says how many results were stored (`results`). A message without a reply is sent again (5 attempts of 15 s, with pauses of 1, 2, 4 and 8 s; the Job's lease is renewed meanwhile); if a result's last part does not complete it, the whole result is sent again. A result that is never acknowledged fails the Job ("Result not acknowledged by the Coordinator: ...") instead of letting it succeed without its result; one the Coordinator refuses fails it with the Coordinator's reason. Older Coordinators do not ask, and results are published as before
- Results are delivered in the background, in order, so waiting for acknowledgements never stalls reading the Cargo's output

### Changed
- Sandbox tier memory ceilings rise from 256 MB / 1 GB / 8 GB to 4 GB / 8 GB / 16 GB (restricted / standard / elevated). The ceiling now bounds what a Cargo of that tier may ask for, not what every Cargo gets; the previous limits stay the defaults for Cargos without `required_ram_mb`, and a container still never gets more than the Island's `resource_limits.memory_mb`

## [0.10.0] - 2026-12-11

### Added
- The Island runs models whose weights are split across several files (llama.cpp's `<name>-00001-of-0000N.gguf`). A Cargo names the first shard and pins one SHA-256 per shard; the Island downloads every shard into the model's cache directory, checks each against its hash, and llama.cpp loads them together. It tells the Coordinator so with `-split` runtime tags (`llmcpp-split`, `llmcpp-2604-split`, `llmcpp-2611-split`), so older Islands are never sent a split Cargo
- Signed container Cargos: when the Coordinator marks a Job as signed, the Island checks the image's cosign signature against its trusted keys before pulling, then pulls and runs exactly the signed digest. A Job that fails the check reports "Cargo verification failed". The check runs inside the Island, so the `cosign` program is no longer needed
- The Island fetches the Coordinator's Cargo signing keys in the background at startup and every hour (`/api/v1/signing-keys`, or `keys_url`), without delaying startup. It caches them in `~/.island/signing-keys.json`, and a key the Coordinator revokes is dropped at the next refresh. With Docker and at least one key it advertises `container-signed` (from the next heartbeat on), so signed Cargos only go to Islands that can check them
- `trust_coordinator_keys = false` makes the Island trust only keys bundled with it and `trusted_keys` from its config, so a compromised Coordinator cannot add a key. A key id that is already trusted cannot be replaced
- With Docker, the Island advertises `container-digest`: it pulls a pinned container digest by digest, so the Coordinator may send it one. A digest the Island already holds is reused without asking the registry
- Container Cargos' results reach the Consumer. A Cargo's `{"type":"result", ...}` line is published unchanged on `host.<id>.result`; one larger than the NATS server's `max_payload` goes in parts that the Coordinator joins, and one over 32 MB fails the Job with "Result too large". With Docker the Island advertises `container-result`, so Cargos that report results this way only go to Islands that deliver them
- A line with an output `type` the Island does not know is logged and forwarded like a result instead of being dropped

### Changed
- Container Cargos run with all Linux capabilities dropped and `no-new-privileges` in every sandbox tier, and with a process limit (256 restricted, 512 standard, 1024 elevated, 512 without a tier) and no swap beyond the memory limit. With no capabilities, the syscalls Docker's default seccomp profile only allows to privileged containers (mount, unshare, setns, bpf and the like) stay blocked
- A sandbox tier's memory is now a ceiling: the container gets the lower of the tier's limit and the Island's `resource_limits.memory_mb`, so a tier never gives a container more memory than the Island owner allows. An unknown tier name gets the restricted tier's limits instead of the Island's defaults
- The model cache counts every file of a model against its size limit (after a restart too), and makes room for each file before downloading it rather than only for files already cached
- A model file already on disk that matches its pinned hash is reused instead of downloaded again, so an interrupted split download resumes at the first missing shard
- A model file in a Hugging Face repo subdirectory (`hf://repo:dir/file.gguf`) is saved under its base name; previously its download failed
- A model file name that could reach outside the model cache (empty, a `..` component, a `\` or `:`) is refused before anything is downloaded, and a direct URL's query string is no longer part of the saved file name
- The update notice also counts split-model Cargos (`-split` tags) that the update would let this Island run
- `[signing] enabled` now defaults to true when the section is missing. `require_signature = true` makes every container Job need a valid signature, not only the ones the Coordinator marks; such an Island no longer advertises plain `container`, so it is only sent signed container Cargos
- When the Coordinator pins a container image digest, the Island pulls and runs that digest instead of the tag, so a tag that moved no longer fails the digest check. The pinned digest replaces any tag or digest in the image name, and a registry port (`localhost:5000/...`) is kept

### Fixed
- Container Cargos can start under every sandbox tier. The tiers attached their own seccomp allowlists, which blocked syscalls runc needs to start any container (`fstatfs`, then `capset`; the restricted tier did not even allow `fstat`, `fcntl`, `openat` or `execve`), so no container Cargo could start. Every tier now runs under Docker's default seccomp profile, which is never disabled, and the Island's own allowlists are removed
- Containers that were created but failed to attach or start are now removed; before, each such Job left a container behind
- A container Cargo that reports an error (`{"type":"error", ...}`, with the text in `message` or `error`) fails the Job with that text, prefixed `Cargo error: ` (as is "Result too large"), so the Coordinator does not hold the Cargo's or the Consumer's mistake against the Island. Before, the error was dropped and the Job succeeded with empty output whenever the container exited 0. An error line on stderr now explains a crash
- A container Job whose container could not be created or started fails with the reason; before, it succeeded with empty output
- Container output split by Docker inside a multi-byte UTF-8 character is joined again; before, the whole piece was dropped, which could cut a result line
- Container output lines of several MB are no longer re-scanned for every piece that arrives
- Islands with 24 GB or more of video memory preload Qwen3.8-27B instead of Qwen3.5-27B, which left the catalog in December 2026, so the preloaded file now serves Jobs

## [0.9.2] - 2026-12-10

### Added
- When a newer Island release is available, the update notice is followed by the catalog models the update would let this Island run (those that need a newer llama.cpp and fit its memory), for example "The update also lets this Island run 2 more models: Qwen3.8-27B and Nemotron 3.5 Lightning 30B-A3B." The line is left out when there are none or the Coordinator cannot be reached within 5 seconds

## [0.9.1] - 2026-12-09

### Fixed
- If the response parser fails partway through a reply, the rest of the reply is sent as plain text once; previously text from around the failure could reach the Consumer twice

### Changed
- JSON-schema and required-tool-call requests on models whose tokenizer splits the prompt differently no longer rescan the whole vocabulary on every Job; the result is kept while the model stays loaded

## [0.9.0] - 2026-12-09

### Added
- The Island loads models released up to November 2026 (tested: Qwen3.8, Nemotron 3.5, Mellum 2.1, Nanbeige 4.2): it bundles the November 2026 llama.cpp and tells the Coordinator so (`llmcpp-2611`), next to `llmcpp-2604`. Chat templates, tool calls, reasoning, stop sequences and JSON-schema output work as before
- A JSON-schema or required-tool-call request whose grammar cannot be applied to the model's prompt fails with a clear error instead of returning malformed output

## [0.8.0] - 2026-12-09

### Added
- The Island loads Gemma 4 and other models released up to April 2026: it bundles a newer llama.cpp and tells the Coordinator so (`llmcpp-2604`), which then sends it the Cargos for those models. Islands on older versions are not sent them, so they never fail those Jobs

## [0.7.3] - 2026-12-09

### Fixed
- The quieter NATS log lines from 0.7.2 now take effect: the NATS client library logged every connection event a second time on its own, so "Permissions Violation" and the hourly "User Authentication Expired" still appeared as server errors. Set `RUST_LOG` to see the library's own lines again

## [0.7.2] - 2026-12-08

### Fixed
- An Island waiting for approval no longer fills its log with "Permissions Violation" lines: it explains once that NATS refuses its Job subscriptions until it is approved. The hourly renewal of its login ("User Authentication Expired") is no longer logged as a server error

## [0.7.1] - 2026-12-08

### Fixed
- Model recommendations from the Coordinator were never read ("Failed to parse recommendations" every 15 minutes): the demand score is a decimal, not a whole number
- Preloading recommended models respects `[preload] enabled = false`, downloads one model at a time (most wanted first), and only when it fits in the free model cache space, so it never evicts a model you already have

## [0.7.0] - 2026-12-07

### Added
- Each Island gets its own NATS login. On its first start it asks the Coordinator for a token, keeps it in `~/.island/state.json` (readable by its owner only) and connects with it. The token only grants this Island's own subjects, so no other Island can read its Jobs or speak in its name
- An Island that was already approved or paired shows an 8-character code the first time it gets its own login. Its owner enters it at app.archipelag.io/pair; until then the Island receives no Jobs. Islands that are new to the network need no code
- When an Island is approved, or its code is entered, it reconnects on its own and starts receiving Jobs; no restart needed

### Changed
- Registration and pairing go to the Island's own `host.<id>.register` and `host.<id>.pairing` subjects when it has its own login
- Until the network switches over, an Island falls back to the shared login when the Coordinator does not issue tokens yet or the NATS server refuses its token, and asks for a new token when its stored one was refused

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
