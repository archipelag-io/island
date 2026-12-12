//! What a container Job's output lines mean for the Coordinator.
//!
//! A container Cargo writes one JSON object per stdout line (see
//! [`WorkloadOutput`]). [`ContainerJobOutput`] turns those lines into the
//! messages the Island publishes ([`Publish`]) and remembers what decides
//! the Job's final state: an error the Cargo reported, or a result too large
//! to deliver. It does no I/O, so the whole path from stdout text to
//! published messages can be tested without NATS or Docker.

use crate::messages::{JsonObject, LineBuffer, WorkloadOutput, CARGO_ERROR, MAX_RESULT_BYTES};
use crate::nats::result_too_large;
use tracing::{debug, info, warn};

/// Longest stderr line kept for an error message; longer ones are skipped.
const MAX_STDERR_LINE: usize = 64 * 1024;

/// A message to publish for the Job.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Publish {
    /// The Job is streaming (sent once, on the Cargo's `ready` status)
    Streaming,
    Token {
        seq: u64,
        content: String,
    },
    Progress {
        step: u32,
        total: u32,
    },
    Image {
        data: String,
        format: String,
        width: u32,
        height: u32,
    },
    /// A result object, or an event of a type this Island does not know,
    /// forwarded unchanged
    Result {
        seq: u64,
        object: JsonObject,
    },
}

/// Output state of one container Job.
pub(crate) struct ContainerJobOutput {
    stdout: LineBuffer,
    stderr: LineBuffer,
    seq: u64,
    streaming_started: bool,
    token_count: u32,
    results: usize,
    /// First error the Cargo reported on stdout
    error: Option<String>,
    /// Last error the Cargo reported on stderr (some write errors there
    /// before exiting non-zero)
    stderr_error: Option<String>,
    /// Why the Job fails regardless of how the container ends
    failure: Option<String>,
}

impl Default for ContainerJobOutput {
    fn default() -> Self {
        Self::new()
    }
}

impl ContainerJobOutput {
    pub(crate) fn new() -> Self {
        Self {
            stdout: LineBuffer::new(MAX_RESULT_BYTES),
            stderr: LineBuffer::new(MAX_STDERR_LINE),
            seq: 0,
            streaming_started: false,
            token_count: 0,
            results: 0,
            error: None,
            stderr_error: None,
            failure: None,
        }
    }

    /// Handle a piece of stdout. Once the Job has failed (a line over the
    /// limit), further output is ignored.
    pub(crate) fn stdout(&mut self, chunk: &str) -> Vec<Publish> {
        if self.failure.is_some() {
            return Vec::new();
        }
        match self.stdout.push(chunk) {
            Ok(lines) => lines.iter().filter_map(|l| self.line(l)).collect(),
            Err(len) => {
                warn!("Container output line of {} bytes is over the limit", len);
                self.fail(result_too_large(len));
                Vec::new()
            }
        }
    }

    /// Handle a piece of stderr: only kept for an error the Cargo reports there.
    pub(crate) fn stderr(&mut self, chunk: &str) {
        debug!("Container stderr: {}", chunk);
        // A long stderr line is not an error event; skip it
        let lines = self.stderr.push(chunk).unwrap_or_default();
        for line in lines {
            if let Ok(WorkloadOutput::Error { message }) = WorkloadOutput::parse(&line) {
                self.stderr_error = Some(message);
            }
        }
    }

    /// Handle output that ended without a final newline.
    pub(crate) fn finish(&mut self) -> Vec<Publish> {
        if let Some(line) = self.stderr.finish() {
            self.stderr(&format!("{}\n", line));
        }
        if self.failure.is_some() {
            return Vec::new();
        }
        match self.stdout.finish() {
            Some(line) => self.line(&line).into_iter().collect(),
            None => Vec::new(),
        }
    }

    /// The Job fails with `reason` (the first reason wins).
    pub(crate) fn fail(&mut self, reason: String) {
        self.failure.get_or_insert(reason);
    }

    /// Why the Job failed, if it did, given the container's own failure
    /// (timeout, out of memory, crash) if any. An error the Cargo reported
    /// fails a Job whose container exited normally (as a [`CARGO_ERROR`],
    /// which costs the Island no Karma), and explains a crash.
    pub(crate) fn failure_reason(&self, container_failure: Option<String>) -> Option<String> {
        if let Some(reason) = &self.failure {
            return Some(reason.clone());
        }
        let reported = self.error.as_ref().or(self.stderr_error.as_ref());
        match (container_failure, reported) {
            (Some(failure), Some(message)) if failure.starts_with("Container crash") => {
                Some(format!("{}: {}", failure, message))
            }
            (Some(failure), _) => Some(failure),
            (None, Some(message)) => Some(format!("{}: {}", CARGO_ERROR, message)),
            (None, None) => None,
        }
    }

    /// Sequence number for the final (empty) output chunk.
    pub(crate) fn final_seq(&self) -> u64 {
        self.seq + 1
    }

    pub(crate) fn token_count(&self) -> u32 {
        self.token_count
    }

    pub(crate) fn result_count(&self) -> usize {
        self.results
    }

    fn line(&mut self, line: &str) -> Option<Publish> {
        if line.trim().is_empty() {
            return None;
        }
        let output = match WorkloadOutput::parse(line) {
            Ok(output) => output,
            Err(reason) => {
                // Plain text or a malformed event: logged, not sent
                warn!(
                    "Container output line ignored ({}): {}",
                    reason,
                    preview(line)
                );
                return None;
            }
        };

        match output {
            WorkloadOutput::Status { message } => {
                debug!("Workload status: {}", message);
                if message == "ready" && !self.streaming_started {
                    self.streaming_started = true;
                    return Some(Publish::Streaming);
                }
                None
            }
            WorkloadOutput::Token { content } => {
                self.token_count += 1;
                self.seq += 1;
                Some(Publish::Token {
                    seq: self.seq,
                    content,
                })
            }
            WorkloadOutput::Progress { step, total } => {
                debug!("Workload progress: {}/{}", step, total);
                Some(Publish::Progress { step, total })
            }
            WorkloadOutput::Image {
                data,
                format,
                width,
                height,
            } => {
                info!("Received image: {}x{} {}", width, height, format);
                Some(Publish::Image {
                    data,
                    format,
                    width,
                    height,
                })
            }
            WorkloadOutput::Done { usage, seed } => {
                debug!("Workload done: usage={:?}, seed={:?}", usage, seed);
                None
            }
            WorkloadOutput::Error { message } => {
                warn!("Cargo reported an error: {}", message);
                self.error.get_or_insert(message);
                None
            }
            WorkloadOutput::Result(object) => {
                info!("Received result ({} fields)", object.len());
                Some(self.result(object))
            }
            WorkloadOutput::Other { kind, object } => {
                warn!(
                    "Unknown output type \"{}\": forwarding it to the Coordinator as a result",
                    kind
                );
                Some(self.result(object))
            }
        }
    }

    fn result(&mut self, object: JsonObject) -> Publish {
        self.results += 1;
        self.seq += 1;
        Publish::Result {
            seq: self.seq,
            object,
        }
    }
}

/// The start of a line for the log (results can be MB of base64).
fn preview(line: &str) -> String {
    const MAX: usize = 200;
    if line.len() <= MAX {
        return line.to_string();
    }
    let mut end = MAX;
    while !line.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}... ({} bytes)", &line[..end], line.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(v: serde_json::Value) -> JsonObject {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn result_line_is_forwarded_unchanged() {
        let mut out = ContainerJobOutput::new();
        let line =
            r#"{"type":"result","image":"aGVsbG8=","width":2,"height":1,"nested":{"a":[1,2]}}"#;
        let published = out.stdout(&format!("{}\n{{\"type\":\"done\"}}\n", line));
        assert_eq!(
            published,
            vec![Publish::Result {
                seq: 1,
                object: obj(serde_json::from_str(line).unwrap()),
            }]
        );
        assert_eq!(out.result_count(), 1);
        assert_eq!(out.failure_reason(None), None);
        assert_eq!(out.final_seq(), 2);
    }

    #[test]
    fn result_split_across_chunks_and_utf8() {
        let mut out = ContainerJobOutput::new();
        let line = json!({"type": "result", "text": "Grüße 日本語 ✓"}).to_string();
        let (a, b) = line.split_at(10);
        assert!(out.stdout(a).is_empty());
        let published = out.stdout(&format!("{}\n", b));
        assert_eq!(published.len(), 1);
        let Publish::Result { object, .. } = &published[0] else {
            panic!("expected a result")
        };
        assert_eq!(object["text"], "Grüße 日本語 ✓");
    }

    #[test]
    fn error_line_with_error_field_fails_the_job() {
        let mut out = ContainerJobOutput::new();
        out.stdout("{\"type\":\"error\",\"error\":\"No image provided\"}\n");
        assert_eq!(
            out.failure_reason(None).as_deref(),
            Some("Cargo error: No image provided")
        );
    }

    #[test]
    fn first_stdout_error_wins_and_explains_a_crash() {
        let mut out = ContainerJobOutput::new();
        out.stdout("{\"type\":\"error\",\"message\":\"first\"}\n{\"type\":\"error\",\"message\":\"second\"}\n");
        assert_eq!(
            out.failure_reason(Some("Container crash: General error".into()))
                .as_deref(),
            Some("Container crash: General error: first")
        );
        // A timeout is reported as such
        assert_eq!(
            out.failure_reason(Some("Timeout: job exceeded 300s limit".into()))
                .as_deref(),
            Some("Timeout: job exceeded 300s limit")
        );
    }

    #[test]
    fn stderr_error_explains_a_crash() {
        let mut out = ContainerJobOutput::new();
        out.stderr(
            "Traceback...\n{\"type\": \"error\", \"message\": \"Validation error: bad codec\"}",
        );
        assert!(out.finish().is_empty());
        assert_eq!(
            out.failure_reason(Some("Container crash: General error".into()))
                .as_deref(),
            Some("Container crash: General error: Validation error: bad codec")
        );
    }

    #[test]
    fn unknown_type_is_forwarded_as_a_result() {
        let mut out = ContainerJobOutput::new();
        let published = out.stdout("{\"type\":\"barcode\",\"data\":\"123\"}\n");
        assert_eq!(
            published,
            vec![Publish::Result {
                seq: 1,
                object: obj(json!({"type": "barcode", "data": "123"})),
            }]
        );
    }

    #[test]
    fn tokens_and_results_share_the_sequence() {
        let mut out = ContainerJobOutput::new();
        let published = out.stdout(
            "{\"type\":\"status\",\"message\":\"ready\"}\n{\"type\":\"token\",\"content\":\"a\"}\n{\"type\":\"result\",\"n\":1}\n{\"type\":\"status\",\"message\":\"ready\"}\n",
        );
        assert_eq!(published.len(), 3);
        assert_eq!(published[0], Publish::Streaming);
        assert_eq!(
            published[1],
            Publish::Token {
                seq: 1,
                content: "a".into()
            }
        );
        assert!(matches!(published[2], Publish::Result { seq: 2, .. }));
        assert_eq!(out.token_count(), 1);
        assert_eq!(out.final_seq(), 3);
    }

    #[test]
    fn plain_text_and_malformed_events_are_not_published() {
        let mut out = ContainerJobOutput::new();
        let published = out.stdout("hello\n{\"type\":\"progress\",\"step\":\"x\"}\n[1,2]\n");
        assert!(published.is_empty());
        assert_eq!(out.failure_reason(None), None);
    }

    #[test]
    fn last_line_without_newline_is_handled() {
        let mut out = ContainerJobOutput::new();
        assert!(out.stdout("{\"type\":\"result\",\"ok\":true}").is_empty());
        let published = out.finish();
        assert_eq!(published.len(), 1);
    }

    #[test]
    fn oversized_line_fails_the_job_and_stops_reading() {
        let mut out = ContainerJobOutput::new();
        let big = "x".repeat(MAX_RESULT_BYTES / 4 + 1);
        for _ in 0..4 {
            assert!(out.stdout(&big).is_empty());
        }
        let reason = out.failure_reason(None).unwrap();
        assert!(
            reason.starts_with("Cargo error: Result too large"),
            "{}",
            reason
        );
        assert!(reason.contains("limit 32 MB"), "{}", reason);
        // Later output is ignored, and the size failure outranks a crash
        assert!(out.stdout("{\"type\":\"result\"}\n").is_empty());
        assert!(out.finish().is_empty());
        assert_eq!(
            out.failure_reason(Some("Container crash: x".into())),
            Some(reason)
        );
    }

    #[test]
    fn preview_cuts_long_lines_on_a_char_boundary() {
        let line = "é".repeat(300);
        let p = preview(&line);
        assert!(p.ends_with("(600 bytes)"));
        assert!(p.len() < 230);
    }

    // --- Real stdout of container Cargos (captured with the Island's sandbox
    // flags: read-only root, tmpfs /tmp, no network) ---

    fn run_fixture(text: &str) -> (ContainerJobOutput, Vec<Publish>) {
        let mut out = ContainerJobOutput::new();
        let mut published = out.stdout(text);
        published.extend(out.finish());
        (out, published)
    }

    fn only_result(published: &[Publish]) -> &JsonObject {
        match published {
            [Publish::Result { object, .. }] => object,
            other => panic!("expected one result, got {:?}", other),
        }
    }

    #[test]
    fn fixture_resize_result() {
        let (out, published) = run_fixture(include_str!(
            "../tests/fixtures/container-stdout/resize.jsonl"
        ));
        let result = only_result(&published);
        assert_eq!(result["type"], "result");
        assert_eq!(result["width"], 16);
        assert_eq!(result["height"], 12);
        assert_eq!(result["original_width"], 64);
        assert_eq!(result["format"], "png");
        use base64::Engine;
        let png = base64::engine::general_purpose::STANDARD
            .decode(result["image"].as_str().unwrap())
            .unwrap();
        assert!(png.starts_with(b"\x89PNG"));
        assert_eq!(out.failure_reason(None), None);
    }

    #[test]
    fn fixture_resize_error() {
        let (out, published) = run_fixture(include_str!(
            "../tests/fixtures/container-stdout/resize-error.jsonl"
        ));
        assert!(published.is_empty());
        // The container exits 0 after reporting the error
        assert_eq!(
            out.failure_reason(None).as_deref(),
            Some("Cargo error: No image provided")
        );
    }

    #[test]
    fn fixture_json_to_types_result() {
        let (out, published) = run_fixture(include_str!(
            "../tests/fixtures/container-stdout/json-to-types.jsonl"
        ));
        let result = only_result(&published);
        assert_eq!(result["language"], "typescript");
        assert!(result["definition"]
            .as_str()
            .unwrap()
            .starts_with("interface Person {\n  name: string;"));
        assert_eq!(out.failure_reason(None), None);
    }

    #[test]
    fn fixture_json_to_types_error() {
        let (out, published) = run_fixture(include_str!(
            "../tests/fixtures/container-stdout/json-to-types-error.jsonl"
        ));
        assert!(published.is_empty());
        assert_eq!(
            out.failure_reason(None).as_deref(),
            Some("Cargo error: Unsupported language: cobol. Use 'typescript' or 'python'")
        );
    }

    #[test]
    fn fixture_result_survives_the_nats_messages() {
        let (_, published) = run_fixture(include_str!(
            "../tests/fixtures/container-stdout/resize.jsonl"
        ));
        let result = only_result(&published);
        // Small enough for one message; forced into parts it joins back the same
        for max_payload in [1024 * 1024, 200] {
            let messages = crate::nats::result_messages("job-1", 1, result, max_payload).unwrap();
            assert!(messages.iter().all(|m| m.len() <= max_payload));
            assert_eq!(&crate::nats::join_result_messages(&messages), result);
        }
    }

    // --- End to end: real images through the Island's container runner ---

    /// A 64x48 red PNG.
    const RED_PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAEAAAAAwCAIAAAAuKetIAAAAUklEQVR4nO3PMQ0AIADAMEAI/qUgCxEcDcmqYJtn7/GzpQNeNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oF2vFwFk2XER3gAAAABJRU5ErkJggg==";

    /// Run `image` the way a container Job runs (standard sandbox tier,
    /// read-only root, tmpfs) and feed its output through the Job handler.
    async fn run_cargo(
        docker: &bollard::Docker,
        image: &str,
        input: serde_json::Value,
    ) -> (ContainerJobOutput, Vec<Publish>, Option<String>) {
        let config = cargo_config(image, input, "standard");
        let (out, published, failure) = run_cargo_config(docker, config).await;
        (out, published, failure.expect("container ran"))
    }

    /// A container Job's config for `image` under sandbox `tier`, with the
    /// Island's default resource limits and memory sized for a Cargo that
    /// needs 512 MB, as resize and json-to-types state (as
    /// `execute_container_job` builds it).
    fn cargo_config(
        image: &str,
        input: serde_json::Value,
        tier: &str,
    ) -> crate::docker::ContainerConfig {
        let named = crate::docker::SandboxTier::named(tier);
        let memory_mb = crate::docker::container_memory_mb(Some(512), Some(&named), 8192).unwrap();
        assert_eq!(memory_mb, 768);
        crate::docker::ContainerConfig {
            image: image.to_string(),
            input: input.to_string(),
            memory_bytes: Some(memory_mb as i64 * 1024 * 1024),
            read_only_rootfs: true,
            tmpfs_mounts: crate::executor::build_tmpfs_mounts(true, 256),
            sandbox_tier: Some(tier.to_string()),
            ..Default::default()
        }
    }

    /// Run a container Job and feed its output through the Job handler. The
    /// outer `Err` is the runner's error (the container did not start).
    async fn run_cargo_config(
        docker: &bollard::Docker,
        config: crate::docker::ContainerConfig,
    ) -> (
        ContainerJobOutput,
        Vec<Publish>,
        Result<Option<String>, String>,
    ) {
        use crate::docker::{run_verified_container, ContainerOutput};
        let (tx, mut rx) = tokio::sync::mpsc::channel(256);
        let docker = docker.clone();
        let runner = tokio::spawn(async move { run_verified_container(&docker, config, tx).await });

        let mut out = ContainerJobOutput::new();
        let mut published = Vec::new();
        let mut failure = None;
        while let Some(next) = rx.recv().await {
            match next {
                ContainerOutput::Stdout(chunk) => published.extend(out.stdout(&chunk)),
                ContainerOutput::Stderr(text) => out.stderr(&text),
                ContainerOutput::Exit(_) => break,
                ContainerOutput::Timeout => failure = Some("timeout".to_string()),
                ContainerOutput::OomKilled => failure = Some("oom".to_string()),
                ContainerOutput::Crashed { reason, .. } => {
                    failure = Some(format!("Container crash: {}", reason))
                }
            }
        }
        let ran = runner.await.unwrap().map_err(|e| format!("{:#}", e));
        published.extend(out.finish());
        (out, published, ran.map(|_| failure))
    }

    /// Needs Docker and the Cargo images built from workload-containers:
    ///
    /// ```text
    /// docker build -t cr-test/resize:local containers/resize
    /// docker build -t cr-test/json-to-types:local containers/json-to-types
    /// ISLAND_E2E_RESIZE_IMAGE=cr-test/resize:local \
    /// ISLAND_E2E_JSON_TO_TYPES_IMAGE=cr-test/json-to-types:local \
    ///   cargo test --features gguf container_results_end_to_end -- --ignored
    /// ```
    #[tokio::test]
    #[ignore = "needs Docker and locally built Cargo images"]
    async fn container_results_end_to_end() {
        use base64::Engine;
        let resize = std::env::var("ISLAND_E2E_RESIZE_IMAGE").expect("ISLAND_E2E_RESIZE_IMAGE");
        let json_to_types = std::env::var("ISLAND_E2E_JSON_TO_TYPES_IMAGE")
            .expect("ISLAND_E2E_JSON_TO_TYPES_IMAGE");
        let docker = crate::docker::connect().await.expect("Docker");
        let b64 = base64::engine::general_purpose::STANDARD;

        // A small result: one NATS message
        let (out, published, failure) = run_cargo(
            &docker,
            &resize,
            serde_json::json!({"image": RED_PNG, "width": 16}),
        )
        .await;
        assert_eq!(out.failure_reason(failure), None);
        let result = only_result(&published);
        assert_eq!(
            (result["width"].clone(), result["height"].clone()),
            (16.into(), 12.into())
        );
        let messages = crate::nats::result_messages("job", 1, result, 1024 * 1024).unwrap();
        assert_eq!(messages.len(), 1);

        // A 4 MB result (1000x1000 BMP): split across 1 MB messages, joined unchanged
        let (out, published, failure) = run_cargo(
            &docker,
            &resize,
            serde_json::json!({"image": RED_PNG, "width": 1000, "height": 1000,
                               "mode": "stretch", "format": "bmp"}),
        )
        .await;
        assert_eq!(out.failure_reason(failure), None);
        let result = only_result(&published);
        let bmp = b64.decode(result["image"].as_str().unwrap()).unwrap();
        assert!(bmp.starts_with(b"BM"));
        assert_eq!(bmp.len(), 54 + 1000 * 1000 * 3);
        let messages = crate::nats::result_messages("job", 1, result, 1024 * 1024).unwrap();
        assert!(messages.len() >= 4, "{} parts", messages.len());
        assert!(messages.iter().all(|m| m.len() <= 1024 * 1024));
        assert_eq!(&crate::nats::join_result_messages(&messages), result);

        // An error line fails the Job, though the container exits 0
        let (out, published, failure) =
            run_cargo(&docker, &resize, serde_json::json!({"width": 16})).await;
        assert!(published.is_empty());
        assert_eq!(failure, None);
        assert_eq!(
            out.failure_reason(None).as_deref(),
            Some("Cargo error: No image provided")
        );

        // Text result with escapes
        let (out, published, failure) = run_cargo(
            &docker,
            &json_to_types,
            serde_json::json!({"json": {"name": "Zoë", "tags": ["a"]}, "name": "Person",
                               "language": "python"}),
        )
        .await;
        assert_eq!(out.failure_reason(failure), None);
        let result = only_result(&published);
        assert_eq!(result["language"], "python");
        assert!(result["definition"]
            .as_str()
            .unwrap()
            .contains("class Person"));
    }

    /// Containers named like the Island's Job containers.
    async fn job_containers(docker: &bollard::Docker) -> Vec<String> {
        let mut filters = std::collections::HashMap::new();
        filters.insert("name".to_string(), vec!["archipelag-job-".to_string()]);
        docker
            .list_containers(Some(bollard::container::ListContainersOptions {
                all: true,
                filters,
                ..Default::default()
            }))
            .await
            .expect("list containers")
            .into_iter()
            .flat_map(|c| c.names.unwrap_or_default())
            .collect()
    }

    /// Every sandbox tier starts real Cargo images, which run to completion
    /// and report their result, and no container is left behind, including
    /// one that fails to start. Needs Docker and the images built as for
    /// `container_results_end_to_end`:
    ///
    /// ```text
    /// ISLAND_E2E_RESIZE_IMAGE=cr-test/resize:local \
    /// ISLAND_E2E_JSON_TO_TYPES_IMAGE=cr-test/json-to-types:local \
    ///   cargo test --features gguf container_cargos_run_under_every_sandbox_tier -- --ignored
    /// ```
    #[tokio::test]
    #[ignore = "needs Docker and locally built Cargo images"]
    async fn container_cargos_run_under_every_sandbox_tier() {
        let resize = std::env::var("ISLAND_E2E_RESIZE_IMAGE").expect("ISLAND_E2E_RESIZE_IMAGE");
        let json_to_types = std::env::var("ISLAND_E2E_JSON_TO_TYPES_IMAGE")
            .expect("ISLAND_E2E_JSON_TO_TYPES_IMAGE");
        let docker = crate::docker::connect().await.expect("Docker");
        let before = job_containers(&docker).await;

        for tier in ["restricted", "standard", "elevated"] {
            let config = cargo_config(
                &resize,
                serde_json::json!({"image": RED_PNG, "width": 32}),
                tier,
            );
            let (out, published, ran) = run_cargo_config(&docker, config).await;
            let failure = ran.unwrap_or_else(|e| panic!("resize under {tier}: {e}"));
            assert_eq!(out.failure_reason(failure), None, "resize under {tier}");
            let result = only_result(&published);
            assert_eq!(
                (result["width"].clone(), result["height"].clone()),
                (32.into(), 24.into()),
                "resize under {tier}"
            );

            let config = cargo_config(
                &json_to_types,
                serde_json::json!({"json": {"id": 1, "ok": true}, "name": "Row",
                                   "language": "typescript"}),
                tier,
            );
            let (out, published, ran) = run_cargo_config(&docker, config).await;
            let failure = ran.unwrap_or_else(|e| panic!("json-to-types under {tier}: {e}"));
            assert_eq!(
                out.failure_reason(failure),
                None,
                "json-to-types under {tier}"
            );
            let result = only_result(&published);
            assert!(
                result["definition"]
                    .as_str()
                    .unwrap()
                    .contains("interface Row"),
                "json-to-types under {tier}: {result:?}"
            );
        }

        // A container that is created but cannot start (a GPU device that
        // does not exist) fails the run and is still removed
        let mut config = cargo_config(&resize, serde_json::json!({}), "elevated");
        config.gpu_devices = Some(vec!["99".to_string()]);
        let (_, _, ran) = run_cargo_config(&docker, config).await;
        let err = ran.expect_err("a request for a missing GPU fails to start");
        assert!(err.contains("Failed to start container"), "{err}");

        assert_eq!(
            job_containers(&docker).await,
            before,
            "containers left behind"
        );
    }
}
