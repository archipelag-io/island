//! Message types for workload I/O
//!
//! These match the JSON format expected by workload containers.

use serde::{Deserialize, Serialize};

/// Input to an LLM chat workload
#[derive(Debug, Serialize)]
pub struct ChatInput {
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
}

/// Input to an image generation workload
#[allow(dead_code)]
#[derive(Debug, Serialize)]
pub struct ImageGenInput {
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

/// Runtime tag an Island advertises when it forwards a container Cargo's
/// result lines (`{"type":"result", ...}`) to the Coordinator. Older Islands
/// drop them and return an empty output, so the Coordinator only sends Cargos
/// that report their result this way to Islands with this tag.
pub const RESULT_CONTAINER_RUNTIME: &str = "container-result";

/// Runtime tag an Island advertises when it sizes a container Cargo's memory
/// from the Cargo's `required_ram_mb` (and reports its own container memory
/// limit as `container_memory_mb`). Older Islands give every Cargo of a
/// sandbox tier the same limit (256 MB for restricted), so the Coordinator
/// sends a Cargo that needs more than that only to Islands with this tag.
pub const MEMORY_CONTAINER_RUNTIME: &str = "container-memory";

/// Runtime tag an Island advertises when it writes a container's input while
/// the container runs. Older Islands write all of it before starting the
/// container, which hangs for an input over a few hundred KB, so the
/// Coordinator sends a container Job with an input over 256 KB only to
/// Islands with this tag.
pub const LARGE_INPUT_CONTAINER_RUNTIME: &str = "container-large-input";

/// Runtime tag an Island advertises when a WASM Cargo's result may be as
/// large as a container Cargo's and its own error fails the Job. Older
/// Islands cut a module's output off at 4 KB. For the Coordinator to require
/// on WASM Cargos.
pub const RESULT_WASM_RUNTIME: &str = "wasm-result";

/// Start of a Job error for a result the Coordinator never acknowledged
/// (see `result_delivery`).
pub const RESULT_NOT_ACKNOWLEDGED: &str = "Result not acknowledged by the Coordinator";

/// Largest result one Job may return, measured as the JSON text of its
/// result object (and the longest stdout line the Island buffers). Base64
/// images, PDFs and audio fit; a larger result fails the Job with a clear
/// error instead of being cut off.
pub const MAX_RESULT_BYTES: usize = 32 * 1024 * 1024;

/// Prefix of a Job error caused by the Cargo's own output: an error it
/// reported (often about the Consumer's input) or a result too large. The
/// Coordinator does not hold such a failure against the Island's Karma.
pub const CARGO_ERROR: &str = "Cargo error";

/// A JSON object as a Cargo wrote it.
pub type JsonObject = serde_json::Map<String, serde_json::Value>;

/// Output event from a workload: one JSON line on its stdout.
#[derive(Debug, Clone)]
pub enum WorkloadOutput {
    /// Status message (loading, ready, etc.)
    Status { message: String },

    /// Token from LLM streaming
    Token { content: String },

    /// Progress update (for image generation)
    Progress { step: u32, total: u32 },

    /// Generated image (base64 encoded)
    Image {
        data: String,
        format: String,
        width: u32,
        height: u32,
    },

    /// Workload complete
    Done {
        usage: Option<Usage>,
        seed: Option<u64>,
    },

    /// Error occurred. Cargos write the text as `message` or as `error`.
    Error { message: String },

    /// The Job's result (`{"type":"result", ...}`): the whole object as the
    /// Cargo wrote it, `type` included. Its fields differ per Cargo.
    Result(JsonObject),

    /// An object whose `type` this Island does not know. It is forwarded to
    /// the Coordinator like a result, never dropped.
    Other { kind: String, object: JsonObject },
}

/// The known event types with fixed fields (everything except `result`,
/// `error` and unknown types, which are read from the object directly).
#[derive(Deserialize)]
#[serde(tag = "type")]
#[serde(rename_all = "lowercase")]
enum FixedOutput {
    Status {
        message: String,
    },
    Token {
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
    Done {
        #[serde(default)]
        usage: Option<Usage>,
        #[serde(default)]
        seed: Option<u64>,
    },
}

impl WorkloadOutput {
    /// Parse one stdout line. `Err` says why the line is not an event: not
    /// a JSON object, no string `type`, or a known type with missing or
    /// mistyped fields.
    pub fn parse(line: &str) -> Result<Self, String> {
        let value: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("not JSON: {}", e))?;
        let serde_json::Value::Object(object) = value else {
            return Err("not a JSON object".to_string());
        };
        let kind = match object.get("type") {
            Some(serde_json::Value::String(kind)) => kind.clone(),
            Some(_) => return Err("\"type\" is not a string".to_string()),
            None => return Err("no \"type\" field".to_string()),
        };

        match kind.as_str() {
            "result" => Ok(Self::Result(object)),
            "error" => Ok(Self::Error {
                message: error_message(&object),
            }),
            "status" | "token" | "progress" | "image" | "done" => {
                let fixed: FixedOutput = serde_json::from_value(serde_json::Value::Object(object))
                    .map_err(|e| format!("malformed \"{}\" event: {}", kind, e))?;
                Ok(match fixed {
                    FixedOutput::Status { message } => Self::Status { message },
                    FixedOutput::Token { content } => Self::Token { content },
                    FixedOutput::Progress { step, total } => Self::Progress { step, total },
                    FixedOutput::Image {
                        data,
                        format,
                        width,
                        height,
                    } => Self::Image {
                        data,
                        format,
                        width,
                        height,
                    },
                    FixedOutput::Done { usage, seed } => Self::Done { usage, seed },
                })
            }
            _ => Ok(Self::Other { kind, object }),
        }
    }
}

/// The text of an error event: `message`, else `error` (Cargos use both).
fn error_message(object: &JsonObject) -> String {
    for key in ["message", "error"] {
        match object.get(key) {
            Some(serde_json::Value::String(s)) if !s.trim().is_empty() => return s.clone(),
            Some(serde_json::Value::Null) | Some(serde_json::Value::String(_)) | None => {}
            Some(other) => return other.to_string(),
        }
    }
    "The Cargo reported an error without a message".to_string()
}

/// Splits a stream of text into lines without scanning the same bytes twice,
/// so a result line of several MB arriving in small pieces stays cheap. A
/// line longer than `max_line` is refused.
pub struct LineBuffer {
    buf: String,
    /// Bytes of `buf` already searched for a newline
    scanned: usize,
    max_line: usize,
}

impl LineBuffer {
    pub fn new(max_line: usize) -> Self {
        Self {
            buf: String::new(),
            scanned: 0,
            max_line,
        }
    }

    /// Append `chunk` and return the lines it completed (without the
    /// newline). `Err(len)` when a line reaches `len` bytes, more than the
    /// limit; the buffer is then empty.
    pub fn push(&mut self, chunk: &str) -> Result<Vec<String>, usize> {
        self.buf.push_str(chunk);
        let mut lines = Vec::new();
        let mut start = 0;
        while let Some(pos) = self.buf[self.scanned..].find('\n') {
            let end = self.scanned + pos;
            if end - start > self.max_line {
                let len = end - start;
                self.clear();
                return Err(len);
            }
            lines.push(self.buf[start..end].trim_end_matches('\r').to_string());
            start = end + 1;
            self.scanned = start;
        }
        self.buf.drain(..start);
        self.scanned = self.buf.len();
        if self.buf.len() > self.max_line {
            let len = self.buf.len();
            self.clear();
            return Err(len);
        }
        Ok(lines)
    }

    /// The unterminated last line, if any (output that ended without a
    /// newline).
    pub fn finish(&mut self) -> Option<String> {
        let rest = std::mem::take(&mut self.buf);
        self.scanned = 0;
        (!rest.trim().is_empty()).then_some(rest)
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.scanned = 0;
    }
}

/// Token usage statistics from LLM workloads
#[derive(Debug, Deserialize, Clone)]
pub struct Usage {
    #[allow(dead_code)]
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chat_input_serialization() {
        let input = ChatInput {
            prompt: "Hello, world!".to_string(),
            max_tokens: Some(100),
            temperature: None,
        };
        let json = serde_json::to_string(&input).unwrap();
        assert!(json.contains("\"prompt\":\"Hello, world!\""));
        assert!(json.contains("\"max_tokens\":100"));
        // temperature should be skipped when None
        assert!(!json.contains("temperature"));
    }

    #[test]
    fn test_chat_input_all_fields() {
        let input = ChatInput {
            prompt: "Test".to_string(),
            max_tokens: Some(50),
            temperature: Some(0.7),
        };
        let json = serde_json::to_string(&input).unwrap();
        assert!(json.contains("\"temperature\":0.7"));
    }

    #[test]
    fn test_image_gen_input_serialization() {
        let input = ImageGenInput {
            prompt: "A cat".to_string(),
            width: Some(512),
            height: Some(512),
            steps: None,
            seed: Some(42),
        };
        let json = serde_json::to_string(&input).unwrap();
        assert!(json.contains("\"prompt\":\"A cat\""));
        assert!(json.contains("\"width\":512"));
        assert!(json.contains("\"seed\":42"));
        assert!(!json.contains("steps"));
    }

    #[test]
    fn test_workload_output_status_deserialization() {
        let json = r#"{"type":"status","message":"Loading model..."}"#;
        let output = WorkloadOutput::parse(json).unwrap();
        match output {
            WorkloadOutput::Status { message } => assert_eq!(message, "Loading model..."),
            _ => panic!("Expected Status variant"),
        }
    }

    #[test]
    fn test_workload_output_token_deserialization() {
        let json = r#"{"type":"token","content":"Hello"}"#;
        let output = WorkloadOutput::parse(json).unwrap();
        match output {
            WorkloadOutput::Token { content } => assert_eq!(content, "Hello"),
            _ => panic!("Expected Token variant"),
        }
    }

    #[test]
    fn test_workload_output_progress_deserialization() {
        let json = r#"{"type":"progress","step":5,"total":20}"#;
        let output = WorkloadOutput::parse(json).unwrap();
        match output {
            WorkloadOutput::Progress { step, total } => {
                assert_eq!(step, 5);
                assert_eq!(total, 20);
            }
            _ => panic!("Expected Progress variant"),
        }
    }

    #[test]
    fn test_workload_output_done_with_usage() {
        let json = r#"{"type":"done","usage":{"prompt_tokens":10,"completion_tokens":25}}"#;
        let output = WorkloadOutput::parse(json).unwrap();
        match output {
            WorkloadOutput::Done { usage, seed } => {
                let u = usage.unwrap();
                assert_eq!(u.prompt_tokens, Some(10));
                assert_eq!(u.completion_tokens, Some(25));
                assert!(seed.is_none());
            }
            _ => panic!("Expected Done variant"),
        }
    }

    #[test]
    fn test_workload_output_done_without_usage() {
        let json = r#"{"type":"done"}"#;
        let output = WorkloadOutput::parse(json).unwrap();
        match output {
            WorkloadOutput::Done { usage, seed } => {
                assert!(usage.is_none());
                assert!(seed.is_none());
            }
            _ => panic!("Expected Done variant"),
        }
    }

    #[test]
    fn test_workload_output_error_deserialization() {
        let json = r#"{"type":"error","message":"OOM killed"}"#;
        let output = WorkloadOutput::parse(json).unwrap();
        match output {
            WorkloadOutput::Error { message } => assert_eq!(message, "OOM killed"),
            _ => panic!("Expected Error variant"),
        }
    }

    #[test]
    fn test_workload_output_image_deserialization() {
        let json =
            r#"{"type":"image","data":"base64data","format":"png","width":512,"height":512}"#;
        let output = WorkloadOutput::parse(json).unwrap();
        match output {
            WorkloadOutput::Image {
                data,
                format,
                width,
                height,
            } => {
                assert_eq!(data, "base64data");
                assert_eq!(format, "png");
                assert_eq!(width, 512);
                assert_eq!(height, 512);
            }
            _ => panic!("Expected Image variant"),
        }
    }

    #[test]
    fn error_text_may_be_in_error() {
        let output =
            WorkloadOutput::parse(r#"{"type":"error","error":"No image provided"}"#).unwrap();
        assert!(
            matches!(output, WorkloadOutput::Error { message } if message == "No image provided")
        );
        // `message` wins when both are present; a non-string is shown as JSON
        let output =
            WorkloadOutput::parse(r#"{"type":"error","message":"m","error":"e"}"#).unwrap();
        assert!(matches!(output, WorkloadOutput::Error { message } if message == "m"));
        let output = WorkloadOutput::parse(r#"{"type":"error","error":{"code":3}}"#).unwrap();
        assert!(matches!(output, WorkloadOutput::Error { message } if message == r#"{"code":3}"#));
        let output = WorkloadOutput::parse(r#"{"type":"error"}"#).unwrap();
        assert!(
            matches!(output, WorkloadOutput::Error { message } if message.contains("without a message"))
        );
    }

    #[test]
    fn result_keeps_the_whole_object() {
        let line = r#"{"type":"result","barcodes":[{"data":"123","type":"EAN13"}],"count":1}"#;
        let WorkloadOutput::Result(object) = WorkloadOutput::parse(line).unwrap() else {
            panic!("expected a result")
        };
        assert_eq!(
            serde_json::Value::Object(object),
            serde_json::from_str::<serde_json::Value>(line).unwrap()
        );
    }

    #[test]
    fn unknown_type_is_kept() {
        let output = WorkloadOutput::parse(r#"{"type":"audio","data":"AAA="}"#).unwrap();
        let WorkloadOutput::Other { kind, object } = output else {
            panic!("expected Other")
        };
        assert_eq!(kind, "audio");
        assert_eq!(object["data"], "AAA=");
    }

    #[test]
    fn known_types_ignore_extra_fields() {
        let output =
            WorkloadOutput::parse(r#"{"type":"progress","step":1,"total":2,"phase":"x"}"#).unwrap();
        assert!(matches!(
            output,
            WorkloadOutput::Progress { step: 1, total: 2 }
        ));
        let output = WorkloadOutput::parse(r#"{"type":"done","duration_ms":5}"#).unwrap();
        assert!(matches!(output, WorkloadOutput::Done { .. }));
    }

    #[test]
    fn lines_that_are_not_events() {
        for line in [
            "plain text",
            "[1,2]",
            r#"{"no_type":1}"#,
            r#"{"type":5}"#,
            r#"{"type":"status"}"#,
            r#"{"type":"progress","step":"one","total":2}"#,
        ] {
            assert!(WorkloadOutput::parse(line).is_err(), "{}", line);
        }
    }

    #[test]
    fn line_buffer_splits_lines_across_chunks() {
        let mut lines = LineBuffer::new(100);
        assert_eq!(lines.push("ab").unwrap(), Vec::<String>::new());
        assert_eq!(lines.push("c\nde\r\nf").unwrap(), vec!["abc", "de"]);
        assert_eq!(lines.push("\n\n").unwrap(), vec!["f", ""]);
        assert_eq!(lines.push("tail").unwrap(), Vec::<String>::new());
        assert_eq!(lines.finish().as_deref(), Some("tail"));
        assert_eq!(lines.finish(), None);
    }

    #[test]
    fn line_buffer_refuses_long_lines() {
        let mut lines = LineBuffer::new(10);
        assert_eq!(lines.push("0123456789").unwrap(), Vec::<String>::new());
        assert_eq!(lines.push("x"), Err(11));
        // Complete line over the limit within one chunk
        let mut lines = LineBuffer::new(10);
        assert_eq!(lines.push("ok\n0123456789AB\n"), Err(12));
        // Exactly at the limit is fine
        let mut lines = LineBuffer::new(10);
        assert_eq!(lines.push("0123456789\n").unwrap(), vec!["0123456789"]);
    }
}
