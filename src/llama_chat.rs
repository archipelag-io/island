//! OpenAI-style chat templates and response parsing on llama.cpp.
//!
//! llama-cpp-2 0.1.150 removed its wrapper around llama.cpp's `common` chat
//! code (`apply_chat_template_oaicompat`, `ChatParseStateOaicompat`). This
//! module and its C++ shim (`llama_chat.cpp`, compiled by build.rs) bring
//! the same operations back:
//!
//! - [`apply_chat_template`] renders `messages` with the model's own template,
//!   including tool definitions, and returns the grammar, grammar triggers and
//!   response parser llama.cpp derived for that template
//! - [`ChatParser`] turns the generated text into OpenAI deltas (`content`,
//!   `reasoning_content`, `tool_calls`) while it streams, and into the final
//!   assistant message at the end

use std::ffi::{c_char, c_int, CStr, CString};
use std::ptr::{self, NonNull};

use anyhow::{anyhow, bail, Context, Result};
use llama_cpp_2::model::{LlamaChatTemplate, LlamaModel};
use llama_cpp_2::token::LlamaToken;
use serde::Deserialize;
use serde_json::Value;

mod ffi {
    use std::ffi::{c_char, c_int};

    #[repr(C)]
    pub struct ChatInputs {
        pub messages_json: *const c_char,
        pub tools_json: *const c_char,
        pub tool_choice: *const c_char,
        pub json_schema: *const c_char,
        pub reasoning_format: *const c_char,
        pub bos_token: *const c_char,
        pub eos_token: *const c_char,
        pub add_bos: bool,
        pub add_eos: bool,
        pub add_generation_prompt: bool,
        pub parallel_tool_calls: bool,
        pub enable_thinking: bool,
    }

    #[repr(C)]
    pub struct ChatParser {
        _private: [u8; 0],
    }

    extern "C" {
        pub fn island_chat_apply(
            chat_template: *const c_char,
            inputs: *const ChatInputs,
            out_json: *mut *mut c_char,
            out_error: *mut *mut c_char,
        ) -> c_int;
        pub fn island_chat_parser_new(
            format: c_int,
            parser: *const c_char,
            generation_prompt: *const c_char,
            parse_tool_calls: bool,
            out_error: *mut *mut c_char,
        ) -> *mut ChatParser;
        pub fn island_chat_parser_update(
            parser: *mut ChatParser,
            text: *const c_char,
            text_len: usize,
            is_partial: bool,
            out_deltas_json: *mut *mut c_char,
            out_error: *mut *mut c_char,
        ) -> c_int;
        pub fn island_chat_parser_message(
            parser: *const ChatParser,
            out_json: *mut *mut c_char,
            out_error: *mut *mut c_char,
        ) -> c_int;
        pub fn island_chat_parser_free(parser: *mut ChatParser);
        pub fn island_chat_string_free(s: *mut c_char);
    }
}

/// What to render: an OpenAI chat request, serialized
#[derive(Debug, Clone, Default)]
pub struct ChatTemplateParams<'a> {
    pub messages_json: &'a str,
    pub tools_json: Option<&'a str>,
    pub tool_choice: Option<&'a str>,
    pub json_schema: Option<&'a str>,
    /// `auto` separates reasoning from the answer where the template has it
    pub reasoning_format: Option<&'a str>,
    pub add_generation_prompt: bool,
    pub parallel_tool_calls: bool,
    pub enable_thinking: bool,
    /// Parse tool calls out of the response
    pub parse_tool_calls: bool,
}

/// How a lazy grammar is switched on (llama.cpp `common_grammar_trigger_type`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarTriggerType {
    Token,
    Word,
    Pattern,
    PatternFull,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GrammarTrigger {
    pub trigger_type: GrammarTriggerType,
    pub value: String,
    pub token: Option<LlamaToken>,
}

/// A rendered chat prompt plus what llama.cpp derived from the template
#[derive(Debug, Clone)]
pub struct ChatTemplateResult {
    pub prompt: String,
    /// GBNF grammar for tool calls or the JSON schema
    pub grammar: Option<String>,
    /// The grammar only applies once a trigger fires (tool calls with `auto`)
    pub grammar_lazy: bool,
    pub grammar_triggers: Vec<GrammarTrigger>,
    /// Special tokens the response parser must see as text
    pub preserved_tokens: Vec<String>,
    pub additional_stops: Vec<String>,
    /// What the template put at the start of the assistant turn (e.g. `<think>`)
    pub generation_prompt: String,
    format: c_int,
    parser: String,
    parse_tool_calls: bool,
}

#[derive(Deserialize)]
struct RawTrigger {
    #[serde(rename = "type")]
    kind: i32,
    value: String,
    token: i32,
}

#[derive(Deserialize)]
struct RawResult {
    prompt: String,
    format: i32,
    grammar: String,
    grammar_lazy: bool,
    grammar_triggers: Vec<RawTrigger>,
    preserved_tokens: Vec<String>,
    additional_stops: Vec<String>,
    generation_prompt: String,
    parser: String,
}

/// Render `params` with `template`, the way llama-server does for
/// `/v1/chat/completions`.
pub fn apply_chat_template(
    model: &LlamaModel,
    template: &LlamaChatTemplate,
    params: &ChatTemplateParams<'_>,
) -> Result<ChatTemplateResult> {
    let vocab = model.vocab();
    let token_text = |token: LlamaToken| {
        if token.0 < 0 {
            String::new()
        } else {
            String::from_utf8_lossy(&vocab.token_to_piece(token, true, None)).into_owned()
        }
    };
    let bos = cstring(&token_text(vocab.bos()))?;
    let eos = cstring(&token_text(vocab.eos()))?;

    let messages = cstring(params.messages_json)?;
    let tools = params.tools_json.map(cstring).transpose()?;
    let tool_choice = params.tool_choice.map(cstring).transpose()?;
    let json_schema = params.json_schema.map(cstring).transpose()?;
    let reasoning_format = params.reasoning_format.map(cstring).transpose()?;

    let inputs = ffi::ChatInputs {
        messages_json: messages.as_ptr(),
        tools_json: opt_ptr(&tools),
        tool_choice: opt_ptr(&tool_choice),
        json_schema: opt_ptr(&json_schema),
        reasoning_format: opt_ptr(&reasoning_format),
        bos_token: bos.as_ptr(),
        eos_token: eos.as_ptr(),
        add_bos: vocab.should_add_bos(),
        add_eos: vocab.should_add_eos(),
        add_generation_prompt: params.add_generation_prompt,
        parallel_tool_calls: params.parallel_tool_calls,
        enable_thinking: params.enable_thinking,
    };

    let mut out = ptr::null_mut();
    let mut err = ptr::null_mut();
    // SAFETY: every pointer in `inputs` borrows a CString that outlives the
    // call; the shim writes only to `out` and `err`.
    let rc = unsafe {
        ffi::island_chat_apply(template.as_c_str().as_ptr(), &inputs, &mut out, &mut err)
    };
    let json = take_result(rc, out, err).context("Failed to apply chat template")?;
    let raw: RawResult =
        serde_json::from_str(&json).context("Chat template shim returned invalid JSON")?;

    let grammar_triggers = raw
        .grammar_triggers
        .into_iter()
        .map(|t| {
            let trigger_type = match t.kind {
                0 => GrammarTriggerType::Token,
                1 => GrammarTriggerType::Word,
                2 => GrammarTriggerType::Pattern,
                3 => GrammarTriggerType::PatternFull,
                other => bail!("Unknown grammar trigger type {other}"),
            };
            Ok(GrammarTrigger {
                trigger_type,
                value: t.value,
                token: (trigger_type == GrammarTriggerType::Token).then_some(LlamaToken(t.token)),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(ChatTemplateResult {
        prompt: raw.prompt,
        grammar: Some(raw.grammar).filter(|g| !g.is_empty()),
        grammar_lazy: raw.grammar_lazy,
        grammar_triggers,
        preserved_tokens: raw.preserved_tokens,
        additional_stops: raw.additional_stops,
        generation_prompt: raw.generation_prompt,
        format: raw.format,
        parser: raw.parser,
        parse_tool_calls: params.parse_tool_calls,
    })
}

impl ChatTemplateResult {
    /// A streaming parser for the model's reply to this prompt
    pub fn parser(&self) -> Result<ChatParser> {
        let parser = cstring(&self.parser)?;
        let generation_prompt = cstring(&self.generation_prompt)?;
        let mut err = ptr::null_mut();
        // SAFETY: both strings outlive the call, which copies them
        let state = unsafe {
            ffi::island_chat_parser_new(
                self.format,
                parser.as_ptr(),
                generation_prompt.as_ptr(),
                self.parse_tool_calls,
                &mut err,
            )
        };
        match NonNull::new(state) {
            Some(state) => Ok(ChatParser { state }),
            None => Err(anyhow!(take_error(err))).context("Failed to init response parser"),
        }
    }
}

/// Incremental parser for one generated reply
pub struct ChatParser {
    state: NonNull<ffi::ChatParser>,
}

impl ChatParser {
    /// Add generated text. Returns the OpenAI deltas for what changed; the
    /// last call (with `is_partial` false) closes any open structure.
    pub fn update(&mut self, text: &str, is_partial: bool) -> Result<Vec<Value>> {
        let mut out = ptr::null_mut();
        let mut err = ptr::null_mut();
        // SAFETY: `state` is live until drop; the shim copies `text`
        let rc = unsafe {
            ffi::island_chat_parser_update(
                self.state.as_ptr(),
                text.as_ptr().cast(),
                text.len(),
                is_partial,
                &mut out,
                &mut err,
            )
        };
        let json = take_result(rc, out, err)?;
        match serde_json::from_str(&json)? {
            Value::Array(deltas) => Ok(deltas),
            _ => bail!("Response parser returned no delta list"),
        }
    }

    /// The assistant message from the latest parse (OpenAI shape)
    pub fn message(&self) -> Result<Value> {
        let mut out = ptr::null_mut();
        let mut err = ptr::null_mut();
        // SAFETY: `state` is live until drop
        let rc =
            unsafe { ffi::island_chat_parser_message(self.state.as_ptr(), &mut out, &mut err) };
        Ok(serde_json::from_str(&take_result(rc, out, err)?)?)
    }
}

impl Drop for ChatParser {
    fn drop(&mut self) {
        // SAFETY: created by island_chat_parser_new, freed once
        unsafe { ffi::island_chat_parser_free(self.state.as_ptr()) };
    }
}

fn cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| anyhow!("text contains a NUL byte"))
}

fn opt_ptr(s: &Option<CString>) -> *const c_char {
    s.as_ref().map_or(ptr::null(), |s| s.as_ptr())
}

/// Take ownership of a shim string
fn take_string(s: *mut c_char) -> Option<String> {
    if s.is_null() {
        return None;
    }
    // SAFETY: the shim returns NUL-terminated malloc'd strings
    let text = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
    unsafe { ffi::island_chat_string_free(s) };
    Some(text)
}

fn take_error(err: *mut c_char) -> String {
    take_string(err).unwrap_or_else(|| "unknown error".to_string())
}

fn take_result(rc: c_int, out: *mut c_char, err: *mut c_char) -> Result<String> {
    let out = take_string(out);
    if rc != 0 {
        bail!(take_error(err));
    }
    take_string(err);
    out.ok_or_else(|| anyhow!("llama.cpp chat shim returned nothing"))
}
