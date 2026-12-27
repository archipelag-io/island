//! Native GGUF runtime for executing llama.cpp workloads
//!
//! Downloads GGUF model files, loads them with llama-cpp-2, and streams
//! token-by-token output back through NATS.
//!
//! Chat inputs (`messages`) are rendered with the model's own chat template,
//! so multi-turn history, tool definitions and tool results reach the model in
//! the format it was trained on. When tools or a JSON schema are present,
//! llama.cpp supplies a grammar that keeps the output well-formed, and its
//! parser turns the raw text into OpenAI-style deltas (content, reasoning,
//! tool calls).

/// llama.cpp generations this Island can load, advertised next to `llmcpp`.
///
/// Models with a newer architecture (Gemma 4 and later) fail to load on an
/// older llama.cpp, and each failure costs the Island Karma. Their Cargos
/// require one of these tags, so the Coordinator sends them only to Islands
/// that can load them. When `llama-cpp-2` is updated, add the new generation
/// (YYMM of the bundled llama.cpp) and keep the older ones: the Coordinator
/// matches tags exactly, and a newer llama.cpp still loads the older models.
pub(crate) const LLAMA_CPP_RUNTIMES: &[&str] = &["llmcpp-2604", "llmcpp-2611"];

/// Suffix of the tags that say this Island loads split GGUFs (a model in
/// several `-0000N-of-0000M.gguf` files). Older Islands download only the
/// first file and fail the Job, so a split Cargo requires `llmcpp-split`, or
/// `llmcpp-YYMM-split` when it also needs a llama.cpp generation; the
/// Coordinator adds the suffix itself when a Cargo's model is split.
pub(crate) const SPLIT_SUFFIX: &str = "-split";

/// Says that this Island carries on an answer from its last character
/// (`continue_final_message`). Older Islands would start a new answer, so the
/// Coordinator asks them for the rest in words instead.
pub(crate) const CONTINUE_TAG: &str = "llmcpp-continue";

/// Every llama.cpp runtime tag this Island advertises: `llmcpp`, its
/// generations, the split-GGUF form of each, and `llmcpp-continue`.
pub(crate) fn llama_cpp_runtime_tags() -> Vec<String> {
    let base = std::iter::once("llmcpp").chain(LLAMA_CPP_RUNTIMES.iter().copied());
    base.clone()
        .map(str::to_string)
        .chain(base.map(|tag| format!("{tag}{SPLIT_SUFFIX}")))
        .chain([CONTINUE_TAG.to_string()])
        .collect()
}

use anyhow::{Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::session::{LlamaStateSeqFlags, SeqState};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;
use tokio::sync::{watch, RwLock};
use tracing::{info, warn};

use crate::chat::{self, ChatRequest, SamplingParams, StopScanner};
use crate::config::AgentConfig;
use crate::llama_chat::{
    self, ChatParser, ChatTemplateParams, ChatTemplateResult, GrammarTriggerType,
};
use crate::nats::{AssignJob, NatsAgent};
use crate::progress::{JobActivity, Stage};
use crate::prompt_cache::{self, ModelKey, Plan, PromptCache};
use crate::state::StateManager;

/// Context size when the Cargo does not set one
const DEFAULT_CONTEXT_SIZE: u32 = 4096;
/// Tokens decoded per batch while reading the prompt
const PROMPT_BATCH: usize = 512;

/// llama.cpp's backend may only be initialized once per process
static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();

/// The most recently used model stays loaded, so back-to-back Jobs on the
/// same Cargo (an agent's tool loop, a chat) skip the load.
static LOADED_MODEL: Mutex<Option<(PathBuf, Arc<LlamaModel>)>> = Mutex::new(None);

/// [`tokens_spelling`] results for the loaded model, by text. Finding them
/// scans the whole vocabulary, and the text (a template's generation
/// prompt) is the same for every Job on a model.
type SpellingCache = (PathBuf, HashMap<String, Option<Vec<LlamaToken>>>);
static SPELLINGS: Mutex<Option<SpellingCache>> = Mutex::new(None);

/// Prompts the loaded model has already read
static PROMPTS: Mutex<PromptCache<SeqState>> = Mutex::new(PromptCache::new());

fn prompts() -> MutexGuard<'static, PromptCache<SeqState>> {
    PROMPTS.lock().unwrap_or_else(|e| e.into_inner())
}

fn backend() -> Result<&'static LlamaBackend> {
    if let Some(backend) = BACKEND.get() {
        return Ok(backend);
    }
    let backend = LlamaBackend::init()
        .map_err(|e| anyhow::anyhow!("Failed to init llama backend: {:?}", e))?;
    Ok(BACKEND.get_or_init(|| backend))
}

fn load_model(path: &Path, progress: &Arc<JobActivity>) -> Result<Arc<LlamaModel>> {
    let mut slot = LOADED_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((loaded_path, model)) = slot.as_ref() {
        if loaded_path == path {
            return Ok(model.clone());
        }
    }
    // Release the previous model before loading the next one
    *slot = None;
    prompts().clear();
    let loading = progress.clone();
    let params = LlamaModelParams::default().with_progress_callback(move |_| {
        loading.advance(Stage::Loading);
        true // go on
    });
    let model = LlamaModel::load_from_file(backend()?, path, &params)
        .map_err(|e| anyhow::anyhow!("Failed to load GGUF model: {:?}", e))?;
    let model = Arc::new(model);
    *slot = Some((path.to_path_buf(), model.clone()));
    Ok(model)
}

/// Drop the cached model. Call before exit: llama.cpp's Metal backend
/// aborts if a model is still alive when the process tears it down.
pub fn unload_model() {
    let mut slot = LOADED_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    *slot = None;
    *SPELLINGS.lock().unwrap_or_else(|e| e.into_inner()) = None;
    prompts().clear();
}

/// What the generation thread sends back to the async side
enum Event {
    /// Visible answer text
    Text(String),
    /// A structured delta (reasoning, tool calls) as OpenAI JSON
    Delta(Value),
}

/// Result of a finished generation
struct Generation {
    prompt_tokens: usize,
    /// Prompt tokens that did not have to be read again
    cached_tokens: usize,
    completion_tokens: u64,
    finish_reason: &'static str,
    /// Parsed final assistant message (chat inputs only)
    message: Option<Value>,
}

/// Final output chunk. A struct rather than `json!` so `"type":"done"`
/// stays first: serde_json sorts map keys, and the web chat finds the
/// marker by its `{"type":"done"` prefix.
#[derive(serde::Serialize)]
struct DoneEvent<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    finish_reason: &'static str,
    usage: Usage,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<&'a Value>,
}

#[derive(serde::Serialize)]
struct Usage {
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
    prompt_tokens_details: PromptTokensDetails,
}

/// As in OpenAI's API
#[derive(serde::Serialize)]
struct PromptTokensDetails {
    cached_tokens: u64,
}

fn done_event(gen: &Generation) -> String {
    let prompt_tokens = gen.prompt_tokens as u64;
    let event = DoneEvent {
        kind: "done",
        finish_reason: gen.finish_reason,
        usage: Usage {
            prompt_tokens,
            completion_tokens: gen.completion_tokens,
            total_tokens: prompt_tokens + gen.completion_tokens,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: gen.cached_tokens as u64,
            },
        },
        message: gen.message.as_ref(),
    };
    serde_json::to_string(&event).unwrap_or_else(|_| r#"{"type":"done"}"#.to_string())
}

/// Execute a GGUF/llmcpp workload
pub async fn execute_gguf_job(
    nats: &NatsAgent,
    state: &Arc<RwLock<StateManager>>,
    _config: &AgentConfig,
    job: &AssignJob,
    progress: &Arc<JobActivity>,
    cancel_rx: watch::Receiver<bool>,
) -> Result<()> {
    let job_id = &job.job_id;

    let model_url = job
        .model_url
        .as_ref()
        .context("GGUF workload missing model_url")?;

    let context_size = job.model_context_size.unwrap_or(DEFAULT_CONTEXT_SIZE);
    let sampling = chat::sampling_params(&job.input, job.model_temperature);
    let chat_request = chat::chat_request(&job.input);

    info!(
        "Executing GGUF workload: {} (ctx={}, temp={}, max_tokens={}, chat={}, tools={})",
        model_url,
        context_size,
        sampling.temperature,
        sampling.max_tokens,
        chat_request.is_some(),
        chat_request.as_ref().is_some_and(ChatRequest::has_tools)
    );

    // Download model via cache
    let model_cache = {
        let st = state.read().await;
        st.model_cache()
            .context("Model cache not initialized")?
            .clone()
    };

    progress.advance(Stage::Downloading);
    let model_path = model_cache
        .download_model(model_url, job.model_hash.as_deref())
        .await
        .with_context(|| format!("Failed to download GGUF model: {}", model_url))?;
    progress.advance(Stage::Loading);

    // Check cancellation
    if *cancel_rx.borrow() {
        nats.publish_status(job_id, "cancelled", None).await?;
        return Ok(());
    }

    let prompt = match chat_request {
        Some(_) => None,
        None => Some(extract_prompt(&job.input)?),
    };

    let (tx, mut rx) = tokio::sync::mpsc::channel::<Event>(256);
    let cancel = cancel_rx.clone();
    let job_progress = progress.clone();
    // A confidential prompt leaves nothing behind
    let cache_scope = job.cache_scope.clone().filter(|_| !job.confidential);
    let remembers = cache_scope.is_some();
    let generate_handle = tokio::task::spawn_blocking(move || {
        generate(
            &model_path,
            context_size,
            chat_request,
            prompt,
            sampling,
            cache_scope.as_deref(),
            &tx,
            &cancel,
            &job_progress,
        )
    });

    // Stream output as it arrives. Text goes in `chunk` as before; structured
    // deltas ride alongside with an empty chunk.
    let mut seq: u64 = 0;
    while let Some(event) = rx.recv().await {
        match event {
            Event::Text(text) => nats.publish_output(job_id, seq, &text, false).await?,
            Event::Delta(delta) => nats.publish_output_delta(job_id, seq, delta, false).await?,
        }
        seq += 1;
    }

    let generated = generate_handle.await?;
    progress.clear();
    if remembers {
        // Drop the prompt even if no other Job comes
        tokio::spawn(async {
            tokio::time::sleep(prompt_cache::MAX_IDLE).await;
            prompts().drop_idle(Instant::now());
        });
    }
    match generated {
        Ok(gen) => {
            nats.publish_output(job_id, seq, &done_event(&gen), true)
                .await?;
            if *cancel_rx.borrow() {
                nats.publish_status(job_id, "cancelled", None).await?;
            } else {
                nats.publish_status(job_id, "succeeded", None).await?;
            }
            info!(
                "GGUF job {} completed: {} tokens ({}), {} of {} prompt tokens reused",
                job_id,
                gen.completion_tokens,
                gen.finish_reason,
                gen.cached_tokens,
                gen.prompt_tokens
            );
        }
        Err(e) => {
            nats.publish_status(job_id, "failed", Some(format!("GGUF error: {}", e)))
                .await?;
        }
    }

    Ok(())
}

/// Render the chat template; `None` when the model ships without one
fn render_chat(model: &LlamaModel, request: &ChatRequest) -> Result<Option<ChatTemplateResult>> {
    let template = match model.chat_template(None) {
        Ok(t) => t,
        Err(_) => return Ok(None),
    };
    let params = ChatTemplateParams {
        messages_json: &request.messages_json,
        tools_json: if request.has_tools() {
            request.tools_json.as_deref()
        } else {
            None
        },
        tool_choice: request.tool_choice.as_deref(),
        json_schema: request.json_schema.as_deref(),
        reasoning_format: Some("auto"),
        add_generation_prompt: true,
        parallel_tool_calls: request.parallel_tool_calls,
        enable_thinking: request.enable_thinking,
        parse_tool_calls: request.has_tools(),
    };
    llama_chat::apply_chat_template(model, &template, &params).map(Some)
}

/// The prompt for carrying on `answer_start`, and the stop texts of the
/// model's template; `None` when the model ships without a template.
///
/// The reply is not parsed: the template's own opening (which may start with
/// thinking) is behind it, and what follows is plain text.
fn render_continuation(
    model: &LlamaModel,
    request: &ChatRequest,
    answer_start: &str,
) -> Result<Option<(String, Vec<String>)>> {
    let Ok(template) = model.chat_template(None) else {
        return Ok(None);
    };
    let messages = chat::messages_with_marker(&request.messages_json)?;
    let params = ChatTemplateParams {
        messages_json: &messages,
        reasoning_format: Some("auto"),
        ..Default::default()
    };
    let rendered = llama_chat::apply_chat_template(model, &template, &params)?;
    let prompt = chat::prompt_ending_with(&rendered.prompt, answer_start)
        .context("This model's chat template leaves out the answer to continue")?;
    Ok(Some((prompt, rendered.additional_stops)))
}

/// Grammar sampler for tool calls / JSON output, mirroring llama-server:
/// lazy grammars only engage once the model starts a tool call.
fn grammar_sampler(
    model_path: &Path,
    model: &LlamaModel,
    rendered: &ChatTemplateResult,
) -> Result<Option<LlamaSampler>> {
    let Some(grammar) = rendered.grammar.as_deref() else {
        return Ok(None);
    };
    if !rendered.grammar_lazy {
        let new_grammar = || {
            LlamaSampler::grammar(model, grammar, "root")
                .map_err(|e| anyhow::anyhow!("Invalid grammar: {:?}", e))
        };
        // The grammar starts at the assistant turn, but the template already
        // wrote its opening (e.g. an empty think block) into the prompt.
        // Advance the grammar past it, as llama.cpp's common sampler does.
        let prompt = &rendered.generation_prompt;
        let mut sampler = new_grammar()?;
        if accept_all(&mut sampler, &prefill_tokens(model, prompt)) {
            return Ok(Some(sampler));
        }
        // Some tokenizers put a space before text that follows a special
        // token ("<|im_start|>", " assistant"), which the grammar's literal
        // does not have. Feed it tokens that spell the text exactly.
        sampler = new_grammar()?;
        if let Some(tokens) = cached_tokens_spelling(model_path, model, prompt) {
            if accept_all(&mut sampler, &tokens) {
                return Ok(Some(sampler));
            }
        }
        // Without the prefill the grammar would make the model write the
        // template's opening again, and the reply would be parsed as garbage
        // yet end with "stop". Fail the Job instead, as llama.cpp's sampler does.
        anyhow::bail!(
            "The structured-output grammar rejects this model's generation prompt ({} bytes); \
             cannot constrain the reply",
            prompt.len()
        );
    }

    // Same trigger handling as llama.cpp's common/sampling.cpp
    let mut patterns = Vec::new();
    let mut trigger_tokens = Vec::new();
    for trigger in &rendered.grammar_triggers {
        match trigger.trigger_type {
            GrammarTriggerType::Token => trigger_tokens.extend(trigger.token),
            GrammarTriggerType::Word => patterns.push(regex_escape(&trigger.value)),
            GrammarTriggerType::Pattern => patterns.push(trigger.value.clone()),
            GrammarTriggerType::PatternFull => patterns.push(anchor_pattern(&trigger.value)),
        }
    }
    let sampler =
        LlamaSampler::grammar_lazy_patterns(model, grammar, "root", &patterns, &trigger_tokens)
            .map_err(|e| anyhow::anyhow!("Invalid lazy grammar: {:?}", e))?;
    Ok(Some(sampler))
}

/// Anchor a full-match trigger pattern at both ends
fn anchor_pattern(pattern: &str) -> String {
    if pattern.is_empty() {
        return "^$".to_string();
    }
    let start = if pattern.starts_with('^') { "" } else { "^" };
    let end = if pattern.ends_with('$') { "" } else { "$" };
    format!("{start}{pattern}{end}")
}

fn regex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if "\\^$.|?*+()[]{}".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Tokens of the template's generation prompt, skipping a leading space some
/// tokenizers add before the first special token (as common/sampling.cpp)
fn prefill_tokens(model: &LlamaModel, generation_prompt: &str) -> Vec<LlamaToken> {
    if generation_prompt.is_empty() {
        return Vec::new();
    }
    let vocab = model.vocab();
    let starts_with_space = generation_prompt.starts_with(char::is_whitespace);
    vocab
        .tokenize(generation_prompt.as_bytes(), false, true)
        .into_iter()
        .enumerate()
        .filter(|(i, token)| {
            *i != 0
                || starts_with_space
                || !vocab
                    .token_to_piece(*token, true, None)
                    .first()
                    .is_some_and(u8::is_ascii_whitespace)
        })
        .map(|(_, token)| token)
        .collect()
}

fn accept_all(sampler: &mut LlamaSampler, tokens: &[LlamaToken]) -> bool {
    tokens
        .iter()
        .all(|&token| sampler.try_accept(token).is_ok())
}

/// [`tokens_spelling`], remembered per model so only the first Job pays
/// for the vocabulary scan
fn cached_tokens_spelling(
    model_path: &Path,
    model: &LlamaModel,
    text: &str,
) -> Option<Vec<LlamaToken>> {
    let lookup = |cache: &Option<SpellingCache>| match cache {
        Some((path, spellings)) if path == model_path => spellings.get(text).cloned(),
        _ => None,
    };
    if let Some(hit) = lookup(&SPELLINGS.lock().unwrap_or_else(|e| e.into_inner())) {
        return hit;
    }
    // Scan without holding the lock
    let tokens = tokens_spelling(model, text);
    let mut cache = SPELLINGS.lock().unwrap_or_else(|e| e.into_inner());
    if !matches!(&*cache, Some((path, _)) if path == model_path) {
        *cache = Some((model_path.to_path_buf(), HashMap::new()));
    }
    if let Some((_, spellings)) = cache.as_mut() {
        spellings.insert(text.to_string(), tokens.clone());
    }
    tokens
}

/// Tokens whose pieces concatenate to exactly `text`, longest piece first.
/// Only used when the tokenizer's own split does not reproduce the text.
fn tokens_spelling(model: &LlamaModel, text: &str) -> Option<Vec<LlamaToken>> {
    let vocab = model.vocab();
    let mut pieces = std::collections::HashMap::new();
    let mut longest = 0;
    for token in vocab.tokens() {
        let piece = vocab.token_to_piece(token, true, None);
        if !piece.is_empty() && text.as_bytes().windows(piece.len()).any(|w| w == piece) {
            longest = longest.max(piece.len());
            pieces.entry(piece).or_insert(token);
        }
    }
    let mut rest = text.as_bytes();
    let mut tokens = Vec::new();
    while !rest.is_empty() {
        let (len, token) = (1..=longest.min(rest.len()))
            .rev()
            .find_map(|len| pieces.get(&rest[..len]).map(|t| (len, *t)))?;
        tokens.push(token);
        rest = &rest[len..];
    }
    Some(tokens)
}

/// Special tokens the response parser needs to see (e.g. `<tool_call>`)
fn preserved_token_ids(model: &LlamaModel, preserved: &[String]) -> HashSet<LlamaToken> {
    let vocab = model.vocab();
    preserved
        .iter()
        .filter_map(
            |text| match vocab.tokenize(text.as_bytes(), false, true)[..] {
                [id] => Some(id),
                _ => None,
            },
        )
        .collect()
}

/// Jobs generating right now
static GENERATING: AtomicUsize = AtomicUsize::new(0);

/// Counts one Job in [`GENERATING`] until dropped
struct Generating;

impl Generating {
    /// Registers a Job; returns it with the number now generating
    fn start() -> (Self, usize) {
        (Self, GENERATING.fetch_add(1, Ordering::SeqCst) + 1)
    }
}

impl Drop for Generating {
    fn drop(&mut self) {
        GENERATING.fetch_sub(1, Ordering::SeqCst);
    }
}

/// CPU threads for one Job when `jobs` generate on `cores`.
///
/// llama.cpp's threads busy-wait for each other, so more threads than cores
/// make it many times slower, not faster. Its default of 4 is the maximum.
fn threads_per_job(cores: usize, jobs: usize) -> i32 {
    (cores / jobs.max(1)).clamp(1, 4) as i32
}

/// Cores this process may use: container limits count, hyper-threads do not
fn usable_cores() -> usize {
    num_cpus::get().min(num_cpus::get_physical())
}

/// Tokens at the end of a prompt that are never saved: the next prompt may
/// split the text there into other tokens
const UNSTABLE_TAIL: usize = 4;

/// Read `range` of the prompt in batches. Only the prompt's last token needs
/// logits. Returns false when the Job was cancelled.
fn read_prompt(
    ctx: &mut LlamaContext,
    batch: &mut LlamaBatch,
    tokens: &[LlamaToken],
    range: std::ops::Range<usize>,
    cancel: &watch::Receiver<bool>,
    progress: &Arc<JobActivity>,
) -> Result<bool> {
    let mut pos = range.start;
    while pos < range.end {
        let end = range.end.min(pos + PROMPT_BATCH);
        batch.clear();
        for (i, &token) in tokens[pos..end].iter().enumerate() {
            let at = pos + i;
            batch
                .add(token, at as i32, &[0], at == tokens.len() - 1)
                .map_err(|e| anyhow::anyhow!("Failed to add token to batch: {:?}", e))?;
        }
        ctx.decode(batch)
            .map_err(|e| anyhow::anyhow!("Failed to decode prompt: {:?}", e))?;
        progress.advance(Stage::Generating);
        if *cancel.borrow() {
            return Ok(false);
        }
        pos = end;
    }
    Ok(true)
}

/// Read a prompt from where an earlier Job of the same scope left off, and
/// save the state for the next one. `head` is the prompt without the opening
/// of the answer. Returns the number of tokens that were not read again.
#[allow(clippy::too_many_arguments)]
fn read_and_remember(
    ctx: &mut LlamaContext,
    batch: &mut LlamaBatch,
    tokens: &[LlamaToken],
    head: &[LlamaToken],
    key: &ModelKey,
    scope: &str,
    cancel: &watch::Receiver<bool>,
    progress: &Arc<JobActivity>,
) -> Result<usize> {
    let ids: Vec<i32> = tokens.iter().map(|t| t.0).collect();
    let head: Vec<i32> = head.iter().map(|t| t.0).collect();
    let stable = prompt_cache::common_prefix(&ids, &head).saturating_sub(UNSTABLE_TAIL);

    let now = Instant::now();
    let Plan {
        mut restore,
        mut save_at,
    } = prompts().plan(key, scope, &ids, stable, now);
    let mut done = 0;
    if let Some((covered, state)) = restore.take() {
        let last = covered as i32 - 1;
        let restored = ctx.state_seq_set(&state, 0);
        if restored.is_ok() && ctx.kv_cache_seq_pos_max(0) == last {
            done = covered;
        } else {
            warn!("Could not restore a prompt, reading it again: {restored:?}");
            ctx.clear_kv_cache();
            let mut cache = prompts();
            cache.remove(&state);
            save_at = cache.plan(key, scope, &ids, stable, now).save_at;
        }
    }
    let reused = done;

    for point in save_at {
        if !read_prompt(ctx, batch, tokens, done..point.tokens, cancel, progress)? {
            return Ok(reused);
        }
        done = point.tokens;
        remember(ctx, &ids[..done], point.shared, key, scope);
    }
    read_prompt(ctx, batch, tokens, done..tokens.len(), cancel, progress)?;
    Ok(reused)
}

/// Save the state after `tokens`, if there is memory for it
fn remember(ctx: &LlamaContext, tokens: &[i32], shared: bool, key: &ModelKey, scope: &str) {
    let bytes = ctx.state_seq_get_size_ext(0, LlamaStateSeqFlags::empty()) as u64;
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    {
        let mut cache = prompts();
        let budget = prompt_cache::budget(system.available_memory(), cache.bytes());
        if !cache.make_room(bytes, budget) {
            return;
        }
    }
    // Copied without holding the lock
    match ctx.state_seq_get(0, LlamaStateSeqFlags::empty()) {
        Ok(state) => {
            let now = Instant::now();
            prompts().store(key, scope, tokens, shared, state, bytes, now);
        }
        Err(e) => warn!("Could not save a prompt for reuse: {:?}", e),
    }
}

#[allow(clippy::too_many_arguments)]
fn generate(
    model_path: &Path,
    context_size: u32,
    chat_request: Option<ChatRequest>,
    prompt: Option<String>,
    sampling: SamplingParams,
    cache_scope: Option<&str>,
    tx: &tokio::sync::mpsc::Sender<Event>,
    cancel: &watch::Receiver<bool>,
    progress: &Arc<JobActivity>,
) -> Result<Generation> {
    let model = load_model(model_path, progress)?;
    progress.advance(Stage::Generating);
    let context_size = context_size.min(model.n_ctx_train().max(512));

    // Render the prompt
    let answer_start = chat_request.as_ref().and_then(|r| r.answer_start.clone());
    let continuation = match (&chat_request, &answer_start) {
        (Some(request), Some(start)) => render_continuation(&model, request, start)?,
        _ => None,
    };
    let rendered = match &chat_request {
        Some(request) if answer_start.is_none() => render_chat(&model, request)?,
        _ => None,
    };
    let prompt_text = match (&rendered, &chat_request, prompt) {
        (Some(r), _, _) => r.prompt.clone(),
        _ if continuation.is_some() => continuation
            .as_ref()
            .map(|(prompt, _)| prompt.clone())
            .unwrap_or_default(),
        (None, Some(_), _) => {
            warn!("Model has no chat template; falling back to ChatML");
            let messages: Value =
                serde_json::from_str(&chat_request.as_ref().unwrap().messages_json)?;
            extract_prompt(&json!({ "messages": messages }))? + &answer_start.unwrap_or_default()
        }
        (None, None, Some(p)) => p,
        (None, None, None) => anyhow::bail!("No prompt to generate from"),
    };

    let mut stops = sampling.stop.clone();
    stops.extend(continuation.into_iter().flat_map(|(_, stops)| stops));
    let mut keep_special = HashSet::new();
    let mut grammar = None;
    let mut parser = None;
    if let Some(r) = &rendered {
        stops.extend(r.additional_stops.iter().cloned());
        keep_special = preserved_token_ids(&model, &r.preserved_tokens);
        grammar = grammar_sampler(model_path, &model, r)?;
        parser = Some(r.parser()?);
    }

    // Tokenize and check the prompt fits, leaving room for the answer
    let vocab = model.vocab();
    let tokens = vocab.tokenize(prompt_text.as_bytes(), true, true);
    if tokens.is_empty() {
        anyhow::bail!("Prompt is empty after tokenization");
    }
    let n_ctx = context_size as usize;
    if tokens.len() + 16 > n_ctx {
        anyhow::bail!(
            "Prompt is {} tokens, but the context holds {}; shorten the conversation",
            tokens.len(),
            n_ctx
        );
    }
    let max_tokens = sampling.max_tokens.min(n_ctx - tokens.len());

    let (_generating, jobs) = Generating::start();
    let threads = threads_per_job(usable_cores(), jobs);
    let ctx_params = LlamaContextParams::default()
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
        .with_n_ctx(std::num::NonZeroU32::new(context_size))
        .with_n_batch(PROMPT_BATCH as u32);
    let mut ctx = model
        .new_context(backend()?, ctx_params)
        .map_err(|e| anyhow::anyhow!("Failed to create llama context: {:?}", e))?;

    let mut batch = LlamaBatch::new(PROMPT_BATCH, 1);
    let cached_tokens = match cache_scope {
        Some(scope) => {
            let key = ModelKey {
                path: model_path.to_path_buf(),
                context_size,
            };
            // The next Job has an answer after this point, which need not
            // begin the way the template opens it here
            let opening = rendered.as_ref().map_or("", |r| &r.generation_prompt);
            let head = prompt_text.strip_suffix(opening).unwrap_or(&prompt_text);
            let head_tokens = vocab.tokenize(head.as_bytes(), true, true);
            read_and_remember(
                &mut ctx,
                &mut batch,
                &tokens,
                &head_tokens,
                &key,
                scope,
                cancel,
                progress,
            )?
        }
        None => {
            read_prompt(
                &mut ctx,
                &mut batch,
                &tokens,
                0..tokens.len(),
                cancel,
                progress,
            )?;
            0
        }
    };

    // Sampler chain: grammar first so constrained output is always valid
    let mut chain: Vec<LlamaSampler> = grammar.into_iter().collect();
    if sampling.temperature <= 0.0 {
        chain.push(LlamaSampler::greedy());
    } else {
        chain.extend([
            LlamaSampler::top_k(40),
            LlamaSampler::top_p(sampling.top_p, 1),
            LlamaSampler::min_p(0.05, 1),
            LlamaSampler::temp(sampling.temperature),
            LlamaSampler::dist(sampling.seed),
        ]);
    }
    let mut sampler = LlamaSampler::chain_simple(chain);

    let mut scanner = StopScanner::new(stops);
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let mut completion_tokens: u64 = 0;
    let mut hit_limit = true;

    for n_cur in tokens.len()..tokens.len() + max_tokens {
        if *cancel.borrow() {
            hit_limit = false;
            break;
        }

        // sample() also records the token with every sampler (grammar
        // included); accepting it again would feed the grammar twice
        let token = sampler.sample(&ctx, -1);

        if vocab.is_eog(token) {
            hit_limit = false;
            break;
        }
        completion_tokens += 1;
        progress.advance(Stage::Generating);

        let bytes = vocab.token_to_piece(token, keep_special.contains(&token), None);
        let mut piece = String::with_capacity(
            decoder
                .max_utf8_buffer_length(bytes.len())
                .unwrap_or(bytes.len() * 3),
        );
        // A multi-byte character split across tokens stays in the decoder
        // until its last byte arrives
        let _ = decoder.decode_to_string(&bytes, &mut piece, false);
        let ready = scanner.push(&piece);
        if !ready.is_empty() && !emit(tx, ready, &mut parser, true).0 {
            break;
        }
        if scanner.stopped() {
            hit_limit = false;
            break;
        }

        batch.clear();
        batch
            .add(token, n_cur as i32, &[0], true)
            .map_err(|e| anyhow::anyhow!("Failed to add token to batch: {:?}", e))?;
        ctx.decode(&mut batch)
            .map_err(|e| anyhow::anyhow!("Failed to decode token: {:?}", e))?;
    }

    // Flush held-back text and let the parser close any open structure
    let rest = scanner.finish();
    let (_, parsed) = emit(tx, rest, &mut parser, false);

    // The final, complete parse; tool call ids match the streamed deltas
    let message = match &parser {
        Some(p) if parsed => p
            .message()
            .map_err(|e| warn!("Could not read the parsed reply: {:#}", e))
            .ok(),
        _ => None,
    };
    let has_tool_calls = message
        .as_ref()
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty());

    Ok(Generation {
        prompt_tokens: tokens.len(),
        cached_tokens,
        completion_tokens,
        finish_reason: chat::finish_reason(has_tool_calls, hit_limit),
        message,
    })
}

/// What [`emit`] needs from the response parser
trait ReplyParser {
    fn update(&mut self, text: &str, is_partial: bool) -> Result<Vec<Value>>;
}

impl ReplyParser for ChatParser {
    fn update(&mut self, text: &str, is_partial: bool) -> Result<Vec<Value>> {
        ChatParser::update(self, text, is_partial)
    }
}

/// Send generated text, parsed into deltas when there is a parser. Returns
/// whether the receiver is still there, and whether the parser understood
/// the text so far.
fn emit<P: ReplyParser>(
    tx: &tokio::sync::mpsc::Sender<Event>,
    text: String,
    parser: &mut Option<P>,
    is_partial: bool,
) -> (bool, bool) {
    if let Some(p) = parser {
        match p.update(&text, is_partial) {
            Ok(deltas) => return (deltas.into_iter().all(|d| send_delta(tx, d)), true),
            Err(e) => {
                // The parser keeps all text it was given and diffs each parse
                // against the last good one, so a later successful parse
                // would send this text a second time. Stop using it: the
                // rest of the reply goes out as raw text.
                warn!(
                    "Response parser failed, sending the rest as raw text: {:#}",
                    e
                );
                *parser = None;
            }
        }
    }
    (
        text.is_empty() || tx.blocking_send(Event::Text(text)).is_ok(),
        false,
    )
}

/// Forward one parser delta: answer text as plain text, anything else
/// (reasoning, tool calls) as structured JSON. Returns false if the
/// receiver has gone away.
fn send_delta(tx: &tokio::sync::mpsc::Sender<Event>, delta: Value) -> bool {
    let Value::Object(mut delta) = delta else {
        return true;
    };
    if let Some(Value::String(text)) = delta.remove("content") {
        if !text.is_empty() && tx.blocking_send(Event::Text(text)).is_err() {
            return false;
        }
    }
    delta.retain(|_, v| !v.is_null());
    if delta.is_empty() {
        return true;
    }
    tx.blocking_send(Event::Delta(Value::Object(delta))).is_ok()
}

/// Extract prompt string from job input JSON
pub fn extract_prompt(input: &serde_json::Value) -> Result<String> {
    // Try "prompt" field first
    if let Some(prompt) = input.get("prompt").and_then(|v| v.as_str()) {
        return Ok(prompt.to_string());
    }

    // Try "messages" array (OpenAI chat format). Used only for models that
    // ship without a chat template, and by the distributed runtimes.
    if let Some(messages) = input.get("messages").and_then(|v| v.as_array()) {
        let mut prompt = String::new();
        for msg in messages {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
            match role {
                "system" => {
                    prompt.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", content));
                }
                "user" => {
                    prompt.push_str(&format!("<|im_start|>user\n{}<|im_end|>\n", content));
                }
                "assistant" => {
                    prompt.push_str(&format!("<|im_start|>assistant\n{}<|im_end|>\n", content));
                }
                _ => {
                    prompt.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", role, content));
                }
            }
        }
        // Add assistant opening
        prompt.push_str("<|im_start|>assistant\n");
        return Ok(prompt);
    }

    // Try "text" field
    if let Some(text) = input.get("text").and_then(|v| v.as_str()) {
        return Ok(text.to_string());
    }

    anyhow::bail!("GGUF workload requires 'prompt', 'messages', or 'text' in input")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_never_exceed_the_cores() {
        assert_eq!(threads_per_job(1, 1), 1);
        assert_eq!(threads_per_job(2, 1), 2);
        assert_eq!(threads_per_job(2, 2), 1);
        assert_eq!(threads_per_job(2, 5), 1);
        assert_eq!(threads_per_job(6, 2), 3);
        assert_eq!(threads_per_job(12, 1), 4);
    }

    /// Run a generation against a real model. Set ISLAND_TEST_GGUF to a
    /// tool-capable chat model (e.g. Qwen3-0.6B-Q8_0.gguf) and run with
    /// `cargo test --features gguf -- --ignored`.
    fn run_model(input: Value) -> Option<(Generation, Vec<Event>)> {
        let result = run_model_in_scope(input, None);
        unload_model();
        result
    }

    /// Like [`run_model`], but the model stays loaded with what it has read
    fn run_model_in_scope(input: Value, scope: Option<&str>) -> Option<(Generation, Vec<Event>)> {
        let path = PathBuf::from(std::env::var("ISLAND_TEST_GGUF").ok()?);
        let (tx, mut rx) = tokio::sync::mpsc::channel(100_000);
        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let sampling = chat::sampling_params(&input, None);
        let request = chat::chat_request(&input);
        let prompt = if request.is_none() {
            Some(extract_prompt(&input).unwrap())
        } else {
            None
        };
        let gen = generate(
            &path,
            4096,
            request,
            prompt,
            sampling,
            scope,
            &tx,
            &cancel_rx,
            &Arc::default(),
        )
        .unwrap();
        drop(tx);
        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        Some((gen, events))
    }

    /// Mimics the shim's parser: it keeps all text and returns the content
    /// that is new since its last good parse; `fail` lists calls that error.
    struct FakeParser {
        text: String,
        sent: usize,
        calls: usize,
        fail: Vec<usize>,
    }

    impl ReplyParser for FakeParser {
        fn update(&mut self, text: &str, _is_partial: bool) -> Result<Vec<Value>> {
            self.calls += 1;
            self.text.push_str(text);
            if self.fail.contains(&self.calls) {
                anyhow::bail!("parse error");
            }
            let delta = self.text[self.sent..].to_string();
            self.sent = self.text.len();
            Ok(vec![json!({ "content": delta })])
        }
    }

    #[test]
    fn emit_sends_each_piece_once_after_a_parse_failure() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let mut parser = Some(FakeParser {
            text: String::new(),
            sent: 0,
            calls: 0,
            fail: vec![2],
        });
        let results: Vec<_> = ["Hello", ", wor", "ld", ""]
            .iter()
            .enumerate()
            .map(|(i, piece)| emit(&tx, piece.to_string(), &mut parser, i < 3))
            .collect();
        assert!(parser.is_none(), "a failed parser is not used again");
        assert_eq!(results.last(), Some(&(true, false)));
        drop(tx);
        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        assert_eq!(text_of(&events), "Hello, world");
    }

    #[test]
    fn emit_reports_a_parsed_reply() {
        let (tx, _rx) = tokio::sync::mpsc::channel(16);
        let mut parser = Some(FakeParser {
            text: String::new(),
            sent: 0,
            calls: 0,
            fail: vec![],
        });
        assert_eq!(emit(&tx, "Hi".into(), &mut parser, false), (true, true));
        assert!(parser.is_some());
    }

    fn text_of(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                Event::Text(t) => Some(t.as_str()),
                Event::Delta(_) => None,
            })
            .collect()
    }

    /// Downloads a real split GGUF (three shards, about 26 MB) from Hugging
    /// Face through the model cache, checking each shard's pinned hash, and
    /// generates from it: llama.cpp finds shards 2 and 3 beside the first.
    #[tokio::test]
    #[ignore]
    async fn split_model_downloads_and_generates() {
        let dir = tempfile::tempdir().unwrap();
        let cache = crate::model_cache::ModelCache::new(&crate::config::ModelCacheConfig {
            max_cache_gb: 1,
            cache_dir: Some(dir.path().to_string_lossy().to_string()),
            hf_token: None,
        })
        .unwrap();
        let hashes = [
            "sha256:8a3a74042ae05dda34985dff2d49adf2ee3f9d0fd73b03fa6cc4307c924e4040",
            "sha256:4a70d35fdd275b054c29979da9c5d27e7045f011fdf11f736a652a03b1ffb355",
            "sha256:b2d72a3315df3e2834be32adbbc737ca02cc443125e26bbc2cfe8695ec3814bc",
        ]
        .join(",");
        let path = cache
            .download_model(
                "hf://ggml-org/models-moved:tinyllamas/split/stories15M-q8_0-00001-of-00003.gguf",
                Some(&hashes),
            )
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            3
        );

        let input = json!({"prompt": "Once upon a time", "temperature": 0, "max_tokens": 24});
        let gen = tokio::task::spawn_blocking(move || {
            let (tx, mut rx) = tokio::sync::mpsc::channel(100_000);
            let (_cancel_tx, cancel_rx) = watch::channel(false);
            let sampling = chat::sampling_params(&input, None);
            let prompt = Some(extract_prompt(&input).unwrap());
            let gen = generate(
                &path,
                512,
                None,
                prompt,
                sampling,
                None,
                &tx,
                &cancel_rx,
                &Arc::default(),
            )
            .unwrap();
            unload_model();
            drop(tx);
            let mut events = Vec::new();
            while let Ok(e) = rx.try_recv() {
                events.push(e);
            }
            (gen, events)
        })
        .await
        .unwrap();
        let text = text_of(&gen.1);
        println!("split model says: {text:?}");
        assert!(gen.0.completion_tokens > 0);
        assert!(!text.trim().is_empty());
    }

    #[test]
    #[ignore]
    fn model_answers_multi_turn_chat() {
        let Some((gen, events)) = run_model(json!({
            "messages": [
                {"role": "system", "content": "Answer in one short sentence."},
                {"role": "user", "content": "My name is Ada."},
                {"role": "assistant", "content": "Nice to meet you, Ada."},
                {"role": "user", "content": "What is my name?"}
            ],
            "enable_thinking": false,
            "temperature": 0,
            "max_tokens": 64
        })) else {
            return;
        };
        let text = text_of(&events);
        println!("answer: {text:?} finish={}", gen.finish_reason);
        assert!(text.contains("Ada"), "{text}");
        assert!(!text.contains("<|im_end|>"));
        assert_eq!(gen.finish_reason, "stop");
        assert_eq!(gen.message.unwrap()["role"], "assistant");
    }

    /// An answer cut at the length limit and then continued goes on with the
    /// words of one that was never cut. CI runs this with a small model.
    ///
    /// Only the next words are compared: reading a text in one batch rounds
    /// differently than writing it token by token, so further on the model may
    /// choose another word when two are about equally likely.
    #[test]
    #[ignore]
    fn model_continues_a_cut_answer_with_its_next_words() {
        let question =
            json!({"role": "user", "content": "Explain in one paragraph why the sea has tides."});
        let Some((_, events)) =
            run_model(json!({"messages": [question], "temperature": 0, "max_tokens": 48}))
        else {
            return;
        };
        let whole = text_of(&events);
        println!("whole: {whole:?}");

        for cut in [7, 16, 23, 30, 37] {
            let input = json!({"messages": [question], "temperature": 0, "max_tokens": cut});
            let (gen, events) = run_model(input).unwrap();
            assert_eq!(gen.finish_reason, "length");
            let start = text_of(&events);
            let (gen, events) = run_model(json!({
                "messages": [question, {"role": "assistant", "content": start}],
                "continue_final_message": true,
                "temperature": 0,
                "max_tokens": 48 - cut
            }))
            .unwrap();
            let rest = text_of(&events);
            println!("after {start:?}: {rest:?}");
            let expected = whole.strip_prefix(&start).expect("the same start");
            let same = rest
                .chars()
                .zip(expected.chars())
                .take_while(|(a, b)| a == b)
                .count();
            assert!(
                same >= 12,
                "cut after {cut} tokens: {rest:?}, not {expected:?}"
            );
            assert!(gen.message.is_none());
        }
    }

    /// The second Job of a conversation starts where the first left off. CI
    /// runs this with a model that has a recurrent part and one with a sliding
    /// window.
    #[test]
    #[ignore]
    fn model_reuses_a_prompt_it_has_read() {
        let notes: String = (1..=60)
            .map(|day| format!("Day {day}: the ferry carried {} people. ", day * 7 % 50))
            .collect();
        let first = json!({"role": "user", "content": format!("{notes}Say OK.")});
        let ask = |answer: &str| {
            json!({
                "messages": [
                    first,
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": "Explain in one paragraph why the sea has tides."}
                ],
                "enable_thinking": false,
                "temperature": 0,
                "max_tokens": 24
            })
        };
        let start = json!({
            "messages": [first], "enable_thinking": false, "temperature": 0, "max_tokens": 8
        });
        if std::env::var("ISLAND_TEST_GGUF").is_err() {
            return;
        }
        unload_model();
        let (gen, _) = run_model_in_scope(start, Some("a")).unwrap();
        assert_eq!(gen.cached_tokens, 0);

        let began = Instant::now();
        let (fresh, events) = run_model_in_scope(ask("OK."), None).unwrap();
        let expected = text_of(&events);
        println!("fresh in {:?}: {expected:?}", began.elapsed());
        assert_eq!(fresh.cached_tokens, 0);

        let (other, _) = run_model_in_scope(ask("OK."), Some("b")).unwrap();
        assert_eq!(other.cached_tokens, 0, "another scope's prompt was used");

        let began = Instant::now();
        let (gen, events) = run_model_in_scope(ask("OK."), Some("a")).unwrap();
        let text = text_of(&events);
        println!(
            "{} of {} prompt tokens reused, {} bytes kept, in {:?}: {text:?}",
            gen.cached_tokens,
            gen.prompt_tokens,
            prompts().bytes(),
            began.elapsed()
        );
        assert_eq!(gen.prompt_tokens, fresh.prompt_tokens);
        assert!(gen.cached_tokens * 10 > gen.prompt_tokens * 8);
        // Not compared with `expected`: the two prompts are read in batches of
        // other sizes, which rounds differently, and a small model may then
        // pick another first word. The next test checks the restored state.
        assert!(!text.trim().is_empty());
        unload_model();
    }

    /// Reading on from a restored state gives the numbers that reading on
    /// without a break gives, when the batches are the same.
    #[test]
    #[ignore]
    fn model_reuses_a_prompt_without_changing_the_result() {
        let Ok(path) = std::env::var("ISLAND_TEST_GGUF") else {
            return;
        };
        let progress = Arc::default();
        let (_cancel_tx, cancel) = watch::channel(false);
        let model = load_model(Path::new(&path), &progress).unwrap();
        let text: String = (1..=80)
            .map(|day| format!("Day {day}: the ferry carried {} people. ", day * 7 % 50))
            .collect();
        let tokens = model.vocab().tokenize(text.as_bytes(), true, true);
        let (cut, end) = (tokens.len() - 40, tokens.len());
        let new_context = || {
            let params = LlamaContextParams::default()
                .with_n_ctx(std::num::NonZeroU32::new(4096))
                .with_n_batch(PROMPT_BATCH as u32);
            model.new_context(backend().unwrap(), params).unwrap()
        };
        let mut batch = LlamaBatch::new(PROMPT_BATCH, 1);
        let mut read = |ctx: &mut LlamaContext, range| {
            assert!(read_prompt(ctx, &mut batch, &tokens, range, &cancel, &progress).unwrap());
        };
        let largest_difference = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f32::max)
        };

        let mut whole = new_context();
        read(&mut whole, 0..cut);
        let state = whole.state_seq_get(0, LlamaStateSeqFlags::empty()).unwrap();
        read(&mut whole, cut..end);
        let expected = whole.get_logits_ith((end - cut) as i32 - 1).to_vec();
        drop(whole);

        let mut restored = new_context();
        restored.state_seq_set(&state, 0).unwrap();
        assert_eq!(restored.kv_cache_seq_pos_max(0), cut as i32 - 1);
        read(&mut restored, cut..end);
        let logits = restored.get_logits_ith((end - cut) as i32 - 1).to_vec();
        drop(restored);

        // For comparison: the same text without a break at `cut`
        let mut other_batches = new_context();
        read(&mut other_batches, 0..end);
        let last = (end - 1) % PROMPT_BATCH;
        let rounded = other_batches.get_logits_ith(last as i32).to_vec();
        drop(other_batches);

        let restoring = largest_difference(&expected, &logits);
        let batches = largest_difference(&expected, &rounded);
        println!("largest difference: {restoring} by restoring, {batches} by other batches");
        drop(model);
        unload_model();
        assert!(restoring < 0.001, "the restored state differs");
    }

    #[test]
    #[ignore]
    fn model_calls_a_tool_and_uses_the_result() {
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }]);
        let Some((gen, events)) = run_model(json!({
            "messages": [{"role": "user", "content": "What's the weather in Oslo right now?"}],
            "tools": tools,
            "enable_thinking": false,
            "temperature": 0,
            "max_tokens": 256
        })) else {
            return;
        };
        let message = gen.message.expect("parsed message");
        println!("message: {message}");
        assert_eq!(gen.finish_reason, "tool_calls");
        let call = &message["tool_calls"][0];
        assert_eq!(call["function"]["name"], "get_weather");
        let args: Value =
            serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert!(args["city"].as_str().unwrap().contains("Oslo"));
        assert!(events
            .iter()
            .any(|e| matches!(e, Event::Delta(d) if d.get("tool_calls").is_some())));

        // Second turn: feed the tool result back
        let call_id = call["id"].as_str().unwrap_or("call_0").to_string();
        let Some((gen, events)) = run_model(json!({
            "messages": [
                {"role": "user", "content": "What's the weather in Oslo right now?"},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call_id, "content": "{\"temp_c\": 4, \"sky\": \"rain\"}"}
            ],
            "tools": tools,
            "enable_thinking": false,
            "temperature": 0,
            "max_tokens": 128
        })) else {
            return;
        };
        let text = text_of(&events);
        println!("final: {text:?}");
        assert_eq!(gen.finish_reason, "stop");
        assert!(text.contains('4'), "{text}");
    }

    #[test]
    #[ignore]
    fn model_reasoning_is_separated_from_the_answer() {
        let Some((gen, events)) = run_model(json!({
            "messages": [{"role": "user", "content": "What is 17 + 25? Reply with just the number."}],
            "temperature": 0,
            "max_tokens": 2048
        })) else {
            return;
        };
        let text = text_of(&events);
        println!(
            "answer: {text:?} finish={} message={:?}",
            gen.finish_reason, gen.message
        );
        assert!(!text.contains("<think>"), "{text}");
        assert!(text.contains("42"), "{text}");
        assert!(events
            .iter()
            .any(|e| matches!(e, Event::Delta(d) if d.get("reasoning_content").is_some())));
        assert!(gen.message.unwrap().get("reasoning_content").is_some());
    }

    #[test]
    #[ignore]
    fn model_honours_stop_sequences_and_json_schema() {
        let Some((gen, events)) = run_model(json!({
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by spaces."}],
            "enable_thinking": false,
            "temperature": 0,
            "stop": [" 5"],
            "max_tokens": 64
        })) else {
            return;
        };
        let text = text_of(&events);
        println!("stopped: {text:?}");
        assert!(text.contains('4') && !text.contains('5'), "{text}");
        assert_eq!(gen.finish_reason, "stop");

        let Some((_, events)) = run_model(json!({
            "messages": [{"role": "user", "content": "Give me a person called Ada aged 36."}],
            "enable_thinking": false,
            "temperature": 0,
            "max_tokens": 128,
            "response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                "required": ["name", "age"]
            }}}
        })) else {
            return;
        };
        let text = text_of(&events);
        println!("json: {text}");
        let v: Value = serde_json::from_str(text.trim()).expect("valid JSON");
        assert!(v["age"].is_i64());
    }

    #[test]
    fn regex_escape_escapes_metacharacters() {
        assert_eq!(regex_escape("<tool_call>"), "<tool_call>");
        assert_eq!(regex_escape("[TOOL_CALLS]"), "\\[TOOL_CALLS\\]");
        assert_eq!(regex_escape("a.b*c"), "a\\.b\\*c");
    }

    #[test]
    fn done_event_keeps_the_type_marker_first() {
        let gen = Generation {
            prompt_tokens: 10,
            cached_tokens: 8,
            completion_tokens: 5,
            finish_reason: "tool_calls",
            message: Some(json!({"role": "assistant", "content": "a\nb", "tool_calls": []})),
        };
        let chunk = done_event(&gen);
        assert!(chunk.starts_with(r#"{"type":"done","#), "{chunk}");
        assert!(!chunk.contains('\n'), "must stay on one line: {chunk}");
        let v: Value = serde_json::from_str(&chunk).unwrap();
        assert_eq!(v["finish_reason"], "tool_calls");
        assert_eq!(v["usage"]["total_tokens"], 15);
        assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 8);
        assert_eq!(v["message"]["content"], "a\nb");
    }

    #[test]
    fn full_patterns_are_anchored_once() {
        assert_eq!(
            anchor_pattern("<tool_call>[\\s\\S]*"),
            "^<tool_call>[\\s\\S]*$"
        );
        assert_eq!(anchor_pattern("^already$"), "^already$");
        assert_eq!(anchor_pattern(""), "^$");
    }
}
