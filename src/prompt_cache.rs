//! Remembers prompts the model has already read.
//!
//! An agent's tool loop, or a chat, sends the whole conversation with every
//! Job, and each Job starts with the text of the one before. Reading it is
//! most of the work on a CPU. So while a prompt is read, the model's state is
//! saved shortly before its end, and the next Job that starts with the same
//! tokens restores that state and reads only what is new.
//!
//! A state is only ever used whole: models with a recurrent part (Qwen3.5,
//! Mamba) or a sliding window (Gemma 3) cannot go back to an earlier token.
//!
//! Reuse can be seen from outside, because the answer starts sooner. If it
//! crossed Consumers, one could find out what another has asked by trying
//! texts. The Coordinator therefore sends a scope with each Job, states are
//! only shared within one scope, and a Job without a scope uses none.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Shorter prompts are read quickly; saving their state is not worth it
const MIN_TOKENS: usize = 256;
/// A new state must cover at least this many tokens more than the restored one
const MIN_NEW_TOKENS: usize = 64;
/// States kept at once
const MAX_STATES: usize = 4;
/// States take at most this much memory
const MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// A state not used for this long is dropped: it is somebody's conversation,
/// and memory the owner may need
pub const MAX_IDLE: Duration = Duration::from_secs(30 * 60);

/// The memory states may take when `available` bytes are free next to the
/// `held` bytes of the states kept now
pub fn budget(available: u64, held: u64) -> u64 {
    ((available.saturating_add(held)) / 4).min(MAX_BYTES)
}

/// States fit only the model and context size they were saved with
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelKey {
    pub path: PathBuf,
    pub context_size: u32,
}

struct Entry<S> {
    scope: String,
    tokens: Vec<i32>,
    /// The start that several conversations have in common (instructions and
    /// tools), kept when a conversation goes on
    shared: bool,
    state: Arc<S>,
    bytes: u64,
    used: Instant,
}

/// How to read a prompt
pub struct Plan<S> {
    /// State to restore, and the number of tokens it covers
    pub restore: Option<(usize, Arc<S>)>,
    /// Where to save a state while reading, in order
    pub save_at: Vec<SavePoint>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavePoint {
    pub tokens: usize,
    pub shared: bool,
}

pub struct PromptCache<S> {
    model: Option<ModelKey>,
    entries: Vec<Entry<S>>,
}

impl<S> PromptCache<S> {
    pub const fn new() -> Self {
        Self {
            model: None,
            entries: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.model = None;
        self.entries.clear();
    }

    /// Bytes held by all states
    pub fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// Drop the states nobody has used for [`MAX_IDLE`]
    pub fn drop_idle(&mut self, now: Instant) {
        self.entries
            .retain(|e| now.saturating_duration_since(e.used) < MAX_IDLE);
    }

    /// How to read `tokens`. `stable` is the number of leading tokens the
    /// next Job of this conversation is expected to start with.
    pub fn plan(
        &mut self,
        model: &ModelKey,
        scope: &str,
        tokens: &[i32],
        stable: usize,
        now: Instant,
    ) -> Plan<S> {
        if self.model.as_ref() != Some(model) {
            self.clear();
            self.model = Some(model.clone());
        }
        self.drop_idle(now);

        // At least one token must be read: the answer starts from its logits
        let best = self
            .entries
            .iter_mut()
            .filter(|e| {
                e.scope == scope && e.tokens.len() < tokens.len() && tokens.starts_with(&e.tokens)
            })
            .max_by_key(|e| e.tokens.len());
        let restore = best.map(|entry| {
            entry.used = now;
            (entry.tokens.len(), entry.state.clone())
        });
        let restored = restore.as_ref().map_or(0, |(n, _)| *n);

        // The longest start in common with another prompt of this scope
        let common = self
            .entries
            .iter()
            .filter(|e| e.scope == scope)
            .map(|e| common_prefix(&e.tokens, tokens))
            .max()
            .unwrap_or(0);

        let mut save_at = Vec::new();
        let mut last = restored;
        for (at, shared) in [(common.min(stable), true), (stable, false)] {
            if at >= MIN_TOKENS && at >= last + MIN_NEW_TOKENS && at < tokens.len() {
                save_at.push(SavePoint { tokens: at, shared });
                last = at;
            }
        }
        Plan { restore, save_at }
    }

    /// Make room for a state of `bytes`, dropping the ones unused for
    /// longest. Returns false, and drops nothing, when it can never fit.
    pub fn make_room(&mut self, bytes: u64, budget: u64) -> bool {
        if bytes == 0 || bytes > budget {
            return false;
        }
        while self.entries.len() >= MAX_STATES || self.bytes() + bytes > budget {
            let Some(oldest) = (0..self.entries.len()).min_by_key(|&i| self.entries[i].used) else {
                break;
            };
            self.entries.remove(oldest);
        }
        true
    }

    /// Keep the state reached after `tokens`
    #[allow(clippy::too_many_arguments)]
    pub fn store(
        &mut self,
        model: &ModelKey,
        scope: &str,
        tokens: &[i32],
        shared: bool,
        state: S,
        bytes: u64,
        now: Instant,
    ) {
        // Another model was loaded while this prompt was read
        if self.model.as_ref() != Some(model) {
            return;
        }
        // The conversation has moved on: its earlier state is not needed
        self.entries.retain(|e| {
            e.scope != scope
                || !tokens.starts_with(&e.tokens)
                || (e.shared && e.tokens.len() < tokens.len())
        });
        self.entries.push(Entry {
            scope: scope.to_string(),
            tokens: tokens.to_vec(),
            shared,
            state: Arc::new(state),
            bytes,
            used: now,
        });
    }

    /// Forget a state that could not be restored
    pub fn remove(&mut self, state: &Arc<S>) {
        self.entries.retain(|e| !Arc::ptr_eq(&e.state, state));
    }
}

/// Number of leading tokens `a` and `b` have in common
pub fn common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1024 * 1024 * 1024;

    fn key(name: &str) -> ModelKey {
        ModelKey {
            path: PathBuf::from(name),
            context_size: 4096,
        }
    }

    /// `parts` as (token, how often)
    fn text(parts: &[(i32, usize)]) -> Vec<i32> {
        parts
            .iter()
            .flat_map(|&(token, n)| std::iter::repeat_n(token, n))
            .collect()
    }

    /// Reads a prompt as the generation does; returns the tokens it reused
    fn read(cache: &mut PromptCache<usize>, scope: &str, prompt: &[i32], now: Instant) -> usize {
        let model = key("m");
        let plan = cache.plan(&model, scope, prompt, prompt.len() - 5, now);
        for point in plan.save_at {
            assert!(cache.make_room(10, GB));
            let tokens = &prompt[..point.tokens];
            cache.store(&model, scope, tokens, point.shared, point.tokens, 10, now);
        }
        plan.restore.map_or(0, |(n, state)| {
            assert_eq!(n, *state);
            n
        })
    }

    #[test]
    fn a_conversation_reads_only_what_is_new() {
        let mut cache = PromptCache::new();
        let now = Instant::now();
        let first = text(&[(1, 1000), (9, 5)]);
        let second = text(&[(1, 1000), (2, 200), (9, 5)]);
        let third = text(&[(1, 1000), (2, 200), (3, 300), (9, 5)]);
        assert_eq!(read(&mut cache, "a", &first, now), 0);
        assert_eq!(read(&mut cache, "a", &second, now), 1000);
        assert_eq!(read(&mut cache, "a", &third, now), 1200);
        // Only the newest state of the conversation is kept
        assert_eq!(cache.entries.len(), 1);
        // The same Job again
        assert_eq!(read(&mut cache, "a", &third, now), 1500);
    }

    #[test]
    fn nothing_is_shared_between_scopes() {
        let mut cache = PromptCache::new();
        let now = Instant::now();
        let prompt = text(&[(1, 1000), (9, 5)]);
        read(&mut cache, "a", &prompt, now);
        let plan = cache.plan(&key("m"), "b", &prompt, 1000, now);
        assert!(plan.restore.is_none());
        // Not even the place to save gives away the other scope's prompt
        let points: Vec<_> = plan.save_at.iter().map(|p| p.tokens).collect();
        assert_eq!(points, [1000]);
    }

    #[test]
    fn a_common_start_is_learned_from_the_second_conversation() {
        let mut cache = PromptCache::new();
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let chat = |question| text(&[(1, 1000), (question, 100), (9, 5)]);
        assert_eq!(read(&mut cache, "a", &chat(2), at(1)), 0);
        assert_eq!(read(&mut cache, "a", &chat(3), at(2)), 0);
        assert_eq!(read(&mut cache, "a", &chat(4), at(3)), 1000);
        assert_eq!(read(&mut cache, "a", &chat(5), at(4)), 1000);
        assert!(cache.entries.len() <= MAX_STATES);
        // It outlives a conversation that goes on
        let longer = text(&[(1, 1000), (5, 100), (6, 100), (9, 5)]);
        assert_eq!(read(&mut cache, "a", &longer, at(5)), 1100);
        assert_eq!(read(&mut cache, "a", &chat(7), at(6)), 1000);
    }

    #[test]
    fn a_changed_start_is_read_again() {
        let mut cache = PromptCache::new();
        let now = Instant::now();
        read(&mut cache, "a", &text(&[(1, 1000), (9, 5)]), now);
        // Part of a state cannot be used
        let changed = text(&[(1, 999), (2, 100), (9, 5)]);
        assert_eq!(read(&mut cache, "a", &changed, now), 0);
    }

    #[test]
    fn short_prompts_are_not_saved() {
        let mut cache = PromptCache::new();
        let now = Instant::now();
        read(&mut cache, "a", &text(&[(1, 100), (9, 5)]), now);
        assert!(cache.entries.is_empty());
    }

    #[test]
    fn states_go_when_idle_or_when_the_model_changes() {
        let mut cache = PromptCache::new();
        let now = Instant::now();
        let prompt = text(&[(1, 1000), (9, 5)]);
        read(&mut cache, "a", &prompt, now);
        cache.drop_idle(now + MAX_IDLE - Duration::from_secs(1));
        assert_eq!(cache.entries.len(), 1);
        cache.drop_idle(now + MAX_IDLE);
        assert!(cache.entries.is_empty());

        read(&mut cache, "a", &prompt, now);
        let other = ModelKey {
            context_size: 8192,
            ..key("m")
        };
        assert!(cache
            .plan(&other, "a", &prompt, 1000, now)
            .restore
            .is_none());
        // A state of the old model that arrives late is not kept
        cache.store(&key("m"), "a", &prompt[..1000], false, 1000, 10, now);
        assert!(cache.entries.is_empty());
    }

    #[test]
    fn the_oldest_states_make_room() {
        let mut cache = PromptCache::new();
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        for (i, scope) in ["a", "b", "c", "d", "e"].iter().enumerate() {
            read(&mut cache, scope, &text(&[(1, 1000), (9, 5)]), at(i as u64));
        }
        let scopes: Vec<_> = cache.entries.iter().map(|e| e.scope.as_str()).collect();
        assert_eq!(scopes, ["b", "c", "d", "e"]);
        assert!(cache.make_room(10, 30));
        assert_eq!(cache.entries.len(), 2);
        assert!(!cache.make_room(31, 30));
        assert_eq!(cache.entries.len(), 2);
    }

    #[test]
    fn the_budget_leaves_memory_to_others() {
        assert_eq!(budget(4 * GB, 0), GB);
        assert_eq!(budget(3 * GB, GB), GB);
        assert_eq!(budget(100 * GB, 0), 2 * GB);
    }
}
