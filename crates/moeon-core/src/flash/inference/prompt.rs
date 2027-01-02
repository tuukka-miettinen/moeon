//! One Qwen3.8FN conversation. Reuse the live sequence for a continuation,
//! or rewind to the last complete prompt for a retry or edited reply.
use super::{Cache, History, Session, VOCAB};
use crate::flash::Family;

pub(super) struct Prompt {
    // Prompt tokens followed by only the generated IDs actually evaluated.
    tokens: Vec<u32>,
    len: usize,
    previous: [u32; 2],
    state: Vec<f32>,
    scores: Vec<f32>,
}

impl Session<'_> {
    /// Retain the last Qwen3.8FN prompt in RAM. Returns false if disabled,
    /// unsupported or the extra storage cannot be reserved within the budget.
    pub fn enable_prompt_cache(&mut self, budget_mib: usize) -> bool {
        self.prompt = None;
        if self.dims.family == Family::FlashNext && budget_mib > 0 {
            self.prompt = Prompt::new(&mut self.history, self.dims.context, budget_mib);
        }
        self.prompt.is_some()
    }
}

impl History {
    pub(super) fn recurrent(&mut self) -> impl Iterator<Item = &mut [f32]> {
        std::iter::once(self.ple.data.as_mut_slice())
            .chain(self.cache.iter_mut().flat_map(Cache::recurrent))
    }
}

impl Prompt {
    pub(super) fn new(history: &mut History, context: usize, budget_mib: usize) -> Option<Self> {
        let floats = history.recurrent().map(|s| s.len()).sum::<usize>();
        // The active session already owns the append-only sparse KV and index.
        // Reserve the entire ID capacity so decoding never grows this budget.
        let bytes = (floats + VOCAB) * size_of::<f32>() + context * size_of::<u32>();
        if bytes.div_ceil(1 << 20) > budget_mib {
            return None;
        }
        let mut tokens = Vec::new();
        let mut state = Vec::new();
        let mut scores = Vec::new();
        tokens.try_reserve_exact(context).ok()?;
        state.try_reserve_exact(floats).ok()?;
        scores.try_reserve_exact(VOCAB).ok()?;
        Some(Self {
            tokens,
            len: 0,
            previous: [0; 2],
            state,
            scores,
        })
    }

    pub(super) fn clear(&mut self) {
        self.len = 0;
        self.tokens.clear();
    }

    pub(super) fn save(&mut self, history: &mut History, ids: &[u32], logits: &[f32]) {
        debug_assert_eq!(history.position, ids.len());
        self.tokens.clear();
        self.tokens.extend_from_slice(ids);
        self.len = ids.len();
        self.previous = history.previous;
        self.state.clear();
        for data in history.recurrent() {
            self.state.extend_from_slice(data);
        }
        self.scores.clear();
        self.scores.extend_from_slice(logits);
    }

    pub(super) fn extend(&mut self, ids: &[u32], position: usize) {
        if self.len > 0 && self.tokens.len() + ids.len() == position {
            self.tokens.extend_from_slice(ids);
        }
    }

    pub(super) fn discard_live(&mut self) {
        self.tokens.truncate(self.len);
    }

    pub(super) fn logits(&self) -> Vec<f32> {
        self.scores.clone()
    }

    pub(super) fn resume(&mut self, history: &mut History, ids: &[u32]) -> bool {
        if self.len == 0 || !ids.starts_with(&self.tokens[..self.len]) {
            return false;
        }
        // Only the saved prompt has logits. If the new prompt exactly equals
        // the longer live sequence, replay its suffix to obtain the right scores.
        if history.position == self.tokens.len()
            && ids.len() > history.position
            && ids[self.len..].starts_with(&self.tokens[self.len..])
        {
            return true;
        }
        self.discard_live();
        if history.position != self.len {
            let mut state = self.state.as_slice();
            for data in history.recurrent() {
                data.copy_from_slice(state.split_off(..data.len()).unwrap());
            }
            debug_assert!(state.is_empty());
            for layer in &mut history.cache {
                layer.truncate(self.len);
            }
            history.previous = self.previous;
            history.position = self.len;
        }
        true
    }
}
