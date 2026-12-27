//! Exact snapshots for a hybrid attention model.
//!
//! A shared KV prefix alone cannot restore the recurrent layers. A hit
//! must end at a saved recurrent state and match every token leading to
//! it. Entries belong to one loaded checkpoint and tokenizer.
mod lookup;
pub use lookup::Lookup;
use std::{collections::VecDeque, sync::Arc};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    Catalog,
    Tool,
    Tail,
}

/// Token positions after complete conversation segments. Never split the
/// serialized text of a tool result. Skip tiny initial prefixes.
pub fn boundaries(
    ids: &[u32],
    tools_end: u32,
    results_end: u32,
    user: u32,
) -> Vec<(usize, Boundary)> {
    let mut out = vec![];
    if let Some(i) = ids.iter().position(|&id| id == tools_end)
        && i >= 127
        && i + 1 < ids.len()
    {
        out.push((i + 1, Boundary::Catalog));
    }
    if let Some(i) = ids.iter().rposition(|&id| id == user)
        && i >= 256
        && ids[..i].contains(&results_end)
    {
        out.push((i, Boundary::Tool));
    }
    if !ids.is_empty() {
        out.push((ids.len(), Boundary::Tail));
    }
    out
}

struct Entry<T> {
    ids: Arc<[u32]>,
    state: T,
    bytes: usize,
    last: u64,
    hits: u32,
    kind: Boundary,
}

/// Byte- and count-bounded store. Age is measured in admissions, so waiting
/// for a tool never evicts state on its own. Expensive and frequently reused
/// branches survive one-off prompts. No partial or approximate state hits.
pub struct PrefixCache<T> {
    entries: Vec<Entry<T>>,
    limit: usize,
    max_bytes: usize,
    used: usize,
    tick: u64,
}

impl<T> PrefixCache<T> {
    pub fn new(limit: usize, max_bytes: usize) -> Self {
        Self {
            entries: vec![],
            limit,
            max_bytes,
            used: 0,
            tick: 0,
        }
    }
    pub fn bytes(&self) -> usize {
        self.used
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn longest(&mut self, ids: &[u32]) -> Option<(usize, &T)> {
        self.tick = self.tick.saturating_add(1);
        let hit = self
            .entries
            .iter_mut()
            .filter(|e| ids.starts_with(&e.ids))
            .max_by_key(|e| e.ids.len())?;
        hit.last = self.tick;
        hit.hits = hit.hits.saturating_add(1);
        Some((hit.ids.len(), &hit.state))
    }

    pub fn insert(&mut self, ids: &[u32], kind: Boundary, bytes: usize, state: T) -> bool {
        let Some(cost) = bytes.checked_add(size_of_val(ids)) else {
            return false;
        };
        if ids.is_empty() || cost > self.max_bytes || self.limit == 0 {
            return false;
        }
        if let Some(old) = self.entries.iter_mut().find(|e| e.ids.as_ref() == ids) {
            old.last = self.tick;
            return false;
        }
        while self.entries.len() >= self.limit || cost > self.max_bytes - self.used {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| {
                    let decay = ((self.tick.saturating_sub(e.last)) / 2).min(16);
                    let credit = match e.kind {
                        Boundary::Tail => 1,
                        _ => 2,
                    };
                    let value =
                        (e.ids.len() as u64).saturating_mul(credit + u64::from(e.hits.min(6)));
                    (value >> decay, e.last)
                })
                .unwrap()
                .0;
            self.used -= self.entries.swap_remove(victim).bytes;
        }
        self.entries.push(Entry {
            ids: ids.into(),
            state,
            bytes: cost,
            last: self.tick,
            hits: 0,
            kind,
        });
        self.used += cost;
        true
    }
    pub fn clear(&mut self) {
        self.entries.clear();
        self.used = 0;
    }
}

struct Block {
    key: Arc<str>,
    encoded: Arc<[u32]>,
}
impl Block {
    fn bytes(&self) -> usize {
        self.key.len() + size_of_val(&*self.encoded)
    }
}

/// Recent tool catalogs and results are separated by control tokens, so
/// caching the full text of such a block cannot change a BPE boundary.
pub struct ToolCache {
    queue: VecDeque<Block>,
    used: usize,
    limit: usize,
}

impl ToolCache {
    pub fn new(limit: usize) -> Self {
        Self {
            queue: VecDeque::new(),
            limit,
            used: 0,
        }
    }
    pub fn get(&mut self, raw: &str) -> Option<Arc<[u32]>> {
        let i = self.queue.iter().position(|b| &*b.key == raw)?;
        let hit = self.queue.remove(i)?;
        let result = hit.encoded.clone();
        self.queue.push_front(hit);
        Some(result)
    }
    pub fn put(&mut self, raw: &str, tokens: Arc<[u32]>) {
        let size = raw.len().saturating_add(size_of_val(&*tokens));
        if raw.len() < 256 || size > self.limit || self.get(raw).is_some() {
            return;
        }
        while self.limit - self.used < size || self.queue.len() >= 256 {
            self.used -= self.queue.pop_back().unwrap().bytes();
        }
        self.queue.push_front(Block {
            key: raw.into(),
            encoded: tokens,
        });
        self.used += size;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn branches_must_match_their_entire_checkpoint() {
        let mut c = PrefixCache::new(4, 4096);
        for (k, v) in [
            (vec![1, 2], "catalog"),
            (vec![1, 2, 3, 4], "pi"),
            (vec![1, 2, 3, 5], "hermes"),
        ] {
            assert!(c.insert(&k, Boundary::Tail, 32, v));
        }
        assert_eq!(c.longest(&[1, 2, 3, 5, 8]), Some((4, &"hermes")));
        assert_eq!(c.longest(&[1, 2, 3, 4]), Some((4, &"pi")));
        assert_eq!(c.longest(&[1, 2, 3, 0]), Some((2, &"catalog")));
        assert!(c.longest(&[1]).is_none());
        assert!(!c.insert(&[1, 2], Boundary::Tail, 30, "duplicate"));
    }
    #[test]
    fn budgets_apply_to_tokens_and_state() {
        let mut c = PrefixCache::new(3, 48);
        assert!(c.insert(&[1, 2], Boundary::Tail, 40, 9));
        assert_eq!(c.bytes(), 48);
        assert!(!c.insert(&[1], Boundary::Tail, usize::MAX, 0));
        c.insert(&[1], Boundary::Tail, 9, 10);
        assert_eq!(c.len(), 1);
        assert_eq!(c.bytes(), 13);
        c.clear();
        assert!(c.is_empty());
    }
    #[test]
    fn exact_bytes() {
        let mut c = ToolCache::new(580);
        let a = "ß".repeat(130);
        let b = "ä".repeat(130);
        c.put(&a, Arc::new([1, 2]));
        c.put(&b, Arc::new([3]));
        assert_eq!(&*c.get(&a).unwrap(), &[1, 2]);
        assert!(c.get(&(a.clone() + " ")).is_none());
        c.put(&"c".repeat(270), Arc::new([3]));
        assert!(c.get(&b).is_none());
    }
    #[test]
    fn checkpoint_positions() {
        let mut ids = vec![2000; 500];
        ids[230] = 6;
        ids[422] = 8;
        ids[448] = 3;
        assert_eq!(
            boundaries(&ids, 6, 8, 3),
            vec![
                (231, Boundary::Catalog),
                (448, Boundary::Tool),
                (500, Boundary::Tail)
            ]
        );
    }
}
