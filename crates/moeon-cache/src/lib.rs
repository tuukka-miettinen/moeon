//! Exact snapshots for a hybrid attention model.
//!
//! A shared KV prefix alone cannot restore the recurrent layers. A hit
//! must end at a saved recurrent state and match every token leading to
//! it. Entries belong to one loaded checkpoint and tokenizer.
mod lookup;
pub use lookup::Lookup;
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    Catalog,
    Tool,
    Page,
    Tail,
}

/// Endpoints of complete conversation segments. For a long unstructured
/// tail, also retain a page boundary before the last 128 tokens so the
/// next edit can branch without repeating most of the prefill.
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
    if ids.len() >= 1024 {
        let page = (ids.len() - 128) / 256 * 256;
        if out.iter().all(|&(n, _)| n + 512 <= page) {
            out.push((page, Boundary::Page));
        }
    }
    if !ids.is_empty() {
        out.push((ids.len(), Boundary::Tail));
    }
    out
}

type SharedBytes<T> = fn(&T, &mut std::collections::HashSet<u64>) -> usize;

// Chats with several recent edits often differ only at the end of
// the stored prefix. Always compare every token before using a hit.
fn has_prefix(ids: &[u32], prefix: &[u32]) -> bool {
    let Some(candidate) = ids.get(..prefix.len()) else {
        return false;
    };
    let split = prefix.len().saturating_sub(32);
    candidate[split..] == prefix[split..] && candidate[..split] == prefix[..split]
}

struct Entry<T> {
    ids: Arc<[u32]>,
    // Length of the next shorter checkpoint for these exact tokens.
    // Used only to estimate the cost of eviction, never to restore state.
    fallback: usize,
    state: T,
    bytes: usize,
    last: u64,
    hits: u32,
    kind: Boundary,
}

/// Byte- and count-bounded store. Age is measured in admissions, so waiting
/// for a tool never evicts state on its own. Expensive and frequently reused
/// branches survive one-off prompts. Keep the bounded list ordered by
/// length. A long exact hit then needs one prefix comparison even after
/// a thread has accumulated many shorter snapshots.
pub struct PrefixCache<T> {
    entries: Vec<Entry<T>>,
    shared: Option<SharedBytes<T>>,
    limit: usize,
    max_bytes: usize,
    used: usize,
    tick: u64,
}

impl<T> PrefixCache<T> {
    pub fn new(limit: usize, max_bytes: usize) -> Self {
        Self {
            entries: vec![],
            shared: None,
            limit,
            max_bytes,
            used: 0,
            tick: 0,
        }
    }
    /// Keep a full-size charge per entry, but discount pages shared
    /// between snapshots. Page identities are local to the loaded model.
    pub fn with_shared(mut self, shared: SharedBytes<T>) -> Self {
        self.shared = Some(shared);
        self
    }

    // Recount the bounded set only at insertion time. Evicting a snapshot
    // releases its private storage and the pages for which it was last owner.
    fn cost_with(&self, state: &T, cost: usize) -> Option<usize> {
        let mut pages = std::collections::HashSet::new();
        if let Some(shared) = self.shared {
            shared(state, &mut pages);
        }
        self.entries.iter().try_fold(cost, |total, e| {
            let rebate = self.shared.map_or(0, |f| f(&e.state, &mut pages));
            total.checked_add(e.bytes.checked_sub(rebate)?)
        })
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

    pub fn enabled(&self) -> bool {
        self.limit > 0 && self.max_bytes > 0
    }

    pub fn longest(&mut self, ids: &[u32]) -> Option<(usize, &T)> {
        self.longest_where(ids, |_, _| true)
    }

    /// Longest common prefix ending in a mismatch beyond `after`, or
    /// `after` if none exists. Use this only to place a new checkpoint.
    /// A partial match never supplies recurrent state or counts as a hit.
    pub fn fork_point(&self, ids: &[u32], after: usize) -> usize {
        let mut best = after;
        for entry in self.entries.iter().rev() {
            if entry.ids.len() <= best || ids.len() <= best {
                break;
            }
            if has_prefix(&entry.ids, &ids[..best])
                && let Some(equal) = entry.ids[best..]
                    .iter()
                    .zip(&ids[best..])
                    .position(|(a, b)| a != b)
            {
                best += equal;
            }
        }
        best
    }

    /// Estimate fresh input for scheduling without incrementing hit
    /// counts or extending the lifetime of a waiting conversation.
    pub fn matched(&self, ids: &[u32], accept: impl Fn(usize, &T) -> bool) -> Option<usize> {
        self.entries
            .iter()
            .rev()
            .find(|e| has_prefix(ids, &e.ids) && accept(e.ids.len(), &e.state))
            .map(|e| e.ids.len())
    }

    /// Reject unusable hits before ranking by length. An exact endpoint
    /// without next-token scores may still have a shorter usable ancestor.
    pub fn longest_where(
        &mut self,
        ids: &[u32],
        accept: impl Fn(usize, &T) -> bool,
    ) -> Option<(usize, &T)> {
        self.tick = self.tick.saturating_add(1);
        let hit = self
            .entries
            .iter_mut()
            .rev()
            .find(|e| has_prefix(ids, &e.ids) && accept(e.ids.len(), &e.state))?;
        hit.last = self.tick;
        hit.hits = hit.hits.saturating_add(1);
        Some((hit.ids.len(), &hit.state))
    }

    pub fn insert(&mut self, ids: &[u32], kind: Boundary, bytes: usize, state: T) -> bool {
        self.insert_if(ids, kind, bytes, state, |_, _| false)
    }
    /// Allow a new snapshot to upgrade an existing hit, for instance
    /// when a repeated request provides the missing prompt logits.
    pub fn insert_if(
        &mut self,
        ids: &[u32],
        kind: Boundary,
        bytes: usize,
        state: T,
        upgrade: impl FnOnce(&T, &T) -> bool,
    ) -> bool {
        self.insert_evicting(ids, kind, bytes, state, upgrade, |_, _, _| {})
    }
    /// True if the entry could fit by itself.
    pub fn fits(&self, ids: &[u32], bytes: usize) -> bool {
        !ids.is_empty()
            && self.limit > 0
            && bytes
                .checked_add(size_of_val(ids))
                .is_some_and(|cost| cost <= self.max_bytes)
    }

    fn remove(&mut self, i: usize) -> Entry<T> {
        let old = self.entries.remove(i);
        for e in &mut self.entries {
            if e.fallback == old.ids.len() && has_prefix(&e.ids, &old.ids) {
                e.fallback = old.fallback;
            }
        }
        old
    }

    // Link a new checkpoint to the longest retained prefix. A restored
    // checkpoint may also be inserted between two existing ones. Track
    // lengths so moving entries never invalidates a link.
    fn link(&mut self, ids: &[u32]) -> usize {
        for e in self.entries.iter_mut().rev() {
            if e.ids.len() < ids.len() {
                if has_prefix(ids, &e.ids) {
                    return e.ids.len();
                }
            } else if e.fallback < ids.len() && has_prefix(&e.ids, ids) {
                e.fallback = ids.len();
            }
        }
        0
    }

    /// Report whole snapshots retired for space to the second tier.
    /// A duplicate or superseded entry does not need to be archived.
    pub fn insert_evicting(
        &mut self,
        ids: &[u32],
        kind: Boundary,
        bytes: usize,
        state: T,
        upgrade: impl FnOnce(&T, &T) -> bool,
        mut evict: impl FnMut(Arc<[u32]>, Boundary, T),
    ) -> bool {
        if !self.fits(ids, bytes) {
            return false;
        }
        let cost = bytes + size_of_val(ids);
        let mut hits = 0;
        if let Some(i) = self
            .entries
            .iter()
            .position(|e| e.ids.len() == ids.len() && has_prefix(ids, &e.ids))
        {
            let old = &mut self.entries[i];
            old.last = self.tick;
            if !upgrade(&old.state, &state) {
                return false;
            }
            hits = old.hits;
            self.remove(i);
        }
        self.used = loop {
            if self.entries.len() < self.limit
                && let Some(n) = self.cost_with(&state, cost)
                && n <= self.max_bytes
            {
                break n;
            }
            let victim = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| {
                    let decay = ((self.tick.saturating_sub(e.last)) / 2).min(16);
                    let credit = match e.kind {
                        Boundary::Tail | Boundary::Page => 1,
                        _ => 2,
                    };
                    // Dropping several nearby answers from one batch costs
                    // only the suffix after the last retained checkpoint.
                    // Losing another conversation's only checkpoint costs
                    // the entire prompt.
                    let saved = e.ids.len() - e.fallback;
                    let value = (saved as u64).saturating_mul(credit + u64::from(e.hits.min(6)));
                    // Completing a reply inserts a second checkpoint.
                    // Give its just-used prompt priority over unrelated
                    // older work, even if that work was much longer.
                    (e.last == self.tick, value >> decay, e.last)
                })
                .unwrap()
                .0;
            let old = self.remove(victim);
            evict(old.ids, old.kind, old.state);
        };
        let fallback = self.link(ids);
        let at = self.entries.partition_point(|e| e.ids.len() <= ids.len());
        self.entries.insert(
            at,
            Entry {
                ids: ids.into(),
                fallback,
                state,
                bytes: cost,
                last: self.tick,
                hits,
                kind,
            },
        );
        true
    }
    pub fn clear(&mut self) {
        self.entries.clear();
        self.used = 0;
    }
}

/// Cache independent tokenizer blocks between control tokens or safe splits.
/// Long agents replay hundreds of messages in order. Index by exact text
/// so revisiting a conversation doesn't scan the whole LRU per block.
pub struct ToolCache {
    blocks: HashMap<Arc<str>, (Arc<[u32]>, u64)>,
    ages: BTreeMap<u64, Arc<str>>,
    tick: u64,
    used: usize,
    limit: usize,
}

impl ToolCache {
    /// Skip fragments such as control syntax and short names.
    pub const MIN_BYTES: usize = 64;
    // Limit metadata separately from text and token storage.
    const MAX_ENTRIES: usize = 4096;

    pub fn new(limit: usize) -> Self {
        Self {
            blocks: Default::default(),
            ages: Default::default(),
            tick: 0,
            used: 0,
            limit,
        }
    }

    pub fn get(&mut self, raw: &str) -> Option<Arc<[u32]>> {
        let (encoded, age) = self.blocks.get_mut(raw)?;
        self.tick += 1;
        let key = self.ages.remove(age).unwrap();
        *age = self.tick;
        self.ages.insert(*age, key);
        Some(encoded.clone())
    }

    pub fn put(&mut self, raw: &str, tokens: Arc<[u32]>) {
        let size = raw.len().saturating_add(size_of_val(&*tokens));
        if raw.len() < Self::MIN_BYTES || size > self.limit || self.get(raw).is_some() {
            return;
        }
        while self.limit - self.used < size || self.blocks.len() >= Self::MAX_ENTRIES {
            let (_, key) = self.ages.pop_first().unwrap();
            let (old, _) = self.blocks.remove(&key).unwrap();
            self.used -= key.len() + size_of_val(&*old);
        }
        let key: Arc<str> = raw.into();
        self.tick += 1;
        self.ages.insert(self.tick, key.clone());
        self.blocks.insert(key, (tokens, self.tick));
        self.used += size;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_partial_match_is_a_hint_and_never_a_hit() {
        let mut cache = PrefixCache::new(8, 1 << 20);
        let ids = (0..4096).collect::<Vec<_>>();
        let mut earlier = ids.clone();
        earlier[256] += 1;
        let mut later = ids[..3072].to_vec();
        later[2457] += 1;
        assert!(cache.insert(&later, Boundary::Page, 32, 1));
        assert!(cache.insert(&earlier, Boundary::Tail, 32, 2));
        assert_eq!(cache.fork_point(&ids, 0), 2457);
        assert_eq!(cache.fork_point(&ids, 1000), 2457);
        assert_eq!(cache.fork_point(&ids, 2490), 2490);
        assert_eq!(cache.fork_point(&ids[..1800], 1024), 1024);
        assert_eq!(cache.fork_point(&ids[..=2457], 0), 2457);
        assert_eq!(cache.fork_point(&ids[..2457], 0), 256);
        assert_eq!(cache.fork_point(&ids, 5000), 5000);
        assert!(cache.longest(&ids).is_none());
        assert!(cache.entries.iter().all(|e| e.hits == 0));
        assert!(cache.insert(&ids[..2500], Boundary::Page, 32, 3));
        assert_eq!(cache.fork_point(&ids, 2500), 2500);
        assert_eq!(cache.longest(&ids), Some((2500, &3)));
    }

    #[test]
    fn spill_reports_only_displaced_entries() {
        let mut c = PrefixCache::new(2, 88);
        assert!(c.fits(&[1, 2], 80));
        assert!(!c.fits(&[1, 2], 81));
        assert!(!c.fits(&[1], usize::MAX));
        assert!(!c.fits(&[], 1));
        assert!(c.insert(&[1], Boundary::Catalog, 40, 1usize));
        assert!(c.insert(&[2], Boundary::Tool, 40, 2));
        let mut retired = vec![];
        let mut capture = |k: Arc<[u32]>, b, v| retired.push((k[0], b, v));
        assert!(!c.insert_evicting(&[1], Boundary::Tail, 32, 8, |_, _| false, &mut capture));
        assert!(c.insert_evicting(&[1], Boundary::Tail, 32, 8, |_, _| true, &mut capture));
        assert!(c.insert_evicting(&[3], Boundary::Page, 80, 3, |_, _| false, &mut capture));
        retired.sort_by_key(|r| r.0);
        assert_eq!(
            retired,
            vec![(1, Boundary::Tail, 8), (2, Boundary::Tool, 2)]
        );
        assert_eq!(c.bytes(), 84);
        assert_eq!(c.longest(&[3, 4]), Some((1, &3)));
    }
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
    fn identical_endings_do_not_hide_an_edit_in_the_middle() {
        let mut c = PrefixCache::new(4, 4096);
        let mut ids = [42; 256];
        assert!(c.insert(&ids, Boundary::Tail, 32, "original"));
        assert!(c.insert(&ids[..64], Boundary::Page, 32, "shared"));
        ids[126] = 77;
        assert_eq!(c.matched(&ids, |_, _| true), Some(64));
        assert_eq!(c.longest(&ids), Some((64, &"shared")));
        assert!(c.insert(&ids, Boundary::Tail, 32, "edited"));
        assert_eq!(c.longest(&ids), Some((256, &"edited")));
        ids[126] = 42;
        assert_eq!(c.longest(&ids), Some((256, &"original")));
    }

    #[test]
    fn short_prompt_survives_its_own_reply_after_a_long_read() {
        let mut c = PrefixCache::new(4, 1 << 20);
        for n in [10752, 11008, 11264] {
            c.insert(&vec![1; n], Boundary::Page, 100, n);
        }
        let query = [2, 3, 4];
        assert_eq!(c.longest(&query), None);
        c.insert(&query, Boundary::Tail, 100, 3);
        c.insert(&[2, 3, 4, 5, 6], Boundary::Tail, 100, 5);
        assert_eq!(c.longest(&query), Some((3, &3)));
        assert_eq!(c.longest(&[2, 3, 4, 5, 6, 7]), Some((5, &5)));
        assert_eq!(c.longest(&[1; 11264]), Some((11264, &11264)));
        assert_eq!(c.len(), 4);
    }

    #[test]
    fn edited_prompts_survive_several_branches_of_one_large_request() {
        let mut c = PrefixCache::new(8, 1 << 20);
        let mut old = vec![1; 18432];
        c.insert(&old, Boundary::Page, 32, ());
        for i in 0..7 {
            old.push(i);
            c.insert(&old, Boundary::Tail, 32, ());
            old.pop();
        }
        for id in 2..=4 {
            let prompt = vec![id; 16384];
            assert!(c.longest(&prompt).is_none());
            c.insert(&prompt[..16128], Boundary::Page, 32, ());
            c.insert(&prompt, Boundary::Tail, 32, ());
        }
        for id in 2..=4 {
            let mut edited = vec![id; 16384];
            edited[16200] = 9;
            assert_eq!(c.longest(&edited), Some((16128, &())));
        }
    }

    #[test]
    fn prefix_links_follow_upgrades_eviction_and_out_of_order_insertions() {
        let mut c = PrefixCache::new(9, 500);
        for i in 0..240 {
            let mut ids = vec![1; (i * 13) % 17 + 1];
            if ids.len() > 2 {
                ids[2] = ((i / 3) % 4) as u32;
            }
            c.longest(&ids);
            c.insert_if(&ids, Boundary::Tail, (i * 7) % 80, i, |_, _| true);
            for entry in &c.entries {
                let expected = c
                    .entries
                    .iter()
                    .filter(|e| e.ids.len() < entry.ids.len() && entry.ids.starts_with(&e.ids))
                    .map(|e| e.ids.len())
                    .max()
                    .unwrap_or_default();
                assert_eq!(entry.fallback, expected);
            }
        }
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
    fn replaying_many_tool_calls_does_not_evict_the_next_hit() {
        let mut c = ToolCache::new(1 << 20);
        let text = |i| format!("{i:064}");
        for i in 0..1024_u32 {
            c.put(&text(i), Arc::new([i]));
        }
        let bytes = c.used;
        for i in 0..1024_u32 {
            assert_eq!(c.get(&text(i)).as_deref(), Some([i].as_slice()));
            c.put(&text(i), Arc::new([0]));
        }
        assert_eq!(c.used, bytes);
        assert_eq!(c.ages.len(), 1024);
    }

    #[test]
    fn token_blocks_respect_both_caps_and_promote_reads() {
        let mut c = ToolCache::new(1 << 20);
        let key = |i| format!("{i:064}");
        c.put(&"x".repeat(ToolCache::MIN_BYTES - 1), Arc::new([9]));
        c.put(&"z".repeat(1 << 20), Arc::new([8]));
        assert_eq!(c.used, 0);
        for i in 0..ToolCache::MAX_ENTRIES {
            c.put(&key(i), Arc::new([1]));
        }
        assert!(c.get(&key(0)).is_some());
        c.put(&key(ToolCache::MAX_ENTRIES), Arc::new([2]));
        assert!(c.get(&key(0)).is_some());
        assert!(c.get(&key(1)).is_none());
        assert_eq!(c.used, 68 * ToolCache::MAX_ENTRIES);
        assert_eq!(c.blocks.len(), ToolCache::MAX_ENTRIES);
        assert_eq!(c.ages.len(), ToolCache::MAX_ENTRIES);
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
    fn skip_exact_and_upgrade() {
        let mut c = PrefixCache::new(4, 96);
        assert!(c.enabled());
        assert!(c.insert(&[1, 2], Boundary::Catalog, 32, false));
        assert!(c.insert(&[1, 2, 3], Boundary::Page, 36, false));
        let key = &[1, 2, 3][..];
        assert_eq!(
            c.longest_where(key, |n, ready| n < 3 || *ready),
            Some((2, &false))
        );
        assert!(c.insert_if(key, Boundary::Tail, 44, true, |a, b| !*a && *b));
        assert_eq!(c.bytes(), 96);
        assert_eq!(
            c.longest_where(key, |n, ready| n < 3 || *ready),
            Some((3, &true))
        );
        assert!(!c.insert_if(key, Boundary::Page, 28, false, |a, b| !*a && *b));
        assert_eq!(c.bytes(), 96);
        assert_eq!(c.longest(key), Some((3, &true)));
        assert!(!PrefixCache::<bool>::new(1, 0).enabled());
    }
    #[test]
    fn charge_shared_pages_until_last_owner_leaves() {
        fn shared(pages: &[u64; 2], seen: &mut std::collections::HashSet<u64>) -> usize {
            pages.iter().filter(|&&id| !seen.insert(id)).count() * 32
        }
        let mut c = PrefixCache::new(4, 148).with_shared(shared);
        assert!(c.insert(&[1], Boundary::Tail, 84, [11, 12]));
        assert!(c.insert(&[1, 2], Boundary::Tail, 84, [11, 13]));
        assert_eq!(c.bytes(), 148);
        // Evict the shorter branch. Page 11 is still held by [1,2].
        assert!(c.insert(&[3], Boundary::Tail, 84, [13, 14]));
        assert_eq!(c.bytes(), 148);
        assert_eq!(c.len(), 2);
        assert!(c.longest(&[1]).is_none());
        assert_eq!(c.longest(&[1, 2]), Some((2, &[11, 13])));
        assert!(c.insert(&[4], Boundary::Tail, 84, [15, 16]));
        assert_eq!(c.len(), 1);
        assert_eq!(c.bytes(), 88);
        assert_eq!(c.longest(&[4]), Some((1, &[15, 16])));
    }
    #[test]
    fn page_before_edit() {
        let mut ids = vec![2000; 1152];
        assert_eq!(
            boundaries(&ids, 6, 8, 3),
            vec![(1024, Boundary::Page), (1152, Boundary::Tail)]
        );
        ids[887] = 6;
        assert_eq!(
            boundaries(&ids, 6, 8, 3),
            vec![(888, Boundary::Catalog), (1152, Boundary::Tail)]
        );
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
