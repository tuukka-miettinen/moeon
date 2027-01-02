//! Exact prefixes in VRAM, with optional spill to pinned system memory.
use super::{Boundary, Engine, Result, Saved, Scores, State};
use moeon_cache::PrefixCache;
use moeon_core::state::Archived;
use std::collections::HashSet;

/// An endpoint can produce its first token only from stored scores.
/// A shorter matching prefix can always be extended by a forward pass.
fn usable(require_gpu: bool, gpu_only: bool, exact: bool, scores: bool) -> bool {
    (!require_gpu || gpu_only) && (!exact || scores)
}

struct Backup {
    gpu_only: bool,
    state: Archived,
    logits: Option<Scores>,
}
impl Backup {
    fn shared_bytes(&self, seen: &mut HashSet<u64>) -> usize {
        self.state.page_ids().filter(|&p| !seen.insert(p)).count() * self.state.page_bytes()
    }
}
pub(super) struct History {
    pub gpu: PrefixCache<Saved>,
    ram: PrefixCache<Backup>,
    pub restored: usize,
    pub stored: usize,
}
impl History {
    pub fn new(gpu: usize, ram: usize) -> Self {
        Self {
            gpu: PrefixCache::new(24, gpu).with_shared(Saved::shared_bytes),
            ram: PrefixCache::new(64, ram).with_shared(Backup::shared_bytes),
            restored: 0,
            stored: 0,
        }
    }
    pub fn enabled(&self) -> bool {
        self.gpu.enabled() || self.ram.enabled()
    }
    pub fn ram_usage(&self) -> (usize, usize) {
        (self.ram.len(), self.ram.bytes())
    }
    /// A repeated edit can invalidate the last page of a long prompt.
    /// Learn where it diverged, keeping the page as well for small edits.
    /// Leave space on both sides to amortize another recurrent snapshot.
    pub fn fork(&self, ids: &[u32], start: usize, page: usize) -> Option<usize> {
        const GAP: usize = 512;
        if page < start + 2 * GAP {
            return None;
        }
        let earliest = start + GAP;
        // A more recent edit near the final page must not hide an
        // earlier reusable split. Include the last eligible mismatch.
        let ids = &ids[..=page - GAP];
        let hot = self.gpu.fork_point(ids, earliest - 1);
        let fork = self.ram.fork_point(ids, hot);
        (earliest <= fork).then_some(fork)
    }

    pub fn matched(&self, ids: &[u32], gpu_only: bool) -> usize {
        let (hot, cold) = self.matches(ids, gpu_only);
        hot.max(cold)
    }
    fn matches(&self, ids: &[u32], gpu_only: bool) -> (usize, usize) {
        let hot = self.gpu.matched(ids, |n, v| {
            usable(gpu_only, v.gpu_only, n == ids.len(), v.logits.is_some())
        });
        let cold = self.ram.matched(ids, |n, v| {
            usable(gpu_only, v.gpu_only, n == ids.len(), v.logits.is_some())
        });
        (hot.unwrap_or_default(), cold.unwrap_or_default())
    }

    pub fn start(
        &mut self,
        model: &mut Engine,
        ids: &[u32],
        gpu_only: bool,
    ) -> Result<(State, usize, Option<Scores>)> {
        // Count only the selected entry as a hit. For ties use the
        // device tier, which needs no transfer and reuses live pages.
        let (hot, cold) = self.matches(ids, gpu_only);
        if cold > hot
            && let Some((n, s)) = self.ram.longest_where(ids, |n, _| n == cold)
            && model.reserve(s.state.restore_bytes() + (160 << 20))?
        {
            let state = model.restore(&s.state)?;
            self.restored += 1;
            return Ok((
                state,
                n,
                if n == ids.len() {
                    s.logits.clone()
                } else {
                    None
                },
            ));
        }
        if let Some((n, s)) = self.gpu.longest_where(ids, |n, _| n == hot) {
            Ok((
                model.snapshot(&s.state)?,
                n,
                if n == ids.len() {
                    s.logits.clone()
                } else {
                    None
                },
            ))
        } else {
            Ok((model.state()?, 0, None))
        }
    }

    fn store(&mut self, model: &Engine, ids: &[u32], kind: Boundary, old: Saved) -> bool {
        let size = old.archive_size();
        if !self.ram.fits(ids, size)
            || self
                .ram
                .matched(ids, |n, s| {
                    n == ids.len()
                        && (s.gpu_only, s.logits.is_some()) >= (old.gpu_only, old.logits.is_some())
                })
                .is_some()
        {
            return false;
        }
        let state = match model.archive(&old.state) {
            Ok(saved) => saved,
            Err(e) => {
                // This cache is optional. Do not retry an unavailable
                // pinned allocation on every subsequent eviction.
                eprintln!("disabling host prefix cache after failure to archive state: {e}");
                self.ram = PrefixCache::new(0, 0);
                return false;
            }
        };
        let saved = Backup {
            gpu_only: old.gpu_only,
            state,
            logits: old.logits,
        };
        let kept = self.ram.insert_if(ids, kind, size, saved, |a, b| {
            (a.gpu_only, a.logits.is_some()) < (b.gpu_only, b.logits.is_some())
        });
        self.stored += usize::from(kept);
        kept
    }
    pub fn remember(&mut self, model: &Engine, ids: &[u32], kind: Boundary, new: Saved) -> bool {
        let size = new.size();
        if !self.gpu.fits(ids, size) {
            return self.ram.enabled() && self.store(model, ids, kind, new);
        }
        let mut retired = vec![];
        let spill = self.ram.enabled();
        let kept = self.gpu.insert_evicting(
            ids,
            kind,
            size,
            new,
            |old, new| (old.gpu_only, old.logits.is_some()) < (new.gpu_only, new.logits.is_some()),
            |key, b, state| {
                if spill {
                    retired.push((key, b, state))
                }
            },
        );
        for (key, b, state) in retired {
            self.store(model, &key, b, state);
        }
        kept
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn seeded_requests_require_gpu_history_and_exact_hits_require_scores() {
        use super::usable;
        assert!(!usable(true, false, false, true));
        assert!(!usable(true, false, true, true));
        assert!(usable(false, false, true, true));
        assert!(usable(false, true, true, true));
        assert!(!usable(true, true, true, false));
        assert!(!usable(false, true, true, false));
        assert!(usable(true, true, false, false));
        assert!(usable(true, true, true, true));
    }
}
