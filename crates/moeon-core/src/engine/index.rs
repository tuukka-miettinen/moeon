//! Exact selection of the top 2,048 positions for sparse attention.
//! For a mixed batch each row uses its own page table and causal limit.
//! Long sequences can use separate bounded searches inside that batch.
use super::{D, Mqa, Pass, Read, Result, index_selector};

// Below this size the extra projections and buffers usually cost more
// than waiting for the end of the sparse layer. A 16K append to a 64K
// history qualifies, as does a 1K append near the end of a 1M window.
pub(super) fn long_search(count: usize, time: usize) -> bool {
    count.saturating_mul(time) >= 1 << 30
}

/// A yielding search owns a table of completed rows, packed inputs
/// and four gates per query. Everything else may be overwritten.
pub(super) fn search_bytes(count: usize, time: usize) -> usize {
    (count * (2048 + 512 + 128 + 4) + (time - count) * 64) * 4
}

pub(super) struct Search<'a> {
    pub top: u64,
    pub first: usize,
    pub interrupt: Option<&'a mut dyn super::BetweenLayers>,
}

impl Search<'_> {
    pub(super) fn pause(&mut self, done: usize, count: usize, visible: usize) -> bool {
        done < count
            && (done - self.first) * visible >= 128 << 20
            && self.interrupt.as_mut().is_some_and(|h| h.ready())
    }
}

struct Packed {
    queries: u64,
    keys: u64,
    // Nonzero when only the old keys are in the compact buffer.
    current: u64,
    // Prefix of the otherwise free score arena occupied by cached keys.
    key_words: usize,
}

const LONG: usize = 128 * 1024;
const SHARDS: usize = 8;
const SHARD_WORDS: usize = SHARDS * 2048;
pub(super) const GATHER_WORDS: usize = 2048 * 512 * moeon_hip::KV_BYTES / 4;

// An edit can touch far fewer bytes than a full layer of host pages.
// Only gather when every spilled index is local and all selected vectors
// fit alongside the packed attention probabilities in one stripe.
pub(super) fn prefer_gather(n: usize, words: usize, pages: usize) -> bool {
    let want = n * GATHER_WORDS;
    let layer = pages * crate::state::PAGE_BYTES / 8;
    pages > 0 && n > 16 && (n < 32 || want * 4 <= layer) && want + n * 16 * 2048 <= words
}

// Cached decode groups queries only for a single conversation.
// A mixed decode uses each row's own sequence and offset.
fn cached_scores(rows: usize, time: usize, single: bool) -> (&'static str, usize, usize) {
    debug_assert!((1..=16).contains(&rows));
    if single && rows > 1 {
        ("index_verify", time.div_ceil(64), 1)
    } else {
        ("index_decode", time.div_ceil(32), rows)
    }
}

fn selection_words(time: usize) -> usize {
    time + if time > LONG { SHARD_WORDS } else { 0 }
}

fn shard_kernel(visible: usize) -> &'static str {
    debug_assert!((LONG + 1..=crate::state::MAX_CONTEXT).contains(&visible));
    match visible {
        ..=262144 => "index_shard32",
        262145..=524288 => "index_shard64",
        _ => "index_shard128",
    }
}

impl Pass<'_> {
    /// Build just the index from the unmodified residuals. The regular
    /// layer will append KV, route and update the streams exactly once.
    /// At a stripe boundary all live inputs are in the search buffer.
    pub(super) fn search_before_layer(
        &self,
        read: &Read,
        m: &Mqa,
        search: Search<'_>,
    ) -> Result<usize> {
        debug_assert!(self.attention_tiles().is_some() && self.seq == 1);
        if search.first != 0 {
            let space = self.scratch.mqa.prefill_space(self.count);
            return self.select_keys(m, space.scores, space.score_words, 0, search);
        }
        self.read(read)?;
        let idx = self.scratch.mqa.idx;
        self.mat(&m.key, self.scratch.x, idx, D, 128)?;
        self.run(
            "center_index",
            self.count,
            1,
            &[idx, m.kn.addr(), m.kb.addr(), idx],
            &[],
        )?;
        self.search_index(m, false, search)
    }

    /// Gather the chosen key/value pairs once before the heads reuse
    /// them. A short query from a different lane may still be dense.
    pub(super) fn gather_spilled(&self, m: &Mqa) -> Result<()> {
        let mq = &self.scratch.mqa;
        let stripe = mq.score_words / GATHER_WORDS;
        let (key, groups) = if self.count <= 3 {
            ("attend_two_gathered", 8)
        } else {
            ("attend_four_gathered", 4)
        };
        debug_assert_eq!(mq.scores % 16, 0);
        for start in (0..self.count).step_by(stripe) {
            let n = stripe.min(self.count - start);
            let offset = |width: usize| (4 * start * width) as u64;
            let rows = self.tables.rows + offset(2);
            self.run(
                "attend_gather",
                2048 / 8,
                n,
                &[
                    self.tables.seq,
                    rows,
                    self.b.y.addr() + offset(2048),
                    mq.scores,
                ],
                &[m.index],
            )?;
            self.run(
                key,
                groups * 16,
                n,
                &[
                    self.tables.seq,
                    rows,
                    mq.q + offset(4096),
                    self.b.partials.addr(),
                    mq.scores,
                    self.scratch.x + offset(4096),
                    self.b.route_flag.addr(),
                ],
                &[m.index],
            )?;
        }
        Ok(())
    }

    fn packed_index(&self, scores: u64, words: usize) -> Option<Packed> {
        if !self.use_tiles
            || self.seq != 1
            || (self.count < 256 && (self.count <= 16 || self.time < LONG || moeon_hip::FP32))
        {
            return None;
        }
        // x is dead after the index projections. The usual layout puts
        // packed queries and FP32 keys below the live attention queries.
        let x = self.scratch.x;
        if let Some(keys) = self.scratch.index_keys(self.count, self.time) {
            return Some(Packed {
                queries: x,
                keys,
                current: 0,
                key_words: 0,
            });
        }
        // For long histories keep the cached FP16 keys in x and move
        // the FP32 queries and current keys past the output in y. Never
        // overwrite an expert pair lent from the end of that workspace.
        const _: () = assert!(2048 + 512 + 128 <= D);
        let history = self.time - self.count;
        if moeon_hip::FP32 || self.count > self.b.safe_y_rows() {
            return None;
        }
        let needed = 64 * history; // 128 FP16 values per position
        let (keys, key_words) = if x + (4 * needed) as u64 <= self.scratch.mqa.q {
            (x, 0)
        } else if needed + 10 * selection_words(self.time) <= words {
            // Short follow-ups leave space in the score arena even when
            // x is much too small for a long history. Keep one full tile
            // of ten queries and its selection workspace free.
            (scores, needed)
        } else {
            return None;
        };
        let queries = self.b.y.addr() + (4 * 2048 * self.count) as u64;
        Some(Packed {
            queries,
            keys,
            key_words,
            current: queries + (4 * 512 * self.count) as u64,
        })
    }

    pub(super) fn select_keys(
        &self,
        m: &Mqa,
        scores: u64,
        words: usize,
        fresh: u64,
        mut search: Search<'_>,
    ) -> Result<usize> {
        // Preserve the packed projection, expert tiles and value pass.
        // Only the search uses a separate cutoff per long sequence.
        // Adjacent short requests still run together in the usual path.
        if super::screen::large_enough(self.count, self.time)
            && self.use_tiles
            && !moeon_hip::FP32
            && self.count <= self.b.safe_y_rows()
        {
            for sequence in 0..self.seq {
                let Some(done) =
                    self.screen_keys(m, scores, words, fresh, &mut search, sequence)?
                else {
                    continue;
                };
                if self.seq == 1 {
                    return Ok(done);
                }
                let (begin, n, _) = self.tables.segment(sequence);
                debug_assert!(search.interrupt.is_none() && done == n);
                // This search wrote only its own slice of top. Fill the
                // preceding gap with the ordinary exact scorer before
                // advancing past both ranges.
                if search.first < begin {
                    self.remaining_keys(m, scores, words, fresh, &mut search, begin)?;
                }
                search.first = begin + n;
            }
        }
        if search.first == self.count {
            return Ok(self.count);
        }
        self.remaining_keys(m, scores, words, fresh, &mut search, self.count)
    }

    fn remaining_keys(
        &self,
        m: &Mqa,
        scores: u64,
        words: usize,
        fresh: u64,
        search: &mut Search<'_>,
        end: usize,
    ) -> Result<usize> {
        let mq = &self.scratch.mqa;
        // Save the inputs once for all stripes. The history is already
        // rounded to FP16. Keep the new rows and the gates at FP32.
        let mut projection = mq.proj;
        let packed = if search.interrupt.is_some() {
            debug_assert_eq!(self.seq, 1);
            let queries = search.top + (4 * self.count * 2048) as u64;
            let current = queries + (4 * self.count * 512) as u64;
            let keys = current + (4 * self.count * 128) as u64;
            projection = keys + (4 * (self.time - self.count) * 64) as u64;
            if search.first == 0 {
                // SAFETY: both ranges hold count*4 FP32 gates and the
                // persistent search buffer outlives the compute stream.
                unsafe {
                    self.d
                        .stream
                        .copy(projection, mq.proj, self.count * 4 * 4)?;
                }
            }
            Some(Packed {
                queries,
                keys,
                current,
                key_words: 0,
            })
        } else {
            self.packed_index(scores, words)
        };
        let occupied = packed.as_ref().map_or(0, |p| p.key_words);
        let scores = scores + (4 * occupied) as u64;
        let words = words - occupied;
        if search.first == 0
            && let Some(p) = &packed
        {
            self.run(
                if p.current == 0 {
                    "index_pack"
                } else if self.tables.index_offset != 0 {
                    "index_pack_compact_live"
                } else {
                    "index_pack_compact"
                },
                self.time.div_ceil(8),
                1,
                &[
                    self.tables.seq,
                    mq.query,
                    p.queries,
                    p.keys,
                    fresh,
                    p.current,
                    self.tables.index_offset,
                ],
                &[m.index, self.count, self.time],
            )?;
        }
        // The score arena also holds the positions from each shard.
        // With space for only the scores of a single query, fall back
        // to the single-group selector below.
        anyhow::ensure!(words >= self.time, "sparse row exceeds score workspace");
        let mut stripe = if self.use_tiles {
            (words / selection_words(self.time)).max(1)
        } else {
            words / self.time
        };
        if self.b.quiet_wait {
            stripe = stripe.min((64 << 20) / self.time);
        }
        if packed.is_some() && self.time >= LONG && stripe < self.count && stripe >= 10 {
            stripe -= stripe % 10;
        }
        for start in (search.first..end).step_by(stripe) {
            let n = stripe.min(end - start);
            let offset = |width: usize| (4 * width * start) as u64;
            let rows = self.tables.rows + offset(2);
            let visible = if self.seq == 1 {
                self.time - self.count + start + n
            } else {
                self.time
            };
            if let Some(p) = &packed {
                let history = self.time - self.count;
                self.run(
                    if p.current == 0 {
                        "index_packed"
                    } else {
                        "index_packed_compact"
                    },
                    visible.div_ceil(48),
                    n.div_ceil(10),
                    &[
                        p.queries + offset(512),
                        p.keys,
                        projection + offset(4),
                        scores,
                        p.current,
                    ],
                    &[history + start, n, self.time, history],
                )?;
            } else if self.seq > 1
                && self.time >= LONG
                && self.count > 16
                && n >= 4
                && self.use_tiles
                && !moeon_hip::FP32
            {
                self.score_segments(m.index, fresh, scores, start..start + n)?;
            } else {
                // A stripe can start mid-page. Consecutive rows from one
                // conversation can share loads across adjacent queries.
                let (kernel, grid, groups) =
                    if self.use_tiles && !moeon_hip::FP32 && self.count <= 16 && fresh == 0 {
                        cached_scores(n, visible, self.seq == 1)
                    } else {
                        let many = self.use_tiles
                            && self.seq == 1
                            && (n >= 4 || (n >= 2 && visible >= LONG));
                        let grid = self.time.div_ceil(if many { 16 } else { 8 }).min(1024);
                        let name = match (many, self.tables.index_offset != 0) {
                            (true, false) => "index_pair_keys",
                            (false, false) => "index_scores",
                            (true, true) => "index_pair_live",
                            (false, true) => "index_scores_live",
                        };
                        (name, grid, if many { n.div_ceil(12) } else { n })
                    };
                self.run(
                    kernel,
                    grid,
                    groups,
                    &[
                        self.tables.seq,
                        rows,
                        mq.query + offset(512),
                        mq.proj + offset(4),
                        scores,
                        fresh,
                        self.tables.index_offset,
                    ],
                    &[m.index, grid, self.time, n],
                )?;
            }
            if self.count <= 2048 && n * visible >= 8 * 1024 * 1024 {
                self.pace(true)?;
            }
            let top = search.top + offset(2048);
            // Stripes early in a long prompt can still fit a whole
            // causal row into one workgroup without any scratch IDs.
            if self.use_tiles && visible > LONG && n * selection_words(self.time) <= words {
                let aux = scores + (4 * n * self.time) as u64;
                let ptrs = [self.tables.seq, rows, scores, top, aux];
                self.run(shard_kernel(visible), SHARDS, n, &ptrs, &[self.time])?;
                self.run("index_shard_merge", n, 1, &ptrs, &[self.time])?;
            } else {
                self.run(
                    if self.use_tiles {
                        index_selector(n, visible)
                    } else {
                        "index_choose"
                    },
                    n,
                    1,
                    &[self.tables.seq, rows, scores, top],
                    &[self.time],
                )?;
            }
            // Make progress even if staging and projecting the inputs
            // already took a full turn. Finish the current stripe first.
            let done = start + n;
            if search.pause(done, self.count, visible) {
                return Ok(done);
            }
        }
        Ok(end)
    }

    // Adjacent queries in the same conversation can reuse index keys.
    // The pair kernels take a single history, so clip each group to
    // both the score stripe and the boundary of that conversation.
    fn score_segments(
        &self,
        layer: usize,
        fresh: u64,
        scores: u64,
        stripe: std::ops::Range<usize>,
    ) -> Result<()> {
        let mq = &self.scratch.mqa;
        for sequence in 0..self.seq {
            let Some((rows, visible)) = self.tables.sparse_segment(sequence, &stripe) else {
                continue;
            };
            let start = rows.start;
            let n = rows.len();
            let grid = visible.div_ceil(16).min(1024);
            let offset = |width: usize| (4 * start * width) as u64;
            // Keep the score stride of the whole batch for selection.
            self.run(
                if self.tables.index_offset != 0 {
                    "index_pair_live"
                } else {
                    "index_pair_keys"
                },
                grid,
                n.div_ceil(12),
                &[
                    self.tables.seq,
                    self.tables.rows + offset(2),
                    mq.query + offset(512),
                    mq.proj + offset(4),
                    scores + (4 * self.time * (start - stripe.start)) as u64,
                    fresh,
                    self.tables.index_offset,
                ],
                &[layer, grid, self.time, n],
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_single_history_can_reuse_keys() {
        assert_eq!(cached_scores(1, 2049, true), ("index_decode", 65, 1));
        assert_eq!(cached_scores(8, 262145, false), ("index_decode", 8193, 8));
        assert_eq!(cached_scores(3, 262145, true), ("index_verify", 4097, 1));
        assert_eq!(cached_scores(16, 1048576, true), ("index_verify", 16384, 1));
    }

    #[test]
    fn long_rows_reserve_one_list_per_shard() {
        assert_eq!(selection_words(LONG), LONG);
        let mut first = LONG + 1;
        for items in [32, 64, 128] {
            let last = SHARDS * 1024 * items;
            for visible in [first, last - 1, last] {
                assert_eq!(shard_kernel(visible), format!("index_shard{items}"));
                assert_eq!(selection_words(visible), visible + 8 * 2048);
            }
            first = last + 1;
        }
        assert_eq!(first - 1, crate::state::MAX_CONTEXT);
    }

    #[test]
    fn stripe_interrupts_only_need_storage_for_very_long_searches() {
        use crate::state::MAX_CONTEXT;
        assert!(!long_search(16_384, 16_384));
        assert!(!long_search(16, MAX_CONTEXT));
        assert!(long_search(16_384, 65_536));
        assert!(long_search(1024, MAX_CONTEXT));
        let (count, time) = (16_384, MAX_CONTEXT);
        let bytes = search_bytes(count, time);
        assert_eq!(
            bytes,
            count * (2048 + 512 + 128 + 4) * 4 + (time - count) * 128 * 2
        );
    }

    #[test]
    fn full_window_edit_fits_the_shared_workspace() {
        use super::super::scratch::Scratch;
        if moeon_hip::FP32 {
            return;
        }
        // The AM4 profile lends all but a 4K scratch arena to the
        // expert cache between turns. Both temporary layouts must
        // fit separately without touching those weights.
        let context = 1 << 20;
        let n = 258;
        let arena = Scratch::new(0, Scratch::bytes(4096, context), n);
        let words = arena.mqa.prefill_space(n).score_words;
        assert!(64 * (context - n) + 10 * selection_words(context) <= words);
        assert!(prefer_gather(n, words, 2912));
    }

    #[test]
    fn gather_accounts_for_scores_as_well_as_kv() {
        let n = 257;
        let words = n * (GATHER_WORDS + 16 * 2048);
        assert!(prefer_gather(n, words, 2912));
        assert!(!prefer_gather(n, words - 1, 2912));
        assert!(!prefer_gather(n, words, 512));
        assert!(!prefer_gather(16, words, 2912));
        assert!(!prefer_gather(17, words, 0));
        assert!(prefer_gather(17, words, 16));
    }
}
