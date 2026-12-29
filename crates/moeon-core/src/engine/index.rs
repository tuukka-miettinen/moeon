//! Exact selection of the top 2,048 positions for sparse attention.
//! Pack a single prompt's keys once. Multiple conversations use the page
//! tables directly, with per-query causal limits.
use super::{D, Mqa, Pass, Result, index_selector};

struct Packed {
    queries: u64,
    keys: u64,
    // Nonzero when only the old keys are in the compact buffer.
    current: u64,
}

const PART: usize = 32 * 256;
const LONG: usize = 128 * 1024;
const MAX_SPLIT: usize = 24;
pub(super) const GATHER_WORDS: usize = 2048 * 512 * moeon_hip::KV_BYTES / 4;

fn part_words(time: usize) -> usize {
    2 + time.div_ceil(PART) * 256
}

impl Pass<'_> {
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

    fn packed_index(&self) -> Option<Packed> {
        if !self.use_tiles || self.seq != 1 || self.count < 256 {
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
            });
        }
        // For long histories keep the cached FP16 keys in x and move
        // the FP32 queries and current keys past the output in y. Never
        // overwrite an expert pair lent from the end of that workspace.
        const _: () = assert!(2048 + 512 + 128 <= D);
        let history = self.time - self.count;
        if moeon_hip::FP32
            || self.count > self.b.safe_y_rows()
            || x + (2 * 128 * history) as u64 > self.scratch.mqa.q
        {
            return None;
        }
        let queries = self.b.y.addr() + (4 * 2048 * self.count) as u64;
        Some(Packed {
            queries,
            keys: x,
            current: queries + (4 * 512 * self.count) as u64,
        })
    }

    pub(super) fn select_keys(&self, m: &Mqa, scores: u64, words: usize, fresh: u64) -> Result<()> {
        let mq = &self.scratch.mqa;
        let packed = self.packed_index();
        if let Some(p) = &packed {
            self.run(
                if p.current == 0 {
                    "index_pack"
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
                ],
                &[m.index, self.count, self.time],
            )?;
        }
        // Score scratch also holds the histogram and lane offsets for
        // parallel selection. A small workspace can always fall back to
        // the single-group selector, even for one full-context row.
        let mut stripe = words / self.time;
        if self.b.quiet_wait {
            stripe = stripe.min((64 << 20) / self.time);
        }
        if self.use_tiles && self.time >= LONG && stripe.min(self.count) <= MAX_SPLIT {
            stripe = stripe.min((words / (self.time + part_words(self.time))).max(1));
        }
        if packed.is_some() && self.time >= LONG && stripe < self.count && stripe >= 10 {
            stripe -= stripe % 10;
        }
        for start in (0..self.count).step_by(stripe) {
            let n = stripe.min(self.count - start);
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
                        mq.proj + offset(4),
                        scores,
                        p.current,
                    ],
                    &[history + start, n, self.time, history],
                )?;
            } else {
                // A stripe can start mid-page. Consecutive rows from one
                // conversation can share loads across adjacent queries.
                let many =
                    self.use_tiles && self.seq == 1 && (n >= 4 || (n >= 2 && visible >= LONG));
                let grid = self.time.div_ceil(if many { 16 } else { 8 }).min(1024);
                self.run(
                    match (many, self.tables.index_offset != 0) {
                        (true, false) => "index_pair_keys",
                        (false, false) => "index_scores",
                        (true, true) => "index_pair_live",
                        (false, true) => "index_scores_live",
                    },
                    grid,
                    if many { n.div_ceil(12) } else { n },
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
            let top = self.b.y.addr() + offset(2048);
            if self.use_tiles
                && visible >= LONG
                && n <= MAX_SPLIT
                && n * (self.time + part_words(visible)) <= words
            {
                let parts = visible.div_ceil(PART);
                let aux = scores + (4 * n * self.time) as u64;
                let ptrs = [self.tables.seq, rows, scores, top, aux];
                for byte in 0..4 {
                    let dims = [self.time, parts, byte];
                    self.run("index_long_bins", parts, n, &ptrs, &dims)?;
                    self.run("index_long_threshold", n, 1, &ptrs, &dims)?;
                }
                let dims = [self.time, parts];
                self.run("index_long_counts", parts, n, &ptrs, &dims)?;
                self.run("index_long_offsets", n, 1, &ptrs, &dims)?;
                self.run("index_long_emit", parts, n, &ptrs, &dims)?;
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
        }
        Ok(())
    }
}
