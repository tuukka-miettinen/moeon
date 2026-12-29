//! Scratch lifetimes on the compute stream, in order within a routed layer.
//!
//! | Phase | Simultaneously live in this allocation | Separate y rows |
//! | --- | --- | --- |
//! | Route | x, router scores and packed router inputs | unused |
//! | GDP | x, one stripe of raw, filtered and gate | packed input |
//! | MQA | x, q, KV or index query, projection, score stripe, KV residuals | normalized query, then top positions |
//! | Shared FFN | x, packed up projection or one FP32 stripe | down projection |
//! | Experts | all ranked outputs, up stripe, packed inputs or partials | shared result |
//! | Expand | x (replaces ranked outputs after combine) | shared result |
//!
//! Residual streams, latent routes and transfer descriptors span phases and
//! live outside this allocation. No transfer stream writes live scratch.

use super::{D, GDP_WIDTH, SHORT_ROWS};
use moeon_router::{EXPANDED, LATENT, SELECT};

const GDP_STRIPE: usize = 3072;
const GDP_FULL: usize = 4096;
// Every striped pass uses the long or reference recurrence. The short
// kernel does not need to clip its per-sequence bounds.
const _: () = assert!(GDP_FULL >= 512 * crate::state::MAX_SEQUENCES);
const GATE: usize = 1536;
const MQA_WIDTH: usize = 4096;
const MQA_KV: usize = 256 + 256 + 128;
const MQA_PROJ: usize = 4;
const MQA_PREFIX: usize = 2 * MQA_WIDTH + MQA_KV + MQA_PROJ;
const OUTPUTS: usize = SELECT * LATENT;
const DENSE: usize = 12288;
const DENSE_STRIPE: usize = 8192;
const PANEL_ALIGNMENT: usize = 96;
const MAX_ACTIVATIONS: usize = 16384;

// Stripes keep the 4K path intact. Balance larger inputs so the final
// projection also uses matrix tiles. A panel boundary must be a multiple
// of both 32 and 48 rows, even when the last panel needs zero padding.
fn stripe(rows: usize, full: usize, cap: usize) -> usize {
    if rows <= full {
        rows
    } else {
        rows.div_ceil(rows.div_ceil(cap))
            .next_multiple_of(PANEL_ALIGNMENT)
    }
}

pub(super) struct Scratch {
    // After FFN, x becomes the destination for ranked expert outputs.
    pub x: u64,
    // After D inputs per token: router scores, FFN up rows, or draft pairs.
    pub temp: u64,
    pub dense_rows: usize,
    pub gdp: GdpRows,
    pub mqa: MqaRows,
    pub experts: ExpertRows,
}

pub(super) struct GdpRows {
    pub rows: usize,
    pub raw: u64,
    pub filtered: u64,
    pub gate: u64,
}

pub(super) struct MqaRows {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub idx: u64,
    pub query: u64,
    pub proj: u64,
    pub scores: u64,
    pub score_words: usize,
}

#[derive(Clone, Copy)]
pub(super) struct TiledMqa {
    pub scores: u64,
    pub score_words: usize,
    pub residuals: u64,
}

impl MqaRows {
    // At the end of the score arena, allow 256 FP16 key residuals
    // and 256 FP16 value residuals per input. Slot zero supplies zeros
    // for older positions.
    pub fn prefill_space(&self, n: usize) -> TiledMqa {
        debug_assert!(n > 16);
        let words = self.score_words - 256 * (n + 1);
        // Both packed probabilities and KV residuals are read as 16
        // halves at a time. An odd row count or batch limit can put
        // either end of the arena between 32-byte fragment boundaries.
        let scores = self.scores.next_multiple_of(32);
        let residuals = (self.scores + (4 * words) as u64) & !31;
        TiledMqa {
            scores,
            score_words: ((residuals - scores) / 4) as usize,
            residuals,
        }
    }
}

pub(super) struct ExpertRows {
    pub raw: u64,
    pub capacity: usize,
    pub auxiliary: u64,
}

impl Scratch {
    // The full input and each FFN stripe end on a whole wave tile.
    // A pair of half fragments takes the same space as one FP32.
    pub fn split_ffn_mid(&self, n: usize) -> u64 {
        self.x + (4 * D * n.next_multiple_of(super::FFN_TILE_ROWS)) as u64
    }

    // All terms grow monotonically. A prefix sized for N rows is enough
    // for every pass up to N, including an independent draft invocation.
    pub fn bytes(n: usize, context: usize) -> usize {
        let gdp = |rows: usize, chunk: usize| D * rows + (2 * GDP_WIDTH + GATE) * chunk;
        let delta = gdp(n.min(GDP_FULL), n.min(GDP_FULL)).max(gdp(n, n.min(GDP_STRIPE)));
        let scores = (n.min(SHORT_ROWS) * context).max((n * 4096).min(16 << 20));
        let mqa = n * MQA_PREFIX + scores.max(16 * 2048);
        let dense = D * n + n.min(DENSE_STRIPE) * DENSE;
        let draft = n * 3 * D;
        // For column reductions each of 16 rows may need ten 8-way
        // partials. Longer inputs use it for the FP16 gathers and,
        // on the compensated path, their residuals.
        let small = n.min(16) * SELECT * (LATENT + EXPANDED + 8 * LATENT);
        let experts = n * OUTPUTS + (n * SELECT).min(8192) * (EXPANDED + LATENT);
        4 * delta.max(mqa).max(dense).max(draft).max(small).max(experts)
    }

    // After normalization and projection, the space below the live
    // attention queries can hold 512 floats per index query followed
    // by 128 floats per key. A long history may not fit.
    pub fn index_keys(&self, n: usize, history: usize) -> Option<u64> {
        let keys = self.x + (4 * 512 * n) as u64;
        (keys + (4 * 128 * history) as u64 <= self.mqa.q).then_some(keys)
    }

    pub fn new(base: u64, bytes: usize, n: usize) -> Self {
        let words = bytes / 4;
        let at = |i: usize| {
            assert!(i <= words);
            base + (4 * i) as u64
        };
        let rows = stripe(n, GDP_FULL, GDP_STRIPE);
        let raw = D * n;
        let filtered = raw + rows * GDP_WIDTH;
        let gate = filtered + rows * GDP_WIDTH;
        assert!(gate + GATE * rows <= words);
        let q = MQA_WIDTH * n;
        let k = 2 * q;
        let proj = k + MQA_KV * n;
        let scores = proj + MQA_PROJ * n;
        let dense_rows = stripe(
            n,
            DENSE_STRIPE,
            DENSE_STRIPE / PANEL_ALIGNMENT * PANEL_ALIGNMENT,
        );
        assert!(raw + dense_rows * DENSE <= words);
        assert!(3 * D * n <= words);
        let outputs = OUTPUTS * n;
        let available = words - outputs;
        let capacity = if n <= 16 {
            assert!(SELECT * n * (EXPANDED + 8 * LATENT) <= available);
            SELECT * n
        } else {
            // An FP32 row holds either two ordinary FP16 rows or
            // one row with a residual. Both use the same ratio of
            // gathered inputs to expanded activations.
            (available / (EXPANDED + LATENT)).min(MAX_ACTIVATIONS)
        };
        assert!(capacity > 0 && (n < 64 || capacity >= 64));
        Self {
            x: base,
            temp: at(raw),
            dense_rows,
            gdp: GdpRows {
                rows,
                raw: at(raw),
                filtered: at(filtered),
                gate: at(gate),
            },
            mqa: MqaRows {
                q: at(q),
                k: at(k),
                v: at(k + 256 * n),
                idx: at(k + 512 * n),
                // Reuse k and v only. The normalized index keys at idx
                // still feed selection for the current batch.
                query: at(k),
                proj: at(proj),
                scores: at(scores),
                score_words: words - scores,
            },
            experts: ExpertRows {
                raw: at(outputs),
                capacity,
                auxiliary: at(outputs + capacity * EXPANDED),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::MAX_CONTEXT;

    #[test]
    fn bounded_arenas_cover_all_supported_batch_sizes() {
        let base = 1 << 32;
        for context in [1, 65536, MAX_CONTEXT] {
            let mut last = 0;
            for n in 1..=16384 {
                let bytes = Scratch::bytes(n, context);
                assert!(bytes >= last, "non-monotone allocation at {n}");
                last = bytes;
                let s = Scratch::new(base, bytes, n);
                let end = base + bytes as u64;
                let next = |start: u64, words: usize| start + (4 * words) as u64;
                let g = &s.gdp;
                assert_eq!(next(s.x, D * n), g.raw);
                assert_eq!(next(g.raw, g.rows * GDP_WIDTH), g.filtered);
                assert_eq!(next(g.filtered, g.rows * GDP_WIDTH), g.gate);
                assert!(next(g.gate, g.rows * GATE) <= end);
                assert!(next(s.temp, 2 * D * n) <= end);
                if n >= 256 {
                    let router = 512 * n + D * (512 + n.next_multiple_of(4));
                    assert!(next(s.temp, router) <= end);
                }
                assert!(next(s.temp, DENSE * s.dense_rows) <= end);
                assert!(next(s.temp, 4096 * n) <= end);
                if n >= 2048 {
                    // The packed FFN stores all rows through the final
                    // tile. A dense activation is the widest case.
                    assert!(next(s.temp, DENSE / 2 * n.next_multiple_of(32)) <= end);
                    let mid = s.split_ffn_mid(n);
                    assert_eq!(mid, next(s.x, D * n.next_multiple_of(32)));
                    assert!(next(mid, 4096 * n.next_multiple_of(32)) <= end);
                    assert!(next(mid, DENSE * s.dense_rows.next_multiple_of(32)) <= end);
                    if s.dense_rows < n {
                        assert!(s.dense_rows.is_multiple_of(32));
                    }
                }
                let m = &s.mqa;
                assert_eq!(next(s.x, MQA_WIDTH * n), m.q);
                let key_words = 128;
                let history = (MQA_WIDTH - 512) * n / key_words;
                let keys = s.index_keys(n, history).unwrap();
                assert_eq!(keys, next(s.x, 512 * n));
                assert_eq!(next(keys, key_words * history), m.q);
                assert!(s.index_keys(n, history + 1).is_none());
                assert_eq!(next(m.q, MQA_WIDTH * n), m.k);
                assert_eq!(next(m.k, 256 * n), m.v);
                assert_eq!(next(m.v, 256 * n), m.idx);
                assert_eq!(next(m.idx, 128 * n), m.proj);
                assert_eq!(next(m.query, 512 * n), m.idx);
                assert_eq!(next(m.proj, 4 * n), m.scores);
                assert!(m.score_words >= (n.min(8) * context).max(16 * 2048));
                assert_eq!(next(m.scores, m.score_words), end);
                if n > 16 {
                    let tiles = m.prefill_space(n);
                    // Both a full index row and a full softmax row must fit.
                    assert!(tiles.score_words >= context.max(16 * 2048));
                    assert!(tiles.scores >= m.scores && tiles.scores - m.scores < 32);
                    assert!(tiles.scores.is_multiple_of(32));
                    assert_eq!(next(tiles.scores, tiles.score_words), tiles.residuals);
                    assert!(tiles.residuals.is_multiple_of(32));
                    let used = next(tiles.residuals, 256 * (n + 1));
                    assert!(used <= end && end - used < 32);
                }
                let e = &s.experts;
                if n >= 64 {
                    // A group of 64 routes always fits, even with an
                    // FP16 residual for each input and activation.
                    assert!(e.capacity >= 64);
                }
                assert_eq!(next(s.x, n * OUTPUTS), e.raw);
                assert_eq!(next(e.raw, e.capacity * EXPANDED), e.auxiliary);
                assert!(
                    next(
                        e.auxiliary,
                        e.capacity * LATENT * if n <= 16 { 8 } else { 1 }
                    ) <= end
                );
                for addr in [
                    g.raw,
                    g.filtered,
                    g.gate,
                    m.q,
                    m.k,
                    m.query,
                    e.raw,
                    e.auxiliary,
                ] {
                    assert!(addr.is_multiple_of(32));
                }
            }
        }
        assert!(Scratch::bytes(16384, MAX_CONTEXT) <= 640 << 20);
    }

    #[test]
    fn stripe_tails_preserve_panel_padding_and_future_inputs() {
        for n in 320..=16384 {
            let s = Scratch::new(0, Scratch::bytes(n, MAX_CONTEXT), n);
            let padded = n.next_multiple_of(96);
            assert!(2 * padded * D <= 4 * n * D);
            for rows in [s.gdp.rows, s.dense_rows] {
                for start in (0..n).step_by(rows) {
                    let count = rows.min(n - start);
                    assert!(start.is_multiple_of(96));
                    assert!(count >= 320);
                    assert!(start + count.next_multiple_of(96) <= padded);
                    assert!((start + count) * GATE <= (start + count) * D);
                }
            }
        }
    }
}
