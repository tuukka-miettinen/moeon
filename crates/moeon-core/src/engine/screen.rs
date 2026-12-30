//! Filter history only when the exact 2,048th score can be certified.
//! Each eligible sequence pays once to quantize its keys. Use the
//! original projections and global row descriptors for FP32 retries.
use super::{
    D, Mqa, Pass, Result,
    index::{Search, search_bytes},
};

const MQA_WIDTH: usize = 4096;
const TILE: usize = 16;
const MAX_STRIPE: usize = 32;
const CHUNK: usize = 32_768;
const RETRY: usize = 8;
const GRID: usize = 160;
// The status area has one invalid-input flag per layer and three
// words per query (cutoff, candidate count and a certificate flag).
const ROW_STATUS: usize = 3;

struct Layout {
    width: usize,
    stripe: usize,
    // Prefix of the score arena borrowed for short extensions.
    reserved: usize,
    // Word offsets above the packed queries. Output positions and
    // history keys have their own storage.
    gates: usize,
    scales: usize,
    status: usize,
}

impl Layout {
    fn fit(rows: usize, time: usize, words: usize) -> Option<Self> {
        // Each query uses 8192 sample estimates, one bit per key, one
        // prefix per 128 positions, 32768 ids and as many exact scores.
        // On a retry the original FP32 scores overwrite all of these.
        let width = time.next_multiple_of(CHUNK);
        let row_words = 4096 + width / 32 + width / 128 + 2 * CHUNK;
        // Each 128-dimensional vector takes 32 words. Query metadata
        // uses six float4s per token and key metadata one per key.
        let padded = rows.next_multiple_of(TILE);
        let gates = padded * 128;
        let scales = gates + padded * 24;
        let status = scales + width * 4;
        let metadata = status + 1 + ROW_STATUS * MAX_STRIPE;
        // A yielding search stores the entire filter in the space
        // normally reserved for the FP16 history, after saving its FP32
        // inputs. A regular pass uses x and the unused tail of y. If a
        // small edit leaves too little room there, borrow the front of
        // the score arena until selection finishes.
        let filter = (32 * width + metadata).next_multiple_of(8);
        if filter > 64 * (time - rows) {
            return None;
        }
        let reserved = if 32 * width <= MQA_WIDTH * rows && 2048 * rows + metadata <= D * rows {
            0
        } else {
            filter
        };
        let available = words.checked_sub(reserved)?;
        let stripe = (available / row_words).min(MAX_STRIPE) / TILE * TILE;
        if stripe == 0 || RETRY * time > available {
            return None;
        }
        Some(Self {
            width,
            stripe,
            reserved,
            gates,
            scales,
            status,
        })
    }
}

// These are lower bounds on the work that amortizes the filter.
// The batch bounds cheaply rule out short turns before visiting any
// descriptors. Every candidate must also qualify on its own.
pub(super) fn large_enough(rows: usize, time: usize) -> bool {
    rows >= 128 && time >= 192 * 1024
}

impl Pass<'_> {
    pub(super) fn screen_keys(
        &self,
        m: &Mqa,
        scores: u64,
        words: usize,
        fresh: u64,
        search: &mut Search<'_>,
        sequence: usize,
    ) -> Result<Option<usize>> {
        let (begin, count, history) = self.tables.segment(sequence);
        let time = history + count;
        if !large_enough(count, time) || history < 8192 {
            return Ok(None);
        }
        let Some(plan) = Layout::fit(count, time, words) else {
            return Ok(None);
        };
        let first = if self.seq == 1 { search.first } else { 0 };
        debug_assert!(search.interrupt.is_none() || self.seq == 1);
        let mq = &self.scratch.mqa;
        debug_assert!(self.scratch.x + (4 * MQA_WIDTH * self.count) as u64 <= mq.q);
        debug_assert!(first > 0 || fresh != 0);
        // Keep the entire batch's selected positions alive across
        // sessions. All temporary buffers are reused sequentially.
        let query = mq.query + (4 * 512 * begin) as u64;
        let projection = mq.proj + (4 * 4 * begin) as u64;
        let start = search.top + (4 * 2048 * self.count) as u64;
        // For a full prefill chunk, the projection panels are free
        // until attention finishes. Put the signed bytes there and save
        // a contiguous FP16 copy of the old keys in x. A nested forward
        // may overwrite both, so yielding searches always use the pages.
        let panels = self.b.panels.as_ref().filter(|buffer| {
            search.interrupt.is_none()
                && plan.reserved == 0
                && count >= 4096
                && 64 * history <= MQA_WIDTH * self.count
                && 128 * plan.width <= buffer.size()
        });
        let (query, projection, current, keys, packed) = if search.interrupt.is_some() {
            let current = start + (4 * self.count * 512) as u64;
            let gates = current + (4 * self.count * 128) as u64;
            let key = gates + (4 * self.count * 4) as u64;
            let packed = key + (4 * plan.width * 32) as u64;
            debug_assert!(
                packed + (4 * (plan.status + 1 + ROW_STATUS * plan.stripe)) as u64
                    <= search.top + search_bytes(self.count, self.time) as u64
            );
            if search.first == 0 {
                // SAFETY: Layout bounds all three regions within the
                // persistent search buffer. Copies precede the pack and
                // any nested pass on the same stream.
                unsafe {
                    self.d.stream.copy(start, mq.query, self.count * 512 * 4)?;
                    self.d.stream.copy(current, fresh, self.count * 128 * 4)?;
                    self.d.stream.copy(gates, mq.proj, self.count * 4 * 4)?;
                }
            }
            (start, gates, current, key, packed)
        } else if plan.reserved != 0 {
            let packed = scores + (4 * plan.width * 32) as u64;
            (query, projection, fresh, scores, packed)
        } else {
            (
                query,
                projection,
                fresh,
                panels.map_or(self.scratch.x, |p| p.addr()),
                start,
            )
        };
        let scores = scores + (4 * plan.reserved) as u64;
        let at = |offset: usize| packed + (4 * offset) as u64;
        let ptrs = [
            self.tables.seq,
            query,
            projection,
            current,
            keys,
            packed,
            at(plan.scales),
            at(plan.gates),
            scores,
            search.top + (4 * 2048 * begin) as u64,
            at(plan.status),
            self.tables.rows + (8 * begin) as u64,
        ];
        let mut key_ptrs = ptrs;
        // Only key quantization and rescore use a sequence-relative base.
        // The retry scorers follow absolute sequence IDs from the row table.
        key_ptrs[0] += (size_of::<[u64; 4]>() * sequence) as u64;
        let (quantize, rescore) = if panels.is_some() {
            // The quantizer and scorer do not read the row table.
            key_ptrs[11] = self.scratch.x;
            ("index_quant_quads", "index_rescore_quads")
        } else {
            ("index_quant_keys", "index_rescore")
        };
        // Sampling only controls how much work is likely to survive
        // filtering. Every row must still pass the same strict test.
        let target = match time {
            ..=262_144 => 8192,
            262_145..=524_288 => 10240,
            _ => 13312,
        };
        // The index offset is the byte size of the ordinary page
        // table. Even eight full windows use only 8 * 4096 pointers.
        let mut dims: [usize; 11] = [
            m.index,
            time,
            count,
            history,
            0,
            0,
            plan.width,
            target,
            0,
            self.tables.index_offset.try_into()?,
            GRID,
        ];
        if first == 0 {
            self.run("index_reset", 1, 1, &ptrs, &dims)?;
            self.run(
                "index_quant_queries",
                count.next_multiple_of(TILE) / 2,
                1,
                &ptrs,
                &dims,
            )?;
            self.run("index_query_norms", count.div_ceil(256), 1, &ptrs, &dims)?;
            self.run(quantize, plan.width / 8, 1, &key_ptrs, &dims)?;
        }
        for start in (first..count).step_by(plan.stripe) {
            let n = plan.stripe.min(count - start);
            dims[4] = start;
            dims[5] = n;
            self.run("index_probe", 128, n.div_ceil(TILE), &ptrs, &dims)?;
            self.run("index_sample", n, 1, &ptrs, &dims)?;
            self.run(
                "index_bounds",
                plan.width / 64,
                n.div_ceil(TILE),
                &ptrs,
                &dims,
            )?;
            self.pace(true)?;
            self.run("index_prefix", n, 1, &ptrs, &dims)?;
            self.run("index_collect", plan.width / CHUNK, n, &ptrs, &dims)?;
            self.run(rescore, GRID, n, &key_ptrs, &dims)?;
            self.run("index_certify", n, 1, &ptrs, &dims)?;
            // Each kernel exits immediately on a certified row. No
            // host synchronization is needed to decide about retries.
            for skip in (0..n).step_by(RETRY) {
                let retry = (n - skip).min(RETRY);
                dims[8] = skip;
                self.run("index_retry_scores", GRID, retry, &ptrs, &dims)?;
                self.run("index_retry_choose", retry, 1, &ptrs, &dims)?;
            }
            if search.pause(start + n, count, time) {
                return Ok(Some(start + n));
            }
        }
        Ok(Some(count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn screen_thresholds_apply_to_each_sequence() {
        let minimum = 192 * 1024;
        assert!(large_enough(128, minimum));
        assert!(!large_enough(127, 1 << 20));
        assert!(!large_enough(16384, minimum - 1));
    }

    #[test]
    fn scratch_fits_the_last_full_and_partial_chunks() {
        for (n, time) in [
            (16384, 1048576),
            (16256, 1048448),
            (16128, 1048320),
            (8192, 517999),
            (16384, 196609),
        ] {
            let scratch =
                super::super::Scratch::new(0, super::super::Scratch::bytes(16384, 1048576), n);
            let plan = Layout::fit(n, time, scratch.mqa.prefill_space(n).score_words).unwrap();
            assert_eq!(plan.reserved, 0);
            assert!(plan.stripe >= TILE);
            assert!(2048 * n + plan.status + 1 + ROW_STATUS * plan.stripe <= n * D);
        }
        assert!(Layout::fit(16384, 1048576, 8 * 1048576 - 1).is_none());
        assert!(Layout::fit(4096, 1048576, 16 << 20).is_none());
    }

    #[test]
    fn short_edits_can_reuse_the_score_arena_before_attention() {
        use super::super::Scratch;
        let time = 1 << 20;
        for rows in [128, 257, 258, 1024, 4096] {
            let arena = Scratch::new(0, Scratch::bytes(4096, time), rows);
            let words = arena.mqa.prefill_space(rows).score_words;
            let plan = Layout::fit(rows, time, words).unwrap();
            assert!(plan.reserved >= 32 * time + plan.status + 1 + ROW_STATUS * plan.stripe);
            assert!(plan.reserved.is_multiple_of(8));
            assert!(words >= plan.reserved + RETRY * time);
            assert!(Layout::fit(rows, time, plan.reserved + RETRY * time - 1).is_none());
        }
    }
}
