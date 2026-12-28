//! Candidate generation only. The draft's predictions never bypass the target
//! model or the requesting lane's own sampler and control-token mask.
use super::{Engine, Input, MAX_PROPOSALS, MAX_SEQUENCES, Pass, Tables};
use crate::{
    model::{D, Draft, Model, VOCAB},
    residency::PAIR,
};
use anyhow::{Context, Result, ensure};
use moeon_hip::Buffer;

pub(super) fn validate_vocab(n: usize) -> Result<()> {
    ensure!(
        (1024..=VOCAB).contains(&n) && n.is_multiple_of(1024),
        "draft vocabulary must be a multiple of 1024 up to {VOCAB}"
    );
    Ok(())
}

pub(super) const TAIL: usize = 512;

// Keep the low-ID prefix. Fill the final rows with the most recent
// distinct IDs outside it, then use the usual rows to fill any holes.
// Sorted rows keep the lower token ID first on a tie.
fn recent_tail(limit: usize, history: &[u32]) -> Result<Vec<u32>> {
    if limit == VOCAB || history.is_empty() {
        return Ok(vec![]);
    }
    let first = limit - TAIL;
    let mut seen = [0u64; VOCAB / 64];
    let mut ids = Vec::with_capacity(TAIL);
    for &id in history.iter().rev() {
        let i = id as usize;
        if i < first {
            continue;
        }
        ensure!(i < VOCAB, "history token outside vocabulary");
        let bit = 1u64 << (i % 64);
        if seen[i / 64] & bit == 0 {
            seen[i / 64] |= bit;
            ids.push(id);
            if ids.len() == TAIL {
                break;
            }
        }
    }
    if ids.iter().all(|&id| (id as usize) < limit) {
        return Ok(vec![]);
    }
    for i in first..limit {
        if ids.len() == TAIL {
            break;
        }
        if seen[i / 64] & (1u64 << (i % 64)) == 0 {
            ids.push(i as u32);
        }
    }
    ids.sort_unstable();
    Ok(ids)
}

/// Confidence thresholds for a single greedy stream with automatic depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AdaptiveDraft {
    Joint,
    Am4,
}

impl AdaptiveDraft {
    pub(super) fn parse(value: &str) -> Option<Self> {
        match value {
            "1" => Some(Self::Joint),
            "am4" => Some(Self::Am4),
            _ => None,
        }
    }

    // The first guess is always verified. For the next three, computing
    // another guess costs more than keeping one we have already paid for.
    // Only the target decides which tokens the request accepts.
    fn stop_after(self, done: usize, limit: usize, joint: f32) -> Option<usize> {
        debug_assert!((1..=4).contains(&limit) && (1..=limit).contains(&done));
        let (keep, extend) = match self {
            Self::Joint => {
                let min = [0.56, 0.86, 0.93];
                (min, min)
            }
            Self::Am4 => ([0.55, 0.65, 0.75], [0.75, 0.85, 0.95]),
        };
        if done > 1 && joint < keep[done - 2] {
            Some(done - 1)
        } else if done == limit || joint < extend[done - 1] {
            Some(done)
        } else {
            None
        }
    }
}

impl Engine {
    /// The server's default policy. Explicit depths always use `propose`.
    pub fn adaptive_draft(&self) -> Option<AdaptiveDraft> {
        self.buf.adaptive_draft
    }

    /// Limit only the draft head's candidate search. Verification and
    /// sampling always see the output of the full target vocabulary.
    pub fn set_draft_vocabulary(&mut self, limit: usize) -> Result<()> {
        validate_vocab(limit)?;
        self.buf.draft_vocab = limit;
        Ok(())
    }
    pub fn draft_vocabulary(&self) -> usize {
        self.buf.draft_vocab
    }
    pub fn has_draft(&self) -> bool {
        self.model.draft.is_some()
    }

    /// Lend the inactive draft expert matrices to the target cache until
    /// the next proposal. Target passes still build draft keys normally.
    /// Use only between batches when many lanes have disabled drafting.
    pub fn lend_draft_experts(&mut self) -> Result<()> {
        if !self.buf.decode_cache || self.buf.workspace.draft_start.is_some() {
            return Ok(());
        }
        let Some(head) = &self.model.draft else {
            return Ok(());
        };
        let spans = [&head.up, &head.down].map(|buf| (buf.addr(), buf.size()));
        self.detach_workspace()?;
        let ws = &mut self.buf.workspace;
        ws.draft_start = Some(ws.shared.len());
        for (addr, size) in spans {
            ws.add(addr, size, 0, 0);
        }
        Ok(())
    }

    pub(super) fn reclaim_draft_experts(&mut self) -> Result<()> {
        if let Some(start) = self.buf.workspace.draft_start {
            // Both streams and all target slot maps must be done with the
            // old contents. Keep the loan marked until both uploads succeed
            // so that a failed restore is retried before any prediction.
            self.detach_workspace()?;
            let head = self.model.draft.as_ref().context("missing draft")?;
            head.restore_experts(|| self.monitor.poll(&self.dev))?;
            self.buf.workspace.shared.truncate(start);
            self.buf.workspace.draft_start = None;
        }
        Ok(())
    }

    /// Each lane supplies exactly its next pending token. Subsequent
    /// proposal steps feed their own hidden vectors and argmax back on GPU.
    /// No target KV or recurrent state advances until verification.
    pub fn propose(&mut self, lanes: &mut [Input<'_>], depth: usize) -> Result<Vec<Vec<u32>>> {
        self.predict_prefix(lanes, depth, None, &[])
    }

    /// Stop a solo proposal early when the joint probability of the draft
    /// prefix becomes too small. Every retained ID still needs verification.
    pub fn propose_adaptive(
        &mut self,
        lanes: &mut [Input<'_>],
        depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        self.propose_adaptive_with_history(lanes, depth, &[])
    }

    /// Let a single lane nominate recent tokens for the last 512 rows of
    /// the interleaved draft search. A full vocabulary ignores the history.
    /// Pass an empty slice or a suffix of this request ending with the
    /// pending token. The target still verifies each guess.
    pub fn propose_adaptive_with_history(
        &mut self,
        lanes: &mut [Input<'_>],
        depth: usize,
        history: &[u32],
    ) -> Result<Vec<Vec<u32>>> {
        ensure!(
            lanes.len() == 1 && (1..=4).contains(&depth),
            "adaptive draft requires one lane and at most four steps"
        );
        ensure!(
            history.is_empty()
                || (history.len() <= lanes[0].state.len() + 1
                    && history.last() == lanes[0].ids.first()),
            "expected request history ending with the pending token"
        );
        let policy = self.adaptive_draft().unwrap_or(AdaptiveDraft::Joint);
        let tail = if self.model.interleaved {
            recent_tail(self.draft_vocabulary(), history)?
        } else {
            vec![]
        };
        self.predict_prefix(lanes, depth, Some(policy), &tail)
    }

    fn predict_prefix(
        &mut self,
        lanes: &mut [Input<'_>],
        depth: usize,
        adaptive: Option<AdaptiveDraft>,
        tail: &[u32],
    ) -> Result<Vec<Vec<u32>>> {
        let n = lanes.len();
        ensure!(
            (1..=MAX_SEQUENCES.min(self.config.batch)).contains(&n)
                && (1..=MAX_PROPOSALS).contains(&depth),
            "invalid draft size"
        );
        self.reclaim_draft_experts()?;
        let head = self.model.draft.as_ref().context("missing draft")?;
        let d = &self.dev;
        let b = &self.buf;
        let mut seq = vec![];
        let mut pages = vec![];
        let mut ids = vec![];
        let mut rows = vec![];
        let mut time = 0;
        for (i, lane) in lanes.iter_mut().enumerate() {
            ensure!(
                lane.ids.len() == 1 && (lane.ids[0] as usize) < VOCAB && !lane.state.is_empty(),
                "need one pending token per draft lane"
            );
            let s = &mut lane.state;
            s.prepare(d, depth, self.config.context, true)?;
            time = time.max(s.seen);
            seq.push([
                s.memory.addr(),
                b.tables.addr() + (pages.len() * 8) as u64,
                (1 << 32) | i as u64,
                s.seen as u64,
            ]);
            pages.extend(s.page_ids());
            rows.push([i as u32, 0u32]);
            ids.push(lane.ids[0]);
        }
        // Only target passes use the final section for logit row indices.
        let (tables, data) = Tables::pack(b.tables.addr(), &pages, &seq, &rows, &ids, tail);
        b.tables.write(0, &data)?;
        let prefix = b.draft_vocab - tail.len();
        let mut guesses = vec![[0u32; 2]; n * depth];
        let mut joint = 1.0;
        for step in 0..depth {
            self.monitor.poll(d)?;
            let pass = Pass {
                tables,
                d,
                b,
                scratch: b.scratch(n),
                count: n,
                seq: n,
                time: time + step + 1,
                use_tiles: self.use_tiles,
                monitor: None,
                profile: None,
            };
            pass.tick("draft_pace")?;
            pass.draft_keys(&self.model, head, false, step > 0)?;
            pass.predict(&self.model, head, step, prefix)?;
            if adaptive.is_none() && step + 1 < depth {
                continue;
            }
            d.sync()?;
            let done = n * (step + 1);
            // SAFETY: draft_next wrote both words for each completed
            // step on the synchronized stream. Copy only those entries
            // before a later step or target pass reuses the mapping.
            let completed =
                unsafe { std::slice::from_raw_parts(b.predictions.cpu().cast::<[u32; 2]>(), done) };
            guesses[..done].copy_from_slice(completed);
            if let Some(policy) = adaptive {
                let chance = f32::from_bits(guesses[step][1]);
                ensure!((0.0..=1.0).contains(&chance), "invalid draft confidence");
                joint *= chance;
                let Some(keep) = policy.stop_after(step + 1, depth, joint) else {
                    continue;
                };
                guesses.truncate(keep);
            }
            if b.trace.is_some() {
                pass.report("draft")?;
            }
            break;
        }
        ensure!(
            guesses
                .iter()
                .all(|&[id, _]| (id as usize) < prefix || tail.binary_search(&id).is_ok()),
            "invalid draft token"
        );
        Ok((0..n)
            .map(|i| guesses[i..].iter().step_by(n).map(|p| p[0]).collect())
            .collect())
    }
}
impl Pass<'_> {
    fn norm(&self, w: &Buffer, increment: u64, extra: u64) -> Result<()> {
        self.run(
            "draft_norm",
            self.count,
            1,
            &[
                self.b.streams.addr(),
                increment,
                extra,
                w.addr(),
                self.scratch.x,
            ],
            &[],
        )
    }

    /// Build draft keys for fresh input directly from target rows. This
    /// avoids running the draft attention, FFN or vocabulary over a prompt.
    /// Verified rows overwrite tentative draft-only keys at the same offset.
    pub(super) fn draft_keys(
        &self,
        model: &Model,
        head: &Draft,
        target: bool,
        repeat: bool,
    ) -> Result<()> {
        let b = self.b;
        self.run(
            "draft_pair",
            2,
            self.count,
            &[
                self.tables.rows,
                self.tables.seq,
                self.tables.ids,
                model.embed.addr(),
                self.scratch.x,
                head.en.addr(),
                head.hn.addr(),
                self.scratch.temp,
            ],
            &[repeat as usize],
        )?;
        if target {
            self.run(
                "remember_hidden",
                12,
                self.count,
                &[
                    self.tables.rows,
                    self.tables.seq,
                    self.scratch.x,
                    b.undo.as_ref().map_or(0, Buffer::addr),
                ],
                &[],
            )?;
        }
        self.mat(&head.eh, self.scratch.temp, b.streams.addr(), 2 * D, D)?;
        self.norm(&head.attn, 0, 0)?;
        self.keys(&head.k, &head.v, &head.indexer)
    }

    fn predict(&self, model: &Model, head: &Draft, step: usize, prefix: usize) -> Result<()> {
        let b = self.b;
        let n = self.count;
        let x = self.scratch.x;
        let y = b.y.addr();
        self.mat(&head.q, x, self.scratch.mqa.q, D, 4096)?;
        self.attend(&head.out, &head.indexer, false)?;
        self.norm(&head.shortcut, 0, 0)?;
        if self.use_tiles && n <= 8 {
            self.short_route(
                &head.gate,
                &head.bias,
                &head.shrink,
                self.scratch.experts.raw,
                None,
            )?;
        } else {
            self.run(
                "mat32",
                64,
                n,
                &[head.gate.addr(), x, self.scratch.temp],
                &[D, 512, 512, 0],
            )?;
            self.run(
                "routes",
                n,
                1,
                &[
                    self.scratch.temp,
                    head.bias.addr(),
                    self.scratch.experts.raw,
                ],
                &[],
            )?;
            self.mat(&head.shrink, x, b.latent.addr(), D, 768)?;
        }
        let tasks = b.tasks.addr();
        let weights = tasks + (n * 10 * 24) as u64;
        self.run(
            "draft_tasks",
            n,
            1,
            &[
                self.scratch.experts.raw,
                head.up.addr(),
                head.down.addr(),
                tasks,
                weights,
            ],
            &[PAIR / 2],
        )?;
        self.norm(&head.ffn, y, 0)?;
        self.proj(&head.shared_up, x, self.scratch.temp, [D, 4096, 4096], true)?;
        self.mat(&head.shared_down, self.scratch.temp, y, 4096, D)?;
        self.run(
            "fast_up",
            512,
            n * 10,
            &[tasks, b.latent.addr(), self.scratch.experts.raw],
            &[],
        )?;
        self.run(
            "fast_down",
            96,
            n * 10,
            &[tasks, self.scratch.experts.raw, self.scratch.x],
            &[],
        )?;
        self.run(
            "combine",
            n,
            1,
            &[self.scratch.x, weights, head.norm.addr(), b.latent.addr()],
            &[],
        )?;
        self.mat(&head.expand, b.latent.addr(), self.scratch.x, 768, D)?;
        self.norm(&head.head, y, self.scratch.x)?;
        self.tick("projection")?;
        let vocabulary = b.draft_vocab;
        if prefix == vocabulary {
            self.project_head(model, x, n, vocabulary)?;
        } else {
            debug_assert!(model.interleaved && n == 1 && vocabulary - prefix == TAIL);
            self.run(
                "head_recent",
                vocabulary / 8,
                1,
                &[
                    model.output.addr(),
                    x,
                    b.logits.addr(),
                    self.tables.logit_rows,
                ],
                &[D, vocabulary, vocabulary, 0, 1, prefix],
            )?;
        }
        self.tick("vocab")?;
        let tiles = vocabulary / 1024;
        // Up to 256 tiles per lane. Each stores the winning score,
        // token ID and normalized mass in three words of scratch.
        debug_assert!(self.scratch.experts.capacity * 4096 * 4 >= 256 * n * 12);
        self.run(
            "draft_max",
            tiles,
            n,
            &[b.logits.addr(), self.scratch.experts.raw],
            &[vocabulary],
        )?;
        self.run(
            "draft_next",
            n,
            1,
            &[
                self.scratch.experts.raw,
                self.tables.ids,
                b.predictions.addr(),
                self.tables.seq,
                self.tables.logit_rows,
            ],
            &[step * n, tiles, prefix],
        )?;
        self.tick("argmax")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_tokens_only_replace_the_draft_tail() {
        let last = VOCAB as u32 - 1;
        let ids = recent_tail(1024, &[4, last, 1023, 512, 65000, last]).unwrap();
        assert_eq!(ids.len(), TAIL);
        assert!(ids.windows(2).all(|p| p[0] < p[1]));
        assert_eq!(ids[0], 512);
        assert_eq!(&ids[TAIL - 3..], &[1023, 65000, last]);
        assert!(recent_tail(1024, &[0, 512, 1023]).unwrap().is_empty());
        assert!(recent_tail(VOCAB, &[last]).unwrap().is_empty());
        assert!(recent_tail(1024, &[]).unwrap().is_empty());
        assert!(recent_tail(1024, &[VOCAB as u32]).is_err());
    }

    #[test]
    fn recent_tokens_keep_the_latest_distinct_ids_without_reordering_ties() {
        let mut history: Vec<u32> = (2048..=2048 + TAIL as u32).collect();
        history.extend_from_slice(&[2048, 2048, 4, 0]);
        let ids = recent_tail(1024, &history).unwrap();
        assert_eq!(ids.len(), TAIL);
        assert_eq!(ids[0], 2048);
        assert_eq!(ids[1], 2050);
        assert_eq!(ids.last(), Some(&(2048 + TAIL as u32)));
    }

    #[test]
    fn confidence_limits_only_the_unverified_suffix() {
        let policy = AdaptiveDraft::Joint;
        assert_eq!(policy.stop_after(1, 1, 1.0), Some(1));
        assert_eq!(policy.stop_after(1, 4, 0.0), Some(1));
        assert_eq!(policy.stop_after(1, 4, 0.56), None);
        assert_eq!(policy.stop_after(2, 4, 0.28), Some(1));
        assert_eq!(policy.stop_after(2, 4, 0.56), Some(2));
        assert_eq!(policy.stop_after(2, 2, 1.0), Some(2));
        assert_eq!(policy.stop_after(3, 4, 0.86), Some(3));
        assert_eq!(policy.stop_after(4, 4, 0.86), Some(3));
        assert_eq!(policy.stop_after(4, 4, 1.0), Some(4));
    }

    #[test]
    fn am4_separates_starting_a_guess_from_keeping_it() {
        let policy = AdaptiveDraft::Am4;
        assert_eq!(AdaptiveDraft::parse("am4"), Some(policy));
        assert_eq!(AdaptiveDraft::parse("1"), Some(AdaptiveDraft::Joint));
        assert_eq!(AdaptiveDraft::parse("0"), None);
        assert_eq!(AdaptiveDraft::parse(""), None);
        for (done, keep, extend) in [(1, 0.55, 0.75), (2, 0.65, 0.85), (3, 0.75, 0.95)] {
            assert_eq!(policy.stop_after(done, 4, extend - 0.01), Some(done));
            assert_eq!(policy.stop_after(done, 4, extend), None);
            assert_eq!(policy.stop_after(done, done, 1.0), Some(done));
            assert_eq!(policy.stop_after(done + 1, 4, keep - 0.01), Some(done));
            assert_eq!(policy.stop_after(done + 1, 4, keep), Some(done + 1));
        }
        assert_eq!(policy.stop_after(4, 4, 1.0), Some(4));
    }
}
