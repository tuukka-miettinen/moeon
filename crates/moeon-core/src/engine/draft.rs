//! Candidate generation only. The draft's predictions never bypass the target
//! model or the requesting lane's own sampler and control-token mask.
use super::{Engine, Input, MAX_PROPOSALS, MAX_SEQUENCES, NextRead, Pass, ReadState, Tables};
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

// Use joint probability only to decide how much work to verify.
// Always keep the first candidate. Once the product falls below the
// next cutoff it cannot recover by multiplying another probability.
const MIN_JOINT: [f32; 3] = [0.56, 0.86, 0.93];
fn stop_after(done: usize, limit: usize, joint: f32) -> Option<usize> {
    debug_assert!((1..=4).contains(&limit) && (1..=limit).contains(&done));
    if done > 1 && joint < MIN_JOINT[done - 2] {
        Some(done - 1)
    } else if done == limit || joint < MIN_JOINT[done - 1] {
        Some(done)
    } else {
        None
    }
}

impl Engine {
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
        self.predict_prefix(lanes, depth, false)
    }

    /// Stop a solo proposal early when the joint probability of the draft
    /// prefix becomes too small. Every retained ID still needs verification.
    pub fn propose_adaptive(
        &mut self,
        lanes: &mut [Input<'_>],
        depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        ensure!(
            lanes.len() == 1 && (1..=4).contains(&depth),
            "adaptive draft requires one lane and at most four steps"
        );
        self.predict_prefix(lanes, depth, true)
    }

    fn predict_prefix(
        &mut self,
        lanes: &mut [Input<'_>],
        depth: usize,
        adaptive: bool,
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
        let mut index_pages = vec![];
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
            if self.spill.is_some() {
                index_pages.extend(s.index_pages());
            }
            pages.extend(s.page_ids());
            rows.push([i as u32, 0u32]);
            ids.push(lane.ids[0]);
        }
        let (tables, data) = Tables::pack(
            b.tables.addr(),
            &pages,
            &index_pages,
            &seq,
            &rows,
            &ids,
            &[],
        );
        // SAFETY: previous target or draft pass synced d.stream before
        // reusing tables_host, and data.len() <= Tables::capacity(c).
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), b.tables_host.cpu(), data.len());
            d.stream
                .copy(b.tables.addr(), b.tables_host.addr(), data.len())?;
        }
        let mut guesses = vec![[0u32; 2]; n * depth];
        let mut joint = 1.0;
        for step in 0..depth {
            self.monitor.poll(d)?;
            let pass = Pass {
                panel_math: super::PanelMath::Rounded,
                gather_tiled: false,
                selected: None,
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
            let q_and_proj = pass.draft_keys_fused(&self.model, head, step > 0)?;
            pass.predict(&self.model, head, step, q_and_proj)?;
            if !adaptive && step + 1 < depth {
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
            if adaptive {
                let chance = f32::from_bits(guesses[step][1]);
                ensure!((0.0..=1.0).contains(&chance), "invalid draft confidence");
                joint *= chance;
                let Some(keep) = stop_after(step + 1, depth, joint) else {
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
            guesses.iter().all(|&[id, _]| (id as usize) < b.draft_vocab),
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
        if self.use_tiles && self.count <= 4 {
            const KEYS: [&str; 4] = ["duo_dnorm1", "duo_dnorm2", "duo_dnorm3", "duo_dnorm4"];
            self.run(
                KEYS[self.count - 1],
                D / 16,
                1,
                &[
                    head.eh.addr(),
                    self.scratch.temp,
                    b.streams.addr(),
                    head.attn.addr(),
                    self.scratch.x,
                    b.streams.addr(),
                    b.route_flag.addr(),
                ],
                &[2 * D, D, D, 0, self.count],
            )?;
        } else {
            self.mat(&head.eh, self.scratch.temp, b.streams.addr(), 2 * D, D)?;
            self.norm(&head.attn, 0, 0)?;
        }
        self.keys(&head.k, &head.v, &head.indexer)
    }

    /// Draft step projection: fuse head.q (and indexer.proj) with
    /// k, v, and idx_k in mqa_proj1..8 when short tiled dispatch is active.
    pub(super) fn draft_keys_fused(
        &self,
        model: &Model,
        head: &Draft,
        repeat: bool,
    ) -> Result<Option<bool>> {
        if !self.use_tiles || self.count > 8 {
            self.draft_keys(model, head, false, repeat)?;
            return Ok(None);
        }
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
        if self.count <= 4 {
            const KEYS: [&str; 4] = ["duo_dnorm1", "duo_dnorm2", "duo_dnorm3", "duo_dnorm4"];
            self.run(
                KEYS[self.count - 1],
                D / 16,
                1,
                &[
                    head.eh.addr(),
                    self.scratch.temp,
                    b.streams.addr(),
                    head.attn.addr(),
                    self.scratch.x,
                    b.streams.addr(),
                    b.route_flag.addr(),
                ],
                &[2 * D, D, D, 0, self.count],
            )?;
        } else {
            self.mat(&head.eh, self.scratch.temp, b.streams.addr(), 2 * D, D)?;
            self.norm(&head.attn, 0, 0)?;
        }
        let m = &head.indexer;
        let x = self.scratch.x;
        let mq = &self.scratch.mqa;
        const MQA: [&str; 8] = [
            "mqa_proj1",
            "mqa_proj2",
            "mqa_proj3",
            "mqa_proj4",
            "mqa_proj5",
            "mqa_proj6",
            "mqa_proj7",
            "mqa_proj8",
        ];
        let proj_f32 = m.proj.size() == D * 4 * 4;
        let with_proj = self.time > 2048 && (!proj_f32 || self.count <= 4);
        let groups = if self.count <= 4 {
            if with_proj { 593 } else { 592 }
        } else if with_proj {
            297
        } else {
            296
        };
        self.run(
            MQA[self.count - 1],
            groups,
            1,
            &[
                head.q.addr(),
                x,
                head.k.addr(),
                head.v.addr(),
                m.key.addr(),
                m.proj.addr(),
                mq.q,
                mq.k,
                mq.v,
                mq.idx,
                mq.proj,
            ],
            &[
                if with_proj { 4 } else { 0 },
                usize::from(with_proj && proj_f32),
                0,
                0,
                self.count,
            ],
        )?;
        self.run(
            "append_kv_norm",
            self.count,
            1,
            &[
                self.tables.seq,
                self.tables.rows,
                mq.k,
                mq.v,
                mq.idx,
                m.kn.addr(),
                m.kb.addr(),
            ],
            &[m.index],
        )?;
        Ok(Some(with_proj))
    }

    fn predict(
        &self,
        model: &Model,
        head: &Draft,
        step: usize,
        q_and_proj: Option<bool>,
    ) -> Result<()> {
        let b = self.b;
        let n = self.count;
        let x = self.scratch.x;
        let y = b.y.addr();
        let proj_done = match q_and_proj {
            Some(done) => done,
            None => {
                self.mat(&head.q, x, self.scratch.mqa.q, D, 4096)?;
                false
            }
        };
        let shortcut_normed = self.attend(
            &head.out,
            &head.indexer,
            proj_done,
            None,
            Some(NextRead::DraftNorm(head.shortcut.addr())),
        )?;
        if shortcut_normed == ReadState::None {
            self.norm(&head.shortcut, 0, 0)?;
        }
        if self.use_tiles && n <= 8 {
            self.short_route(
                x,
                &head.gate,
                &head.bias,
                &head.shrink,
                self.scratch.experts.raw,
                None,
            )?;
        } else {
            self.run(
                if head.gate.bf16 { "mat_bf16" } else { "mat32" },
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
        if self.use_tiles {
            self.run(
                "draft_norm_tasks",
                n,
                1,
                &[
                    b.streams.addr(),
                    y,
                    0,
                    head.ffn.addr(),
                    x,
                    self.scratch.experts.raw,
                    head.up.addr(),
                    head.down.addr(),
                    tasks,
                    weights,
                ],
                &[PAIR / 2],
            )?;
        } else {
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
        }
        self.proj(&head.shared_up, x, self.scratch.temp, [D, 4096, 4096], true)?;
        self.mat(&head.shared_down, self.scratch.temp, y, 4096, D)?;
        self.run(
            if self.use_tiles {
                "single_up4"
            } else {
                "fast_up"
            },
            if self.use_tiles { 128 } else { 512 },
            n * 10,
            &[tasks, b.latent.addr(), self.scratch.experts.raw],
            &[],
        )?;
        if self.use_tiles && n <= 1024 {
            self.run(
                "fast_down4_combine",
                24,
                n * 10,
                &[
                    tasks,
                    self.scratch.experts.raw,
                    self.scratch.x,
                    weights,
                    head.norm.addr(),
                    b.latent.addr(),
                    b.route_flag.addr(),
                ],
                &[],
            )?;
        } else {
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
        }
        if self.use_tiles && n <= 4 {
            const KEYS: [&str; 4] = [
                "duo_dnorm_add1",
                "duo_dnorm_add2",
                "duo_dnorm_add3",
                "duo_dnorm_add4",
            ];
            self.run(
                KEYS[n - 1],
                D / 16,
                1,
                &[
                    head.expand.addr(),
                    b.latent.addr(),
                    b.streams.addr(),
                    head.head.addr(),
                    self.scratch.x,
                    y,
                    b.route_flag.addr(),
                ],
                &[768, D, D, 0, n],
            )?;
        } else {
            self.mat(&head.expand, b.latent.addr(), self.scratch.x, 768, D)?;
            self.norm(&head.head, y, self.scratch.x)?;
        }
        self.tick("projection")?;
        let vocabulary = b.draft_vocab;
        self.project_head(model, x, n, vocabulary)?;
        self.tick("vocab")?;
        let tiles = vocabulary / 1024;
        // Up to 256 tiles per lane. Each stores the winning score,
        // token ID and normalized mass in three words of scratch.
        debug_assert!(self.scratch.experts.capacity * 4096 * 4 >= 256 * n * 12);
        if self.use_tiles && n <= 1024 {
            self.run(
                "draft_max_next",
                tiles,
                n,
                &[
                    b.logits.addr(),
                    self.scratch.experts.raw,
                    self.tables.ids,
                    b.predictions.addr(),
                    self.tables.seq,
                    b.route_flag.addr(),
                ],
                &[vocabulary, step * n, tiles],
            )?;
        } else {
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
                ],
                &[step * n, tiles],
            )?;
        }
        self.tick("argmax")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn confidence_limits_only_the_unverified_suffix() {
        assert_eq!(stop_after(1, 1, 1.0), Some(1));
        assert_eq!(stop_after(1, 4, 0.0), Some(1));
        assert_eq!(stop_after(1, 4, MIN_JOINT[0]), None);
        assert_eq!(stop_after(2, 4, MIN_JOINT[0] * 0.5), Some(1));
        assert_eq!(stop_after(2, 4, MIN_JOINT[0]), Some(2));
        assert_eq!(stop_after(2, 2, 1.0), Some(2));
        assert_eq!(stop_after(3, 4, MIN_JOINT[1]), Some(3));
        assert_eq!(stop_after(4, 4, MIN_JOINT[1]), Some(3));
        assert_eq!(stop_after(4, 4, 1.0), Some(4));
    }
}
