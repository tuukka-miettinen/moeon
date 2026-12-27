//! Candidate generation only. The draft's predictions never bypass the target
//! model or the requesting lane's own sampler and control-token mask.
use super::{Engine, Input, MAX_PROPOSALS, MAX_SEQUENCES, Pass};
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

    /// Each lane supplies exactly its next pending token. Subsequent
    /// proposal steps feed their own hidden vectors and argmax back on GPU.
    /// No target KV or recurrent state advances until verification.
    pub fn propose(&mut self, lanes: &mut [Input<'_>], depth: usize) -> Result<Vec<Vec<u32>>> {
        let head = self.model.draft.as_ref().context("missing draft")?;
        let n = lanes.len();
        ensure!(
            (1..=MAX_SEQUENCES.min(self.config.batch)).contains(&n)
                && (1..=MAX_PROPOSALS).contains(&depth),
            "invalid draft size"
        );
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
                b.pages.addr() + (pages.len() * 8) as u64,
                (1 << 32) | i as u64,
                s.seen as u64,
            ]);
            pages.extend(s.page_ids());
            rows.push([i as u32, 0u32]);
            ids.push(lane.ids[0]);
        }
        b.ids.write(0, &ids)?;
        b.rows.write(0, &rows)?;
        b.seq.write(0, &seq)?;
        b.pages.write(0, &pages)?;
        for step in 0..depth {
            self.monitor.poll(d)?;
            let pass = Pass {
                d,
                b,
                count: n,
                seq: n,
                time: time + step + 1,
                use_tiles: self.use_tiles,
                monitor: None,
                profile: None,
            };
            pass.tick("draft_pace")?;
            pass.draft_keys(&self.model, head, false, step > 0)?;
            pass.predict(&self.model, head, step)?;
            if step + 1 == depth && b.trace.is_some() {
                d.sync()?;
                pass.report("draft")?;
            }
        }
        d.sync()?;
        let mut guesses = vec![0u32; n * depth];
        b.guesses.read(0, &mut guesses)?;
        ensure!(
            guesses.iter().all(|&id| (id as usize) < VOCAB),
            "invalid draft token"
        );
        Ok((0..n)
            .map(|i| guesses[i..].iter().step_by(n).copied().collect())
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
                self.b.x.addr(),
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
                b.rows.addr(),
                b.seq.addr(),
                b.ids.addr(),
                model.embed.addr(),
                b.x.addr(),
                head.en.addr(),
                head.hn.addr(),
                b.raw.addr(),
            ],
            &[repeat as usize],
        )?;
        if target {
            self.run(
                "remember_hidden",
                12,
                self.count,
                &[
                    b.rows.addr(),
                    b.seq.addr(),
                    b.x.addr(),
                    b.undo.as_ref().map_or(0, Buffer::addr),
                ],
                &[],
            )?;
        }
        self.mat(&head.eh, b.raw.addr(), b.streams.addr(), 2 * D, D)?;
        self.norm(&head.attn, 0, 0)?;
        self.keys(&head.k, &head.v, &head.indexer)
    }

    fn predict(&self, model: &Model, head: &Draft, step: usize) -> Result<()> {
        let b = self.b;
        let n = self.count;
        let x = b.x.addr();
        let y = b.y.addr();
        self.mat(&head.q, x, b.mqa.q, D, 4096)?;
        self.attend(&head.out, &head.indexer)?;
        self.norm(&head.shortcut, 0, 0)?;
        self.run(
            "mat32",
            64,
            n,
            &[head.gate.addr(), x, b.router.addr()],
            &[D, 512, 512, 0],
        )?;
        self.run(
            "routes",
            n,
            1,
            &[b.router.addr(), head.bias.addr(), b.raw.addr()],
            &[],
        )?;
        self.mat(&head.shrink, x, b.latent.addr(), D, 768)?;
        let tasks = b.tasks.addr();
        let weights = tasks + (n * 10 * 24) as u64;
        self.run(
            "draft_tasks",
            n,
            1,
            &[
                b.raw.addr(),
                head.up.addr(),
                head.down.addr(),
                tasks,
                weights,
            ],
            &[PAIR / 2],
        )?;
        self.norm(&head.ffn, y, 0)?;
        self.proj(&head.shared_up, x, b.z.addr(), [D, 4096, 4096], true)?;
        self.mat(&head.shared_down, b.z.addr(), y, 4096, D)?;
        self.run(
            "fast_up",
            512,
            n * 10,
            &[tasks, b.latent.addr(), b.raw.addr()],
            &[],
        )?;
        self.run(
            "fast_down",
            96,
            n * 10,
            &[tasks, b.raw.addr(), b.z.addr()],
            &[],
        )?;
        self.run(
            "combine",
            n,
            1,
            &[b.z.addr(), weights, head.norm.addr(), b.latent.addr()],
            &[],
        )?;
        self.mat(&head.expand, b.latent.addr(), b.x.addr(), 768, D)?;
        self.norm(&head.head, y, b.x.addr())?;
        self.tick("projection")?;
        let vocabulary = b.draft_vocab;
        self.mat(&model.output, x, b.logits.addr(), D, vocabulary)?;
        self.tick("vocab")?;
        let tiles = vocabulary / 1024;
        self.run(
            "draft_max",
            tiles,
            n,
            &[b.logits.addr(), b.router.addr()],
            &[vocabulary],
        )?;
        self.run(
            "draft_next",
            n,
            1,
            &[
                b.router.addr(),
                b.ids.addr(),
                b.guesses.addr(),
                b.seq.addr(),
            ],
            &[step * n, tiles],
        )?;
        self.tick("argmax")
    }
}
