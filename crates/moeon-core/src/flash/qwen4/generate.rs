//! Exact speculative decoding. Draft rows are guesses only. The callback
//! gets the target distribution, once per emitted token, including on a miss.
use super::{
    Choice, EPS, H, L, ROWS, Selection, Session, W,
    buffers::{ATTN, CHUNK, SEEN},
    graph::run,
    model::{Draft, Mixer},
    residency::KV,
};
use anyhow::{Result, ensure};
use std::time::{Duration, Instant};

const SHORT: usize = 32768;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub max_tokens: usize,
    pub selection: Selection,
    /// Maximum MTP guesses. Zero requests ordinary one-token decoding.
    pub draft: usize,
}

#[derive(Default, Debug)]
pub struct Timings {
    pub cached: usize,
    pub prefill: Duration,
    pub decode: Duration,
    pub prefill_pause: Duration,
    pub decode_pause: Duration,
    pub generated: usize,
    pub passes: usize,
    pub proposed: usize,
    pub lookup: usize,
    pub copied: usize,
    pub accepted: usize,
}

/// Estimate how likely further verification rows are to pay off. Each
/// position learns separately, since later guesses rely on guessed states.
struct History([[f32; 10]; ROWS - 1]);
impl Default for History {
    fn default() -> Self {
        Self(std::array::from_fn(|_| {
            std::array::from_fn(|i| 0.1 + 0.09 * i as f32)
        }))
    }
}
fn bin(p: f32) -> usize {
    ((p * 10.) as usize).min(9)
}

impl Session {
    /// Given the hidden state of each token in the last committed block
    /// and the IDs immediately after them, update the draft attention cache.
    fn pairs(&self, d: Draft, ids: u64, hidden: u64, n: usize, at: usize) -> Result<()> {
        let f = &self.fixed;
        let w = &f.decode;
        run(
            &self.device,
            "m_join",
            [n, 1],
            256,
            [self.model.embedding.addr(), ids, hidden, d.en, d.hn, f.join],
            [EPS.to_bits()],
        )?;
        for i in 0..n {
            self.mat(
                d.join,
                f.join + (i * W * 8) as u64,
                w.st + (i * W * 4) as u64,
                4,
                H,
            )?;
        }
        self.enter(0, n, Some(d.layer.first), 0, false)?;
        self.mix(d.layer.first, w.x, n)?;
        let Mixer::Sparse(a) = d.layer.mixer else {
            unreachable!()
        };
        self.mat(a.proj, w.x, w.proj, n, ATTN)?;
        let mut args = self.attention_args(w, a, 0, at, n, 32);
        args.0[1] = f.dkv + KV as u64;
        run(&self.device, "m_prep", [18, n], 256, args.0, args.1)
    }
    fn join_previous(&mut self, d: Draft, lead: u32, last: usize) -> Result<()> {
        debug_assert!((1..=ROWS).contains(&last));
        let at = self.tokens.len() - last;
        let mut ids = [0u32; ROWS];
        ids[..last - 1].copy_from_slice(&self.tokens[at + 1..]);
        ids[last - 1] = lead;
        // SAFETY: the previous pass completed. This tail never overlaps
        // the staging area used by forward or prompt input.
        (unsafe { self.fixed.ids.as_bytes_mut() })[CHUNK * 4..CHUNK * 4 + last * 4]
            .copy_from_slice(bytemuck::cast_slice(&ids[..last]));
        self.pairs(
            d,
            self.fixed.ids.addr() + (CHUNK * 4) as u64,
            self.fixed.decode.st,
            last,
            at,
        )
    }
    /// Project the last pair through the draft block, then find the strongest
    /// candidate in a small prefix of the vocabulary and its probability.
    fn proposal(&self, d: Draft, o: usize, end: usize) -> Result<(u32, f32)> {
        let f = &self.fixed;
        let w = &f.decode;
        let Mixer::Sparse(a) = d.layer.mixer else {
            unreachable!()
        };
        let keys = end.min(SEEN);
        let mut args = self.attention_args(w, a, 0, keys - 1, 1, 32);
        args.0[0] += (o * ATTN * 4) as u64;
        args.0[1] = f.dkv + KV as u64;
        args.0[2] += (o * 4096 * 4) as u64;
        self.lookup(args, keys)?;
        self.mat(a.out, w.output, w.update, 1, H)?;
        self.enter(o, 1, Some(d.layer.second), w.update, false)?;
        self.mix(d.layer.second, w.ffn, 1)?;
        self.experts(L, d.layer.ffn, 1)?;
        self.enter(o, 1, Some(d.head), w.shared, true)?;
        self.mix(d.head, w.x, 1)?;
        self.head(w.x, 1, SHORT)?;
        let p = [f.scores.addr(), f.tmp, f.token, f.answer.addr()];
        let k = [SHORT as u32, 0, 0];
        run(&self.device, "m_max", [SHORT / 1024, 1], 256, p, k)?;
        run(&self.device, "m_confidence", [1, 1], 32, p, k)?;
        self.device.sync()?;
        // SAFETY: m_confidence initialized the first two words and the
        // stream has finished. The mapping is CPU-readable and page aligned.
        let [id, bits] = unsafe { f.answer.cpu().cast::<[u32; 2]>().read() };
        let prob = f32::from_bits(bits);
        ensure!(
            id < SHORT as u32 && prob.is_finite() && prob > 0.,
            "invalid draft scores"
        );
        Ok((id, prob))
    }
    fn speculate(
        &mut self,
        last: usize,
        limit: usize,
        history: &History,
        ids: &mut [u32; ROWS],
        prob: &mut [f32; ROWS - 1],
    ) -> Result<usize> {
        let Some(d) = self.model.draft.filter(|_| limit > 0) else {
            return Ok(1);
        };
        self.join_previous(d, ids[0], last)?;
        let mut mass = 1.;
        let mut n = 1;
        let mut o = last - 1;
        for (i, probability) in prob.iter_mut().enumerate().take(limit) {
            let at = self.tokens.len() + i;
            if i > 0 {
                self.pairs(
                    d,
                    self.fixed.token,
                    self.fixed.decode.st + (o * W * 4) as u64,
                    1,
                    at - 1,
                )?;
                o = 0;
            }
            let (id, confidence) = self.proposal(d, o, at)?;
            mass *= history.0[i][bin(confidence)];
            if i > 0 && mass < 0.24 {
                break;
            }
            ids[n] = id;
            *probability = confidence;
            n += 1;
            if mass < 0.48 {
                break;
            }
        }
        Ok(n)
    }

    fn prompt(
        &mut self,
        ids: &[u32],
        options: Options,
        cancelled: &impl Fn() -> bool,
    ) -> Result<usize> {
        let end = self.tokens.len() + ids.len();
        if ids.len() >= 96
            || self
                .vision
                .as_ref()
                .is_some_and(|v| v.placement().1 as usize > self.tokens.len())
        {
            return self.bulk_prompt(ids, options, cancelled);
        }
        let mut last = 0;
        for group in ids.chunks(ROWS) {
            if cancelled() {
                return Ok(0);
            }
            self.monitor.poll(&self.device)?;
            let pos = self.tokens.len();
            self.cache.prepare(&self.device, pos + group.len(), 0)?;
            let p = self.upload_ids(group)?;
            if last != 0
                && options.draft > 0
                && let Some(d) = self.model.draft
            {
                self.join_previous(d, group[0], last)?;
            }
            let final_group = pos + group.len() == end;
            self.verify(p, pos, group.len(), final_group)?;
            if final_group {
                self.select_scores(group.len(), options.selection)?;
            } else {
                self.device.stream.park()?;
            }
            self.commit(group)?;
            last = group.len();
        }
        Ok(last)
    }

    /// The callback returns a target token and whether generation should
    /// continue. Cancellation is checked between passes and before emission.
    pub fn generate(
        &mut self,
        ids: &[u32],
        options: Options,
        cancelled: impl Fn() -> bool,
        emit: impl FnMut(&Choice<'_>) -> Result<(u32, bool)>,
    ) -> Result<Timings> {
        self.generate_images(ids, &[], options, cancelled, emit)
    }
    /// A prompt containing the image token runs described by images.
    pub fn generate_images(
        &mut self,
        ids: &[u32],
        images: &[super::Image],
        options: Options,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(&Choice<'_>) -> Result<(u32, bool)>,
    ) -> Result<Timings> {
        ensure!(
            !ids.is_empty() && ids.len() < self.context && options.max_tokens > 0,
            "invalid Qwen4 prompt or generation limit"
        );
        ensure!(options.draft < ROWS, "at most five MTP guesses per pass");
        if let Selection::Filtered(value) = options.selection {
            ensure!(value.is_finite() && value <= 0., "invalid sampling window");
        }
        let mut timing = Timings::default();
        let limit = options.max_tokens.min(self.context - ids.len());
        let paused = self.monitor.paused;
        let start = Instant::now();
        ensure!(
            ids.iter().all(|&id| (id as usize) < super::VOCAB),
            "Qwen4 token out of range"
        );
        let draft = options.draft > 0 && self.model.draft.is_some();
        let mut last = self.resume(ids, images, draft)?;
        timing.cached = self.tokens.len();
        if cancelled() || !self.prepare_images(ids, images, &cancelled)? {
            return Ok(timing);
        }
        let row = if timing.cached == ids.len() {
            self.cache.prepare(&self.device, ids.len(), 0)?;
            self.repeat_head(last, options.selection)?;
            0
        } else {
            let suffix = &ids[timing.cached..];
            if last != 0
                && draft
                && let Some(d) = self.model.draft
            {
                self.join_previous(d, suffix[0], last)?;
                self.device.sync()?;
            }
            last = self.prompt(suffix, options, &cancelled)?;
            if last == 0 || cancelled() {
                return Ok(timing);
            }
            last - 1
        };
        self.save_prompt(last, images, draft)?;
        timing.prefill = start.elapsed();
        timing.prefill_pause = self.monitor.paused - paused;
        let (mut lead, more) = emit(&self.choice(row, options.selection)?)?;
        timing.generated = 1;
        if !more || limit == 1 {
            return Ok(timing);
        }
        let start = Instant::now();
        let mut history = History::default();
        let mut lookup = draft.then(|| moeon_cache::Lookup::new(ids.len() + limit));
        let mut misses = 0usize;
        'generate: while timing.generated < limit && !cancelled() {
            self.monitor.poll(&self.device)?;
            let room = limit - timing.generated;
            let mut ids = [0; ROWS];
            let mut p = [0.; ROWS - 1];
            ensure!((lead as usize) < super::VOCAB, "invalid target token");
            ids[0] = lead;
            // Pi often asks to reproduce existing code. A sufficiently
            // long exact suffix gives us guesses without serial MTP steps.
            // Every row still takes the same target sampling path.
            let cap = options.draft.min(room - 1);
            let mut reuse = 0;
            if cap > 0
                && let Some(index) = &mut lookup
            {
                self.tokens.push(lead);
                let (matched, tail) =
                    index.continuation(&self.tokens, cap, if misses >= 2 { 16 } else { 10 });
                self.tokens.pop();
                if tail.len() >= 2 {
                    reuse = tail.len().min(if matched >= 10 { cap } else { 3 });
                    ids[1..=reuse].copy_from_slice(&tail[..reuse]);
                }
            }
            let n = if reuse > 0 {
                self.join_previous(self.model.draft.unwrap(), lead, last)?;
                self.device.sync()?;
                timing.lookup += reuse;
                reuse + 1
            } else {
                self.speculate(last, cap, &history, &mut ids, &mut p)?
            };
            let ptr = self.upload_ids(&ids[..n])?;
            self.cache.prepare(&self.device, self.tokens.len() + n, 0)?;
            self.verify(ptr, self.tokens.len(), n, true)?;
            self.select_scores(n, options.selection)?;
            timing.passes += 1;
            timing.proposed += n - 1;
            for j in 0..n {
                if cancelled() {
                    break 'generate;
                }
                let (next, again) = emit(&self.choice(j, options.selection)?)?;
                timing.generated += 1;
                let accepted = j + 1 < n && ids[j + 1] == next;
                if j + 1 < n {
                    if reuse == 0 {
                        let rate = &mut history.0[j][bin(p[j])];
                        *rate += 0.04 * (u32::from(accepted) as f32 - *rate);
                    } else {
                        timing.copied += usize::from(accepted);
                        if j == 0 {
                            misses = if accepted { 0 } else { misses + 1 };
                        }
                    }
                    timing.accepted += usize::from(accepted);
                }
                if !again || timing.generated == limit || !accepted {
                    last = j + 1;
                    self.commit(&ids[..last])?;
                    if !again || timing.generated == limit {
                        // When only a final token was left, speculation did
                        // not update the preceding draft pairs. Fall back
                        // to the prompt snapshot on the next request.
                        if !draft || room > 1 {
                            self.prefix.extend(last);
                        }
                        break 'generate;
                    }
                    lead = next;
                    break;
                }
            }
        }
        self.device.sync()?;
        timing.decode = start.elapsed();
        timing.decode_pause = self.monitor.paused - paused - timing.prefill_pause;
        Ok(timing)
    }
}
