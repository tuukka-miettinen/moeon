//! Prompt processing. Activations between matrix multiplies are f16, with
//! f32 accumulators, residuals and recurrent state. Only the routing and the
//! expert GEMMs benefit from seeing the entire chunk at once. All large
//! attention intermediates are bounded independently of the chunk length.

use super::{
    E, EPS, H, L, RING, Session, VOCAB, W,
    buffers::*,
    graph::run,
    model::{Attention, Delta, Draft, Ffn, Mat, Mix, Mixer},
    residency::{KV, Prefetch},
};
use anyhow::{Result, ensure};

const F_EPS: u32 = EPS.to_bits();

fn workspace(n: usize, end: usize) -> usize {
    let mut size = Space::new(0);
    Work::layout(&mut size, n, end, true);
    size.size()
}

impl Session {
    fn gemm(&self, m: Mat, x: u64, y: u64, n: usize, stride: usize) -> Result<()> {
        let t = n.div_ceil(128);
        let r = m.rows.div_ceil(128);
        let rows_first = r <= 2 * t;
        run(
            &self.device,
            if m.scales == 0 { "p_mul" } else { "p_mul_q8" },
            if rows_first { [r, t] } else { [t, r] },
            128,
            [m.w, m.scales, x, y],
            [
                n as u32,
                m.cols as u32,
                m.rows as u32,
                stride as u32,
                m.factor.to_bits(),
                rows_first as u32,
            ],
        )
    }

    fn normalized(
        &self,
        w: &Work,
        mix: Mix,
        o: usize,
        n: usize,
        update: u64,
        out: u64,
    ) -> Result<()> {
        let d = &self.device;
        let inj = w.inject + (o * 16) as u64;
        run(
            d,
            "p_enter",
            [n, 1],
            256,
            [
                w.st + (o * W * 4) as u64,
                update,
                if update == 0 { 0 } else { inj },
                mix.norm,
                mix.inject,
                w.norm,
                inj,
                0,
                0,
                0,
                0,
                0,
            ],
            [F_EPS],
        )?;
        let p = [mix.down.w, mix.down.scales, w.norm, w.part, w.low];
        let k = [n as u32, mix.down.factor.to_bits()];
        let groups = n.div_ceil(128);
        run(d, "p_low1", [groups, 8], 256, p, k)?;
        run(d, "p_low2", [n, 1], 256, p, k)?;
        run(
            d,
            "p_mix_q8",
            [groups, W / 128],
            128,
            [mix.up.w, w.low, w.norm, out, mix.up.scales],
            [n as u32, mix.up.factor.to_bits()],
        )
    }

    fn prompt_ple(
        &self,
        w: &Work,
        pos: usize,
        o: usize,
        n: usize,
        from: u64,
        to: u64,
    ) -> Result<()> {
        let p = self.model.ple;
        let d = &self.device;
        run(
            d,
            "p_ple_rows",
            [16, n],
            32,
            [self.model.table.addr(), self.fixed.past, w.embed],
            [pos as u32, 0],
        )?;
        self.gemm(p.kv, w.embed, w.proj, n, H + W)?;
        let ptr = [
            w.st + (o * W * 4) as u64,
            w.proj,
            p.nk,
            p.nq,
            p.nc,
            p.conv,
            w.part,
            from + PLE as u64,
            to + PLE as u64,
        ];
        let k = [n as u32, 0, F_EPS];
        run(d, "p_ple", [4, n], 256, ptr, k)?;
        run(d, "p_ple_conv", [32, n], 256, ptr, k)
    }

    fn prompt_delta(
        &self,
        w: &Work,
        g: Delta,
        i: usize,
        n: usize,
        state: [u64; 2],
        out: u64,
    ) -> Result<()> {
        let d = &self.device;
        self.gemm(g.proj, w.x, w.proj, n, GDN)?;
        let [from, to] = state;
        let conv = (i * CONV) as u64;
        // Each scan wave owns all columns of its sixteen rows
        // through completion, so it can update them in place.
        let rec = self.fixed.matrix + (i * REC) as u64;
        let ptr = [
            w.proj,
            w.conv,
            g.conv,
            g.decay,
            g.bias,
            g.norm,
            from + conv,
            to + conv,
            rec,
            rec,
            w.output,
            w.inter,
        ];
        let k = [n as u32, F_EPS];
        run(d, "p_conv", [32, n.div_ceil(8)], 256, ptr, k)?;
        run(d, "p_gdn_blocks", [32, n.div_ceil(16)], 32, ptr, k)?;
        run(d, "p_gdn_scan", [32, 8], 32, ptr, k)?;
        run(d, "p_gdn_norm", [32, n], 32, ptr, k)?;
        self.gemm(g.out, w.output, out, n, H)
    }

    fn prompt_attention(
        &self,
        w: &Work,
        a: Attention,
        i: usize,
        pos: usize,
        n: usize,
        out: u64,
    ) -> Result<()> {
        let d = &self.device;
        self.gemm(a.proj, w.x, w.proj, n, ATTN)?;
        self.gemm(a.index, w.x, w.proj + (a.proj.rows * 2) as u64, n, ATTN)?;
        let base = self.attention_args(w, a, i, pos, n, 64);
        run(d, "p_attn_prep", [23, n], 256, base.0, base.1)?;
        for off in (0..n).step_by(WINDOW) {
            let count = WINDOW.min(n - off);
            let mut args = base;
            args.0[0] += (off * ATTN * 2) as u64;
            args.0[2] += (off * 4096 * 4) as u64;
            args.0[3] += (off * 512 * 4) as u64;
            args.0[9] += (off * 4096 * 2) as u64;
            args.1[1] = (pos + off) as u32;
            args.1[2] = count as u32;
            if (pos + off) / 4 >= 512 {
                args.0[12] = w.list;
                let blocks = (pos + off + count) / 4;
                run(
                    d,
                    "p_find",
                    [count.div_ceil(4), blocks.div_ceil(128)],
                    32,
                    args.0,
                    args.1,
                )?;
                run(d, "p_among", [count, 1], 256, args.0, args.1)?;
                run(d, "p_rest", [count, 1], 256, args.0, args.1)?;
            } else {
                self.select(w, &mut args, false)?;
            }
            let key = if args.0[12] == 0 {
                "p_flash"
            } else {
                "p_flash_list"
            };
            run(d, key, [16, count], 64, args.0, args.1)?;
            run(d, "p_flash_sum", [16, count], 256, args.0, args.1)?;
        }
        self.gemm(a.out, w.output, out, n, H)
    }

    fn prompt_experts(
        &self,
        w: &Work,
        i: usize,
        f: Ffn,
        n: usize,
        stage: Option<&Prefetch>,
    ) -> Result<()> {
        let d = &self.device;
        let tiles = n.div_ceil(128);
        // SAFETY: counts has space for one counter per expert. The previous
        // layer has finished reading its offsets on this stream.
        unsafe {
            d.stream.zero(w.counts, E * 4)?;
        }
        run(
            d,
            "p_router",
            [2, tiles],
            128,
            [f.router.w, w.ffn, w.logits],
            [n as u32, f.router.factor.to_bits()],
        )?;
        run(
            d,
            "p_route",
            [n, 1],
            32,
            [w.logits, w.ids, w.weights, w.counts],
            [],
        )?;
        // At most one partial group for each expert. The remaining groups
        // have 128 assignments each and there are exactly n * 8 assignments.
        let groups = (n * 8).div_ceil(128) + E;
        let (tail, first, step) = self.cache.staged(stage, i);
        let p = [
            w.counts,
            self.cache.table(i),
            w.groups,
            w.ids,
            w.tasks,
            tail,
        ];
        let k = [(n * 8) as u32, groups as u32, first, step];
        run(d, "p_groups", [1, 1], 256, p, k)?;
        run(d, "p_scatter", [(n * 8).div_ceil(256), 1], 256, p, k)?;
        run(
            d,
            "p_shared1",
            [8, tiles],
            128,
            [f.up.w, w.ffn, w.inter],
            [n as u32, f.up.factor.to_bits()],
        )?;
        self.gemm(f.down, w.inter, w.shared, n, H)?;
        let p = [w.groups, w.tasks, w.ffn, w.inter, w.part];
        if let Some(s) = stage {
            s.finish(d)?;
        }
        run(d, "p_expert1", [4, groups], 256, p, [f.kind])?;
        run(d, "p_expert2", [8, groups], 256, p, [f.kind])?;
        run(
            d,
            "p_enter_moe",
            [n, 1],
            256,
            [
                w.st, w.shared, w.inject, 0, 0, w.norm, w.inject, 0, w.part, w.weights, w.ffn,
                f.gate,
            ],
            [F_EPS],
        )
    }

    /// The draft block only uses a short tail. Initialize its K and V in
    /// bulk, with the same absolute positions as the incremental draft path.
    fn warm_draft(&self, mut w: Work, draft: Draft, pos: usize, n: usize) -> Result<()> {
        let d = &self.device;
        let Mixer::Sparse(a) = draft.layer.mixer else {
            unreachable!()
        };
        let kv = Mat {
            w: a.proj.w + (8192 * H) as u64,
            scales: a.proj.scales + (8192 * H / 16) as u64,
            rows: 1024,
            ..a.proj
        };
        let hidden = w.st;
        // Reuse the now-dead expert reductions for the input of join,
        // followed by its output. The cast can overwrite the input.
        w.st = w.part;
        for offset in (n.saturating_sub(SEEN)..n - 1).step_by(256) {
            let count = (n - 1 - offset).min(256);
            let next = self.fixed.past + ((pos + offset + 1) * 4) as u64;
            let y = w.st + (count * W * 4) as u64;
            run(
                d,
                "m_join_many",
                [count, 1],
                256,
                [
                    self.model.embedding.addr(),
                    next,
                    hidden + (offset * W * 4) as u64,
                    draft.en,
                    draft.hn,
                    w.st,
                ],
                [F_EPS],
            )?;
            self.gemm(draft.join, w.st, y, count * 4, H)?;
            run(d, "m_cast", [count * 4, 1], 256, [y, w.st], [])?;
            self.normalized(&w, draft.layer.first, 0, count, 0, w.x)?;
            self.gemm(kv, w.x, w.proj + 8192 * 2, count, ATTN)?;
            let mut args = self.attention_args(&w, a, 0, pos + offset, count, 32);
            args.0[1] = self.fixed.dkv + KV as u64;
            run(d, "m_prep_many", [2, count], 256, args.0, args.1)?;
        }
        Ok(())
    }

    pub(super) fn bulk_prompt(
        &mut self,
        ids: &[u32],
        options: super::Options,
        cancelled: &impl Fn() -> bool,
    ) -> Result<usize> {
        let mut left = ids;
        while !left.is_empty() {
            if cancelled() {
                return Ok(0);
            }
            let pos = self.tokens.len();
            let mut n = left.len().min(CHUNK);
            // Keep at least one full draft window in the final chunk.
            while n > 0 {
                if n < left.len() && left.len() - n < SEEN {
                    n = left.len().saturating_sub(SEEN);
                }
                if n > 0 && self.cache.fits(pos + n, workspace(n, pos + n)) {
                    break;
                }
                n /= 2;
            }
            ensure!(n > 0, "insufficient VRAM for Qwen4 prompt");
            let p = self.upload_ids(&left[..n])?;
            let scratch = workspace(n, pos + n);
            let extra = if n >= 768 {
                self.cache.stage_size(pos + n, scratch)
            } else {
                0
            };
            let base = self.cache.prepare(&self.device, pos + n, scratch + extra)?;
            let stage = (extra > 0)
                .then(|| Prefetch::new(&self.device, base + scratch as u64, extra))
                .transpose()?;
            let w = Work::layout(&mut Space::new(base), n, pos + n, true);
            run(
                &self.device,
                "d_embed",
                [n, 1],
                64,
                [
                    self.model.embedding.addr(),
                    p,
                    w.st,
                    self.fixed.past + (pos * 4) as u64,
                ],
                [],
            )?;
            self.inject_images(pos, n, w.st)?;
            for i in 0..L {
                if cancelled() {
                    self.device.sync()?;
                    return Ok(0);
                }
                if let Some(s) = &stage {
                    s.start(&self.device, &self.cache, i)?;
                }
                let b = self.model.layers[i];
                for (j, o) in (0..n).step_by(SUB).enumerate() {
                    let count = SUB.min(n - o);
                    let from = self.fixed.states[(self.ring + j) % RING];
                    let to = self.fixed.states[(self.ring + j + 1) % RING];
                    if i == 1 {
                        self.prompt_ple(&w, pos + o, o, count, from, to)?;
                    }
                    self.normalized(&w, b.first, o, count, 0, w.x)?;
                    let update = w.update;
                    match b.mixer {
                        Mixer::Delta(g) => {
                            self.prompt_delta(&w, g, i - i / 4, count, [from, to], update)?
                        }
                        Mixer::Sparse(a) => {
                            self.prompt_attention(&w, a, i / 4, pos + o, count, update)?
                        }
                    }
                    self.normalized(&w, b.second, o, count, update, w.ffn + (o * H * 2) as u64)?;
                }
                self.prompt_experts(&w, i, b.ffn, n, stage.as_ref())?;
                self.monitor.pace(&self.device, n >= 1024)?;
            }
            if left.len() == n {
                if options.draft > 0
                    && let Some(draft) = self.model.draft
                {
                    self.warm_draft(w, draft, pos, n)?;
                }
                let decode = &self.fixed.decode;
                // SAFETY: copy exactly one final hidden row into the fixed
                // decode buffer before giving the prompt space back.
                unsafe {
                    self.device
                        .stream
                        .copy(decode.st, w.st + ((n - 1) * W * 4) as u64, W * 4)?;
                }
                self.enter(0, 1, Some(self.model.head), 0, false)?;
                self.mix(self.model.head, decode.x, 1)?;
                self.head(decode.x, 1, VOCAB)?;
                self.select_scores(1, options.selection)?;
            } else {
                self.device.sync()?;
            }
            self.ring = (self.ring + n.div_ceil(SUB)) % RING;
            self.tokens.extend_from_slice(&left[..n]);
            left = &left[n..];
        }
        self.cache.prepare(&self.device, self.tokens.len(), 0)?;
        self.device.sync()?;
        Ok(1)
    }
}
