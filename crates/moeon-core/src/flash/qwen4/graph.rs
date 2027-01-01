//! Launch Qwen4 kernels on Moeon's device. The device argument structs all
//! start with 64-bit addresses followed by 32-bit scalars. Keep the ordering
//! here synchronized with kernels/qwen4/qwen4.hip.
use super::{Device, EPS, H, LOGITS, M, RING, ROWS, Session, VOCAB, W, buffers::*, model::*};
use anyhow::Result;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Args<const P: usize, const N: usize>(pub [u64; P], pub [u32; N]);

#[inline]
pub(super) fn run<const P: usize, const N: usize>(
    d: &Device,
    key: &'static str,
    grid: [usize; 2],
    threads: u32,
    ptrs: [u64; P],
    ints: [u32; N],
) -> Result<()> {
    // SAFETY: this module binds only the Qwen4 image. Each call site below
    // provides the matching C argument block, with dimensions fixed by the
    // verified layout and work buffers owned by Session through completion.
    unsafe {
        d.run_struct(
            key,
            [grid[0] as u32, grid[1] as u32, 1],
            threads,
            &Args(ptrs, ints),
        )
    }
}

macro_rules! by_rows {
    ($prefix:literal,$n:expr) => {
        [
            concat!($prefix, "_t1"),
            concat!($prefix, "_t2"),
            concat!($prefix, "_t3"),
            concat!($prefix, "_t4"),
            concat!($prefix, "_t5"),
            concat!($prefix, "_t6"),
        ][$n - 1]
    };
}

pub(super) type Attn = Args<16, 8>;
const F_EPS: u32 = EPS.to_bits();

impl Session {
    pub(super) fn mat(&self, m: Mat, x: u64, y: u64, n: usize, stride: usize) -> Result<()> {
        let (key, threads) = match (m.cols, m.scales) {
            (H, 0) => (by_rows!("d_mul_2048", n), 64),
            (H, _) => (by_rows!("d_head", n), 64),
            (4096, _) => (by_rows!("d_mulq_4096", n), 128),
            _ => unreachable!(),
        };
        run(
            &self.device,
            key,
            [m.rows / 4, 1],
            threads,
            [m.w, m.scales, x, y],
            [stride as u32, m.factor.to_bits()],
        )
    }
    pub(super) fn head(&self, x: u64, n: usize, limit: usize) -> Result<()> {
        run(
            &self.device,
            by_rows!("d_head6", n),
            [limit / 4, 1],
            64,
            [self.model.output, 0, x, self.fixed.scores.addr()],
            [LOGITS as u32, 1f32.to_bits()],
        )
    }
    pub(super) fn mix(&self, m: Mix, out: u64, n: usize) -> Result<()> {
        let w = &self.fixed.decode;
        run(
            &self.device,
            by_rows!("d_low", n),
            [128, 1],
            256,
            [m.down.w, m.down.scales, w.norm, w.low],
            [],
        )?;
        run(
            &self.device,
            by_rows!("d_mix_head", n),
            [H, 1],
            32,
            [m.up.w, m.up.scales, w.low, w.norm, out],
            [m.up.factor.to_bits()],
        )
    }
    pub(super) fn enter(
        &self,
        o: usize,
        n: usize,
        next: Option<Mix>,
        update: u64,
        experts: bool,
    ) -> Result<()> {
        let f = &self.fixed;
        let w = &f.decode;
        let inj = w.inject + (o * 16) as u64;
        let (norm, winj) = next.map_or((0, 0), |m| (m.norm, m.inject));
        run(
            &self.device,
            if experts { "d_enter_moe" } else { "d_enter" },
            [n, 1],
            256,
            [
                w.st + (o * W * 4) as u64,
                update,
                if update != 0 { inj } else { 0 },
                norm,
                winj,
                w.norm,
                inj,
                f.route,
                w.part,
                0,
                0,
                0,
            ],
            [F_EPS],
        )
    }
    pub(super) fn state_pointers(&self) -> [u64; RING] {
        std::array::from_fn(|i| self.fixed.states[(self.ring + i) % RING])
    }
    fn ple(&self, pos: usize, n: usize) -> Result<()> {
        let f = &self.fixed;
        let w = &f.decode;
        let p = &self.model.ple;
        run(
            &self.device,
            "d_ple_rows",
            [16, n],
            32,
            [self.model.table.addr(), f.past, w.embed],
            [pos as u32, 0],
        )?;
        self.mat(p.kv, w.embed, w.proj, n, H + W)?;
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Step {
            args: Args<9, 3>,
            states: [u64; RING],
            offset: u64,
            ring: i32,
        }
        let step = Step {
            args: Args(
                [w.st, w.proj, p.nk, p.nq, p.nc, p.conv, w.part, 0, 0],
                [n as u32, 0, F_EPS],
            ),
            states: self.state_pointers(),
            offset: PLE as u64,
            ring: 0,
        };
        // SAFETY: PleStepArgs. All states have STATE bytes with 9 rows at PLE.
        unsafe { self.device.run_struct("d_ple", [4, 1, 1], 256, &step) }
    }
    fn delta(&self, g: Delta, i: usize, n: usize) -> Result<()> {
        let w = &self.fixed.decode;
        self.mat(g.proj, w.x, w.proj, n, GDN)?;
        let [a, b, c, d, e, f, h] = self.state_pointers();
        run(
            &self.device,
            "d_gdn",
            [32, 1],
            256,
            [
                w.proj,
                g.conv,
                g.decay,
                g.bias,
                g.norm,
                w.output,
                a,
                b,
                c,
                d,
                e,
                f,
                h,
                (i * CONV) as u64,
                self.fixed.matrix + (i * REC) as u64,
                self.fixed.changes + (i * CHANGES) as u64,
            ],
            [0, n as u32, F_EPS],
        )?;
        self.mat(g.out, w.output, w.update, n, H)
    }
    pub(super) fn attention_args(
        &self,
        w: &Work,
        a: Attention,
        layer: usize,
        pos: usize,
        n: usize,
        chunk: usize,
    ) -> Attn {
        let (place, placed, shift) = self.vision.as_ref().map_or((0, 0, 0), |v| v.placement());
        Args(
            [
                w.proj,
                self.cache.end(),
                w.q,
                w.iq,
                a.nq,
                a.nk,
                a.niq,
                a.nik,
                self.model.rot,
                w.output,
                w.part,
                w.blocks,
                0,
                w.inter,
                w.attn,
                place,
            ],
            [
                layer as u32,
                pos as u32,
                n as u32,
                chunk as u32,
                ((pos + n) / 4).max(1) as u32,
                F_EPS,
                placed,
                shift,
            ],
        )
    }
    pub(super) fn select(&self, w: &Work, args: &mut Attn, decode: bool) -> Result<usize> {
        let f = &self.fixed;
        let n = args.1[2] as usize;
        let pos = args.1[1] as usize;
        let len = pos + n;
        let blocks = len / 4;
        if blocks <= 512 {
            return Ok(len);
        }
        if decode {
            run(
                &self.device,
                by_rows!("d_idx_score", n),
                [blocks.div_ceil(16), 1],
                32,
                args.0,
                args.1,
            )?;
        } else {
            run(
                &self.device,
                "p_idx_score",
                [blocks.div_ceil(128), n],
                32,
                args.0,
                args.1,
            )?;
        }
        args.0[12] = w.list;
        if decode && blocks <= 32768 {
            run(&self.device, "d_choose", [n, 1], 256, args.0, args.1)?;
        } else {
            let p = [args.0[10], f.hist, f.meta, f.cnt, w.blocks];
            let mut k = [args.1[4], pos as u32 + 1, 1, 0];
            let g = [blocks.div_ceil(8192), n];
            for level in 0..3 {
                k[3] = level;
                run(&self.device, "b_hist", g, 256, p, k)?;
                run(&self.device, "b_pick", [1, n], 32, p, k)?;
            }
            run(&self.device, "b_count", g, 256, p, k)?;
            run(&self.device, "b_emit", g, 256, p, k)?;
            run(&self.device, "a_list", [n, 1], 256, args.0, args.1)?;
        }
        Ok(2051)
    }
    pub(super) fn lookup(&self, mut a: Attn, keys: usize) -> Result<()> {
        let n = a.1[2] as usize;
        let chunk = a.1[3];
        a.1[3] = 8;
        run(&self.device, "a_dot", [keys.div_ceil(8), n], 32, a.0, a.1)?;
        a.1[3] = chunk;
        run(&self.device, "a_soft", [16, n], 256, a.0, a.1)?;
        run(
            &self.device,
            "a_val",
            [keys.div_ceil(chunk as usize), n],
            32,
            a.0,
            a.1,
        )?;
        run(&self.device, "d_attn_sum", [16, n], 256, a.0, a.1)
    }
    fn attention(&self, a: Attention, i: usize, pos: usize, n: usize) -> Result<()> {
        let w = &self.fixed.decode;
        run(
            &self.device,
            by_rows!("d_proj", n),
            [ATTN / 4, 1],
            64,
            [a.index.w, a.proj.w, a.proj.scales, w.x, w.proj],
            [a.index.factor.to_bits()],
        )?;
        let mut args = self.attention_args(w, a, i, pos, n, 32);
        run(&self.device, "d_attn_prep", [23, n], 256, args.0, args.1)?;
        let keys = self.select(w, &mut args, true)?;
        self.lookup(args, keys)?;
        self.mat(a.out, w.output, w.update, n, H)
    }
    pub(super) fn experts(&self, i: usize, ffn: Ffn, n: usize) -> Result<()> {
        let f = &self.fixed;
        let w = &f.decode;
        run(
            &self.device,
            by_rows!("d_ffn_a", n),
            [192 + n, 1],
            64,
            [
                ffn.router.w,
                ffn.up.w,
                ffn.gate,
                w.ffn,
                w.logits,
                f.sy,
                f.sg,
            ],
            [ffn.router.factor.to_bits(), ffn.up.factor.to_bits()],
        )?;
        run(
            &self.device,
            "d_route",
            [n, 1],
            32,
            [w.logits, self.cache.table(i), f.route],
            [],
        )?;
        let p = [
            f.route, w.ffn, f.ey, ffn.down.w, f.sy, f.sg, w.shared, w.part,
        ];
        let k = [ffn.down.factor.to_bits(), ffn.kind];
        run(&self.device, "d_ffn1", [128 * n, 1], 256, p, k)?;
        run(
            &self.device,
            by_rows!("d_ffn2", n),
            [32 + 256 * n, 1],
            M as u32 / 4,
            p,
            k,
        )
    }
    /// Run 1..=6 causally consecutive tokens. The first is always real.
    /// Intermediate prompt groups only need the hidden states for pairing.
    pub(super) fn verify(&self, ids: u64, pos: usize, n: usize, scores: bool) -> Result<()> {
        debug_assert!((1..=ROWS).contains(&n));
        let m = &self.model;
        let f = &self.fixed;
        let w = &f.decode;
        run(
            &self.device,
            "d_embed",
            [n, 1],
            64,
            [m.embedding.addr(), ids, w.st, f.past + (pos * 4) as u64],
            [],
        )?;
        self.enter(0, n, Some(m.layers[0].first), 0, false)?;
        for (i, b) in m.layers.iter().enumerate() {
            self.mix(b.first, w.x, n)?;
            match b.mixer {
                Mixer::Delta(g) => self.delta(g, i - i / 4, n)?,
                Mixer::Sparse(a) => self.attention(a, i / 4, pos, n)?,
            }
            self.enter(0, n, Some(b.second), w.update, false)?;
            self.mix(b.second, w.ffn, n)?;
            self.experts(i, b.ffn, n)?;
            let next = m
                .layers
                .get(i + 1)
                .map(|b| b.first)
                .or_else(|| scores.then_some(m.head));
            if i == 0 {
                self.enter(0, n, None, w.shared, true)?;
                self.ple(pos, n)?;
                self.enter(0, n, next, 0, false)?;
            } else {
                self.enter(0, n, next, w.shared, true)?;
            }
        }
        if scores {
            self.mix(m.head, w.x, n)?;
            self.head(w.x, n, VOCAB)?;
        }
        Ok(())
    }
}
