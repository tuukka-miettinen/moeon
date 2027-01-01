//! Memory shared by the decode, verification and prompt kernels.
//! All sizes below are bytes. Device addresses belong to the owning session.
use super::{Device, E, H, L, LOGITS, M, RING, ROWS, W};
use anyhow::Result;
use moeon_hip::{Buffer, Host};

pub(super) const CONV: usize = 8192 * 3 * 4;
pub(super) const REC: usize = 32 * 128 * 128 * 4;
pub(super) const DELTA: usize = L * 3 / 4;
pub(super) const PLE: usize = DELTA * CONV;
pub(super) const MATRIX: usize = DELTA * REC;
pub(super) const CHANGES: usize = 32 * (ROWS - 1) * 260 * 4;
pub(super) const STATE: usize = PLE + 9 * W * 4;
pub(super) const SEEN: usize = 2048;
pub(super) const DKV: usize = (4096 + SEEN) * 1024;
pub(super) const GDN: usize = 12288 + 64;
pub(super) const ATTN: usize = 8192 + 1024 + 640;
pub(super) const KEYS: usize = 2304;
pub(super) const SUB: usize = 2048;
pub(super) const CHUNK: usize = 16384;
pub(super) const WINDOW: usize = 128;

#[derive(Clone, Copy)]
pub(super) struct Space {
    next: u64,
}
impl Space {
    pub fn new(base: u64) -> Self {
        Self { next: base }
    }
    pub fn get(&mut self, n: usize) -> u64 {
        let p = self.next;
        self.next += n.next_multiple_of(256) as u64;
        p
    }
    pub fn size(self) -> usize {
        self.next as usize
    }
}

/// Keep full precision small histories for all candidate rows, but
/// only one copy of the large recurrent matrices. See commit() and
/// d_apply for the exact updates of accepted speculative rows.
pub(super) struct Fixed {
    pub matrix: u64,
    pub changes: u64,
    pub states: [u64; RING],
    pub past: u64,
    pub dkv: u64,
    pub join: u64,
    pub hist: u64,
    pub meta: u64,
    pub cnt: u64,
    pub route: u64,
    pub sy: u64,
    pub sg: u64,
    pub ey: u64,
    pub token: u64,
    pub tmp: u64,
    pub scores: Buffer,
    pub ids: Host,
    pub answer: Host,
    pub decode: Work,
    _mem: Buffer,
}

impl Fixed {
    pub fn new(d: &Device, ctx: usize) -> Result<Self> {
        let layout = |a: &mut Space| {
            let states = std::array::from_fn(|_| a.get(STATE));
            let matrix = a.get(MATRIX);
            let changes = a.get(DELTA * CHANGES);
            let past = a.get(ctx * 4);
            let dkv = a.get(DKV);
            let join = a.get(ROWS * W * 8);
            let hist = a.get(WINDOW * 2048 * 4);
            let meta = a.get(WINDOW * 16);
            let cnt = a.get(WINDOW * 1024);
            let route = a.get(ROWS * 128);
            let sy = a.get(ROWS * M * 4);
            let sg = a.get(ROWS * 4);
            let ey = a.get(ROWS * 8 * M * 4);
            let token = a.get(256);
            let tmp = a.get(ROWS * 256 * 12);
            let decode = Work::layout(a, ROWS, ctx, false);
            (
                states, matrix, changes, past, dkv, join, hist, meta, cnt, route, sy, sg, ey,
                token, tmp, decode,
            )
        };
        let mut count = Space::new(0);
        layout(&mut count);
        let mem = d.allocate(count.size())?;
        let (
            states,
            matrix,
            changes,
            past,
            dkv,
            join,
            hist,
            meta,
            cnt,
            route,
            sy,
            sg,
            ey,
            token,
            tmp,
            decode,
        ) = layout(&mut Space::new(mem.addr()));
        Ok(Self {
            states,
            matrix,
            changes,
            past,
            dkv,
            join,
            hist,
            meta,
            cnt,
            route,
            sy,
            sg,
            ey,
            token,
            tmp,
            decode,
            scores: d.allocate(ROWS * LOGITS * 4)?,
            ids: d.mapped((CHUNK + 16) * 4)?,
            answer: d.mapped(super::scores::BUFFER)?,
            _mem: mem,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Work {
    pub st: u64,
    pub norm: u64,
    pub low: u64,
    pub inject: u64,
    pub x: u64,
    pub ffn: u64,
    pub update: u64,
    pub shared: u64,
    pub logits: u64,
    pub proj: u64,
    pub conv: u64,
    pub output: u64,
    pub embed: u64,
    pub iq: u64,
    pub q: u64,
    pub blocks: u64,
    pub list: u64,
    pub part: u64,
    pub inter: u64,
    pub attn: u64,
    pub tasks: u64,
    pub groups: u64,
    pub ids: u64,
    pub weights: u64,
    pub counts: u64,
}

impl Work {
    pub fn layout(a: &mut Space, n: usize, ctx: usize, prompt: bool) -> Self {
        let sub = n.min(SUB);
        let f = if prompt { 2 } else { 4 };
        let win = n.min(WINDOW);
        let dots = win * 16 * KEYS * 4;
        let sums = win * KEYS.div_ceil(if prompt { 64 } else { 32 }) * 4096 * 4;
        let scores = win * ctx.div_ceil(4) * 4;
        let parts = n * 8 * H * 4;
        let tmp = (dots + sums).max(if prompt {
            (n * 8 * M * 2).max(sub.div_ceil(16) * 401408)
        } else {
            0
        });
        let inter = a.get(tmp);
        // All subchunks finish attention and mixing before prompt_experts
        // writes its per-expert results. Let those results reuse the same
        // bytes. Keep the stream state, expert inputs, and intermediate
        // activations outside the overlap. In decode the two phases are
        // interleaved, so allocate separate regions there.
        let part = a.get(if prompt {
            // Before the expert reduction, part holds either index scores,
            // PLE normalized values, split sums (smaller), or two 256-row
            // join buffers for the draft tail.
            scores.max(sub * W * 4).max(n.min(256) * W * 8)
        } else {
            parts.max(scores)
        });
        let mut region = *a;
        let norm = region.get(sub * W * f);
        let low = region.get(sub * 256 * f);
        let x = region.get(sub * H * f);
        let update = region.get(sub * H * f);
        let proj = region.get(sub * GDN * f);
        let conv = region.get(if prompt { sub * 8192 * 2 } else { 0 });
        let output = region.get(sub.next_multiple_of(16) * 4096 * f);
        let embed = region.get(sub * H * f);
        let iq = region.get(sub * 512 * 4);
        let q = region.get(sub * 4096 * 4);
        let blocks = region.get(win * 512 * 4);
        let list = region.get(win * KEYS * 4);
        a.next = region.next.max(part + parts as u64);
        Self {
            st: a.get(n * W * 4),
            norm,
            low,
            inject: a.get(n * 16),
            x,
            ffn: a.get(n * H * f),
            update,
            shared: a.get(n * H * f),
            logits: a.get(n * E * 4),
            proj,
            conv,
            output,
            embed,
            iq,
            q,
            blocks,
            list,
            part,
            inter,
            attn: inter + dots as u64,
            tasks: a.get(n * 8 * 4),
            groups: a.get((E + (n * 8).div_ceil(128) + 1) * 16),
            ids: a.get(n * 8 * 4),
            weights: a.get(n * 8 * 4),
            counts: a.get(E * 4),
        }
    }
}
