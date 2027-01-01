//! Optional NemoChonk BF16 Pixtral projector. Mapped, prepacked host
//! weights are streamed by layer. All GPU allocations are local to the
//! image pass, so a text-only deployment keeps its entire expert cache.
//! Model layout and preprocessing follow the MIT Pyroclast reference
//! (third_party/Pyroclast-LICENSE).
mod image;
mod weights;
use super::{BetweenLayers, Engine};
use anyhow::{Context, Result, ensure};
pub use image::{ImageFormat, ImageGrid, Patches};
use moeon_hip::{Buffer, Device, Fence, Launch, Stream};
use weights::Frame;

const D: usize = 2048;
const FF: usize = 6144;
const OUT: usize = crate::model::D;
const HEADS: usize = 16;
const HEAD: usize = D / HEADS;
const LAYERS: usize = 30;
const STRIPE: usize = 256;
const CHUNK: usize = 1024;

pub(super) struct Projector {
    format: ImageFormat,
    frames: Vec<Frame>,
    frame_bytes: usize,
    row_break: Vec<f32>,
}

/// Consecutive prompt rows to replace after text embedding. Offsets are
/// relative to the beginning of the concatenated, fresh rows in this pass.
pub struct Embedding<'a> {
    pub offset: usize,
    pub data: &'a [f32],
}

fn rotations() -> Vec<f32> {
    let mut table = vec![0f32; image::EDGE / image::PATCH * HEAD];
    for (pos, row) in table.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
        for (pair, cs) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            // Alternating frequencies are split between height and width.
            let index = (pair % 32) * 2 + usize::from(pair >= 32);
            let theta = pos as f64 * 10000f64.powf(-(index as f64) / 64.);
            let (s, c) = theta.sin_cos();
            *cs = [c as f32, s as f32];
        }
    }
    table
}

struct Slot {
    gpu: Buffer,
    ready: Fence,
    used: Fence,
}

/// Copy frame i+1 during frame i. On errors, drain both streams before
/// releasing the staging allocations or the caller's activation buffers.
struct Pipeline {
    copy: Stream,
    slots: [Slot; 2],
}

impl Pipeline {
    fn new(d: &Device, bytes: usize) -> Result<Self> {
        let slot = || -> Result<Slot> {
            Ok(Slot {
                gpu: d.allocate(bytes)?,
                ready: d.fence()?,
                used: d.fence()?,
            })
        };
        Ok(Self {
            copy: d.extra_stream()?,
            slots: [slot()?, slot()?],
        })
    }
    fn fetch(&self, i: usize, frame: &Frame) -> Result<()> {
        let slot = &self.slots[i % 2];
        if i >= 2 {
            slot.used.wait_on(&self.copy)?;
        }
        // SAFETY: the projector owns these filled frames for the whole
        // pass. Each slot fits the largest frame and reuse is fenced.
        unsafe {
            self.copy
                .copy(slot.gpu.addr(), frame.data.addr(), frame.data.size())?;
        }
        slot.ready.record(&self.copy)
    }
    fn begin(&self, d: &Device, frames: &[Frame], i: usize) -> Result<Vec<u64>> {
        let slot = &self.slots[i % 2];
        slot.ready.wait_on(&d.stream)?;
        if let Some(next) = frames.get(i + 1) {
            self.fetch(i + 1, next)?;
        }
        Ok(frames[i]
            .offsets
            .iter()
            .map(|offset| slot.gpu.addr() + offset)
            .collect())
    }
    fn finish(&self, d: &Device, i: usize) -> Result<()> {
        self.slots[i % 2].used.record(&d.stream)
    }
}

// Keep both staging slots allocated across interruptions. Before giving
// the worker back to the scheduler, drain every command that borrows
// the projector or writes the image workspace, including on errors.
struct Segment<'a> {
    d: &'a Device,
    pipe: &'a Pipeline,
}
impl Drop for Segment<'_> {
    fn drop(&mut self) {
        let _ = self.pipe.copy.sync();
        let _ = self.d.sync();
    }
}

#[derive(Clone, Copy)]
enum Op {
    Set,
    Add,
    Gelu,
}

// All addresses in this layout are byte offsets from one allocation.
// Padded channels are either zeroed by the packing kernel or masked.
struct Layout {
    n: usize,
    padded: usize,
    x: u64,
    norm: u64,
    tmp: u64,
    packed: u64,
    q: u64,
    k: u64,
    v: u64,
    score: u64,
    bytes: usize,
}

impl Layout {
    fn new(n: usize, base: u64) -> Self {
        let padded = n.next_multiple_of(32);
        let plane = padded * D;
        let mut bytes = 0;
        let mut take = |words: usize| {
            let at = base + bytes as u64;
            bytes += 4 * words;
            at
        };
        // One FP32 scalar or two residual fragments occupy four bytes.
        // The largest packed input can also be the 2x2 merger or FFN.
        let packed = plane
            .max((n / 4).next_multiple_of(32) * 4 * D)
            .max(n.min(CHUNK).next_multiple_of(32) * FF);
        let attention = HEADS * padded * STRIPE.min(padded);
        Self {
            n,
            padded,
            x: take(plane),
            norm: take(plane),
            tmp: take(plane),
            packed: take(packed),
            q: take(plane),
            k: take(plane),
            v: take(plane),
            score: take(attention),
            bytes,
        }
    }
}

struct Encoder<'a> {
    d: &'a Device,
    mem: &'a Layout,
    rope: u64,
}

impl Encoder<'_> {
    fn launch(
        &self,
        kernel: &'static str,
        grid: [usize; 3],
        args: &[u64],
        dims: &[usize],
    ) -> Result<()> {
        let mut n = [0; 12];
        for (out, &v) in n.iter_mut().zip(dims) {
            *out = v.try_into()?;
        }
        // SAFETY: the validated projection shapes and the 55x55 grid
        // bound every offset. Each address belongs to the pass or to a
        // layer that stays resident until its last kernel finishes.
        unsafe {
            self.d
                .run(kernel, grid.map(|v| v as u32), 256, Launch::args(args, &n))
        }
    }
    fn norm(&self, weight: u64, dst: u64) -> Result<()> {
        self.launch(
            "vision_norm",
            [self.mem.n, 1, 1],
            &[self.mem.x, weight, dst],
            &[],
        )
    }
    fn pack(&self, x: u64, n: usize, width: usize) -> Result<()> {
        self.launch(
            "vision_pack",
            [width / 16, n.div_ceil(32) * 2, 1],
            &[x, self.mem.packed],
            &[width, n],
        )
    }
    fn linear(&self, w: u64, dst: u64, n: usize, k: usize, height: usize, op: Op) -> Result<()> {
        self.launch(
            "vision_linear",
            [height.div_ceil(128), n.div_ceil(64), 1],
            &[w, self.mem.packed, dst],
            &[k, height, n, op as usize],
        )
    }
    fn attention(
        &self,
        cols: usize,
        w: &[u64],
        monitor: &mut crate::thermal::Monitor,
    ) -> Result<()> {
        let m = self.mem;
        self.norm(w[7], m.norm)?;
        self.pack(m.norm, m.n, D)?;
        for (i, dst) in [m.q, m.k, m.v].into_iter().enumerate() {
            self.linear(w[i], m.tmp, m.n, D, D, Op::Set)?;
            self.launch(
                "vision_heads",
                [m.padded, 1, 1],
                &[m.tmp, self.rope, dst],
                &[m.n, m.padded, 2 * cols, usize::from(i == 2)],
            )?;
        }
        // The softmax overwrites the score stripe with FP16 pairs.
        // The largest permitted input has 4 x 55 x 55 patches.
        let softmax = match m.padded.div_ceil(256) {
            ..=8 => "vision_softmax8",
            9..=16 => "vision_softmax16",
            17..=32 => "vision_softmax32",
            _ => "vision_softmax48",
        };
        for start in (0..m.padded).step_by(STRIPE) {
            let rows = (m.padded - start).min(STRIPE);
            let dims = [m.n, m.padded, start, rows];
            self.launch(
                "vision_qk",
                [m.padded.div_ceil(128), rows.div_ceil(64), HEADS],
                &[m.q, m.k, m.score],
                &dims,
            )?;
            self.launch(softmax, [rows, HEADS, 1], &[m.score], &dims)?;
            self.launch(
                "vision_pv",
                [2, rows.div_ceil(32), HEADS],
                &[m.score, m.v, m.norm],
                &dims,
            )?;
            if start % (4 * STRIPE) == 3 * STRIPE {
                monitor.pace(self.d, true)?;
            }
        }
        self.pack(m.norm, m.n, D)?;
        self.linear(w[3], m.x, m.n, D, D, Op::Add)
    }
    fn feed_forward(&self, w: &[u64], monitor: &mut crate::thermal::Monitor) -> Result<()> {
        let m = self.mem;
        self.norm(w[8], m.norm)?;
        // The three attention planes are dead. Borrow their joint space
        // for two FFN intermediates, each three times the encoding width.
        let step = CHUNK.min(m.padded / 2);
        let gate = m.q;
        let up = gate + (step * FF * 4) as u64;
        for start in (0..m.n).step_by(step) {
            let rows = (m.n - start).min(step);
            let offset = (start * D * 4) as u64;
            self.pack(m.norm + offset, rows, D)?;
            self.linear(w[4], gate, rows, D, FF, Op::Set)?;
            self.linear(w[5], up, rows, D, FF, Op::Set)?;
            self.launch("vision_gate", [rows * FF / 256, 1, 1], &[gate, up], &[])?;
            self.pack(gate, rows, FF)?;
            self.linear(w[6], m.x + offset, rows, FF, D, Op::Add)?;
            if m.n > CHUNK {
                monitor.pace(self.d, true)?;
            }
        }
        Ok(())
    }
    fn merge(&self, cols: usize, w: &[u64]) -> Result<()> {
        let m = self.mem;
        let cells = m.n / 4;
        self.norm(w[0], m.norm)?;
        self.launch("vision_merge", [cells, 1, 1], &[m.norm, m.tmp], &[cols])?;
        self.pack(m.tmp, cells, 4 * D)?;
        self.linear(w[1], m.norm, cells, 4 * D, D, Op::Set)?;
        self.pack(m.norm, cells, D)?;
        self.linear(w[2], m.tmp, cells, D, OUT, Op::Gelu)?;
        self.pack(m.tmp, cells, OUT)?;
        self.linear(w[3], m.x, cells, OUT, OUT, Op::Set)
    }
}

impl Engine {
    pub fn image_format(&self) -> Option<ImageFormat> {
        self.projector.as_ref().map(|p| p.format)
    }

    /// Return one 3072-float row per image token, including row breaks.
    /// No conversation state is changed by a projection.
    pub fn project_image(&mut self, image: &Patches) -> Result<Vec<f32>> {
        self.project_image_with(image, None)
    }

    /// The hook may advance other conversations between completed image
    /// layers. Image activations and weights have separate scratch buffers.
    pub fn project_image_with(
        &mut self,
        image: &Patches,
        mut hook: Option<&mut dyn BetweenLayers>,
    ) -> Result<Vec<f32>> {
        let frame_bytes = self
            .projector
            .as_ref()
            .context("image input needs --mmproj")?
            .frame_bytes;
        let n = image.cols * image.rows * 4;
        let bytes = Layout::new(n, 0).bytes;
        ensure!(
            self.reserve(bytes + 2 * frame_bytes + (160 << 20))?,
            "insufficient VRAM for image"
        );
        let workspace = self.dev.allocate(bytes)?;
        let rope = self.dev.upload(&rotations())?;
        let m = Layout::new(n, workspace.addr());
        workspace.write((m.tmp - workspace.addr()) as usize, &image.pixels)?;
        let pipe = Pipeline::new(&self.dev, frame_bytes)?;
        let mut i = 0;
        loop {
            let d = &self.dev;
            let p = self.projector.as_ref().unwrap();
            let segment = Segment { d, pipe: &pipe };
            let encoder = Encoder {
                d,
                mem: &m,
                rope: rope.addr(),
            };
            if i == 0 {
                pipe.fetch(0, &p.frames[0])?;
            }
            while i < p.frames.len() {
                let w = pipe.begin(d, &p.frames, i)?;
                if i == 0 {
                    encoder.launch(
                        "vision_patch",
                        [D / 256, n / 4, 1],
                        &[w[0], m.tmp, m.x],
                        &[],
                    )?;
                    encoder.norm(w[1], m.x)?;
                } else if i <= LAYERS {
                    encoder.attention(image.cols, &w, &mut self.monitor)?;
                    encoder.feed_forward(&w, &mut self.monitor)?;
                } else {
                    encoder.merge(image.cols, &w)?;
                }
                pipe.finish(d, i)?;
                self.monitor.pace(d, n >= 1024)?;
                i += 1;
                if i < p.frames.len() && hook.as_mut().is_some_and(|h| h.ready()) {
                    break;
                }
            }
            d.stream.rest()?;
            drop(segment);
            if i == p.frames.len() {
                break;
            }
            // A callback has mutable access to the engine. A replacement
            // cannot use the suspended projector's buffers and events.
            let instance = self.instance.clone();
            hook.as_mut().unwrap().run(self)?;
            ensure!(
                std::rc::Rc::ptr_eq(&instance, &self.instance),
                "cannot replace a suspended engine"
            );
        }
        let p = self.projector.as_ref().unwrap();
        let mut result = vec![0f32; image.tokens() * OUT];
        let stride = image.cols * OUT;
        let len = image.rows * stride;
        workspace.read(0, &mut result[..len])?;
        for row in (1..image.rows).rev() {
            let src = row * stride;
            let dst = src + row * OUT;
            result.copy_within(src..src + stride, dst);
            result[dst - OUT..dst].copy_from_slice(&p.row_break);
        }
        ensure!(
            result.iter().all(|v| v.is_finite()),
            "non-finite image embeddings"
        );
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scratch_fits_all_image_geometries() {
        for n in (4..=55 * 55 * 4).step_by(4) {
            let m = Layout::new(n, 0);
            let step = CHUNK.min(m.padded / 2);
            assert!(m.q + 2 * (step * FF * 4) as u64 <= m.score);
            assert!(m.packed + ((n / 4).next_multiple_of(32) * 4 * D * 4) as u64 <= m.q);
            assert!(m.packed + (step.next_multiple_of(32) * FF * 4) as u64 <= m.q);
            assert!(m.x + (n / 4 * OUT * 4) as u64 <= m.norm);
            assert!(m.bytes < 1 << 30);
            assert!(m.padded <= 48 * 256);
            assert_eq!(
                m.bytes - m.score as usize,
                4 * HEADS * m.padded * STRIPE.min(m.padded)
            );
        }
    }
    #[test]
    fn first_rotations_use_alternating_frequencies() {
        let r = rotations();
        assert_eq!(&r[..2], &[1., 0.]);
        assert_eq!(r[HEAD + 1], 1f32.sin());
        assert_eq!(r[HEAD + 65], 10000f64.powf(-1. / 64.).sin() as f32);
    }
}
