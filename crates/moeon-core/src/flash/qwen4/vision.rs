//! Qwen4 still images. The projector temporarily borrows expert slots. Its
//! weights and a bounded cache of embeddings stay in RAM between requests.
mod weights;
use super::{Device, EPS, H, Session, W, buffers::Space, graph::run};
use crate::thermal::Monitor;
use anyhow::{Context, Result, ensure};
use moeon_hip::Host;
use std::{collections::VecDeque, path::Path, sync::Arc};
use weights::{Linear, Model};

const PATCH: usize = 16;
const PX: usize = PATCH * PATCH * 3;
const D: usize = 1152;
const F: usize = 4304;
const HEADS: usize = 16;
const LAYERS: usize = 27;
const QUERY: usize = 256;
const INNER: usize = 2048;
pub const IMAGE_PAD: u32 = 248056;
pub const MAX_CELLS: usize = 4096;
pub const MAX_VISUAL_TOKENS: usize = 8192;

#[derive(Clone, PartialEq, Eq)]
pub struct Image {
    pub start: usize,
    cols: usize,
    rows: usize,
    rgb: Arc<[u8]>,
}

impl Image {
    /// RGB rows at full pixel resolution, with 32 pixels per grid cell.
    pub fn new(start: usize, cols: usize, rows: usize, rgb: Vec<u8>) -> Result<Self> {
        ensure!(
            cols > 0 && rows > 0 && cols <= MAX_CELLS / rows && rgb.len() == cols * rows * 4 * PX,
            "invalid Qwen4 image grid"
        );
        Ok(Self {
            start,
            cols,
            rows,
            rgb: rgb.into(),
        })
    }
    pub fn cells(&self) -> usize {
        self.cols * self.rows
    }
    fn matches(&self, o: &Self) -> bool {
        self.cols == o.cols && self.rows == o.rows && self.rgb == o.rgb
    }
}

// The rotary position is [time, row << 16 | column]. Text advances one at a
// time. A whole image advances by the length of its longest edge.
fn positions(ids: &[u32], images: &[Image], out: &mut [[u32; 2]]) -> Result<(usize, usize)> {
    let mut at = 0;
    let mut shift = 0;
    let mut total = 0;
    for pic in images {
        let start = pic.start;
        let end = start
            .checked_add(pic.cells())
            .context("image position overflow")?;
        ensure!(
            start >= at && end <= ids.len() && ids[start..end].iter().all(|&id| id == IMAGE_PAD),
            "invalid Qwen4 image placement"
        );
        total += pic.cells();
        ensure!(
            total <= MAX_VISUAL_TOKENS,
            "Qwen4 image token budget exceeded"
        );
        for (i, p) in out[at..start].iter_mut().enumerate() {
            *p = [(at + i - shift) as u32, 0];
        }
        for (j, p) in out[start..end].iter_mut().enumerate() {
            *p = [
                (start - shift) as u32,
                (((j / pic.cols) << 16) | (j % pic.cols)) as u32,
            ];
        }
        at = end;
        shift += pic.cells() - pic.cols.max(pic.rows);
    }
    Ok((at, shift))
}

pub(super) struct Vision {
    model: Model,
    staging: Host,
    vectors: Host,
    positions: Host,
    images: Vec<Image>,
    cache: VecDeque<(Image, Vec<u8>)>,
    placed: usize,
    shift: usize,
}

struct Work {
    rgb: u64,
    rot: u64,
    x: u64,
    h: u64,
    q: u64,
    k: u64,
    v: u64,
    tmp: u64,
    s: u64,
    p: u64,
    z: u64,
    part: u64,
}

impl Work {
    fn layout(space: &mut Space, n: usize) -> Self {
        let np = n.next_multiple_of(32);
        let wide = np * HEADS * 128 * 4;
        let batch = HEADS * QUERY * 4;
        Self {
            rgb: space.get(n * PX),
            rot: space.get(n * 36 * 4),
            x: space.get(n * D * 4),
            h: space.get(n * D * 4),
            q: space.get(wide),
            k: space.get(wide),
            v: space.get(wide),
            tmp: space.get((n * 3 * D * 4).max(INNER.min(n) * F.next_multiple_of(32) * 4)),
            s: space.get(batch * np),
            p: space.get(batch * np),
            z: space.get(batch),
            part: space.get(batch * np.div_ceil(1024) * 128),
        }
    }
}

impl Vision {
    fn new(device: &Device, path: &Path, ctx: usize) -> Result<Self> {
        Ok(Self {
            model: Model::load(device, path)?,
            staging: device.registered(MAX_CELLS * 4 * (PX + 36 * 4))?,
            positions: device.registered(ctx * 8)?,
            vectors: device.registered(MAX_VISUAL_TOKENS * H * 4)?,
            cache: VecDeque::new(),
            images: Vec::new(),
            placed: 0,
            shift: 0,
        })
    }
    pub fn clear(&mut self) {
        self.placed = 0;
        self.shift = 0;
        self.images.clear();
    }

    pub fn placement(&self) -> (u64, u32, u32) {
        (self.positions.addr(), self.placed as u32, self.shift as u32)
    }

    /// The caller synchronized the last input, so it is safe to reuse
    /// host staging and the position array.
    fn stage(
        &mut self,
        d: &Device,
        monitor: &mut Monitor,
        pic: &Image,
        base: u64,
        output: u64,
        cancelled: &impl Fn() -> bool,
    ) -> Result<bool> {
        let cols = pic.cols * 2;
        let rows = pic.rows * 2;
        let n = cols * rows;
        let np = n.next_multiple_of(32);
        let w = Work::layout(
            &mut Space::new(base + self.model.packed.size().next_multiple_of(256) as u64),
            n,
        );
        let rot_len = cols.max(rows) * 36 * 4;
        let pixels = pic.rgb.len();
        // SAFETY: n <= 4 * MAX_CELLS. No earlier DMA can still be active.
        let stage = unsafe { self.staging.as_bytes_mut() };
        stage[..pixels].copy_from_slice(&pic.rgb);
        let rot: &mut [f32] = bytemuck::cast_slice_mut(&mut stage[pixels..pixels + rot_len]);
        for (i, pair) in rot.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let angle = (i / 18) as f64 * 10000f64.powf(-((i % 18) as f64) / 18.);
            pair[0] = angle.cos() as f32;
            pair[1] = angle.sin() as f32;
        }
        // SAFETY: all buffers are carved from the reservation for the
        // largest picture. Zero the 56 unused values per padded head.
        unsafe {
            d.stream.copy(w.rgb, self.staging.addr(), pixels)?;
            d.stream
                .copy(w.rot, self.staging.addr() + pixels as u64, rot_len)?;
            d.stream.zero(w.v, np * HEADS * 128 * 4)?;
        }
        run(
            d,
            "v_patches",
            [D / 128, n.div_ceil(8)],
            128,
            [
                w.rgb,
                base,
                base + (PX * D * 4) as u64,
                base + ((PX + 1) * D * 4) as u64,
                w.x,
            ],
            [cols as u32, n as u32, rows as u32],
        )?;
        let norm = |offset| {
            run(
                d,
                "v_norm",
                [n, 1],
                128,
                [w.x, base + offset, w.h],
                [D as u32, EPS.to_bits()],
            )
        };
        let mat = |m: Linear, t: usize, x: u64, y: u64, add: u64| {
            let weight = base + m.offset;
            run(
                d,
                "v_gemm",
                [t.div_ceil(128), m.rows.div_ceil(128)],
                256,
                [weight, x, add, y, weight + (2 * m.rows * m.cols) as u64],
                [t as u32, m.cols as u32, m.rows as u32],
            )
        };
        let gelu = |x, len: usize, exact: bool| {
            run(
                d,
                "v_act",
                [len.div_ceil(1024), 1],
                256,
                [x],
                [exact as u32, len as u32],
            )
        };
        for b in &self.model.blocks {
            if cancelled() {
                d.sync()?;
                return Ok(false);
            }
            norm(b.norm)?;
            mat(b.qkv, n, w.h, w.tmp, 0)?;
            run(
                d,
                "v_split",
                [n, 1],
                256,
                [w.tmp, w.rot, w.q, w.k, w.v],
                [n as u32, np as u32, cols as u32],
            )?;
            let parts = np.div_ceil(1024);
            for start in (0..n).step_by(QUERY) {
                let count = (n - start).min(QUERY);
                let ptr = [w.q, w.k, w.v, w.s, w.p, w.z, w.part, w.h];
                let k = [
                    n as u32,
                    np as u32,
                    start as u32,
                    count as u32,
                    parts as u32,
                ];
                run(d, "v_dot", [HEADS * 2, n.div_ceil(128)], 256, ptr, k)?;
                run(d, "v_soft", [count, HEADS], 256, ptr, k)?;
                run(d, "v_val", [HEADS * 2, parts], 256, ptr, k)?;
                run(d, "v_sum", [count, HEADS], 128, ptr, k)?;
            }
            mat(b.out, n, w.h, 0, w.x)?;
            norm(b.norm + (2 * D * 4) as u64)?;
            for start in (0..n).step_by(INNER) {
                let count = INNER.min(n - start);
                let off = (start * D * 4) as u64;
                mat(b.up, count, w.h + off, w.tmp, 0)?;
                gelu(w.tmp, count * b.up.rows, false)?;
                mat(b.down, count, w.tmp, 0, w.x + off)?;
            }
            monitor.pace(d, n >= 1024)?;
        }
        let count = pic.cells();
        norm(self.model.final_norm)?;
        run(d, "v_fold", [count, 1], 128, [w.h, w.tmp], [cols as u32])?;
        mat(self.model.merge, count, w.tmp, w.h, 0)?;
        gelu(w.h, count * 4 * D, true)?;
        mat(self.model.project, count, w.h, w.tmp, 0)?;
        // SAFETY: positions() checked the total number of vectors.
        unsafe {
            d.stream.copy(output, w.tmp, count * H * 4)?;
        }
        d.sync()?;
        Ok(true)
    }

    fn inject(&self, d: &Device, pos: usize, n: usize, hidden: u64) -> Result<()> {
        let mut offset = 0;
        for pic in &self.images {
            let from = pos.max(pic.start);
            let to = (pos + n).min(pic.start + pic.cells());
            if from < to {
                let x = self.vectors.addr() + ((offset + from - pic.start) * H * 4) as u64;
                let dst = hidden + ((from - pos) * W * 4) as u64;
                run(d, "v_put", [to - from, 1], 256, [x, dst], [])?;
            }
            offset += pic.cells();
        }
        Ok(())
    }
}

impl Session {
    pub fn attach_vision(&mut self, path: &Path) -> Result<()> {
        self.reset()?;
        self.vision = Some(Vision::new(&self.device, path, self.context)?);
        Ok(())
    }

    pub(super) fn prepare_images(
        &mut self,
        ids: &[u32],
        images: &[Image],
        cancelled: &impl Fn() -> bool,
    ) -> Result<bool> {
        if images.is_empty() {
            return Ok(true);
        }
        let v = self
            .vision
            .as_mut()
            .context("Qwen4 image input requires --mmproj FILE")?;
        // SAFETY: reset synchronized the previous request, and the mapping
        // holds the entire context in pairs of u32.
        let out = bytemuck::cast_slice_mut(unsafe { v.positions.as_bytes_mut() });
        (v.placed, v.shift) = positions(ids, images, out)?;
        let mut extent = Space::new(0);
        extent.get(v.model.packed.size());
        Work::layout(
            &mut extent,
            images.iter().map(|x| x.cells()).max().unwrap() * 4,
        );
        let mut base = None;
        let mut offset = 0;
        for pic in images {
            if cancelled() {
                return Ok(false);
            }
            let next = offset + pic.cells() * H * 4;
            if let Some(i) = v.cache.iter().position(|(img, _)| img.matches(pic)) {
                let entry = v.cache.remove(i).unwrap();
                // SAFETY: producers of earlier images have synchronized.
                (unsafe { v.vectors.as_bytes_mut() })[offset..next].copy_from_slice(&entry.1);
                v.cache.push_front(entry);
            } else {
                let addr = match base {
                    Some(p) => p,
                    None => {
                        let p =
                            self.cache
                                .prepare(&self.device, self.tokens.len(), extent.size())?;
                        // SAFETY: packed bytes occupy the first part of this
                        // reservation, and the mapping lives for the session.
                        unsafe {
                            self.device.stream.copy(
                                p,
                                v.model.packed.addr(),
                                v.model.packed.size(),
                            )?;
                        }
                        base = Some(p);
                        p
                    }
                };
                if !v.stage(
                    &self.device,
                    &mut self.monitor,
                    pic,
                    addr,
                    v.vectors.addr() + offset as u64,
                    cancelled,
                )? {
                    return Ok(false);
                }
                // SAFETY: stage initialized these rows and completed DMA.
                let bytes = &(unsafe { v.vectors.as_bytes_mut() })[offset..next];
                ensure!(
                    bytemuck::cast_slice::<u8, f32>(bytes)
                        .iter()
                        .all(|x| x.is_finite()),
                    "nonfinite Qwen4 image embedding"
                );
                v.cache.push_front((pic.clone(), bytes.to_vec()));
                while v.cache.len() > 32
                    || v.cache.iter().map(|(img, _)| img.cells()).sum::<usize>() > MAX_VISUAL_TOKENS
                {
                    v.cache.pop_back();
                }
            }
            offset = next;
        }
        v.images = images.to_vec();
        Ok(true)
    }

    pub(super) fn inject_images(&self, pos: usize, n: usize, hidden: u64) -> Result<()> {
        if let Some(v) = &self.vision {
            v.inject(&self.device, pos, n, hidden)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separate_pictures_preserve_the_text_clock() {
        let mut ids = vec![42; 16];
        ids[2..8].fill(IMAGE_PAD);
        ids[11..15].fill(IMAGE_PAD);
        let a = Image::new(2, 3, 2, vec![0; 6 * 4 * PX]).unwrap();
        let b = Image::new(11, 2, 2, vec![0; 4 * 4 * PX]).unwrap();
        let mut grid = [[0; 2]; 16];
        let (end, shift) = positions(&ids, &[a.clone(), b], &mut grid).unwrap();
        assert_eq!((end, shift), (15, 5));
        assert_eq!(grid[7], [2, (1 << 16) | 2]);
        assert_eq!(grid[8], [5, 0]);
        assert_eq!(grid[11], [8, 0]);
        assert!(positions(&ids, &[a.clone(), a], &mut grid).is_err());
        assert!(Image::new(0, 0, 1, vec![]).is_err());
    }
}
