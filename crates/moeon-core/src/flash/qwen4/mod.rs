//! Qwen4 35B-A3B UD-Q4_K_XL. An independent, single-session HIP path for
//! the RX 7900 XTX. The generic Flash session remains a reference backend.
mod buffers;
mod generate;
mod graph;
mod model;
mod pack;
mod prefix;
mod prompt;
mod residency;
mod scores;
#[cfg(test)]
mod tests;
mod vision;
pub use generate::{Options, Timings};
pub use scores::{Choice, Selection};
pub use vision::{IMAGE_PAD, Image, MAX_CELLS, MAX_VISUAL_TOKENS};

use super::{Checkpoint, EPS, Family, VOCAB, layout, matrix::Matrix};
use crate::thermal::Monitor;
use anyhow::{Result, ensure};
use moeon_hip::Device;

const H: usize = 2048;
const W: usize = 4 * H;
const M: usize = 512;
const L: usize = 40;
const E: usize = 256;
const MIB: usize = 1 << 20;
const ROWS: usize = 6;
const RING: usize = ROWS + 1;
const LOGITS: usize = 262144;

pub struct Session {
    device: Device,
    model: model::Model,
    vision: Option<vision::Vision>,
    cache: residency::Residency,
    fixed: buffers::Fixed,
    ring: usize,
    tokens: Vec<u32>,
    prefix: prefix::Prefix,
    monitor: Monitor,
    context: usize,
}

impl Session {
    pub fn open(cp: &Checkpoint, context: usize, mtp: bool) -> Result<Self> {
        model::check(cp)?;
        ensure!(
            (1..=cp.max_context()).contains(&context),
            "invalid Qwen4 context"
        );
        let net = layout::Network::read(&cp.weights, cp.dims)?;
        let draft = mtp
            .then(|| layout::Draft::read(&cp.weights, cp.dims))
            .transpose()?;
        let device = Device::qwen4()?;
        let mut monitor = Monitor::new(&device.info.pci)?;
        #[cfg(target_os = "linux")]
        cp.weights.sequential_grams(true);
        let model = model::Model::load(&device, &net, draft.as_ref(), &mut monitor);
        #[cfg(target_os = "linux")]
        cp.weights.sequential_grams(false);
        let model = model?;
        let fixed = buffers::Fixed::new(&device, context)?;
        let cache = residency::Residency::new(&device, &net, draft.as_ref(), &model, &mut monitor)?;
        ensure!(
            cache.fits(context, MIB),
            "Qwen4 context exceeds available VRAM"
        );
        let mut session = Self {
            device,
            model,
            vision: None,
            monitor,
            cache,
            context,
            fixed,
            ring: 0,
            tokens: Vec::new(),
            prefix: prefix::Prefix::default(),
        };
        session.reset()?;
        session.cache.prepare(&session.device, 1, 0)?;
        session.device.sync()?;
        Ok(session)
    }
    pub fn resident(&self) -> usize {
        self.cache.count()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.device.sync();
    }
}

impl Session {
    pub fn reset(&mut self) -> Result<()> {
        self.ring = 0;
        self.prefix.clear();
        self.tokens.clear();
        if let Some(v) = &mut self.vision {
            v.clear();
        }
        // SAFETY: this is a complete allocated recurrent state. Earlier KV
        // is masked out by position; a new request starts at position zero.
        unsafe {
            self.device
                .stream
                .zero(self.fixed.states[0], buffers::STATE)?;
            self.device
                .stream
                .zero(self.fixed.matrix, buffers::MATRIX)?;
        }
        self.device.sync()
    }

    fn upload_ids(&mut self, ids: &[u32]) -> Result<u64> {
        ensure!(
            !ids.is_empty()
                && ids.len() <= buffers::CHUNK
                && self.tokens.len() + ids.len() <= self.context,
            "invalid Qwen4 token count"
        );
        ensure!(
            ids.iter().all(|&id| (id as usize) < VOCAB),
            "Qwen4 token out of range"
        );
        // SAFETY: prior consumers have completed before staging the next pass.
        (unsafe { self.fixed.ids.as_bytes_mut() })[..ids.len() * 4]
            .copy_from_slice(bytemuck::cast_slice(ids));
        Ok(self.fixed.ids.addr())
    }

    fn commit(&mut self, ids: &[u32]) -> Result<()> {
        // The leading token is always real. All later rows contributed
        // only a rank-one update and a decay per head, still in FP32.
        if ids.len() > 1 {
            graph::run(
                &self.device,
                "d_apply",
                [16, buffers::DELTA * 32],
                256,
                [self.fixed.matrix, self.fixed.changes],
                [(ids.len() - 1) as u32],
            )?;
        }
        self.ring = (self.ring + ids.len()) % RING;
        self.tokens.extend_from_slice(ids);
        Ok(())
    }
    /// Decode consecutive tokens without drafting. Intended for comparison
    /// with the generic CPU session and for exact verification tests.
    pub fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.device.sync()?;
        self.prefix.clear();
        ensure!(!ids.is_empty(), "empty Qwen4 input");
        for group in ids.chunks(ROWS) {
            self.monitor.poll(&self.device)?;
            let p = self.upload_ids(group)?;
            self.cache
                .prepare(&self.device, self.tokens.len() + group.len(), 0)?;
            self.verify(p, self.tokens.len(), group.len(), true)?;
            self.device.sync()?;
            self.commit(group)?;
        }
        self.device.sync()?;
        let mut row = vec![0f32; VOCAB];
        self.fixed
            .scores
            .read((ids.len() - 1) % ROWS * LOGITS * 4, &mut row)?;
        ensure!(row.iter().all(|v| v.is_finite()), "nonfinite Qwen4 logits");
        Ok(row)
    }
}
