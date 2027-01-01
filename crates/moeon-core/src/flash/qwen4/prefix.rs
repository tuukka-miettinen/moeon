//! One live conversation plus its last prompt boundary. KV pages and
//! n-gram history are append-only below a verified prefix. Saving just
//! the recurrent state, last hidden rows and draft ring is enough to
//! handle a retry or re-encoded tool call without copying the whole KV.
use super::{
    Image, ROWS, Session, VOCAB, W,
    buffers::{DKV, MATRIX, STATE},
};
use anyhow::Result;
use moeon_hip::Host;

const HIDDEN: usize = ROWS * W * 4;

#[derive(Default)]
pub(super) struct Prefix {
    copy: Option<Host>,
    len: usize,
    last: usize,
    live: usize,
    draft: bool,
    images: Vec<Image>,
}
impl Prefix {
    pub fn clear(&mut self) {
        self.len = 0;
        self.live = 0;
        self.images.clear();
    }
    fn matches(&self, new: &[Image], n: usize) -> bool {
        new.iter()
            .take_while(|pic| pic.start < n)
            .eq(self.images.iter())
    }
    pub fn extend(&mut self, last: usize) {
        if self.len > 0 {
            self.live = last;
        }
    }
}

impl Session {
    /// Retain the last prompt in pinned memory for one-slot serving.
    pub fn enable_prefix_cache(&mut self) -> Result<()> {
        if self.prefix.copy.is_none() {
            self.prefix.copy = Some(self.device.registered(STATE + HIDDEN + DKV + MATRIX)?);
        }
        Ok(())
    }

    fn transfer_prefix(&self, save: bool, last: usize, draft: bool) -> Result<()> {
        let f = &self.fixed;
        let base = self.prefix.copy.as_ref().unwrap().addr();
        let data = [
            (f.matrix, STATE + HIDDEN + DKV, MATRIX),
            (f.states[self.ring], 0, STATE),
            (f.decode.st, STATE, last * W * 4),
            (f.dkv, STATE + HIDDEN, if draft { DKV } else { 0 }),
        ];
        for (gpu, offset, bytes) in data {
            if bytes == 0 {
                continue;
            }
            let ram = base + offset as u64;
            let (dst, src) = if save { (ram, gpu) } else { (gpu, ram) };
            // SAFETY: all three allocations have the sizes above. Last is
            // the number of committed rows, 1..=ROWS. No overlapping use.
            unsafe {
                self.device.stream.copy(dst, src, bytes)?;
            }
        }
        self.device.sync()
    }

    pub(super) fn save_prompt(&mut self, last: usize, images: &[Image], draft: bool) -> Result<()> {
        if self.prefix.copy.is_none() {
            return Ok(());
        }
        self.transfer_prefix(true, last, draft)?;
        self.prefix.len = self.tokens.len();
        self.prefix.last = last;
        self.prefix.draft = draft;
        self.prefix.images = images.to_vec();
        Ok(())
    }

    /// Return the number of final hidden rows to pair with future IDs.
    /// Invalidate both candidates before launching any mutable work.
    pub(super) fn resume(&mut self, ids: &[u32], images: &[Image], draft: bool) -> Result<usize> {
        let p = &self.prefix;
        let live =
            p.live != 0 && ids.starts_with(&self.tokens) && p.matches(images, self.tokens.len());
        let saved =
            p.len != 0 && ids.starts_with(&self.tokens[..p.len]) && p.matches(images, p.len);
        if (!live && !saved) || (draft && !p.draft) {
            self.reset()?;
            return Ok(0);
        }
        let (last, n) = if live {
            (p.live, self.tokens.len())
        } else {
            (p.last, p.len)
        };
        self.prefix.clear();
        if let Some(v) = &mut self.vision {
            v.clear();
        }
        if !live {
            self.ring = 0;
            self.tokens.truncate(n);
            self.transfer_prefix(false, last, draft)?;
        }
        Ok(last)
    }

    pub(super) fn repeat_head(&self, last: usize, mode: super::Selection) -> Result<()> {
        self.enter(last - 1, 1, Some(self.model.head), 0, false)?;
        let x = self.fixed.decode.x;
        self.mix(self.model.head, x, 1)?;
        self.head(x, 1, VOCAB)?;
        self.select_scores(1, mode)
    }
}
