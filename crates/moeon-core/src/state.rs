//! Sequence-local GDP state and copy-on-write attention pages.
//! One page includes all eight MQA layers, so a sequence needs one table.
use anyhow::{Result, ensure};
use moeon_hip::{Buffer, Device};
use std::rc::Rc;

pub const PAGE: usize = 256;
pub const PAGE_BYTES: usize = PAGE * 640 * 2 * 8;
// The last row holds the final hidden vector for a future draft step.
pub const STATE_BYTES: usize = (32 * (1536 * 128 + 3 * 16896) + 3072) * 4;
pub const MAX_CONTEXT: usize = 1 << 20;
pub const MAX_SEQUENCES: usize = 8;

/// A snapshot shares finished pages. The recurrent state is copied because
/// each step mutates every layer. Access is confined to the GPU worker.
pub struct State {
    pub(crate) memory: Buffer,
    pub(crate) identity: Rc<()>,
    pages: Vec<Rc<Buffer>>,
    pub(crate) seen: usize,
}

impl State {
    pub(crate) fn new(dev: &Device) -> Result<Self> {
        let memory = dev.allocate(STATE_BYTES)?;
        // SAFETY: the entire fresh buffer belongs to this stream.
        unsafe {
            dev.stream.zero(memory.addr(), STATE_BYTES)?;
        }
        Ok(Self {
            memory,
            identity: Rc::new(()),
            pages: vec![],
            seen: 0,
        })
    }
    pub fn len(&self) -> usize {
        self.seen
    }
    pub fn is_empty(&self) -> bool {
        self.seen == 0
    }
    /// Conservative charge for prefix admission, including shared pages.
    pub fn bytes(&self) -> usize {
        STATE_BYTES + PAGE_BYTES * self.pages.len()
    }
    pub fn page_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.pages.iter().map(|p| p.addr())
    }
    pub(crate) fn snapshot(&self, dev: &Device) -> Result<Self> {
        let memory = dev.allocate(STATE_BYTES)?;
        // SAFETY: source operations and the copy are ordered on the worker.
        unsafe {
            dev.stream
                .copy(memory.addr(), self.memory.addr(), STATE_BYTES)?;
        }
        Ok(Self {
            memory,
            identity: Rc::new(()),
            pages: self.pages.clone(),
            seen: self.seen,
        })
    }
    pub(crate) fn shorten(&mut self, len: usize) {
        debug_assert!(len <= self.seen);
        // Keep only pages containing committed positions. The next append
        // overwrites any speculative tail in the last private partial page.
        self.seen = len;
        self.pages.truncate(len.div_ceil(PAGE));
    }
    pub(crate) fn prepare(&mut self, dev: &Device, count: usize, limit: usize) -> Result<()> {
        ensure!(
            count > 0 && self.seen + count <= limit && limit <= MAX_CONTEXT,
            "context limit exceeded"
        );
        if !self.seen.is_multiple_of(PAGE) {
            let i = self.seen / PAGE;
            if Rc::strong_count(&self.pages[i]) > 1 {
                let fresh = dev.allocate(PAGE_BYTES)?;
                // SAFETY: copy from the old page while its other owner is alive.
                unsafe {
                    dev.stream
                        .copy(fresh.addr(), self.pages[i].addr(), PAGE_BYTES)?;
                }
                self.pages[i] = Rc::new(fresh);
            }
        }
        let target = (self.seen + count).div_ceil(PAGE);
        while self.pages.len() < target {
            self.pages.push(Rc::new(dev.allocate(PAGE_BYTES)?));
        }
        Ok(())
    }
}
