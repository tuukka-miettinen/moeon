//! Sequence-local GDP state and copy-on-write attention pages.
//! Each page has eight MQA layers plus an optional ninth for the draft.
use anyhow::{Result, ensure};
use moeon_hip::{Buffer, Device};
use std::{
    cell::RefCell,
    rc::{Rc, Weak},
};
mod archive;
pub use archive::Archived;
use archive::HostPage;

struct Page {
    data: Buffer,
    host: RefCell<Weak<HostPage>>,
}
impl Page {
    fn new(data: Buffer) -> Rc<Self> {
        Rc::new(Self {
            data,
            host: Default::default(),
        })
    }
    fn addr(&self) -> u64 {
        self.data.addr()
    }
}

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
    pages: Vec<Rc<Page>>,
    page_bytes: usize,
    pub(crate) seen: usize,
}

impl State {
    pub(crate) fn new(dev: &Device, draft: bool) -> Result<Self> {
        let memory = dev.allocate(STATE_BYTES)?;
        // SAFETY: the entire fresh buffer belongs to this stream.
        unsafe {
            dev.stream.zero(memory.addr(), STATE_BYTES)?;
        }
        Ok(Self {
            memory,
            identity: Rc::new(()),
            pages: vec![],
            page_bytes: PAGE_BYTES + (draft as usize) * (PAGE_BYTES / 8),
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
        STATE_BYTES + self.page_bytes * self.pages.len()
    }
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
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
            pages: self.pages[..self.seen.div_ceil(PAGE)].to_vec(),
            page_bytes: self.page_bytes,
            seen: self.seen,
        })
    }

    /// The normal forward pass already filled the page table, including
    /// later positions. Expose only pages belonging to the captured prefix.
    pub(crate) fn restore_checkpoint(
        &self,
        dev: &Device,
        records: &Buffer,
        slot: usize,
        len: usize,
    ) -> Result<Self> {
        let offset = slot
            .checked_mul(STATE_BYTES)
            .ok_or_else(|| anyhow::anyhow!("checkpoint offset overflow"))?;
        ensure!(
            len < self.seen && offset < records.size() && records.size() - offset >= STATE_BYTES,
            "checkpoint out of range"
        );
        let memory = dev.allocate(STATE_BYTES)?;
        // SAFETY: the target pass synchronized before returning. The next
        // use of the record bank is ordered on this very same stream.
        unsafe {
            dev.stream
                .copy(memory.addr(), records.addr() + offset as u64, STATE_BYTES)?;
        }
        Ok(Self {
            memory,
            identity: Rc::new(()),
            pages: self.pages[..len.div_ceil(PAGE)].to_vec(),
            page_bytes: self.page_bytes,
            seen: len,
        })
    }
    pub(crate) fn shorten(&mut self, len: usize) {
        debug_assert!(len <= self.seen);
        // Keep only pages containing committed positions. The next append
        // overwrites any speculative tail in the last private partial page.
        self.seen = len;
        self.pages.truncate(len.div_ceil(PAGE));
    }
    pub(crate) fn prepare(
        &mut self,
        dev: &Device,
        count: usize,
        limit: usize,
        draft: bool,
    ) -> Result<()> {
        ensure!(
            draft == (self.page_bytes > PAGE_BYTES),
            "draft page layout mismatch"
        );
        ensure!(
            count > 0 && self.seen + count <= limit && limit <= MAX_CONTEXT,
            "context limit exceeded"
        );
        if !self.seen.is_multiple_of(PAGE) {
            let i = self.seen / PAGE;
            if Rc::strong_count(&self.pages[i]) > 1 {
                let fresh = dev.allocate(self.page_bytes)?;
                // SAFETY: copy from the old page while its other owner is alive.
                unsafe {
                    dev.stream
                        .copy(fresh.addr(), self.pages[i].addr(), self.page_bytes)?;
                }
                self.pages[i] = Page::new(fresh);
            } else if let Some(mirror) = self.pages[i].host.take().upgrade() {
                // The device copy is private. A parked prefix keeps the
                // unmodified host bytes but must no longer reuse this page.
                *mirror.device.borrow_mut() = Weak::new();
            }
        }
        let target = (self.seen + count).div_ceil(PAGE);
        self.pages.truncate(target);
        while self.pages.len() < target {
            self.pages.push(Page::new(dev.allocate(self.page_bytes)?));
        }
        Ok(())
    }
}
