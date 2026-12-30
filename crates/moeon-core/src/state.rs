//! Sequence-local GDP state and copy-on-write attention pages.
//! Each page has eight MQA layers plus an optional ninth for the draft.
use anyhow::{Result, ensure};
use moeon_hip::{Buffer, Device};
use std::{
    cell::RefCell,
    rc::{Rc, Weak},
};
mod archive;
mod spill;
pub use archive::Archived;
use archive::HostPage;
use spill::Storage;
pub(crate) use spill::{BLOCK as SPILL_BLOCK, Spill};

struct Page {
    data: Rc<Storage>,
    offset: usize,
    host: RefCell<Weak<HostPage>>,
    // A sibling may have already moved this page out of VRAM. Keep
    // the link weak so a device snapshot cannot retain a spill block.
    spilled: RefCell<Weak<Page>>,
}
impl Page {
    fn new(data: Rc<Storage>, offset: usize) -> Rc<Self> {
        Rc::new(Self {
            data,
            offset,
            host: Default::default(),
            spilled: Default::default(),
        })
    }
    fn allocate(dev: &Device, bytes: usize, mut count: usize) -> Result<Vec<Rc<Self>>> {
        let mut pages = Vec::with_capacity(count);
        while count != 0 {
            let group = count.min(group_size(bytes));
            let data = Rc::new(Storage::Device(dev.allocate(group * bytes)?));
            for i in 0..group {
                pages.push(Self::new(data.clone(), i * bytes));
            }
            count -= group;
        }
        Ok(pages)
    }

    fn addr(&self) -> u64 {
        self.data.addr() + self.offset as u64
    }
}

// In the default build hipMalloc rounds a 2.5 or 2.8125 MiB page up
// to 4 MiB on the XTX. With FP32 the payloads are twice as large.
// The same groups pack well for both layouts. Four base pages
// need 10 or 20 MiB, seven draft-enabled pages round to 20 or 40 MiB.
// Group only this append. A checkpoint inside a group keeps it alive.
fn group_size(bytes: usize) -> usize {
    if bytes == PAGE_BYTES { 4 } else { 7 }
}
pub const PAGE: usize = 256;
pub const PAGE_BYTES: usize = PAGE * 640 * moeon_hip::KV_BYTES * 8;
pub const PAGE_BYTES_WITH_DRAFT: usize = PAGE_BYTES + PAGE_BYTES / 8;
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
            page_bytes: if draft {
                PAGE_BYTES_WITH_DRAFT
            } else {
                PAGE_BYTES
            },
            seen: 0,
        })
    }
    pub fn len(&self) -> usize {
        self.seen
    }
    pub fn is_empty(&self) -> bool {
        self.seen == 0
    }
    /// Logical payload size. A host archive stores each page individually.
    pub fn bytes(&self) -> usize {
        STATE_BYTES + self.page_bytes * self.pages.len()
    }

    /// Charge each allocation once, even if a checkpoint references only
    /// some of its pages. Include live pinned blocks so retaining a prefix
    /// cannot keep an unaccounted portion of the spill budget in use.
    pub fn allocations(&self) -> impl Iterator<Item = (u64, usize)> + '_ {
        let mut seen = std::collections::HashSet::new();
        self.pages.iter().filter_map(move |p| {
            let base = p.data.addr();
            seen.insert(base).then_some((base, p.data.size()))
        })
    }

    pub fn retained_bytes(&self) -> usize {
        STATE_BYTES + self.allocations().map(|(_, size)| size).sum::<usize>()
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
            // A shorter snapshot can end inside an otherwise sealed block.
            // Never append to an immutable page in mapped host memory.
            if self.pages[i].data.is_pinned() || Rc::strong_count(&self.pages[i]) > 1 {
                let fresh = Page::new(Rc::new(Storage::Device(dev.allocate(self.page_bytes)?)), 0);
                // SAFETY: both pages hold page_bytes. A shared device page
                // has another owner. A shortened branch may be the final
                // owner of a pinned block, so drain before replacing it.
                unsafe {
                    dev.stream
                        .copy(fresh.addr(), self.pages[i].addr(), self.page_bytes)?;
                }
                if self.pages[i].data.is_pinned() {
                    dev.stream.rest()?;
                }
                self.pages[i] = fresh;
            } else {
                // This private page can belong to a shorter checkpoint
                // than a parked or spilled sibling. Appending changes
                // the bytes, so detach both immutable mirrors first.
                self.pages[i].spilled.take();
                if let Some(mirror) = self.pages[i].host.take().upgrade() {
                    *mirror.device.borrow_mut() = Weak::new();
                }
            }
        }
        let target = (self.seen + count).div_ceil(PAGE);
        self.pages.truncate(target);
        if self.pages.len() < target {
            self.pages.extend(Page::allocate(
                dev,
                self.page_bytes,
                target - self.pages.len(),
            )?);
        }
        Ok(())
    }
}
