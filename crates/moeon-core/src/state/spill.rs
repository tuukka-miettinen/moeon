//! Live KV pages can be addressed directly from HIP, even after moving
//! to host RAM. Only complete blocks leave VRAM. A branch keeps its own
//! page table and a shared allocation is charged until its last user exits.
use super::{Device, PAGE, Page, Rc, Result, State};
use moeon_hip::{Buffer, Host, Launch};
use std::cell::Cell;

pub(crate) const BLOCK: usize = 4096;
const PAGES: usize = BLOCK / PAGE;
// Each 640-element KV row contains a 128-element index key. Keeping a
// compact copy of that fifth in VRAM avoids a scan of all RAM on every
// target and draft step. The host copy remains complete and immutable.
const RATIO: usize = 640 / 128;

#[derive(Default)]
pub(super) struct Usage {
    host: Cell<usize>,
    index: Cell<usize>,
}

pub(crate) struct Spill {
    pub limit: usize,
    pub window: usize,
    usage: Rc<Usage>,
    pub written: usize,
    pub staged: usize,
}

impl Spill {
    pub fn new(limit: usize, window: usize) -> Self {
        Self {
            limit,
            window,
            usage: Rc::default(),
            written: 0,
            staged: 0,
        }
    }

    pub fn used(&self) -> usize {
        self.usage.host.get()
    }

    pub fn index_bytes(&self) -> usize {
        self.usage.index.get()
    }
}

pub(super) enum Storage {
    Device(Buffer),
    Pinned {
        data: Host,
        index: Option<Buffer>,
        usage: Rc<Usage>,
    },
}

impl Storage {
    pub fn is_pinned(&self) -> bool {
        matches!(self, Self::Pinned { .. })
    }
    pub fn addr(&self) -> u64 {
        match self {
            Self::Device(buf) => buf.addr(),
            Self::Pinned { data, .. } => data.addr(),
        }
    }
    pub fn size(&self) -> usize {
        match self {
            Self::Device(buf) => buf.size(),
            Self::Pinned { data, index, .. } => {
                data.size() + index.as_ref().map_or(0, Buffer::size)
            }
        }
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        if let Self::Pinned { data, index, usage } = self {
            usage.host.set(usage.host.get() - data.size());
            if let Some(keys) = index {
                usage.index.set(usage.index.get() - keys.size());
            }
        }
    }
}

fn old_pages(seen: usize, window: usize) -> usize {
    seen.saturating_sub(window) / BLOCK * PAGES
}

impl State {
    /// One entry per ordinary page. Zero means to read the index from
    /// the original row, including when VRAM was too scarce for a copy.
    pub(crate) fn index_pages(&self) -> impl Iterator<Item = u64> + '_ {
        self.pages.iter().map(|p| match &*p.data {
            Storage::Pinned {
                index: Some(keys), ..
            } => keys.addr() + (p.offset / RATIO) as u64,
            _ => 0,
        })
    }

    /// Return zero-based page indices, including pages shared with a
    /// longer parent. The open page is moved back by prepare() before use.
    pub(crate) fn pinned_pages(&self) -> impl Iterator<Item = usize> + '_ {
        self.pages
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.data.is_pinned().then_some(i))
    }

    pub(crate) fn spill(&mut self, dev: &Device, pool: &mut Spill) -> Result<()> {
        let end = old_pages(self.seen, pool.window);
        for pages in self.pages[..end].as_chunks_mut::<PAGES>().0 {
            if pages.iter().any(|page| page.data.is_pinned()) {
                continue;
            }
            // A branch made before eviction still has the original
            // device pages. Check every page because branches can split
            // inside a block. Reuse costs no budget even if the pool is
            // full. The sole inference thread owns all the strong refs.
            if pages.iter().all(|p| p.spilled.borrow().strong_count() > 0) {
                for p in pages {
                    let shared = p.spilled.borrow().upgrade().unwrap();
                    *p = shared;
                }
                continue;
            }
            let bytes = self.page_bytes * PAGES;
            if bytes > pool.limit - pool.used() {
                continue;
            }
            let block = dev.registered(bytes)?;
            // This optimization is optional. Leave room for appending the
            // next block and keep direct mapped reads as a fallback.
            let index = (dev.free()? >= (128 << 20) + bytes / RATIO)
                .then(|| dev.allocate(bytes / RATIO))
                .transpose()?;
            // Publish all pointers together. The old device allocations
            // must outlive the last copy, including on an enqueue error.
            let move_page = |(i, p): (usize, &Rc<Page>)| -> Result<()> {
                let offset = i * self.page_bytes;
                // SAFETY: each complete page owns a disjoint destination.
                // The optional copy reads 128 elements per 640-element row
                // across every target and draft layer of that same page.
                unsafe {
                    if let Some(keys) = &index {
                        let rows = self.page_bytes / (640 * moeon_hip::KV_BYTES);
                        let dst = keys.addr() + (offset / RATIO) as u64;
                        dev.run(
                            "index_copy",
                            [rows as u32, 1, 1],
                            128,
                            Launch::args(&[p.addr(), dst], &[]),
                        )?;
                    }
                    dev.stream
                        .copy(block.addr() + offset as u64, p.addr(), self.page_bytes)
                }
            };
            if let Err(e) = pages.iter().enumerate().try_for_each(move_page) {
                let _ = dev.sync();
                return Err(e);
            }
            dev.stream.rest()?;
            pool.usage.host.set(pool.used() + bytes);
            pool.usage
                .index
                .set(pool.index_bytes() + index.as_ref().map_or(0, Buffer::size));
            pool.written += bytes;
            let data = Rc::new(Storage::Pinned {
                data: block,
                index,
                usage: pool.usage.clone(),
            });
            for (i, p) in pages.iter_mut().enumerate() {
                let moved = Page::new(data.clone(), i * self.page_bytes);
                if Rc::strong_count(p) > 1 {
                    *p.spilled.borrow_mut() = Rc::downgrade(&moved);
                }
                *p = moved;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_complete_blocks_before_the_window_are_eligible() {
        for window in [BLOCK, 8 * BLOCK, super::super::MAX_CONTEXT] {
            assert_eq!(old_pages(0, window), 0);
            assert_eq!(old_pages(window + BLOCK - 1, window), 0);
            assert_eq!(old_pages(window + BLOCK, window), PAGES);
            assert_eq!(old_pages(window + 2 * BLOCK + 1, window), 2 * PAGES);
        }
    }
}
