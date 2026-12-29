//! Live KV pages can be addressed directly from HIP, even after moving
//! to host RAM. Only complete blocks leave VRAM. A branch keeps its own
//! page table and a shared allocation is charged until its last user exits.
use super::{Device, PAGE, Page, Rc, Result, State};
use moeon_hip::{Buffer, Host};
use std::cell::Cell;

pub(crate) const BLOCK: usize = 4096;
const PAGES: usize = BLOCK / PAGE;

pub(crate) struct Spill {
    pub limit: usize,
    pub window: usize,
    used: Rc<Cell<usize>>,
    pub written: usize,
    pub staged: usize,
}

impl Spill {
    pub fn new(limit: usize, window: usize) -> Self {
        Self {
            limit,
            window,
            used: Rc::default(),
            written: 0,
            staged: 0,
        }
    }

    pub fn used(&self) -> usize {
        self.used.get()
    }
}

pub(super) enum Storage {
    Device(Buffer),
    Pinned(Host, Rc<Cell<usize>>),
}

impl Storage {
    pub fn is_pinned(&self) -> bool {
        matches!(self, Self::Pinned(..))
    }
    pub fn addr(&self) -> u64 {
        match self {
            Self::Device(buf) => buf.addr(),
            Self::Pinned(buf, _) => buf.addr(),
        }
    }
    pub fn size(&self) -> usize {
        match self {
            Self::Device(buf) => buf.size(),
            Self::Pinned(buf, _) => buf.size(),
        }
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        if let Self::Pinned(data, used) = self {
            used.set(used.get() - data.size());
        }
    }
}

fn old_pages(seen: usize, window: usize) -> usize {
    seen.saturating_sub(window) / BLOCK * PAGES
}

impl State {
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
            let bytes = self.page_bytes * PAGES;
            if bytes > pool.limit - pool.used() {
                break;
            }
            if pages.iter().any(|page| page.data.is_pinned()) {
                continue;
            }
            let block = dev.registered(bytes)?;
            // Publish all pointers together. The old device allocations
            // must outlive the last copy, including on an enqueue error.
            for (i, p) in pages.iter().enumerate() {
                let dst = block.addr() + (i * self.page_bytes) as u64;
                // SAFETY: the source is a complete committed page, and the
                // block owns one disjoint page-sized destination for each.
                if let Err(e) = unsafe { dev.stream.copy(dst, p.addr(), self.page_bytes) } {
                    let _ = dev.sync();
                    return Err(e);
                }
            }
            dev.stream.rest()?;
            pool.used.set(pool.used() + bytes);
            pool.written += bytes;
            let data = Rc::new(Storage::Pinned(block, pool.used.clone()));
            for (i, p) in pages.iter_mut().enumerate() {
                *p = Page::new(data.clone(), i * self.page_bytes);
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
