//! A second, optional prefix store in pinned host memory.
//! A parked state owns its recurrent copy and shares immutable KV pages.
//! Mirror links are weak in both directions. Evicting a host checkpoint
//! never pins its GPU storage, and GPU address reuse cannot alias a hit.
use super::{Device, Page, Rc, RefCell, Result, STATE_BYTES, State, Weak, ensure};
use moeon_hip::Host;

pub(super) struct HostPage {
    data: Saved,
    pub(super) device: RefCell<Weak<Page>>,
}

// A live spill block already contains the exact immutable bytes. Share
// that block instead of copying pinned memory to a second host cache.
enum Saved {
    Copy(Host),
    Shared(Rc<Page>),
}

impl Saved {
    fn addr(&self) -> u64 {
        match self {
            Self::Copy(data) => data.addr(),
            Self::Shared(page) => page.addr(),
        }
    }
}

pub struct Archived {
    owner: Weak<()>,
    memory: Host,
    pages: Vec<Rc<HostPage>>,
    page_bytes: usize,
    seen: usize,
}

impl Archived {
    pub fn bytes(&self) -> usize {
        STATE_BYTES + self.pages.len() * self.page_bytes
    }
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }
    pub fn page_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.pages.iter().map(|p| p.data.addr())
    }
    fn missing(&self) -> usize {
        self.pages
            .iter()
            .filter(|p| p.device.borrow().strong_count() == 0)
            .count()
    }
    pub fn restore_bytes(&self) -> usize {
        STATE_BYTES + self.page_bytes * self.missing()
    }
    pub(crate) fn save(dev: &Device, owner: &Rc<()>, source: &State) -> Result<Self> {
        let memory = dev.mapped(STATE_BYTES)?;
        let mut pages = Vec::with_capacity(source.pages.len());
        let mut copies = vec![(memory.addr(), source.memory.addr(), STATE_BYTES)];
        for page in &source.pages[..source.seen.div_ceil(super::PAGE)] {
            let existing = page.host.borrow().upgrade();
            let saved = if let Some(other) = existing {
                other
            } else {
                let data = if page.data.is_pinned() {
                    Saved::Shared(page.clone())
                } else {
                    let data = dev.mapped(source.page_bytes)?;
                    copies.push((data.addr(), page.addr(), source.page_bytes));
                    Saved::Copy(data)
                };
                let saved = Rc::new(HostPage {
                    data,
                    device: RefCell::new(Rc::downgrade(page)),
                });
                *page.host.borrow_mut() = Rc::downgrade(&saved);
                saved
            };
            pages.push(saved);
        }
        // SAFETY: all allocations live through the synchronous drain. A
        // new host allocation receives exactly one in-bounds device copy.
        unsafe {
            transfer(dev, copies)?;
        }
        Ok(Self {
            owner: Rc::downgrade(owner),
            memory,
            pages,
            page_bytes: source.page_bytes,
            seen: source.seen,
        })
    }

    pub(crate) fn load(&self, dev: &Device, owner: &Rc<()>) -> Result<State> {
        ensure!(
            self.owner.ptr_eq(&Rc::downgrade(owner)),
            "checkpoint belongs to another engine"
        );
        let memory = dev.allocate(STATE_BYTES)?;
        let mut pages = Vec::with_capacity(self.pages.len());
        let mut copies = vec![(memory.addr(), self.memory.addr(), STATE_BYTES)];
        // This worker owns all weak links. Allocate the missing pages as
        // one batch before publishing any mirrors or starting the copies.
        let mut missing = Page::allocate(dev, self.page_bytes, self.missing())?.into_iter();
        for page in &self.pages {
            let existing = page.device.borrow().upgrade();
            let live = if let Some(other) = existing {
                other
            } else {
                let fresh = missing.next().expect("counted missing mirror");
                copies.push((fresh.addr(), page.data.addr(), self.page_bytes));
                *fresh.host.borrow_mut() = Rc::downgrade(page);
                *page.device.borrow_mut() = Rc::downgrade(&fresh);
                fresh
            };
            pages.push(live);
        }
        // SAFETY: every new device page receives one in-bounds
        // host copy. No buffer is exposed until the stream completes.
        unsafe {
            transfer(dev, copies)?;
        }
        Ok(State {
            memory,
            identity: Rc::new(()),
            pages,
            page_bytes: self.page_bytes,
            seen: self.seen,
        })
    }
}

// SAFETY: the caller keeps non-overlapping destinations and readable
// sources of the specified sizes alive through the return of this call.
unsafe fn transfer(dev: &Device, copies: Vec<(u64, u64, usize)>) -> Result<()> {
    for (dst, src, size) in copies {
        // SAFETY: see the lifetime and bounds requirements above.
        if let Err(e) = unsafe { dev.stream.copy(dst, src, size) } {
            let _ = dev.stream.sync();
            return Err(e);
        }
    }
    dev.stream.rest()
}
