//! Compact expert residency. Each layer has its own pitch. The first bank
//! stays put. Extra slots grow upwards in a shared buffer, while prompt work
//! and 4096-position KV pages grow downwards. Nonresident addresses refer
//! directly to mapped, page-locked weights in RAM. No disk reads at decode.
use super::{Device, E, L, MIB, layout, model::Model, pack};
use crate::thermal::Monitor;
use anyhow::{Context, Result, ensure};
use moeon_hip::{Buffer, Host};

const FIXED: usize = 128;
const FLEX: usize = E - FIXED;
pub(super) const PAGE: usize = 4096;
pub(super) const KV: usize = PAGE * 10 * 2 * (4 * 256 + 128 + 32);
fn kv_bytes(len: usize) -> usize {
    len.div_ceil(PAGE) * KV
}

struct Bank {
    _fixed: Buffer,
    ram: Host,
    step: usize,
    /// Position of this layer's first expert in a round of flexible slots.
    start: usize,
    resident: usize,
}
pub(super) struct Residency {
    banks: Vec<Bank>,
    _draft: Option<Buffer>,
    arena: Buffer,
    table: Buffer,
    pointers: Vec<u64>,
    round: usize,
    active: usize,
}

impl Residency {
    pub fn new(
        d: &Device,
        net: &layout::Network<'_>,
        draft: Option<&layout::Draft<'_>>,
        m: &Model,
        monitor: &mut Monitor,
    ) -> Result<Self> {
        let mut banks = Vec::with_capacity(L);
        let mut pointers = Vec::with_capacity((L + 1) * E);
        let mut round = 0;
        let mut temp = vec![];
        for (src, layer) in net.layers.iter().zip(&m.layers) {
            let kind = layer.ffn.kind;
            let step = pack::stride(kind);
            let e = &src.experts;
            temp.resize(FIXED * step, 0u8);
            pack::experts(e.gate, e.up, e.down, &mut temp, kind);
            let fixed = d.upload(&temp)?;
            let mut ram = d.registered(FLEX * step)?;
            // SAFETY: this is an unpublished, newly allocated mapping.
            let dst = unsafe { ram.as_bytes_mut() };
            fn tail(w: super::Matrix<'_>) -> super::Matrix<'_> {
                super::Matrix {
                    data: &w.data[FIXED * w.plane_stride..],
                    ..w
                }
            }
            pack::experts(tail(e.gate), tail(e.up), tail(e.down), dst, kind);
            pointers.extend((0..FIXED).map(|i| fixed.addr() + (i * step) as u64));
            pointers.extend((0..FLEX).map(|i| ram.addr() + (i * step) as u64));
            banks.push(Bank {
                _fixed: fixed,
                ram,
                step,
                start: round,
                resident: 0,
            });
            round += step;
            monitor.poll(d)?;
        }
        let draft = match (draft, &m.draft) {
            (Some(src), Some(layer)) => {
                let kind = layer.layer.ffn.kind;
                let step = pack::stride(kind);
                temp.resize(E * step, 0u8);
                let e = &src.block.experts;
                pack::experts(e.gate, e.up, e.down, &mut temp, kind);
                let gpu = d.upload(&temp)?;
                pointers.extend((0..E).map(|i| gpu.addr() + (i * step) as u64));
                Some(gpu)
            }
            _ => None,
        };
        let table = d.upload(&pointers)?;
        // Leave capacity for the driver's queues and mappings, including
        // the additional stream used while staging experts for a prompt.
        let budget = d.free()?.saturating_sub(480 * MIB) / MIB * MIB;
        let mut cap = budget;
        let arena = loop {
            ensure!(
                cap >= 1024 * MIB,
                "insufficient VRAM for Qwen4, stop other GPU workloads first"
            );
            match d.allocate(cap) {
                Ok(mem) => break mem,
                Err(_) => cap = cap.saturating_sub(128 * MIB),
            }
        };
        Ok(Self {
            banks,
            _draft: draft,
            arena,
            table,
            pointers,
            round,
            active: 0,
        })
    }

    pub fn end(&self) -> u64 {
        self.arena.addr() + self.arena.size() as u64
    }
    pub fn table(&self, layer: usize) -> u64 {
        self.table.addr() + (layer * E * 8) as u64
    }
    pub fn count(&self) -> usize {
        self.active + FIXED * L
    }
    pub fn fits(&self, len: usize, bytes: usize) -> bool {
        kv_bytes(len) + bytes <= self.arena.size()
    }

    /// Reclaim or populate just the slots that cross the current boundary.
    /// The caller has completed all previous uses of the scratch region.
    pub fn prepare(&mut self, d: &Device, len: usize, bytes: usize) -> Result<u64> {
        let room = self
            .arena
            .size()
            .checked_sub(kv_bytes(len) + bytes)
            .context("KV and scratch exceed the Qwen4 arena")?;
        let whole = room / self.round;
        let base = self.arena.addr();
        let mut active = 0;
        let mut changed = false;
        for (i, b) in self.banks.iter_mut().enumerate() {
            let count = (whole + usize::from(room % self.round >= b.start + b.step)).min(FLEX);
            active += count;
            if count == b.resident {
                continue;
            }
            changed = true;
            let row = &mut self.pointers[i * E + FIXED..(i + 1) * E];
            for (j, addr) in row
                .iter_mut()
                .enumerate()
                .take(b.resident.max(count))
                .skip(b.resident.min(count))
            {
                let ram = b.ram.addr() + (j * b.step) as u64;
                *addr = if j < count {
                    let slot = base + (b.start + j * self.round) as u64;
                    // SAFETY: all slots end before room. The copies are ordered
                    // before dispatch on the same stream. Banks outlive the stream.
                    unsafe {
                        d.stream.copy(slot, ram, b.step)?;
                    }
                    slot
                } else {
                    ram
                };
            }
            b.resident = count;
        }
        if changed {
            self.table.write(0, &self.pointers)?;
            self.active = active;
        }
        Ok(base + room as u64)
    }
}

/// Only the tail of each bank can lie outside VRAM. During a prompt it
/// may be used dozens of times. Copy that entire contiguous tail while
/// computing the attention and stream mixing of the same layer.
pub(super) struct Prefetch {
    copy: moeon_hip::Stream,
    reuse: moeon_hip::Fence,
    ready: moeon_hip::Fence,
    base: u64,
    size: usize,
}

impl Prefetch {
    pub fn new(d: &Device, base: u64, size: usize) -> Result<Self> {
        Ok(Self {
            copy: d.extra_stream()?,
            reuse: d.fence()?,
            ready: d.fence()?,
            base,
            size,
        })
    }
    pub fn start(&self, d: &Device, bank: &Residency, i: usize) -> Result<()> {
        let b = &bank.banks[i];
        let bytes = (FLEX - b.resident) * b.step;
        ensure!(
            bytes <= self.size,
            "Qwen4 prefetch would exceed reservation"
        );
        // The previous layer has scheduled its final reads before this
        // event. The main stream need not wait for the copy until FFN.
        self.reuse.record(&d.stream)?;
        self.reuse.wait_on(&self.copy)?;
        if bytes > 0 {
            // SAFETY: the source is the nonresident suffix of a fixed
            // page-locked bank and the destination is reserved as above.
            unsafe {
                self.copy.copy(
                    self.base,
                    b.ram.addr() + (b.resident * b.step) as u64,
                    bytes,
                )?;
            }
        }
        self.ready.record(&self.copy)
    }
    pub fn finish(&self, d: &Device) -> Result<()> {
        self.ready.wait_on(&d.stream)
    }
}
impl Drop for Prefetch {
    fn drop(&mut self) {
        // A failure or cancellation can occur before the main stream has
        // been made to wait on the final prefetch.
        let _ = self.copy.sync();
    }
}

impl Residency {
    pub fn stage_size(&self, len: usize, work: usize) -> usize {
        let room = self.arena.size().saturating_sub(kv_bytes(len) + work);
        let widest = self.banks.iter().map(|b| b.step).max().unwrap();
        let mut size = 0;
        loop {
            let needed = FLEX.saturating_sub((room - size) / self.round) * widest;
            if needed <= size {
                return size;
            }
            if needed > room {
                return 0;
            }
            size = needed;
        }
    }
    pub fn staged(&self, stage: Option<&Prefetch>, i: usize) -> (u64, u32, u32) {
        let Some(s) = stage else {
            return (0, E as u32, 0);
        };
        let b = &self.banks[i];
        (s.base, (FIXED + b.resident) as u32, b.step as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn kv_page_includes_keys_values_and_index() {
        assert_eq!(kv_bytes(0), 0);
        assert_eq!(kv_bytes(PAGE), 92 * MIB + 512 * 1024);
        assert_eq!(kv_bytes(PAGE + 1), 2 * KV);
    }
}
