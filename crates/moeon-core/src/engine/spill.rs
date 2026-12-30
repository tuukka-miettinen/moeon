//! For a long prompt, bring a layer's old KV rows back once for all
//! queries. Alternate two buffers so the next transfer can overlap the
//! current computation. Short batches use the mapped addresses directly.
use crate::state::PAGE_BYTES;
use anyhow::{Result, ensure};
use moeon_hip::{Buffer, Device, Fence, Stream};
use std::collections::{HashMap, hash_map::Entry};

const LAYERS: usize = 8;
const SLICE: usize = PAGE_BYTES / LAYERS;

struct Slot {
    data: Buffer,
    loaded: Fence,
    consumed: Fence,
    layer: Option<usize>,
}

pub(super) struct Streamed<'a> {
    dev: &'a Device,
    copy: Stream,
    source: &'a [u64],
    indices: &'a [usize],
    tables: Buffer,
    slots: [Slot; 2],
}

fn slot_bytes(pages: usize) -> usize {
    // Leave space for the first page pointer to be rebased by up to
    // seven layers. position() adds that layer displacement back.
    (pages + LAYERS - 1) * SLICE
}

fn address(base: u64, layer: usize, page: usize) -> u64 {
    base + ((page + LAYERS - 1 - layer) * SLICE) as u64
}

/// Keep one transfer per immutable host page in a packed batch.
/// The flat page table still contains every lane's original positions.
pub(super) fn deduplicate(pages: &[u64], indices: &mut Vec<usize>) -> Vec<(usize, usize)> {
    let mut first = HashMap::with_capacity(indices.len());
    let mut aliases = Vec::new();
    indices.retain(|&i| match first.entry(pages[i]) {
        Entry::Vacant(slot) => {
            slot.insert(i);
            true
        }
        Entry::Occupied(slot) => {
            aliases.push((i, *slot.get()));
            false
        }
    });
    aliases
}

impl<'a> Streamed<'a> {
    pub fn bytes(pages: usize, pinned: usize) -> usize {
        2 * slot_bytes(pinned) + pages * LAYERS * size_of::<u64>()
    }

    pub fn new(
        dev: &'a Device,
        source: &'a [u64],
        indices: &'a [usize],
        aliases: &[(usize, usize)],
        first: usize,
    ) -> Result<Self> {
        let slot = || -> Result<Slot> {
            Ok(Slot {
                data: dev.allocate(slot_bytes(indices.len()))?,
                loaded: dev.fence()?,
                consumed: dev.fence()?,
                layer: None,
            })
        };
        let slots = [slot()?, slot()?];
        let mut pages = source.repeat(LAYERS);
        for (layer, table) in pages.chunks_exact_mut(source.len()).enumerate() {
            let base = slots[layer % 2].data.addr();
            for (p, &idx) in indices.iter().enumerate() {
                table[idx] = address(base, layer, p);
            }
            for &(idx, first) in aliases {
                table[idx] = table[first];
            }
        }
        let mut run = Self {
            dev,
            copy: dev.extra_stream()?,
            source,
            indices,
            tables: dev.upload(&pages)?,
            slots,
        };
        run.fetch(first)?;
        Ok(run)
    }

    fn fetch(&mut self, layer: usize) -> Result<()> {
        ensure!(layer < LAYERS, "invalid target KV layer");
        let slot = &mut self.slots[layer % 2];
        if slot.layer.is_some() {
            slot.consumed.wait_on(&self.copy)?;
        }
        for (p, &idx) in self.indices.iter().enumerate() {
            let src = self.source[idx] + (layer * SLICE) as u64;
            let dst = slot.data.addr() + ((p + LAYERS - 1) * SLICE) as u64;
            // SAFETY: indices refer only to immutable complete pages in
            // this pass. Each page contributes one non-overlapping slice.
            unsafe {
                self.copy.copy(dst, src, SLICE)?;
            }
        }
        slot.loaded.record(&self.copy)?;
        slot.layer = Some(layer);
        Ok(())
    }

    pub fn begin(&mut self, layer: usize, table: u64) -> Result<()> {
        let slot = &self.slots[layer % 2];
        ensure!(slot.layer == Some(layer), "KV layer order changed");
        slot.loaded.wait_on(&self.dev.stream)?;
        let size = size_of_val(self.source);
        // SAFETY: the GPU table starts with precisely source.len() u64s.
        // Only the pinned entries change. New KV always lands in VRAM.
        unsafe {
            self.dev
                .stream
                .copy(table, self.tables.addr() + (layer * size) as u64, size)?;
        }
        if layer + 1 < LAYERS {
            self.fetch(layer + 1)?;
        }
        Ok(())
    }

    pub fn layer_bytes(&self) -> usize {
        self.indices.len() * SLICE
    }

    pub fn end(&self, layer: usize) -> Result<()> {
        self.slots[layer % 2].consumed.record(&self.dev.stream)
    }
}

impl Drop for Streamed<'_> {
    fn drop(&mut self) {
        // Includes error paths and suspension for an interleaved decoder.
        // The resumed pass rebuilds its table and starts at its next MQA.
        let _ = self.copy.sync();
        let _ = self.dev.sync();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_shared_pinned_addresses_are_staged_once() {
        // Three lanes. The first two share one block, the third has
        // a different continuation after the first page.
        let pages = [10, 11, 12, 10, 11, 13, 10, 14, 15];
        let mut pinned = vec![0, 1, 3, 4, 6, 7];
        let aliases = deduplicate(&pages, &mut pinned);
        assert_eq!(pinned, [0, 1, 7]);
        assert_eq!(aliases, [(3, 0), (4, 1), (6, 0)]);
        assert_eq!(
            Streamed::bytes(9, pinned.len()),
            2 * slot_bytes(3) + 9 * LAYERS * 8
        );
    }

    #[test]
    fn every_rebased_page_points_to_one_whole_layer() {
        for count in [1, 16, 4096] {
            for layer in 0..LAYERS {
                for page in [0, count - 1] {
                    let start = address(0, layer, page) as usize + layer * SLICE;
                    assert_eq!(start, (page + LAYERS - 1) * SLICE);
                    assert!(start + SLICE <= slot_bytes(count));
                }
            }
        }
    }
}
