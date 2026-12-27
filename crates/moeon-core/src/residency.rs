//! Adaptive expert placement. Every expert has a host copy. A retained
//! VRAM slot is separate from the per-batch cold staging area so long
//! prefills can use all 512 experts without flushing the hot set.
use anyhow::{Result, ensure};
use moeon_hip::{Buffer, Device, Host, Stream};
use moeon_router::{EXPERTS, PLANE, SELECT};
use serde::Serialize;

const EMPTY: usize = usize::MAX;
pub(crate) const PAIR: usize = PLANE * 2;

#[derive(Default, Debug, Clone, Copy, Serialize)]
pub struct Traffic {
    pub routed: u64,
    pub resident: u64,
    pub pairs_copied: u64,
    pub promotions: u64,
}

struct Policy {
    slot: [usize; EXPERTS],
    owner: Vec<usize>,
    score: [u32; EXPERTS],
    steps: usize,
}
impl Policy {
    fn new(cap: usize) -> Self {
        Self {
            slot: [EMPTY; EXPERTS],
            owner: vec![EMPTY; cap],
            score: [0; EXPERTS],
            steps: 0,
        }
    }
    fn observe(&mut self, counts: &[u16; EXPERTS], n: usize) {
        self.steps += 1;
        if self.steps.is_multiple_of(32) {
            for x in &mut self.score {
                *x /= 2;
            }
        }
        for (i, &count) in counts.iter().enumerate() {
            // Cap the influence of a large prefill chunk on decode placement.
            self.score[i] += if n <= 8 {
                count as u32 * 8
            } else {
                (count as u32 * 32).div_ceil(n as u32).min(16)
            };
        }
    }

    /// Keep every current hit stable until its last use. Never evict
    /// something referenced by a pending descriptor in the same dispatch.
    fn admit(&mut self, id: usize, counts: &[u16; EXPERTS]) -> Option<usize> {
        if self.slot[id] != EMPTY {
            return Some(self.slot[id]);
        }
        let mut victim = None;
        let mut threshold = self.score[id];
        for (index, &old) in self.owner.iter().enumerate() {
            if old == EMPTY {
                victim = Some(index);
                break;
            }
            if counts[old] == 0 && self.score[old] + 1 < threshold {
                victim = Some(index);
                threshold = self.score[old] + 1;
            }
        }
        let index = victim?;
        let old = self.owner[index];
        if old != EMPTY {
            self.slot[old] = EMPTY;
        }
        self.slot[id] = index;
        self.owner[index] = id;
        Some(index)
    }
}
pub(crate) struct Bank {
    raw: Host,
    hot: Option<Buffer>,
    policy: Policy,
}
impl Bank {
    pub fn new(dev: &Device, capacity: usize, up: &[u8], down: &[u8]) -> Result<Self> {
        ensure!(
            capacity <= EXPERTS && up.len() == PLANE * EXPERTS && down.len() == up.len(),
            "incorrect expert shape"
        );
        let mut raw = dev.mapped(PAIR * EXPERTS)?;
        // SAFETY: private, newly allocated memory, all bytes filled here.
        unsafe {
            let dst = raw.as_bytes_mut();
            // A PCIe miss fetches both projections. Lay each pair out as
            // one contiguous region without changing either matrix.
            for ((pair, a), b) in dst
                .as_chunks_mut::<PAIR>()
                .0
                .iter_mut()
                .zip(up.as_chunks::<PLANE>().0.iter())
                .zip(down.as_chunks::<PLANE>().0.iter())
            {
                pair[..PLANE].copy_from_slice(a);
                pair[PLANE..].copy_from_slice(b);
            }
        }
        let hot = if capacity > 0 {
            Some(dev.allocate(PAIR * capacity)?)
        } else {
            None
        };
        Ok(Self {
            raw,
            hot,
            policy: Policy::new(capacity),
        })
    }

    /// Seed the VRAM set from an optional local histogram. The counts
    /// contain no token IDs or text. Online observations decay this prior.
    pub fn prime(&mut self, dev: &Device, histogram: &[u64]) -> Result<()> {
        ensure!(histogram.len() == EXPERTS, "invalid expert histogram");
        let Some(hot) = &self.hot else { return Ok(()) };
        let total = histogram
            .iter()
            .try_fold(0u64, |sum, &k| sum.checked_add(k))
            .unwrap_or(0);
        ensure!(total > 0 && total < 1 << 48, "invalid profile counts");
        let mut order: Vec<_> = (0..EXPERTS).collect();
        order.sort_by_key(|&id| std::cmp::Reverse(histogram[id]));
        for (i, &freq) in histogram.iter().enumerate() {
            self.policy.score[i] = (freq * 4096 / total) as u32;
        }
        for (slot, &id) in order.iter().take(self.policy.owner.len()).enumerate() {
            self.policy.slot[id] = slot;
            self.policy.owner[slot] = id;
            let src = self.raw.addr() + (PAIR * id) as u64;
            let dst = hot.addr() + (PAIR * slot) as u64;
            // SAFETY: this bank is unused until initialization completes,
            // each source is a checked expert plane, every slot is distinct.
            unsafe {
                dev.stream.copy(dst, src, PAIR)?;
            }
        }
        dev.sync()
    }

    pub fn plan(
        &mut self,
        transfer: &Stream,
        picks: &[[u32; 2]],
        cold: &Buffer,
        traffic: &mut Traffic,
    ) -> Result<Plan> {
        let n = picks.len() / SELECT;
        let mut counts = [0u16; EXPERTS];
        let mut ids = Vec::with_capacity(n * SELECT);
        let mut weights = Vec::with_capacity(n * SELECT);
        for &[expert, bits] in picks {
            let id = expert as usize;
            let w = f32::from_bits(bits);
            ensure!(
                id < EXPERTS && w.is_finite() && w >= 0.,
                "invalid route from GPU"
            );
            counts[id] += 1;
            ids.push(id);
            weights.push(w);
        }
        self.policy.observe(&counts, n);
        let mut addresses = [0u64; EXPERTS];
        let mut staging = 0;
        let mut run: Option<(u64, u64, usize)> = None;
        let send = |(dest, base, bytes)| {
            // SAFETY: this stream owns the staging buffer. A run consists
            // of adjacent complete pairs in both source and destination.
            unsafe { transfer.copy(dest, base, bytes) }
        };
        for (id, &count) in counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let slot = self.policy.slot[id];
            if slot != EMPTY {
                addresses[id] = self.hot.as_ref().unwrap().addr() + (PAIR * slot) as u64;
                traffic.resident += u64::from(count);
                continue;
            }
            let dest = if let Some(index) = self.policy.admit(id, &counts) {
                traffic.promotions += 1;
                self.hot.as_ref().unwrap().addr() + (PAIR * index) as u64
            } else {
                ensure!(
                    (staging + 1) * PAIR <= cold.size(),
                    "expert staging budget exceeded"
                );
                let p = cold.addr() + (PAIR * staging) as u64;
                staging += 1;
                p
            };
            let base = self.raw.addr() + (PAIR * id) as u64;
            if let Some((dst, src, size)) = run.as_mut()
                && dest == *dst + *size as u64
                && base == *src + *size as u64
            {
                *size += PAIR;
            } else if let Some(previous) = run.replace((dest, base, PAIR)) {
                send(previous)?;
            }
            traffic.pairs_copied += 1;
            addresses[id] = dest;
        }
        if let Some(last) = run {
            send(last)?;
        }
        traffic.routed += ids.len() as u64;
        let jobs: Vec<_> = ids
            .into_iter()
            .enumerate()
            .map(|(i, id)| {
                let up = addresses[id];
                [
                    up,
                    up + PLANE as u64,
                    ((i as u64) << 32) | (i / SELECT) as u64,
                ]
            })
            .collect();
        let singles = jobs.len();
        Ok(Plan {
            jobs,
            weights,
            singles,
            groups: vec![],
        })
    }
}
pub(crate) struct Plan {
    pub jobs: Vec<[u64; 3]>,
    pub weights: Vec<f32>,
    pub singles: usize,
    pub groups: Vec<[u32; 2]>,
}

impl Plan {
    /// A sparse remainder with fewer than six rows runs on vector units.
    /// Full and nearly full groups use the 16-row wave matrix path.
    pub fn group(&mut self) {
        self.jobs.sort_unstable_by_key(|t| t[0]);
        let mut singles = Vec::new();
        let mut bulk = Vec::with_capacity(self.jobs.len());
        for bucket in self.jobs.chunk_by(|a, b| a[0] == b[0]) {
            for chunk in bucket.chunks(16) {
                if chunk.len() < 6 {
                    singles.extend_from_slice(chunk);
                } else {
                    self.groups.push([bulk.len() as u32, chunk.len() as u32]);
                    bulk.extend_from_slice(chunk);
                }
            }
        }
        self.singles = singles.len();
        for g in &mut self.groups {
            g[0] += self.singles as u32;
        }
        singles.append(&mut bulk);
        self.jobs = singles;
    }
}

/// Read a little-endian 28 by 512 histogram from a NemoChonk .eprof file.
pub(crate) fn profile(path: &std::path::Path) -> Result<Vec<u64>> {
    const SIZE: usize = 16 + 28 * EXPERTS * 8;
    ensure!(
        path.metadata()?.len() == SIZE as u64,
        "wrong profile length"
    );
    let bytes = std::fs::read(path)?;
    ensure!(
        bytes.len() == SIZE && &bytes[..8] == b"NCEPROF1",
        "expected NCEPROF1"
    );
    let mut values = bytes[8..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| u64::from_le_bytes(*x));
    let samples = values.next().unwrap();
    ensure!((1..1 << 40).contains(&samples), "invalid profile size");
    let histogram: Vec<_> = values.collect();
    for row in histogram.as_chunks::<EXPERTS>().0 {
        ensure!(
            row.iter().all(|&x| x <= samples) && row.iter().sum::<u64>() == 10 * samples,
            "profile count mismatch"
        );
    }
    Ok(histogram)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_eviction_during_one_batch() {
        let mut p = Policy::new(1);
        let mut a = [0; 512];
        a[17] = 1;
        p.observe(&a, 1);
        assert_eq!(p.admit(17, &a), Some(0));
        a[18] = 7;
        p.observe(&a, 7);
        assert_eq!(p.admit(18, &a), None);
        a[17] = 0;
        assert_eq!(p.admit(18, &a), Some(0));
        assert_eq!(p.slot[17], EMPTY);
    }
}
