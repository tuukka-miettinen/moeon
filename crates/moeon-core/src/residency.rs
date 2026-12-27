//! Adaptive expert placement. Every expert has a host copy. A retained
//! VRAM slot is separate from the per-batch cold staging area so long
//! prefills can use all 512 experts without flushing the hot set.
use anyhow::{Result, ensure};
use moeon_hip::{Buffer, Device, Host};
use moeon_router::{EXPERTS, PLANE, SELECT, route};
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
            dst[..up.len()].copy_from_slice(up);
            dst[up.len()..].copy_from_slice(down);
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

    pub fn plan(
        &mut self,
        dev: &Device,
        gate: &[f32],
        bias: &[f32],
        cold: &Buffer,
        traffic: &mut Traffic,
    ) -> Result<Plan> {
        let n = gate.len() / EXPERTS;
        let mut counts = [0u16; EXPERTS];
        let mut ids = Vec::with_capacity(n * SELECT);
        let mut weights = Vec::with_capacity(n * SELECT);
        for row in gate.as_chunks::<EXPERTS>().0 {
            for p in route(row, bias, 3.16)? {
                counts[p.id as usize] += 1;
                ids.push(p.id as usize);
                weights.push(p.weight);
            }
        }
        self.policy.observe(&counts, n);
        let mut addresses = [0u64; EXPERTS];
        let mut staging = 0;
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
                let p = cold.addr() + (PAIR * staging) as u64;
                staging += 1;
                p
            };
            let base = self.raw.addr() + (PLANE * id) as u64;
            // SAFETY: initialized, permanently mapped host weights, one unique
            // destination per id. The next layer reuses staging on this stream.
            unsafe {
                dev.stream.copy(dest, base, PLANE)?;
                dev.stream
                    .copy(dest + PLANE as u64, base + (PLANE * EXPERTS) as u64, PLANE)?;
            }
            traffic.pairs_copied += 1;
            addresses[id] = dest;
        }
        traffic.routed += ids.len() as u64;
        let jobs = ids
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
        Ok(Plan { jobs, weights })
    }
}
pub(crate) struct Plan {
    pub jobs: Vec<[u64; 3]>,
    pub weights: Vec<f32>,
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
