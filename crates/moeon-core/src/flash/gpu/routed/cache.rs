//! Track each layer's expert permutation. Only experts already assigned
//! to the Radeon can move, so a cache hit never changes the arithmetic.

pub(super) struct Placement {
    // Every eligible expert owns exactly one slot. Physical slots start
    // with VRAM, followed by pinned RAM.
    slot: Vec<usize>,
    // Inverse mapping and last use for just the VRAM slots.
    owner: Vec<usize>,
    last: Vec<u64>,
    step: u64,
}

impl Placement {
    pub(super) fn new(resident: usize, count: usize) -> Self {
        Self {
            slot: (0..count).collect(),
            owner: (0..resident).collect(),
            last: vec![0; resident],
            step: 0,
        }
    }

    /// Protect all hits before assigning the first miss. In particular,
    /// routing order must never displace a later member of this batch.
    pub(super) fn begin(&mut self, groups: &[(usize, Vec<usize>)]) {
        self.step += 1;
        for (id, tokens) in groups {
            if !tokens.is_empty()
                && let Some(&slot) = self.slot.get(*id)
                && let Some(stamp) = self.last.get_mut(slot)
            {
                *stamp = self.step;
            }
        }
    }

    /// Called once per distinct GPU expert. A miss swaps all of its
    /// planes with the least recently used idle resident. Once the whole
    /// bank is busy, extra experts use temporary space for this batch.
    pub(super) fn route(&mut self, id: usize, moves: &mut Vec<[u32; 2]>) -> usize {
        let n = self.owner.len();
        let old = self.slot[id];
        if old < n {
            return old;
        }
        let (target, stamp) = self
            .last
            .iter_mut()
            .enumerate()
            .min_by_key(|(_, s)| **s)
            .unwrap();
        let dest = if *stamp == self.step {
            n + moves.len()
        } else {
            self.slot[self.owner[target]] = old;
            self.slot[id] = target;
            self.owner[target] = id;
            *stamp = self.step;
            target
        };
        moves.push([(old - n) as u32, dest as u32]);
        dest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn late_hit_cannot_be_evicted() {
        let mut p = Placement::new(1, 4);
        let mut jobs = vec![];
        p.begin(&[(3, vec![0]), (0, vec![1]), (9, vec![0])]);
        assert_eq!(p.route(3, &mut jobs), 1);
        assert_eq!(p.route(0, &mut jobs), 0);
        assert_eq!(jobs, [[2, 1]]);
        jobs.clear();
        p.begin(&[(2, vec![0])]);
        assert_eq!(p.route(2, &mut jobs), 0);
        assert_eq!(jobs, [[1, 0]]);
        jobs.clear();
        p.begin(&[(0, vec![0])]);
        assert_eq!(p.route(0, &mut jobs), 0);
        assert_eq!(jobs, [[1, 0]]);
        assert_eq!(p.slot, [0, 1, 2, 3]);
    }

    #[test]
    fn permutations_and_overflow_are_lossless() {
        const N: usize = 31;
        for hot in [1, 3, 7, 17, 30] {
            let mut p = Placement::new(hot, N);
            let mut slots: Vec<_> = (0..N).collect();
            for batch in 0..400 {
                let groups: Vec<_> = (0..(1 + batch % N))
                    .map(|k| ((batch * 13 + k * 7) % N, vec![0, 1]))
                    .collect();
                p.begin(&groups);
                let mut moves = Vec::new();
                let ids: Vec<_> = groups
                    .iter()
                    .map(|(id, _)| p.route(*id, &mut moves))
                    .collect();
                let mut touched = [false; N];
                let mut tmp = vec![None; N - hot];
                for [src, dest] in moves {
                    let from = hot + src as usize;
                    let dest = dest as usize;
                    assert!(!touched[from]);
                    touched[from] = true;
                    if dest < hot {
                        assert!(!touched[dest]);
                        touched[dest] = true;
                        slots.swap(from, dest);
                    } else {
                        assert!(tmp[dest - hot].replace(slots[from]).is_none());
                    }
                }
                for (id, &slot) in p.slot.iter().enumerate() {
                    assert_eq!(slots[slot], id);
                }
                for ((id, _), slot) in groups.iter().zip(ids) {
                    let found = if slot < hot {
                        slots[slot]
                    } else {
                        tmp[slot - hot].unwrap()
                    };
                    assert_eq!(*id, found);
                }
            }
        }
    }
}
