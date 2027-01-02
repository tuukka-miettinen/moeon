//! Adaptive expert placement. Every expert has a host copy. A retained
//! VRAM slot is separate from the per-batch cold staging area so long
//! prefills can use all 512 experts without flushing the hot set.
use anyhow::{Context, Result, ensure};
use moeon_hip::{Buffer, Device, Host};
use moeon_router::{EXPERTS, PLANE, SELECT, host::COMPACT_UP};
use serde::Serialize;

const EMPTY: usize = usize::MAX;
pub(crate) const PAIR: usize = PLANE * 2;
const COMPACT_PAIR: usize = COMPACT_UP + PLANE;
pub(crate) const STAGING_WAVE: usize = 64;
pub(crate) const STAGING_PAIRS: usize = 2 * STAGING_WAVE;

/// Distribute `total_slots` permanent hot expert slots across the 28 routed
/// layers by global top-K frequency from an `.eprof` histogram.
pub(crate) fn global_allocation(histogram: &[u64], total_slots: usize) -> [usize; 28] {
    debug_assert_eq!(histogram.len(), 28 * EXPERTS);
    let mut ranked: Vec<(u64, u8)> = Vec::with_capacity(28 * EXPERTS);
    for l in 0..28 {
        let base = l * EXPERTS;
        for e in 0..EXPERTS {
            ranked.push((histogram[base + e], l as u8));
        }
    }
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut per_layer = [0usize; 28];
    for &(_, l) in ranked.iter().take(total_slots.min(28 * EXPERTS)) {
        per_layer[l as usize] += 1;
    }
    per_layer
}

#[derive(Default, Debug, Clone, Copy, Serialize)]
pub struct Traffic {
    pub routed: u64,
    pub resident: u64,
    pub pairs_copied: u64,
    pub up_only_copied: u64,
    /// Transfers that contain the smaller packed up projection.
    pub compact_copies: u64,
    pub down_only_copied: u64,
    pub cpu_jobs: u64,
    pub promotions: u64,
}

impl Traffic {
    pub fn transfers(self) -> u64 {
        self.pairs_copied + self.up_only_copied + self.down_only_copied
    }

    /// Explicit expert DMA only. Excludes GPU reads of sparse columns
    /// in mapped memory, activations and CPU workers' reads.
    pub fn expert_bytes(self) -> u64 {
        self.pairs_copied * PAIR as u64
            + (self.up_only_copied + self.down_only_copied) * PLANE as u64
            - self.compact_copies * (PLANE - COMPACT_UP) as u64
    }
}

#[derive(Clone)]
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
    fn truncate(&mut self, keep: usize) {
        for id in self.owner.drain(keep..) {
            if id != EMPTY {
                self.slot[id] = EMPTY;
            }
        }
    }

    // A KV reservation changes the permanent portion of the table.
    // Keep borrowed owners at their physical addresses and repair the
    // reverse map after their logical indices shift.
    fn resize_base(&mut self, old: usize, new: usize) {
        let extra = self.owner.len() - old;
        assert!(new + extra <= EXPERTS);
        if new < old {
            for id in self.owner.drain(new..old) {
                if id != EMPTY {
                    self.slot[id] = EMPTY;
                }
            }
        } else {
            self.owner.resize(new + extra, EMPTY);
            self.owner.copy_within(old..old + extra, new);
            self.owner[old..new].fill(EMPTY);
        }
        for (i, &id) in self.owner.iter().enumerate().skip(new) {
            if id != EMPTY {
                self.slot[id] = i;
            }
        }
    }

    fn observe(&mut self, counts: &[u16; EXPERTS], n: usize, busy: bool) {
        // Several unrelated streams can replace the working set quickly.
        // Give their packed prompt more influence. Avoid discounting
        // the history on every short speculative verification pass.
        let packed = busy && n >= 64;
        let period = if busy && n <= super::engine::SHORT_ROWS {
            16
        } else {
            32
        };
        self.steps += 1;
        let shift = 2 * u32::from(packed) + u32::from(self.steps.is_multiple_of(period));
        if shift != 0 {
            for x in &mut self.score {
                *x >>= shift;
            }
        }
        let (weight, cap) = if packed { (256, 64) } else { (32, 16) };
        for (i, &count) in counts.iter().enumerate() {
            // Cap the influence of a large prefill chunk on decode placement.
            self.score[i] += if n <= super::engine::SHORT_ROWS {
                count as u32 * 8
            } else {
                (count as u32 * weight).div_ceil(n as u32).min(cap)
            };
        }
    }

    // Matrix batches can amortize the host read over a second token.
    // Group them before singletons so the AVX2 kernel can reuse them.
    fn host_ok(n: usize, count: u16, tile: bool) -> bool {
        count == 1 || (tile && n >= 640 && count == 2)
    }

    fn host_budget(&self, counts: &[u16; EXPERTS], share: usize, tile: bool) -> usize {
        if share == 0 {
            return 0;
        }
        let misses = counts
            .iter()
            .zip(&self.slot)
            .filter(|&(&hits, &slot)| hits > 0 && slot == EMPTY)
            .count();
        let wanted = (misses * share + 50) / 100;
        if tile { wanted.min(64) } else { wanted }
    }

    // Assign lightweight misses to the CPU before the replacement
    // policy decides which of the remaining pairs to transfer. Keep
    // repeated routes together so one DMA serves all of their rows.
    fn short_jobs(&self, counts: &[u16; EXPERTS], share: DecodeShare) -> [bool; EXPERTS] {
        let mut ids = Vec::with_capacity(super::engine::SHORT_ROWS * SELECT);
        for (id, &count) in counts.iter().enumerate() {
            if count != 0 && self.slot[id] == EMPTY {
                ids.push(id);
            }
        }
        ids.sort_unstable_by_key(|&id| (counts[id], self.score[id], id));
        let take = share.quota(ids.len());
        let mut hosts = [false; EXPERTS];
        for id in ids.into_iter().take(take) {
            hosts[id] = true;
        }
        hosts
    }

    // The transfer cost is per missing expert. Host work grows with the
    // number of input rows, even when several share a first projection.
    // Take small groups first and keep all rows for an expert together.
    fn prefill_jobs(&self, counts: &[u16; EXPERTS], n: usize, limit: usize) -> [bool; EXPERTS] {
        let mut ids = Vec::with_capacity(EXPERTS);
        let mut budget = 0;
        for (id, &count) in counts.iter().enumerate() {
            if count != 0 && self.slot[id] == EMPTY {
                budget += 100;
                if count <= 12 {
                    ids.push(id);
                }
            }
        }
        // Cost in hundredths of one expert transfer, measured on the
        // eight-core AVX2 host. Longer prompts hide more CPU work behind
        // GPU attention. The independent row limit also bounds the output.
        let row_cost = match n {
            // Vector tails of tool replies use small, scattered groups.
            24..=63 => 80,
            0..=23 | 64..=319 => 62,
            320..=767 => 52,
            768..=1535 => 45,
            1536..=2048 => 36,
            _ => 30,
        };
        ids.sort_unstable_by_key(|&id| (counts[id], self.score[id], id));
        let mut assigned = [false; EXPERTS];
        let mut rows = 0;
        for id in ids {
            let count = usize::from(counts[id]);
            let cost = 100 + row_cost * count;
            if rows + count > limit || cost > budget {
                break;
            }
            rows += count;
            budget -= cost;
            assigned[id] = true;
        }
        assigned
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

// A layer uses one stride on both devices, so adjacent expert copies
// can be coalesced even when the first projection is compact.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Layout {
    Raw,
    Compact,
}

impl Layout {
    fn new(compact: bool) -> Self {
        if compact { Self::Compact } else { Self::Raw }
    }
    fn bytes(self) -> usize {
        match self {
            Self::Raw => PAIR,
            Self::Compact => COMPACT_PAIR,
        }
    }
    // The driver rounds each allocation to 2 MiB. Seven compact pairs
    // use 21.875 MiB. Five ordinary pairs use 15.9375 MiB. Keep slabs
    // small enough to release individually as conversation state grows.
    fn capacity(self) -> usize {
        match self {
            Self::Raw => 5,
            Self::Compact => 7,
        }
    }
    fn address(self, slabs: &[Buffer], slot: usize) -> u64 {
        let n = self.capacity();
        slabs[slot / n].addr() + ((slot % n) * self.bytes()) as u64
    }
    fn projection(self, up: u64) -> Projection {
        Projection {
            up,
            down: up + (self.bytes() - PLANE) as u64,
        }
    }
}

pub(crate) struct Staging {
    base: Buffer,
    capacity: usize,
}
impl Staging {
    pub fn new(dev: &Device, capacity: usize) -> Result<Self> {
        Ok(Self {
            base: dev.allocate(PAIR * capacity)?,
            capacity,
        })
    }
    // A caller borrowing the tail must pass the same slot limit to
    // plan. Compact pairs take at most PAIR bytes, including both planes.
    pub(super) fn tail(&self, slots: usize) -> (u64, usize) {
        assert!(slots <= self.capacity);
        (
            self.base.addr() + (slots * PAIR) as u64,
            (self.capacity - slots) * PAIR,
        )
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    // Only the base buffer persists through context growth and shrinkage.
    pub(super) fn spare(&self, keep: usize) -> impl Iterator<Item = u64> + '_ {
        (keep..self.capacity).map(|i| self.base.addr() + (i * PAIR) as u64)
    }
    fn addr(&self, slot: usize, layout: Layout) -> u64 {
        debug_assert!(slot < self.capacity);
        self.base.addr() + (layout.bytes() * slot) as u64
    }
}

// Replay CPU choices from the same starting scores on a fresh prompt.
// The live cache keeps its useful contents. These two small tables
// contain only expert IDs and counters, never weights or activations.
struct Session {
    initial: Policy,
    current: Policy,
}
impl Session {
    fn new(initial: &Policy) -> Self {
        Self {
            initial: initial.clone(),
            current: initial.clone(),
        }
    }
    fn reset(&mut self) {
        self.current.clone_from(&self.initial);
    }
    fn hosts(
        &mut self,
        counts: &[u16; EXPERTS],
        n: usize,
        share: usize,
        tile: bool,
    ) -> [bool; EXPERTS] {
        let p = &mut self.current;
        let mut budget = p.host_budget(counts, share, tile);
        let mut result = [false; EXPERTS];
        p.observe(counts, n, false);
        for (id, &count) in counts.iter().enumerate() {
            if count != 0
                && p.admit(id, counts).is_none()
                && Policy::host_ok(n, count, tile)
                && budget > 0
            {
                result[id] = true;
                budget -= 1;
            }
        }
        result
    }
}

/// A fixed percentage preserves the original CPU-first placement rule.
/// Auto also accounts for the fixed cost of starting a transfer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DecodeShare {
    Fixed(usize),
    Auto,
}

impl DecodeShare {
    pub fn parse(raw: &str) -> Result<Self> {
        if raw == "auto" {
            return Ok(Self::Auto);
        }
        let pct = raw.parse::<usize>().ok().filter(|&n| n <= 100);
        Ok(Self::Fixed(pct.context(
            "MOEON_DECODE_CPU_SHARE expects auto or a percentage from 0 to 100",
        )?))
    }

    pub fn for_sessions(self, sessions: usize) -> Self {
        match self {
            // With several unrelated streams the PCIe queue runs longer.
            // Use more host work while keeping multi-row pairs on the GPU
            // when enough misses are available.
            Self::Auto if sessions >= 6 => Self::Fixed(56),
            _ => self,
        }
    }

    pub fn enabled(self) -> bool {
        self != Self::Fixed(0)
    }

    fn quota(self, missing: usize) -> usize {
        match self {
            Self::Fixed(pct) => (missing * pct + 50) / 100,
            Self::Auto if missing <= 3 => missing,
            Self::Auto => missing.div_ceil(2),
        }
    }
}

pub(crate) struct HostBudget {
    pub share: usize,
    pub decode_share: DecodeShare,
    pub prefill_rows: usize,
    pub busy_cache: bool,
}
pub(crate) struct Bank {
    raw: Host,
    // Key by expert, not by physical slot. Borrowed slots can move
    // when the KV cache grows. Only set bits for current owners matter.
    down_pending: [bool; EXPERTS],
    // Host and device use the same second projection layout.
    pub(crate) columns: bool,
    pub(crate) compact_up: bool,
    hot: Vec<Buffer>,
    // Addresses in engine-owned scratch. Only the leading shared
    // entries survive a transition from decode to a small prompt.
    temporary: Vec<u64>,
    shared: usize,
    append: usize,
    policy: Policy,
    session: Option<Box<Session>>,
    pub(crate) observed: Option<Histogram>,
}
// Keep each up projection next to its matching down columns. A batch
// selects one kernel for the whole layer. Discard a partial compact
// bank if any row would need more than two bits per exponent delta.
fn pack_compact(dst: &mut [u8], up: &[u8], down: &[u8]) -> Result<bool> {
    for ((pair, a), b) in dst
        .as_chunks_mut::<COMPACT_PAIR>()
        .0
        .iter_mut()
        .zip(up.as_chunks::<PLANE>().0)
        .zip(down.as_chunks::<PLANE>().0)
    {
        if !moeon_router::host::pack_up(a, &mut pair[..COMPACT_UP])? {
            return Ok(false);
        }
        moeon_router::host::pack_columns(b, &mut pair[COMPACT_UP..])?;
    }
    Ok(true)
}

fn pack_full(dst: &mut [u8], up: &[u8], down: &[u8], columns: bool) -> Result<()> {
    for ((pair, a), b) in dst
        .as_chunks_mut::<PAIR>()
        .0
        .iter_mut()
        .zip(up.as_chunks::<PLANE>().0)
        .zip(down.as_chunks::<PLANE>().0)
    {
        pair[..PLANE].copy_from_slice(a);
        if columns {
            moeon_router::host::pack_columns(b, &mut pair[PLANE..])?;
        } else {
            pair[PLANE..].copy_from_slice(b);
        }
    }
    Ok(())
}

// Only the caller touches HIP. The worker slices cannot outlive this
// scope, even when allocating the following bank fails.
fn pack_while_pinning<T>(
    dst: &mut [u8],
    up: &[u8],
    down: &[u8],
    helpers: usize,
    pin: impl FnOnce() -> Result<T>,
) -> Result<(T, bool)> {
    let pairs = (dst.len() / COMPACT_PAIR).div_ceil(helpers);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(helpers);
        for ((out, a), b) in dst
            .chunks_mut(pairs * COMPACT_PAIR)
            .zip(up.chunks(pairs * PLANE))
            .zip(down.chunks(pairs * PLANE))
        {
            handles.push(
                std::thread::Builder::new().spawn_scoped(scope, move || pack_compact(out, a, b))?,
            );
        }
        let next = pin();
        let mut compact = true;
        for h in handles {
            compact &= h
                .join()
                .map_err(|_| anyhow::anyhow!("expert packer panicked"))??;
        }
        Ok((next?, compact))
    })
}

/// Allocate each pinned bank once, at most one routed layer ahead.
pub(crate) struct BankLoader<'a> {
    capacities: std::slice::Iter<'a, usize>,
    columns: bool,
    helpers: usize,
    next: Option<Host>,
}

impl<'a> BankLoader<'a> {
    pub fn new(capacities: &'a [usize; 28], columns: bool, workers: usize) -> Self {
        Self {
            capacities: capacities.iter(),
            columns,
            helpers: workers.saturating_sub(1).min(4),
            next: None,
        }
    }

    pub fn complete(&self) -> bool {
        self.capacities.len() == 0
    }

    fn pack(&mut self, dev: &Device, up: &[u8], down: &[u8]) -> Result<(Host, bool)> {
        // On Linux the packers can populate disjoint anonymous pages
        // faster than HIP pins and clears an entire untouched bank. A
        // driver without host registration can still use mapped RAM.
        // Once the fallback has allocated ahead, keep using that path.
        if cfg!(target_os = "linux")
            && self.columns
            && self.helpers > 0
            && self.next.is_none()
            && let Ok((raw, result)) = dev.registered_with(COMPACT_PAIR * EXPERTS, |dst| {
                pack_while_pinning(dst, up, down, self.helpers, || Ok(()))
            })
        {
            let ((), compact) = result?;
            return Ok((raw, compact));
        }
        let allocate = || dev.mapped(Layout::new(self.columns).bytes() * EXPERTS);
        let mut raw = match self.next.take() {
            Some(raw) => raw,
            None => allocate()?,
        };
        // SAFETY: this allocation has never been submitted to the GPU.
        // Each successful packing path initializes the whole bank.
        let dst = unsafe { raw.as_bytes_mut() };
        let compact_up = if !self.columns {
            pack_full(dst, up, down, false)?;
            false
        } else if self.helpers > 0 {
            let (next, compact) = pack_while_pinning(dst, up, down, self.helpers, || {
                (!self.complete()).then(allocate).transpose()
            })?;
            self.next = next;
            compact
        } else {
            pack_compact(dst, up, down)?
        };
        Ok((raw, compact_up))
    }

    pub fn load(&mut self, dev: &Device, up: &[u8], down: &[u8]) -> Result<Bank> {
        let &capacity = self.capacities.next().context("too many routed blocks")?;
        ensure!(
            capacity <= EXPERTS && up.len() == PLANE * EXPERTS && down.len() == up.len(),
            "incorrect expert shape"
        );
        let (mut raw, compact_up) = self.pack(dev, up, down)?;
        if self.columns && !compact_up {
            // Helpers finished before pack_while_pinning returned. Free the
            // rejected buffer before allocating the normal, larger pair layout.
            drop(raw);
            raw = dev.mapped(PAIR * EXPERTS)?;
            // SAFETY: fresh allocation, no readers until packing succeeds.
            pack_full(unsafe { raw.as_bytes_mut() }, up, down, true)?;
        }
        let layout = Layout::new(compact_up);
        let hot = (0..capacity)
            .step_by(layout.capacity())
            .map(|i| dev.allocate(layout.bytes() * layout.capacity().min(capacity - i)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Bank {
            raw,
            columns: self.columns,
            compact_up,
            hot,
            temporary: Vec::new(),
            shared: 0,
            append: 0,
            policy: Policy::new(capacity),
            down_pending: [false; EXPERTS],
            session: None,
            observed: None,
        })
    }
}

impl Bank {
    /// Seed the VRAM set from an optional local histogram. The counts
    /// contain no token IDs or text. Online observations decay this prior.
    pub fn prime(&mut self, dev: &Device, histogram: &[u64]) -> Result<()> {
        ensure!(histogram.len() == EXPERTS, "invalid expert histogram");
        if self.hot.is_empty() {
            return Ok(());
        }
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
        let layout = Layout::new(self.compact_up);
        for (slot, &id) in order.iter().take(self.policy.owner.len()).enumerate() {
            self.policy.slot[id] = slot;
            self.down_pending[id] = false;
            self.policy.owner[slot] = id;
            let src = self.raw.addr() + (layout.bytes() * id) as u64;
            let dst = self.locate(slot);
            // SAFETY: this bank is unused until initialization completes,
            // each source is a checked expert plane, every slot is distinct.
            unsafe {
                dev.stream.copy(dst, src, layout.bytes())?;
            }
        }
        dev.sync()
    }

    pub(super) fn track_session(&mut self) {
        self.session = Some(Box::new(Session::new(&self.policy)));
    }
    pub(super) fn begin_session(&mut self) {
        if let Some(s) = self.session.as_mut() {
            s.reset();
        }
    }

    pub(super) fn permanent(&self) -> usize {
        self.policy.owner.len() - self.temporary.len()
    }

    pub(super) fn borrowed(&self) -> usize {
        self.temporary.len()
    }

    fn locate(&self, slot: usize) -> u64 {
        let start = self.permanent();
        if slot < start {
            Layout::new(self.compact_up).address(&self.hot, slot)
        } else {
            self.temporary[slot - start]
        }
    }
    pub(super) fn clear_workspace(&mut self) {
        self.keep_workspace(0);
    }
    fn keep_workspace(&mut self, keep: usize) {
        self.policy.truncate(self.permanent() + keep);
        self.temporary.truncate(keep);
        self.shared = self.shared.min(keep);
        self.append = self.append.min(keep);
    }
    fn append_workspace(&mut self, slots: &[u64]) {
        let n = self.policy.owner.len() + slots.len();
        assert!(n <= EXPERTS);
        self.temporary.extend_from_slice(slots);
        self.policy.owner.resize(n, EMPTY);
    }
    pub(super) fn release(&mut self) -> Option<Buffer> {
        let slab = self.hot.pop()?;
        let old = self.permanent();
        let stride = Layout::new(self.compact_up).bytes();
        self.policy.resize_base(old, old - slab.size() / stride);
        Some(slab)
    }
    pub(super) fn restore(&mut self, slab: Buffer) {
        let old = self.permanent();
        let size = old + slab.size() / Layout::new(self.compact_up).bytes();
        // New loans may have filled the bank while its base was small.
        self.keep_workspace(self.temporary.len().min(EXPERTS - size));
        self.policy.resize_base(old, size);
        self.hot.push(slab);
    }

    pub(super) fn pairs(&self) -> &[u8] {
        // SAFETY: every byte was initialized in new(). The backing store
        // is immutable thereafter, including during DMA reads.
        unsafe { std::slice::from_raw_parts(self.raw.cpu(), self.raw.size()) }
    }

    pub fn plan(
        &mut self,
        picks: &[[u32; 2]],
        cold: &Staging,
        slots: usize,
        traffic: &mut Traffic,
        tile: bool,
        host: HostBudget,
    ) -> Result<Plan> {
        let HostBudget {
            share: host_share,
            decode_share,
            prefill_rows,
            busy_cache,
        } = host;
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
        self.policy.observe(&counts, n, busy_cache);
        let mut budget = 0;
        let assigned = if let Some(s) = &mut self.session {
            s.hosts(&counts, n, host_share, tile)
        } else if decode_share.enabled() {
            debug_assert!(
                self.columns && host_share > 0 && !tile && n <= super::engine::SHORT_ROWS
            );
            self.policy.short_jobs(&counts, decode_share)
        } else if prefill_rows > 0 {
            debug_assert!(self.columns && host_share > 0 && n > super::engine::SHORT_ROWS);
            self.policy.prefill_jobs(&counts, n, prefill_rows)
        } else {
            budget = self.policy.host_budget(&counts, host_share, tile);
            [false; EXPERTS]
        };
        if let Some(obs) = &mut self.observed {
            obs.record(&counts, n);
        }
        let mut addresses = [Projection::default(); EXPERTS];
        let mut staging = 0usize;
        let mut wave_copies: Vec<Vec<Transfer>> = Vec::new();
        let mut wave_of = [0usize; EXPERTS];
        let multi_wave = n > super::engine::SHORT_ROWS;
        let layout = Layout::new(self.compact_up);
        assert!((2..=cold.capacity()).contains(&slots));
        // Short prompts enqueue the GPU work before the CPU pool starts.
        // Overlap small copies with the preceding wave's computation. Large
        // prompts need the full window while the CPU handles its experts.
        let half = if self.columns && (32..128).contains(&n) && prefill_rows > 0 {
            (slots / 2).min(12)
        } else {
            slots / 2
        };
        for (id, &count) in counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            if assigned[id] {
                traffic.cpu_jobs += u64::from(count);
                continue;
            }
            let slot = self.policy.slot[id];
            let short = self.columns && !multi_wave && !tile && count == 1;
            let (dest, w_idx, part) = if slot != EMPTY {
                let dest = self.locate(slot);
                if !std::mem::take(&mut self.down_pending[id]) {
                    addresses[id] = layout.projection(dest);
                    traffic.resident += u64::from(count);
                    continue;
                }
                // A second use earns a complete resident pair. Respect
                // the transfer fence before dispatching this job.
                (dest, 0usize, Part::Down)
            } else if let Some(index) = self.policy.admit(id, &counts) {
                traffic.promotions += 1;
                // Two fresh routes have weight 16. Frequently reused
                // experts should get a contiguous transfer right away.
                let defer = short && self.policy.score[id] <= 16;
                self.down_pending[id] = defer;
                (
                    self.locate(index),
                    0usize,
                    if defer { Part::Up } else { Part::Pair },
                )
            } else if budget > 0
                && (Policy::host_ok(n, count, tile)
                    || (self.columns && !tile && n <= 8 && count == 2))
            {
                // A zero address marks a CPU expert. The budget counts
                // experts while traffic records each activated row.
                budget -= 1;
                traffic.cpu_jobs += u64::from(count);
                continue;
            } else if !multi_wave {
                ensure!(staging < slots, "expert staging budget exceeded");
                let p = cold.addr(staging, layout);
                staging += 1;
                // For a one-use sparse expert only the up projection is
                // dense. The GPU can fetch active down columns directly
                // from the immutable, mapped bank in their usual layout.
                (p, 0usize, if short { Part::Up } else { Part::Pair })
            } else {
                let w = staging / half;
                let phys = (w & 1) * half + (staging % half);
                staging += 1;
                let part = Part::staged(self.columns, n, count, host_share);
                (cold.addr(phys, layout), w, part)
            };
            let base = self.raw.addr() + (layout.bytes() * id) as u64;
            wave_of[id] = w_idx + 1;
            if wave_copies.len() <= w_idx {
                wave_copies.resize_with(w_idx + 1, Vec::new);
            }
            let copies = &mut wave_copies[w_idx];
            let (copy, weights) = part.transfer(dest, base, layout, traffic);
            addresses[id] = weights;
            if let Some(last) = copies.last_mut()
                && copy.dst >= cold.base.addr()
                && copy.dst < cold.base.addr() + cold.base.size() as u64
                && last.dst >= cold.base.addr()
                && copy.dst == last.dst + last.bytes as u64
                && copy.src == last.src + last.bytes as u64
            {
                last.bytes += copy.bytes;
            } else {
                copies.push(copy);
            }
        }
        traffic.routed += ids.len() as u64;
        let mut plan = Plan::arrange(
            &ids,
            &counts,
            &addresses,
            weights,
            tile,
            &wave_of,
            wave_copies,
        );
        plan.compact_up = self.compact_up;
        Ok(plan)
    }
}
/// Estimate the fraction of routes still missing if a layer can
/// keep its most frequent experts. Only used at a batch transition.
struct Demand {
    weights: [u32; EXPERTS],
    base: usize,
    extra: usize,
    uncached: u64,
    total: u64,
}
impl Demand {
    fn new(policy: &Policy) -> Self {
        let base = policy.owner.len();
        let mut weights = policy.score;
        if weights.iter().all(|w| *w == 0) {
            weights.fill(1);
        }
        weights.sort_unstable_by(|a, b| b.cmp(a));
        let sum = |row: &[u32]| row.iter().map(|&s| u64::from(s)).sum();
        Self {
            base,
            extra: 0,
            uncached: sum(&weights[base..]),
            total: sum(&weights),
            weights,
        }
    }
    fn next(&self) -> usize {
        self.base + self.extra
    }
}

fn distribute(banks: &mut [Demand], capacity: usize) {
    // Repeatedly give one more place to the highest remaining
    // miss fraction. Compare fractions without rounding. Spread
    // spare capacity evenly on a tie, including empty histograms.
    for _ in 0..capacity {
        let Some(bank) = banks
            .iter_mut()
            .filter(|b| b.next() < EXPERTS)
            .max_by(|a, b| {
                let x = u128::from(a.uncached) * u128::from(b.total);
                let y = u128::from(b.uncached) * u128::from(a.total);
                x.cmp(&y).then_with(|| b.extra.cmp(&a.extra))
            })
        else {
            break;
        };
        bank.uncached -= u64::from(bank.weights[bank.next()]);
        bank.extra += 1;
    }
}

pub(super) fn share_workspace<'a>(
    banks: impl Iterator<Item = &'a mut Bank>,
    [shared, append, short]: [&[u64]; 3],
) {
    if shared.is_empty() && append.is_empty() && short.is_empty() {
        for bank in banks {
            bank.clear_workspace();
        }
        return;
    }
    let mut banks: Vec<_> = banks.collect();
    let have_shared = banks.iter().any(|b| b.shared != 0);
    let keep_append = !append.is_empty() && banks.iter().any(|b| b.append > b.shared);
    for bank in &mut banks {
        bank.keep_workspace(if keep_append {
            bank.append
        } else if !shared.is_empty() {
            bank.shared
        } else {
            0
        });
    }
    // Distribute append and decode-only slots as one continuous run
    // when both are new. In particular, keep the same tie-breaking
    // counts as the original allocation of a single decode tail.
    let mut needs = Vec::new();
    for (i, (slots, placed)) in [(shared, have_shared), (append, keep_append), (short, false)]
        .into_iter()
        .enumerate()
    {
        if slots.is_empty() || placed {
            continue;
        }
        if needs.is_empty() {
            needs.extend(banks.iter().map(|b| Demand::new(&b.policy)));
        }
        distribute(&mut needs, slots.len());
        let mut offset = 0;
        for (bank, need) in banks.iter_mut().zip(&needs) {
            let end = offset + (need.next() - bank.policy.owner.len());
            bank.append_workspace(&slots[offset..end]);
            if i == 0 {
                bank.shared = bank.temporary.len();
            }
            if i == 1 {
                bank.append = bank.temporary.len();
            }
            offset = end;
        }
        if i == 0 {
            needs.clear();
        }
    }
}

/// Per-expert addresses, kept together when the planner reorders jobs.
/// A zero up address denotes a CPU job.
#[derive(Clone, Copy, Default)]
struct Projection {
    up: u64,
    down: u64,
}

enum Part {
    Pair,
    Up,
    Down,
}

// Short prompts can read sparse down columns directly from
// host memory. With CPU workers, larger batches contend for the same
// bandwidth. GPU-only continuations can share the reads for longer.
pub(super) fn share_cold_columns(n: usize, host_share: usize) -> bool {
    n > 16 && (n < 128 || (host_share == 0 && n < 320))
}

impl Part {
    // Tiled groups (six or more rows) always use a complete pair.
    // The short vector kernel can share one down read between two rows.
    fn staged(columns: bool, n: usize, count: u16, host_share: usize) -> Self {
        debug_assert!(n > super::engine::SHORT_ROWS);
        let limit = if share_cold_columns(n, host_share) {
            if n < 64 { 4 } else { 3 }
        } else if n <= 16 || (host_share == 0 && n <= 4096) {
            2
        } else {
            0
        };
        if columns && count <= limit {
            Self::Up
        } else {
            Self::Pair
        }
    }

    fn transfer(
        self,
        dst: u64,
        src: u64,
        layout: Layout,
        traffic: &mut Traffic,
    ) -> (Transfer, Projection) {
        let mut weights = layout.projection(dst);
        let source_down = src + (layout.bytes() - PLANE) as u64;
        if matches!(self, Self::Down) {
            traffic.down_only_copied += 1;
            return (
                Transfer {
                    dst: weights.down,
                    src: source_down,
                    bytes: PLANE,
                },
                weights,
            );
        }
        let mut copy = Transfer {
            dst,
            src,
            bytes: layout.bytes(),
        };
        if matches!(self, Self::Up) {
            traffic.up_only_copied += 1;
            weights.down = source_down;
            copy.bytes -= PLANE;
        } else {
            traffic.pairs_copied += 1;
        }
        traffic.compact_copies += u64::from(layout == Layout::Compact);
        (copy, weights)
    }
}

/// Adjacent expert weights in both host and device memory. A run may
/// start or end at a projection boundary within an expert pair.
pub(crate) struct Transfer {
    pub dst: u64,
    pub src: u64,
    pub bytes: usize,
}

/// One pipelined transfer wave of cold experts using one half of the staging ring.
pub(crate) struct Wave {
    pub copies: Vec<Transfer>,
    pub singles_end: usize,
    pub groups_end: usize,
    pub pairs: usize,
}

pub(crate) struct Plan {
    pub compact_up: bool,
    /// Prefix lengths that can run before any cold transfer arrives.
    pub ready_singles: usize,
    pub ready_pairs: usize,
    pub ready_groups: usize,
    pub waves: Vec<Wave>,
    /// Individual rows carry both addresses and their input/output indices.
    pub jobs: Vec<[u64; 3]>,
    /// Grouped rows share one pair of addresses per tile. The device
    /// reconstructs the same Task array from each row's original rank.
    pub tile_weights: Vec<[u64; 2]>,
    pub ranks: Vec<u32>,
    pub host: Vec<moeon_router::host::Job>,
    pub weights: Vec<f32>,
    #[cfg(test)]
    pub singles: usize,
    pub groups: Vec<[u32; 2]>,
}

impl Plan {
    pub fn gpu_rows(&self) -> usize {
        self.jobs.len() + self.ranks.len()
    }

    #[cfg(test)]
    fn expanded(&self) -> Vec<[u64; 3]> {
        let mut jobs = self.jobs.clone();
        assert_eq!(self.tile_weights.len(), self.groups.len());
        for (&[start, len], &[up, down]) in self.groups.iter().zip(&self.tile_weights) {
            assert_eq!(start as usize, jobs.len());
            assert!((6..=64).contains(&len));
            let offset = jobs.len() - self.jobs.len();
            for &rank in &self.ranks[offset..offset + len as usize] {
                jobs.push([
                    up,
                    down,
                    (u64::from(rank) << 32) | u64::from(rank / SELECT as u32),
                ]);
            }
        }
        assert_eq!(jobs.len(), self.gpu_rows());
        jobs
    }

    /// Counting sort directly into the descriptor array, partitioned by transfer wave.
    /// Wave 0 holds resident GPU experts; waves 1..=K hold pipelined cold transfers.
    fn arrange(
        ids: &[usize],
        counts: &[u16; EXPERTS],
        addresses: &[Projection; EXPERTS],
        weights: Vec<f32>,
        tile: bool,
        wave_of: &[usize; EXPERTS],
        wave_copies: Vec<Vec<Transfer>>,
    ) -> Self {
        let num_waves = wave_copies.len();
        let record = |i: usize, id: usize| {
            let Projection { up, down } = addresses[id];
            [up, down, ((i as u64) << 32) | (i / SELECT) as u64]
        };
        let pair = |jobs: &mut [[u64; 3]]| {
            if ids.len() <= SELECT || jobs.len() < 4 {
                return 0;
            }
            let mut waiting = [EMPTY; EXPERTS];
            let mut next = 0;
            for i in 0..jobs.len() {
                let rank = (jobs[i][2] >> 32) as usize;
                let id = ids[rank];
                let prior = waiting[id];
                if prior == EMPTY {
                    waiting[id] = rank;
                } else {
                    jobs[next] = record(prior, id);
                    jobs[next + 1] = record(rank, id);
                    waiting[id] = EMPTY;
                    next += 2;
                }
            }
            let pairs = next / 2;
            for (id, &rank) in waiting.iter().enumerate() {
                if rank != EMPTY {
                    jobs[next] = record(rank, id);
                    next += 1;
                }
            }
            debug_assert_eq!(next, jobs.len());
            pairs
        };
        if !tile {
            let mut jobs = Vec::with_capacity(ids.len());
            let mut ready_singles = 0;
            let mut host = vec![];
            let mut waves = Vec::with_capacity(num_waves);
            let mut copies_iter = wave_copies.into_iter();
            for w in 0..=num_waves {
                let start = jobs.len();
                for (i, &id) in ids.iter().enumerate() {
                    if wave_of[id] == w {
                        if addresses[id].up == 0 {
                            host.push(moeon_router::host::Job {
                                expert: id,
                                output: i,
                            });
                        } else {
                            jobs.push(record(i, id));
                        }
                    }
                }
                if w == 0 {
                    ready_singles = jobs.len();
                } else {
                    let pairs = pair(&mut jobs[start..]);
                    waves.push(Wave {
                        copies: copies_iter.next().unwrap_or_default(),
                        singles_end: jobs.len(),
                        groups_end: 0,
                        pairs,
                    });
                }
            }
            if ids.len() > SELECT && host.len() >= 2 {
                host.sort_unstable_by_key(|j| (counts[j.expert] == 1, j.expert));
            }
            let ready_pairs = pair(&mut jobs[..ready_singles]);
            return Self {
                compact_up: false,
                #[cfg(test)]
                singles: jobs.len(),
                ready_pairs,
                waves,
                tile_weights: vec![],
                ranks: vec![],
                jobs,
                host,
                weights,
                ready_singles,
                groups: vec![],
                ready_groups: 0,
            };
        }

        // Stable partition by transfer wave within both dispatch types.
        let mut tails = [0usize; EXPERTS];
        let mut first = [0usize; EXPERTS];
        let mut singles = 0;
        let mut ready_singles = 0;
        let mut wave_singles_end = vec![0usize; num_waves];
        for w in 0..=num_waves {
            for id in 0..EXPERTS {
                if wave_of[id] == w && counts[id] != 0 && addresses[id].up != 0 {
                    first[id] = singles;
                    let spare = usize::from(counts[id]) % 16;
                    if spare < 6 {
                        tails[id] = spare;
                        singles += spare;
                    }
                }
            }
            if w == 0 {
                ready_singles = singles;
            } else {
                wave_singles_end[w - 1] = singles;
            }
        }
        let mut cursor = singles;
        let mut groups = Vec::with_capacity(ids.len() / 16 + EXPERTS);
        let mut tile_weights = Vec::with_capacity(ids.len() / 64 + EXPERTS);
        let mut bulk = [0usize; EXPERTS];
        let mut ready_groups = 0;
        let mut wave_groups_end = vec![0usize; num_waves];
        for w in 0..=num_waves {
            for id in 0..EXPERTS {
                if wave_of[id] == w && counts[id] != 0 && addresses[id].up != 0 {
                    let count = counts[id];
                    bulk[id] = cursor - singles;
                    let end = cursor + usize::from(count) - tails[id];
                    while cursor < end {
                        let size = 64.min(end - cursor);
                        groups.push([cursor as u32, size as u32]);
                        tile_weights.push([addresses[id].up, addresses[id].down]);
                        cursor += size;
                    }
                }
            }
            if w == 0 {
                ready_groups = groups.len();
            } else {
                wave_groups_end[w - 1] = groups.len();
            }
        }
        let mut host = Vec::with_capacity(ids.len() - cursor);
        let mut jobs = vec![[0u64; 3]; singles];
        let mut ranks = vec![0u32; cursor - singles];
        for (i, &id) in ids.iter().enumerate() {
            if addresses[id].up == 0 {
                debug_assert!((1..=12).contains(&counts[id]));
                host.push(moeon_router::host::Job {
                    expert: id,
                    output: i,
                });
                continue;
            }
            if tails[id] > 0 {
                tails[id] -= 1;
                jobs[first[id]] = record(i, id);
                first[id] += 1;
            } else {
                ranks[bulk[id]] = i as u32;
                bulk[id] += 1;
            }
        }
        if ids.len() >= 64 * SELECT {
            host.sort_unstable_by_key(|j| (counts[j.expert] == 1, j.expert));
        }
        debug_assert_eq!(jobs.len() + ranks.len() + host.len(), ids.len());
        let ready_pairs = pair(&mut jobs[..ready_singles]);
        let mut waves = Vec::with_capacity(num_waves);
        let mut prev_s = ready_singles;
        for (w, copies) in wave_copies.into_iter().enumerate() {
            let end_s = wave_singles_end[w];
            let pairs = pair(&mut jobs[prev_s..end_s]);
            waves.push(Wave {
                copies,
                singles_end: end_s,
                groups_end: wave_groups_end[w],
                pairs,
            });
            prev_s = end_s;
        }
        Self {
            compact_up: false,
            ready_pairs,
            waves,
            jobs,
            tile_weights,
            ranks,
            host,
            weights,
            #[cfg(test)]
            singles,
            ready_singles,
            groups,
            ready_groups,
        }
    }
}

/// Collect aggregate frequencies from target forward passes. The histogram
/// contains neither token IDs, activation values nor the order of requests.
pub(crate) struct Histogram {
    counts: Box<[u64; EXPERTS]>,
    rows: u64,
}
impl Default for Histogram {
    fn default() -> Self {
        Self {
            counts: Box::new([0; EXPERTS]),
            rows: 0,
        }
    }
}
impl Histogram {
    fn record(&mut self, counts: &[u16; EXPERTS], rows: usize) {
        self.rows += rows as u64;
        for (sum, &v) in self.counts.iter_mut().zip(counts) {
            *sum += u64::from(v);
        }
    }
}
pub(crate) fn encode(rows: &[&Histogram]) -> Result<(u64, Vec<u8>)> {
    ensure!(rows.len() == 28, "expected 28 routed layers");
    let samples = rows[0].rows;
    ensure!(
        (1..1 << 40).contains(&samples),
        "invalid number of profile rows"
    );
    let mut out = Vec::with_capacity(16 + 28 * EXPERTS * 8);
    out.extend_from_slice(b"NCEPROF1");
    out.extend_from_slice(&samples.to_le_bytes());
    for r in rows {
        ensure!(
            r.rows == samples
                && r.counts.iter().all(|&x| x <= samples)
                && r.counts.iter().sum::<u64>() == samples * SELECT as u64,
            "incomplete expert observations"
        );
        for &v in r.counts.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok((samples, out))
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
    fn one_wide_row_falls_back_to_raw_up_across_parallel_chunks() -> Result<()> {
        if !moeon_router::quant::fast_cpu() {
            return Ok(());
        }
        let mut up = vec![121; 3 * PLANE];
        up[2 * PLANE + 17] = 125;
        let down = vec![0x33; 3 * PLANE];
        let mut dst = vec![0; 3 * COMPACT_PAIR];
        let (_, compact) = pack_while_pinning(&mut dst, &up, &down, 2, || Ok(()))?;
        assert!(!compact);
        let mut dst = vec![0; 3 * PAIR];
        pack_full(&mut dst, &up, &down, true)?;
        for (pair, src) in dst
            .as_chunks::<PAIR>()
            .0
            .iter()
            .zip(up.as_chunks::<PLANE>().0)
        {
            assert!(pair[..PLANE] == *src);
            assert!(pair[PLANE..].iter().all(|&b| b == 0x33));
        }
        Ok(())
    }

    #[test]
    fn compact_transfers_and_slots_preserve_both_projection_boundaries() {
        for layout in [Layout::Raw, Layout::Compact] {
            let mut traffic = Traffic::default();
            let stride = layout.bytes();
            let up_bytes = stride - PLANE;
            let (full, weights) = Part::Pair.transfer(256, 512, layout, &mut traffic);
            assert_eq!((full.dst, full.src, full.bytes), (256, 512, stride));
            assert_eq!(weights.up, 256);
            assert_eq!(weights.down, 256 + up_bytes as u64);
            let (up, first) = Part::Up.transfer(256, 512, layout, &mut traffic);
            let (down, second) = Part::Down.transfer(256, 512, layout, &mut traffic);
            assert_eq!((up.dst, up.src, up.bytes), (full.dst, full.src, up_bytes));
            assert_eq!(
                (down.dst, down.src, down.bytes),
                (weights.down, 512 + up_bytes as u64, PLANE)
            );
            assert_eq!((first.up, first.down), (weights.up, down.src));
            assert_eq!((second.up, second.down), (weights.up, weights.down));
            assert_eq!(down.dst + down.bytes as u64, 256 + stride as u64);
            assert_eq!(traffic.transfers(), 3);
            assert_eq!(traffic.expert_bytes(), (2 * stride) as u64);
        }
    }

    #[test]
    fn parallel_packing_preserves_the_final_partial_group_and_joins_on_error() -> Result<()> {
        if !moeon_router::quant::fast_cpu() {
            return Ok(());
        }
        let planes = 3 * PLANE;
        let up: Vec<_> = (0..planes).map(|i| (i / PLANE + 1) as u8).collect();
        let down: Vec<_> = (0..planes).map(|i| (i + i / PLANE) as u8).collect();
        let mut reference = vec![0; 3 * COMPACT_PAIR];
        assert!(pack_compact(&mut reference, &up, &down)?);
        let mut dst = vec![0; reference.len()];
        let owner = std::thread::current().id();
        let value = pack_while_pinning(&mut dst, &up, &down, 2, || {
            assert_eq!(std::thread::current().id(), owner);
            Ok(42)
        })?;
        assert_eq!(value, (42, true));
        assert!(reference == dst);

        dst.fill(0);
        let result: Result<((), bool)> = pack_while_pinning(&mut dst, &up, &down, 4, || {
            anyhow::bail!("allocation failed")
        });
        assert_eq!(result.unwrap_err().to_string(), "allocation failed");
        assert!(reference == dst);
        Ok(())
    }

    #[test]
    fn busy_cache_favors_the_new_prompt_and_ages_decode_hits() {
        let mut p = Policy::new(0);
        let mut counts = [0; EXPERTS];
        counts[..3].copy_from_slice(&[0, 1, 128]);
        p.score[0] = 128;
        p.observe(&counts, 128, true);
        assert_eq!(&p.score[..3], &[32, 2, 64]);
        // A short verification pass must leave the prefill scores intact.
        counts.fill(0);
        p.observe(&counts, 16, true);
        assert_eq!(p.score[0], 32);
        p.steps = 15;
        p.observe(&counts, 8, true);
        assert_eq!(p.score[0], 16);
        // The default schedule still ages only on multiples of 32.
        p.steps = 15;
        p.observe(&counts, 8, false);
        assert_eq!(p.score[0], 16);
        p.steps = 31;
        p.observe(&counts, 128, false);
        assert_eq!(p.score[0], 8);
    }

    #[test]
    fn busy_cache_discounts_history_only_for_matrix_prefill() {
        let mut counts = [0; EXPERTS];
        counts[0] = 4;
        for (n, busy, expected) in [(63, true, 67), (64, true, 32), (64, false, 66)] {
            let mut p = Policy::new(0);
            p.score[0] = 64;
            p.observe(&counts, n, busy);
            assert_eq!(p.score[0], expected);
        }
    }

    #[test]
    fn prefill_budget_bounds_work_and_skips_resident_experts() {
        let mut p = Policy::new(1);
        p.owner[0] = 0;
        p.slot[0] = 0;
        p.score[1] = 100;
        let mut counts = [0u16; EXPERTS];
        counts[..8].copy_from_slice(&[1, 2, 2, 1, 1, 13, 12, 4]);
        let assigned = p.prefill_jobs(&counts, 1024, 4);
        assert!(assigned[3] && assigned[4] && assigned[2]);
        assert_eq!(assigned.iter().filter(|&&b| b).count(), 3);
        assert!(!assigned[0] && !assigned[5]);
        for n in [
            9, 16, 23, 24, 44, 63, 64, 128, 512, 1024, 2048, 4096, 4097, 8192, 16384,
        ] {
            for limit in [0, 1, 64, 192, 384, 512] {
                for (i, c) in counts.iter_mut().enumerate() {
                    *c = (i % 19) as u16;
                }
                let chosen = p.prefill_jobs(&counts, n, limit);
                let mut total = 0;
                for (id, &is_cpu) in chosen.iter().enumerate() {
                    if is_cpu {
                        assert_eq!(p.slot[id], EMPTY);
                        assert!((1..=12).contains(&counts[id]));
                        total += usize::from(counts[id]);
                    }
                }
                assert!(total <= limit);
            }
        }
    }

    #[test]
    fn decode_costs_account_for_small_groups_and_busy_servers() {
        let auto = DecodeShare::parse("auto").unwrap();
        assert_eq!(auto.for_sessions(1).quota(3), 3);
        assert_eq!(auto.for_sessions(2).quota(4), 2);
        assert_eq!(auto.for_sessions(5).quota(25), 13);
        assert_eq!(auto.for_sessions(6).quota(25), 14);
        assert_eq!(auto.for_sessions(8).quota(9), 5);
        assert_eq!(auto.quota(0), 0);
        let half = DecodeShare::parse("50").unwrap();
        assert_eq!(half.for_sessions(8).quota(25), 13);
        assert_eq!(half.quota(3), 2);
        assert!(!DecodeShare::parse("0").unwrap().enabled());
        for v in ["101", "5.5", "", "-2", "foo"] {
            assert!(DecodeShare::parse(v).is_err());
        }
        for n in 0..=80 {
            assert!(auto.quota(n) <= n);
            assert!(auto.for_sessions(8).quota(n) <= n);
        }
    }

    #[test]
    fn short_jobs_keep_cached_and_reused_routes_on_the_gpu() {
        let mut policy = Policy::new(1);
        policy.owner[0] = 1;
        policy.slot[1] = 0;
        policy.score[3] = 11;
        let mut counts = [0; EXPERTS];
        counts[..5].copy_from_slice(&[2, 1, 1, 1, 1]);
        let assigned = policy.short_jobs(&counts, DecodeShare::Fixed(50));
        assert_eq!(&assigned[..5], &[false, false, true, false, true]);
        assert_eq!(assigned.iter().filter(|&&b| b).count(), 2);
        let all = policy.short_jobs(&counts, DecodeShare::Fixed(100));
        assert_eq!(&all[..5], &[true, false, true, true, true]);
    }
    #[test]
    fn scratch_follows_pressure_and_respects_the_expert_count() {
        let mut concentrated = Policy::new(4);
        concentrated.score[0] = 1_000_000;
        let mut spread = Policy::new(4);
        spread.score.fill(1);
        let mut requests = [Demand::new(&concentrated), Demand::new(&spread)];
        distribute(&mut requests, 16);
        assert_eq!([requests[0].extra, requests[1].extra], [0, 16]);
        let cold = Policy::new(EXPERTS - 3);
        let mut requests = [Demand::new(&cold), Demand::new(&cold)];
        distribute(&mut requests, 4);
        assert_eq!([requests[0].extra, requests[1].extra], [2, 2]);
        distribute(&mut requests, 12);
        assert_eq!([requests[0].next(), requests[1].next()], [EXPERTS, EXPERTS]);
    }
    #[test]
    fn only_lightly_used_cold_columns_skip_the_full_transfer() {
        for (n, gpu, mixed) in [
            (9, 2, 2),
            (16, 2, 2),
            (17, 4, 4),
            (63, 4, 4),
            (64, 3, 3),
            (127, 3, 3),
            (128, 3, 0),
            (319, 3, 0),
            (320, 2, 0),
            (4096, 2, 0),
            (4097, 0, 0),
        ] {
            for (share, limit) in [(0, gpu), (62, mixed)] {
                for count in 1..=7 {
                    assert_eq!(
                        matches!(Part::staged(true, n, count, share), Part::Up),
                        count <= limit,
                        "{n} tokens, {share}% host, {count} uses"
                    );
                    assert!(matches!(Part::staged(false, n, count, share), Part::Pair));
                }
            }
        }
    }

    #[test]
    fn deferred_down_fills_only_the_missing_projection() {
        let src = 0x1_0000_0000;
        let dst = 0x2_0000_0000;
        let mut traffic = Traffic::default();
        let (a, first) = Part::Up.transfer(dst, src, Layout::Raw, &mut traffic);
        let (b, next) = Part::Down.transfer(dst, src, Layout::Raw, &mut traffic);
        assert_eq!((a.dst, a.src, a.bytes), (dst, src, PLANE));
        assert_eq!((first.up, first.down), (a.dst, b.src));
        assert_eq!(
            (b.dst, b.src, b.bytes),
            (dst + PLANE as u64, src + PLANE as u64, PLANE)
        );
        assert_eq!((next.up, next.down), (dst, b.dst));
        assert_eq!(traffic.transfers(), 2);
        assert_eq!(traffic.expert_bytes(), PAIR as u64);
    }

    #[test]
    fn mapped_down_survives_pair_sort_and_borrowed_slots_are_complete() {
        let ids = [
            3, 1, 0, 4, 2, 1, 5, 6, 7, 8, 2, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        ];
        let mut counts = [0; EXPERTS];
        for &id in &ids {
            counts[id] += 1;
        }
        let mut addresses = [Projection::default(); EXPERTS];
        let mut wave = [0; EXPERTS];
        let mut traffic = Traffic::default();
        let host = 0x1_0000_0000u64;
        let staging = 0x2_0000_0000u64;
        let borrowed = staging + (80 * PAIR) as u64;
        for i in 1..=4 {
            wave[i] = 1;
            let src = host + (i * PAIR) as u64;
            let dst = if i == 4 {
                borrowed
            } else {
                staging + (i * PAIR) as u64
            };
            let part = if i == 3 { Part::Up } else { Part::Pair };
            addresses[i] = part.transfer(dst, src, Layout::Raw, &mut traffic).1;
        }
        let plan = Plan::arrange(
            &ids,
            &counts,
            &addresses,
            vec![1.; ids.len()],
            false,
            &wave,
            vec![vec![]],
        );
        assert_eq!(plan.host.len(), 14);
        assert_eq!(plan.waves[0].pairs, 2);
        for [up, down, rank] in plan.jobs {
            let id = ids[(rank >> 32) as usize];
            if id == 3 {
                assert_eq!(up, staging + (3 * PAIR) as u64);
                assert_eq!(down, host + (3 * PAIR + PLANE) as u64);
            } else {
                if id == 4 {
                    assert_eq!(up, borrowed);
                }
                assert_eq!(down, up + PLANE as u64);
            }
        }
        assert_eq!(traffic.transfers(), 4);
        assert_eq!(traffic.expert_bytes(), (3 * PAIR + PLANE) as u64);
    }

    #[test]
    fn multi_wave_arrangement_partitions_cold_experts_cleanly() {
        let mut counts = [0u16; EXPERTS];
        counts[..84].fill(16);
        counts[6] = 80;
        let addresses = std::array::from_fn(|i| (4096 + (i + 100) * PAIR) as u64);
        let wave_of = std::array::from_fn(|i| if i < 4 { 0 } else { 1 + (i - 4) / 40 });
        let ids = counts
            .iter()
            .enumerate()
            .flat_map(|(id, &n)| std::iter::repeat_n(id, n as usize))
            .collect::<Vec<_>>();
        let p = Plan::arrange(
            &ids,
            &counts,
            &addresses.map(|p| Layout::Raw.projection(p)),
            vec![1.; ids.len()],
            true,
            &wave_of,
            vec![vec![], vec![]],
        );
        assert_eq!(p.ready_groups, 4);
        assert_eq!(p.waves.len(), 2);
        assert_eq!(p.waves[0].groups_end, 4 + 41);
        assert_eq!(p.waves[1].groups_end, 85);
    }

    #[test]
    fn replay_chooses_only_singletons_and_resets_to_initial_scores() {
        let p = Policy::new(4);
        let mut s = Session::new(&p);
        let mut counts = [0u16; EXPERTS];
        for i in [3, 11, 23, 41, 92, 114, 200, 300, 370, 431, 462, 470, 510] {
            counts[i] = 1;
        }
        counts[92] = 3;
        counts[220..235].fill(1);
        let first = s.hosts(&counts, 3, 35, false);
        assert!(first.iter().any(|&v| v));
        assert!(!first[92]);
        assert!(
            first
                .iter()
                .enumerate()
                .all(|(id, &v)| !v || counts[id] == 1)
        );
        assert!(s.hosts(&counts, 3, 0, false).iter().all(|&v| !v));
        let mut churn = [1; EXPERTS];
        churn[384..].fill(2);
        let hot = s.hosts(&churn, 64, 100, true);
        assert_eq!(hot.iter().filter(|&&v| v).count(), 64);
        s.reset();
        assert_eq!(s.hosts(&counts, 3, 35, false), first);
    }

    #[test]
    fn host_jobs_leave_gpu_output_indices_intact() {
        let ids = [2usize, 8, 7, 9, 13, 16, 7, 23, 11, 0];
        let mut counts = [0u16; EXPERTS];
        for id in ids {
            counts[id] += 1;
        }
        let wave_of = std::array::from_fn(|i| usize::from(i % 2 == 0));
        let mut addresses = std::array::from_fn(|i| (4096 + PAIR * i) as u64);
        addresses[8] = 0;
        addresses[9] = 0;
        let p = Plan::arrange(
            &ids,
            &counts,
            &addresses.map(|p| Layout::Raw.projection(p)),
            vec![1.; 10],
            false,
            &wave_of,
            vec![vec![]],
        );
        assert_eq!(p.host.len(), 2);
        assert_eq!(p.singles, 8);
        let mut seen = [false; 10];
        for j in p.host {
            assert_eq!(ids[j.output], j.expert);
            assert!(addresses[j.expert] == 0 && !seen[j.output]);
            seen[j.output] = true;
        }
        for [w, _, slot] in p.jobs {
            assert!(w != 0);
            let out = (slot >> 32) as usize;
            assert_eq!(w, addresses[ids[out]]);
            assert!(!seen[out]);
            seen[out] = true;
        }
        assert!(seen.into_iter().all(|x| x));
    }

    #[test]
    fn profile_compatibility_and_incomplete_rows() {
        let mut counts = [0u16; EXPERTS];
        counts[..SELECT].fill(3);
        let mut hist = Histogram::default();
        assert!(encode(&[&hist; 28]).is_err());
        hist.record(&counts, 3);
        let (samples, bytes) = encode(&[&hist; 28]).unwrap();
        assert_eq!(samples, 3);
        let path = std::env::temp_dir().join(format!(
            "moeon-{}-{:?}.eprof",
            std::process::id(),
            std::thread::current().id()
        ));
        {
            use std::io::Write;
            std::fs::File::create_new(&path)
                .unwrap()
                .write_all(&bytes)
                .unwrap();
        }
        let result = profile(&path);
        std::fs::remove_file(path).unwrap();
        let result = result.unwrap();
        for row in result.as_chunks::<EXPERTS>().0 {
            assert_eq!(row, &counts.map(u64::from));
        }
        let mut rows = [&hist; 28];
        let empty = Histogram::default();
        rows[18] = &empty;
        assert!(encode(&rows).is_err());
        assert!(encode(&rows[..27]).is_err());
    }
    #[test]
    fn host_jobs_and_tiles_cover_each_output_exactly_once() {
        let ids = (0..6400)
            .map(|i| {
                if i % 17 == 0 {
                    60 + (i / 17) % 211
                } else {
                    i % 39
                }
            })
            .collect::<Vec<_>>();
        let mut counts = [0u16; EXPERTS];
        for &id in &ids {
            counts[id] += 1;
        }
        let wave_of = std::array::from_fn(|i| usize::from(i % 3 == 0));
        let addresses = std::array::from_fn(|i| {
            if Policy::host_ok(ids.len() / SELECT, counts[i], true) && i % 2 == 0 {
                0
            } else {
                (4096 + PAIR * i) as u64
            }
        });
        let p = Plan::arrange(
            &ids,
            &counts,
            &addresses.map(|p| Layout::Raw.projection(p)),
            vec![1.; ids.len()],
            true,
            &wave_of,
            vec![vec![]],
        );
        let jobs = p.expanded();
        let cold = std::array::from_fn::<bool, EXPERTS, _>(|i| wave_of[i] != 0);
        assert!(
            p.singles > 0
                && p.ready_groups > 0
                && p.ready_groups < p.groups.len()
                && !p.host.is_empty()
        );
        assert!(p.host.windows(2).any(|p| p[0].expert == p[1].expert));
        assert!(p.host.iter().any(|j| counts[j.expert] == 1));
        assert!(p.host.len() <= EXPERTS);
        let mut seen = vec![false; ids.len()];
        for job in p.host {
            assert_eq!(job.expert, ids[job.output]);
            assert_eq!(addresses[job.expert], 0);
            assert!(!std::mem::replace(&mut seen[job.output], true));
        }
        let mut expected = p.singles;
        for (i, [start, n]) in p.groups.iter().copied().enumerate() {
            assert_eq!(start as usize, expected);
            expected += n as usize;
            let id = ids[(jobs[start as usize][2] >> 32) as usize];
            assert_eq!(cold[id], i >= p.ready_groups);
        }
        assert_eq!(expected, jobs.len());
        for [w, _, slot] in jobs {
            assert_ne!(w, 0);
            let out = (slot >> 32) as usize;
            assert_eq!(w, addresses[ids[out]]);
            assert!(!std::mem::replace(&mut seen[out], true));
        }
        assert!(seen.into_iter().all(|v| v));
    }
    #[test]
    fn splitting_a_decode_loan_preserves_capacity_on_ties() {
        let banks = [
            Policy::new(173),
            Policy::new(175),
            Policy::new(175),
            Policy::new(173),
        ];
        let mut single = banks.each_ref().map(Demand::new);
        let mut split = banks.each_ref().map(Demand::new);
        distribute(&mut single, 117);
        distribute(&mut split, 53);
        distribute(&mut split, 64);
        assert_eq!(single.map(|b| b.next()), split.map(|b| b.next()));
    }

    #[test]
    fn resize_drops_only_released_experts() {
        let mut p = Policy::new(9);
        let counts = [0u16; EXPERTS];
        for i in 0..8 {
            assert_eq!(p.admit(i + 91, &counts), Some(i));
        }
        p.truncate(4);
        for i in 0..8 {
            assert_eq!(p.slot[i + 91], if i < 4 { i } else { EMPTY });
        }
        p.owner.resize(9, EMPTY);
        assert_eq!(p.admit(98, &counts), Some(4));
        p.truncate(0);
        assert!(p.slot.iter().all(|&s| s == EMPTY));
    }
    #[test]
    fn resizing_permanent_slabs_keeps_the_borrowed_tail() {
        let mut p = Policy::new(9);
        let counts = [0; EXPERTS];
        for id in 10..19 {
            assert_eq!(p.admit(id, &counts), Some(id - 10));
        }
        // Six permanent slots and three borrowed slots. Remove a slab,
        // then put it back while the borrowed experts are still in use.
        p.resize_base(6, 2);
        assert_eq!(p.owner, [10, 11, 16, 17, 18]);
        assert_eq!(
            &p.slot[10..19],
            &[0, 1, EMPTY, EMPTY, EMPTY, EMPTY, 2, 3, 4]
        );
        p.resize_base(2, 6);
        assert_eq!(&p.owner[6..], &[16, 17, 18]);
        assert_eq!(&p.slot[16..19], &[6, 7, 8]);
        assert!(p.owner[2..6].iter().all(|&id| id == EMPTY));
        assert_eq!(p.admit(12, &counts), Some(2));
        // Revoking decode-only rows must also invalidate the reverse map.
        p.truncate(8);
        assert_eq!(p.slot[18], EMPTY);
        p.resize_base(6, 0);
        assert_eq!(p.owner, [16, 17]);
        p.resize_base(0, 5);
        assert_eq!(&p.slot[16..18], &[5, 6]);
        assert!(p.slot[..16].iter().all(|&s| s == EMPTY));
    }

    #[test]
    fn grouping_preserves_all_positions() {
        let ids = (0..8192)
            .map(|i| (i * i + 17 * i + 31) % 512)
            .collect::<Vec<_>>();
        let mut counts = [0u16; 512];
        for &id in &ids {
            counts[id] += 1;
        }
        let addresses = std::array::from_fn(|i| (4096 + i * PAIR) as u64);
        let wave_of = std::array::from_fn(|i| usize::from(i % 3 == 0));
        let cold = std::array::from_fn::<bool, EXPERTS, _>(|i| wave_of[i] != 0);
        let p = Plan::arrange(
            &ids,
            &counts,
            &addresses.map(|p| Layout::Raw.projection(p)),
            vec![],
            true,
            &wave_of,
            vec![vec![]],
        );
        let jobs = p.expanded();
        for (j, job) in jobs[..p.singles].iter().enumerate() {
            assert_eq!(cold[ids[(job[2] >> 32) as usize]], j >= p.ready_singles);
        }
        for (j, &[start, _]) in p.groups.iter().enumerate() {
            let id = ids[(jobs[start as usize][2] >> 32) as usize];
            assert_eq!(cold[id], j >= p.ready_groups);
        }
        let mut seen = vec![false; ids.len()];
        let mut cursor = p.singles;
        for [start, len] in p.groups {
            assert_eq!(cursor, start as usize);
            assert!((6..=64).contains(&len) && (len % 16 == 0 || len % 16 >= 6));
            let end = cursor + len as usize;
            assert!(jobs[cursor..end].iter().all(|r| r[0] == jobs[cursor][0]));
            cursor = end;
        }
        assert_eq!(cursor, ids.len());
        for [up, down, id] in jobs {
            let k = (id >> 32) as usize;
            assert_eq!(up, addresses[ids[k]]);
            assert_eq!(up + PLANE as u64, down);
            assert_eq!(id as u32 as usize, k / SELECT);
            assert!(!seen[k]);
            seen[k] = true;
        }
        assert!(seen.into_iter().all(|v| v));
    }
    #[test]
    fn regrouping_does_not_change_precision_or_rank_order() {
        let mut counts = [0u16; EXPERTS];
        let mut ids = Vec::new();
        // Sweep every remainder and interleave experts, like rows in
        // routing order. Include experts used in several full tiles.
        for repeat in 0..142 {
            for id in (0..EXPERTS).rev() {
                if repeat < (37 * id) % 143 {
                    ids.push(id);
                    counts[id] += 1;
                }
            }
        }
        let addresses = std::array::from_fn(|i| (4096 + PAIR * i) as u64);
        for tiled in [false, true] {
            let mut reference = None;
            for k in 0..5 {
                let wave_of = std::array::from_fn(|id| usize::from(id % 4 < k));
                let cold = std::array::from_fn::<bool, EXPERTS, _>(|id| wave_of[id] != 0);
                let weights = ids.iter().map(|&id| id as f32).collect::<Vec<_>>();
                let waves = if k == 0 { vec![] } else { vec![vec![]] };
                let p = Plan::arrange(
                    &ids,
                    &counts,
                    &addresses.map(|p| Layout::Raw.projection(p)),
                    weights.clone(),
                    tiled,
                    &wave_of,
                    waves,
                );
                let jobs = p.expanded();
                assert_eq!(p.weights, weights);
                let wave_pairs = p.waves.first().map_or(0, |w| w.pairs);
                for (offset, end, pairs) in [
                    (0, p.ready_singles, p.ready_pairs),
                    (p.ready_singles, p.singles, wave_pairs),
                ] {
                    let bound = offset + 2 * pairs;
                    assert!(bound <= end);
                    for pair in jobs[offset..bound].as_chunks::<2>().0 {
                        assert_eq!(pair[0][..2], pair[1][..2]);
                        assert_ne!(pair[0][2], pair[1][2]);
                    }
                    if end - offset >= 4 {
                        let mut seen = std::collections::BTreeSet::new();
                        for job in &jobs[bound..end] {
                            assert!(seen.insert(job[0]));
                        }
                    }
                }
                let mut by_output = vec![None; ids.len()];
                let mut group = 0;
                for (i, &[up, _, tag]) in jobs.iter().enumerate() {
                    let output = (tag >> 32) as usize;
                    let id = ids[output];
                    let vector = i < p.singles;
                    if !vector {
                        while group + 1 < p.groups.len() && p.groups[group + 1][0] as usize <= i {
                            group += 1;
                        }
                    }
                    let ready = if vector {
                        i < p.ready_singles
                    } else {
                        group < p.ready_groups
                    };
                    assert_eq!(ready, !cold[id]);
                    assert_eq!(up, addresses[id]);
                    assert_eq!(tag as u32 as usize, output / SELECT);
                    assert_eq!(by_output[output].replace(vector), None);
                }
                assert!(by_output.iter().all(Option::is_some));
                if let Some(expected) = &reference {
                    assert_eq!(&by_output, expected);
                } else {
                    reference = Some(by_output);
                }
            }
        }
    }
    #[test]
    fn no_eviction_during_one_batch() {
        let mut p = Policy::new(1);
        let mut a = [0; 512];
        a[17] = 1;
        p.observe(&a, 1, false);
        assert_eq!(p.admit(17, &a), Some(0));
        a[18] = 7;
        p.observe(&a, 7, false);
        assert_eq!(p.admit(18, &a), None);
        a[17] = 0;
        assert_eq!(p.admit(18, &a), Some(0));
        assert_eq!(p.slot[17], EMPTY);
    }
}
