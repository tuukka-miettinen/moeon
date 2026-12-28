//! Optional CPU execution of cold expert routes. All weights stay in
//! MXFP4. SIMD accumulates float dot products in a different order than
//! HIP, so CPU dispatch is opt-in and checked separately against a scalar
//! implementation. No worker holds a device handle or pointer.
use super::{EXPANDED, LATENT, PLANE, SELECT, activate, quant};
use anyhow::{Result, ensure};
use std::cell::UnsafeCell;
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};
use std::thread::JoinHandle;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub expert: usize,
    /// Position in the token-major, rank-minor result array.
    pub output: usize,
}

#[cfg(target_arch = "x86_64")]
// The complete E8M0 scale map fits in one KiB for a broadcast load.
const SCALE: [f32; 256] = {
    let mut table = [0f32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = quant::half_scale(i as u8);
        i += 1;
    }
    table
};

#[cfg(target_arch = "x86_64")]
mod columns;
#[cfg(target_arch = "x86_64")]
pub use columns::pack_columns;
#[cfg(not(target_arch = "x86_64"))]
pub fn pack_columns(_: &[u8], _: &mut [u8]) -> Result<()> {
    anyhow::bail!("sparse columns require AVX2, FMA and F16C")
}

/// Low-heat thread pool where the caller acts as worker 0 and helpers
/// sleep on a condvar after a brief spin window instead of busy-waiting
/// across GPU phases.
struct Shared {
    epoch: AtomicU64,
    done: AtomicUsize,
    sleeping: AtomicUsize,
    task: UnsafeCell<Option<*const (dyn Fn(usize) + Sync)>>,
    mu: Mutex<()>,
    cv: Condvar,
}
// SAFETY: `task` is only written by the single owning `Pool::run` caller
// before releasing `gen` and cleared only after all helpers increment `done`.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

struct Pool {
    threads: usize,
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl Pool {
    fn new(threads: usize, offset: usize) -> Result<Self> {
        let shared = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            task: UnsafeCell::new(None),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(threads.saturating_sub(1));
        for id in 1..threads {
            let s = shared.clone();
            let h = std::thread::Builder::new()
                .name(format!("moeon-expert-{}", offset + id))
                .spawn(move || {
                    let mut seen = 0u64;
                    loop {
                        let mut g = s.epoch.load(Ordering::Acquire);
                        if g == seen {
                            // Very brief spin (~1.5 us) to catch phase-2 inside a layer, then sleep immediately.
                            for _ in 0..60 {
                                std::hint::spin_loop();
                                g = s.epoch.load(Ordering::Acquire);
                                if g != seen {
                                    break;
                                }
                            }
                        }
                        if g == seen {
                            let mut guard = s.mu.lock().unwrap();
                            s.sleeping.fetch_add(1, Ordering::Release);
                            loop {
                                g = s.epoch.load(Ordering::Acquire);
                                if g != seen {
                                    break;
                                }
                                guard = s.cv.wait(guard).unwrap();
                            }
                            s.sleeping.fetch_sub(1, Ordering::Relaxed);
                            drop(guard);
                        }
                        if g == u64::MAX {
                            break;
                        }
                        seen = g;
                        // SAFETY: caller guarantees pointer stays valid until done == helpers.
                        let f = unsafe { &*(*s.task.get()).unwrap() };
                        f(id);
                        s.done.fetch_add(1, Ordering::Release);
                    }
                })?;
            handles.push(h);
        }
        Ok(Self {
            threads,
            shared,
            handles,
        })
    }

    fn run<F: Fn(usize) + Sync>(&self, f: F) {
        let helpers = self.handles.len();
        if helpers == 0 {
            f(0);
            return;
        }
        let erased: &(dyn Fn(usize) + Sync) = &f;
        // SAFETY: we erase lifetime strictly for the duration of this call and
        // wait until every helper finishes before returning or dropping `f`.
        let ptr: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(erased) };
        unsafe {
            *self.shared.task.get() = Some(ptr);
        }
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        if self.shared.sleeping.load(Ordering::Acquire) > 0 {
            let _guard = self.shared.mu.lock().unwrap();
            self.shared.cv.notify_all();
        }
        f(0);
        while self.shared.done.load(Ordering::Acquire) < helpers {
            std::hint::spin_loop();
        }
        unsafe {
            *self.shared.task.get() = None;
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        {
            let _guard = self.shared.mu.lock().unwrap();
            self.shared.epoch.store(u64::MAX, Ordering::Release);
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

pub struct Workers {
    pool: Pool,
    #[cfg(target_arch = "x86_64")]
    extra: Option<Pool>,
    mid: Vec<f32>,
    #[cfg(target_arch = "x86_64")]
    masks: Vec<[u32; columns::BLOCKS]>,
}

impl Workers {
    pub fn new(threads: usize) -> Result<Self> {
        Self::with_bulk_threads(threads, threads)
    }

    /// Use up to `bulk` workers for large groups of sparse experts.
    /// Both counts include the calling thread. Only the difference is
    /// created as extra helpers, which sleep through short dispatches.
    pub fn with_bulk_threads(threads: usize, bulk: usize) -> Result<Self> {
        ensure!(quant::fast_cpu(), "host offload needs AVX2, FMA and F16C");
        ensure!((1..=16).contains(&threads), "expected 1 to 16 host workers");
        ensure!((threads..=16).contains(&bulk), "invalid bulk worker count");
        Ok(Self {
            pool: Pool::new(threads, 0)?,
            #[cfg(target_arch = "x86_64")]
            extra: (bulk > threads)
                .then(|| Pool::new(bulk - threads + 1, threads - 1))
                .transpose()?,
            mid: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            masks: Vec::new(),
        })
    }

    /// Configured worker counts for ordinary and grouped dispatches.
    pub fn thread_counts(&self) -> (usize, usize) {
        let small = self.pool.threads;
        #[cfg(target_arch = "x86_64")]
        let extra = self.extra.as_ref().map_or(0, |p| p.handles.len());
        #[cfg(not(target_arch = "x86_64"))]
        let extra = 0;
        (small, small + extra)
    }

    #[cfg(target_arch = "x86_64")]
    fn run_groups(&self, work: impl Fn() + Sync) {
        let main = || self.pool.run(|_| work());
        if let Some(extra) = &self.extra {
            // Only the caller enters the main pool. All helpers draw
            // independent expert groups from the same atomic cursor.
            extra.run(|id| if id == 0 { main() } else { work() });
        } else {
            main();
        }
    }

    /// Divide a single expert among the workers even if a layer has only
    /// one cold route. Input is indexed by token, output by job.
    pub fn execute(
        &mut self,
        weights: &[u8],
        x: &[f32],
        jobs: &[Job],
        output: &mut [f32],
    ) -> Result<()> {
        self.execute_with_columns(weights, false, x, jobs, output)
    }

    /// With columns enabled, the input must contain unmodified first
    /// projections paired with down projections from pack_columns.
    pub fn execute_with_columns(
        &mut self,
        weights: &[u8],
        columns: bool,
        x: &[f32],
        jobs: &[Job],
        output: &mut [f32],
    ) -> Result<()> {
        ensure!(
            !columns || cfg!(target_arch = "x86_64"),
            "invalid sparse worker architecture"
        );
        let w = weights.as_chunks::<{ 2 * PLANE }>().0;
        let inputs = x.as_chunks::<LATENT>().0;
        ensure!(
            jobs.len() == output.len() / LATENT
                && output.len().is_multiple_of(LATENT)
                && jobs
                    .iter()
                    .all(|j| j.expert < w.len() && j.output / SELECT < inputs.len()),
            "host job exceeds input, weight or result allocation"
        );
        if jobs.is_empty() {
            return Ok(());
        }

        #[cfg(target_arch = "x86_64")]
        if columns {
            return self.execute_sparse(weights, w, inputs, jobs, output);
        }

        // Dense fallback path (non-columns)
        let paired = if jobs.len() >= 16 {
            jobs.as_chunks::<2>()
                .0
                .iter()
                .take_while(|j| j[0].expert == j[1].expert)
                .count()
                * 2
        } else {
            0
        };
        let (pairs, rest_jobs) = jobs.split_at(paired);
        let (both, rest_out) = output.split_at_mut(paired * LATENT);
        if !pairs.is_empty() {
            let pair_count = pairs.len() / 2;
            let cursor = AtomicUsize::new(0);
            let both_ptr = both.as_mut_ptr() as usize;
            self.pool.run(|_| {
                let mut a = [0f32; 2 * EXPANDED];
                loop {
                    let i = cursor.fetch_add(1, Ordering::Relaxed);
                    if i >= pair_count {
                        break;
                    }
                    let j = &pairs[i * 2..i * 2 + 2];
                    let p = &w[j[0].expert];
                    let inp = [
                        &inputs[j[0].output / SELECT][..],
                        &inputs[j[1].output / SELECT][..],
                    ];
                    product::<LATENT, true, 2>(&p[..PLANE], inp, &mut a);
                    // SAFETY: disjoint 2*LATENT slices per i.
                    let y = unsafe {
                        std::slice::from_raw_parts_mut(
                            (both_ptr as *mut f32).add(i * 2 * LATENT),
                            2 * LATENT,
                        )
                    };
                    product::<EXPANDED, false, 2>(&p[PLANE..], [&a[..EXPANDED], &a[EXPANDED..]], y);
                }
            });
        }
        if rest_jobs.is_empty() {
            return Ok(());
        }
        self.mid.resize(rest_jobs.len() * EXPANDED, 0.);
        const UP: usize = 64;
        const DOWN: usize = 32;
        let up_tasks = rest_jobs.len() * (EXPANDED / UP);
        let mid_ptr = self.mid.as_mut_ptr() as usize;
        let cursor = AtomicUsize::new(0);
        self.pool.run(|_| {
            loop {
                let i = cursor.fetch_add(1, Ordering::Relaxed);
                if i >= up_tasks {
                    break;
                }
                let job = rest_jobs[i / (EXPANDED / UP)];
                let off = (i * UP % EXPANDED) * (PLANE / EXPANDED);
                let src = &w[job.expert][off..off + UP * (PLANE / EXPANDED)];
                // SAFETY: disjoint UP-sized chunks per i.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((mid_ptr as *mut f32).add(i * UP), UP)
                };
                product::<LATENT, true, 1>(src, [&inputs[job.output / SELECT][..]], dst);
            }
        });
        let down_tasks = rest_jobs.len() * (LATENT / DOWN);
        let out_ptr = rest_out.as_mut_ptr() as usize;
        let mid_ref: &[f32] = &self.mid;
        let cursor = AtomicUsize::new(0);
        self.pool.run(|_| {
            loop {
                let i = cursor.fetch_add(1, Ordering::Relaxed);
                if i >= down_tasks {
                    break;
                }
                let j = i / (LATENT / DOWN);
                let off = PLANE + (i * DOWN % LATENT) * (PLANE / LATENT);
                let src = &w[rest_jobs[j].expert][off..off + DOWN * (PLANE / LATENT)];
                // SAFETY: disjoint DOWN-sized chunks per i.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(i * DOWN), DOWN)
                };
                product::<EXPANDED, false, 1>(
                    src,
                    [&mid_ref[j * EXPANDED..(j + 1) * EXPANDED]],
                    dst,
                );
            }
        });
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    fn execute_sparse(
        &mut self,
        weights: &[u8],
        w: &[[u8; 2 * PLANE]],
        inputs: &[[f32; LATENT]],
        jobs: &[Job],
        output: &mut [f32],
    ) -> Result<()> {
        // Group consecutive jobs sharing the same expert (up to 4 tokens per group)
        // so the up projection weight decode is amortized across repeated routes.
        let mut groups: [(usize, usize); 512] = [(0, 0); 512];
        let mut ng = 0usize;
        let mut pos = 0usize;
        while pos < jobs.len() {
            let expert = jobs[pos].expert;
            let mut n = 1usize;
            while n < 4 && pos + n < jobs.len() && jobs[pos + n].expert == expert {
                n += 1;
            }
            groups[ng] = (pos, n);
            ng += 1;
            pos += n;
        }
        let groups = &groups[..ng];
        let out_ptr = output.as_mut_ptr() as usize;

        // When there are enough expert groups (>= 3*threads) to balance load,
        // fuse up + mask + sparse down per group so 16 KiB mid stays in L1/L2.
        let (_, threads) = self.thread_counts();
        if groups.len() >= 3 * threads {
            let cursor = AtomicUsize::new(0);
            self.run_groups(|| {
                let mut local_mid = [0f32; 4 * EXPANDED];
                loop {
                    let g = cursor.fetch_add(1, Ordering::Relaxed);
                    if g >= groups.len() {
                        break;
                    }
                    let (start, len) = groups[g];
                    let batch = &jobs[start..start + len];
                    let plane = &w[batch[0].expert][..PLANE];
                    let dst = &mut local_mid[..len * EXPANDED];
                    let inp = |i: usize| &inputs[batch[i].output / SELECT][..];
                    match len {
                        1 => product::<LATENT, true, 1>(plane, [inp(0)], dst),
                        2 => product::<LATENT, true, 2>(plane, [inp(0), inp(1)], dst),
                        3 => product::<LATENT, true, 3>(plane, [inp(0), inp(1), inp(2)], dst),
                        4 => {
                            product::<LATENT, true, 4>(plane, [inp(0), inp(1), inp(2), inp(3)], dst)
                        }
                        _ => unreachable!(),
                    }
                    for k in 0..len {
                        let act: &[f32; EXPANDED] =
                            dst[k * EXPANDED..(k + 1) * EXPANDED].try_into().unwrap();
                        let mask = columns::compute_mask(act);
                        // SAFETY: each (start + k) owns a disjoint LATENT slice in output.
                        let y = unsafe {
                            std::slice::from_raw_parts_mut(
                                (out_ptr as *mut f32).add((start + k) * LATENT),
                                LATENT,
                            )
                        };
                        for stripe in 0..(LATENT / columns::STRIPE) {
                            columns::apply_stripe(
                                weights,
                                batch[k].expert,
                                stripe,
                                act,
                                &mask,
                                &mut y[stripe * columns::STRIPE..(stripe + 1) * columns::STRIPE],
                            );
                        }
                    }
                }
            });
            return Ok(());
        }

        // Few expert groups (e.g. 1-4 jobs in single-stream decode): split each
        // projection across all cores with fine-grained 64-row / 128-row tiles.
        self.mid.resize(jobs.len() * EXPANDED, 0.);
        self.masks.resize(jobs.len(), [0u32; columns::BLOCKS]);
        const UP: usize = 64;
        const CHUNKS: usize = EXPANDED / UP;
        let up_tasks = groups.len() * CHUNKS;
        let mid_ptr = self.mid.as_mut_ptr() as usize;
        let cursor = AtomicUsize::new(0);
        self.pool.run(|_| {
            loop {
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                if idx >= up_tasks {
                    break;
                }
                let (start, len) = groups[idx / CHUNKS];
                let chunk = idx % CHUNKS;
                let batch = &jobs[start..start + len];
                let off = (chunk * UP) * (PLANE / EXPANDED);
                let src = &w[batch[0].expert][off..off + UP * (PLANE / EXPANDED)];
                let inp = |i: usize| &inputs[batch[i].output / SELECT][..];
                if len == 1 {
                    // SAFETY: disjoint UP slice inside job `start`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (mid_ptr as *mut f32).add(start * EXPANDED + chunk * UP),
                            UP,
                        )
                    };
                    product::<LATENT, true, 1>(src, [inp(0)], dst);
                } else {
                    let mut tmp = [0f32; 4 * UP];
                    let dst = &mut tmp[..len * UP];
                    match len {
                        2 => product::<LATENT, true, 2>(src, [inp(0), inp(1)], dst),
                        3 => product::<LATENT, true, 3>(src, [inp(0), inp(1), inp(2)], dst),
                        4 => product::<LATENT, true, 4>(src, [inp(0), inp(1), inp(2), inp(3)], dst),
                        _ => unreachable!(),
                    }
                    for k in 0..len {
                        // SAFETY: disjoint UP slice inside job `start + k`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                dst.as_ptr().add(k * UP),
                                (mid_ptr as *mut f32).add((start + k) * EXPANDED + chunk * UP),
                                UP,
                            );
                        }
                    }
                }
            }
        });
        // Compute masks for the few jobs (<= threads - 1) without heap allocation.
        for (j, slot) in self.masks[..jobs.len()].iter_mut().enumerate() {
            let act: &[f32; EXPANDED] = self.mid[j * EXPANDED..(j + 1) * EXPANDED]
                .try_into()
                .unwrap();
            *slot = columns::compute_mask(act);
        }
        let stripes_per_job = LATENT / columns::STRIPE;
        let down_tasks = jobs.len() * stripes_per_job;
        let mid_ref: &[f32] = &self.mid;
        let masks_ref: &[[u32; columns::BLOCKS]] = &self.masks[..jobs.len()];
        let cursor = AtomicUsize::new(0);
        self.pool.run(|_| {
            loop {
                let i = cursor.fetch_add(1, Ordering::Relaxed);
                if i >= down_tasks {
                    break;
                }
                let j = i / stripes_per_job;
                let stripe = i % stripes_per_job;
                // SAFETY: disjoint STRIPE slice per i.
                let y = unsafe {
                    std::slice::from_raw_parts_mut(
                        (out_ptr as *mut f32).add(i * columns::STRIPE),
                        columns::STRIPE,
                    )
                };
                columns::apply_stripe(
                    weights,
                    jobs[j].expert,
                    stripe,
                    &mid_ref[j * EXPANDED..(j + 1) * EXPANDED],
                    &masks_ref[j],
                    y,
                );
            }
        });
        Ok(())
    }
}

fn product<const WIDTH: usize, const UP: bool, const N: usize>(
    w: &[u8],
    x: [&[f32]; N],
    out: &mut [f32],
) {
    assert!(out.len().is_multiple_of(N));
    assert_eq!(w.len(), out.len() / N * (WIDTH / 32 * 17));
    assert!(x.iter().all(|v| v.len() == WIDTH));
    #[cfg(target_arch = "x86_64")]
    // SAFETY: private call from Workers, which checks CPU capabilities on
    // construction. Length checks above cover each 16-byte and 8-float load.
    unsafe {
        rows::<WIDTH, UP, N>(w, x, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    for (x, y) in x.into_iter().zip(out.chunks_exact_mut(out.len() / N)) {
        for (row, dst) in w.chunks_exact(WIDTH / 32 * 17).zip(y) {
            let y = quant::scalar(row, x);
            *dst = if UP { activate(y) } else { y };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn rows<const WIDTH: usize, const UP: bool, const N: usize>(
    w: &[u8],
    x: [&[f32]; N],
    out: &mut [f32],
) {
    // The high bytes of binary16 encode twice the E2M1 magnitude, plus
    // the sign. Multiplying by the half-scale restores the true value.
    const MX: [u8; 16] = [
        0, 60, 64, 66, 68, 70, 72, 74, 128, 188, 192, 194, 196, 198, 200, 202,
    ];
    let mask = _mm_set1_epi8(15);
    let zero = _mm_setzero_si128();
    unsafe {
        let table = _mm_loadu_si128(MX.as_ptr().cast());
        let pitch = out.len() / N;
        for row in 0..pitch {
            let ptr = w.as_ptr().add(row * (WIDTH / 32 * 17));
            let mut acc = [[_mm256_setzero_ps(); 2]; N];
            for block in 0..WIDTH / 32 {
                let p = ptr.add(17 * block);
                let q = _mm_loadu_si128(p.add(1).cast());
                let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, mask));
                let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(q), mask));
                let levels = [
                    _mm256_cvtph_ps(_mm_unpacklo_epi8(zero, lo)),
                    _mm256_cvtph_ps(_mm_unpackhi_epi8(zero, lo)),
                    _mm256_cvtph_ps(_mm_unpacklo_epi8(zero, hi)),
                    _mm256_cvtph_ps(_mm_unpackhi_epi8(zero, hi)),
                ];
                let scale = _mm256_set1_ps(SCALE[*p as usize]);
                for (&v, acc) in x.iter().zip(&mut acc) {
                    let vals = v.as_ptr().add(32 * block);
                    let mut dot = _mm256_mul_ps(levels[0], _mm256_loadu_ps(vals));
                    for (i, &v) in levels.iter().enumerate().skip(1) {
                        dot = _mm256_fmadd_ps(v, _mm256_loadu_ps(vals.add(8 * i)), dot);
                    }
                    acc[block % 2] = _mm256_fmadd_ps(dot, scale, acc[block % 2]);
                }
            }
            for (j, acc) in acc.iter().enumerate() {
                let v = _mm256_add_ps(acc[0], acc[1]);
                let h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
                let s = _mm_add_ps(h, _mm_movehl_ps(h, h));
                let y = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s)));
                out[j * pitch + row] = if UP {
                    if y <= 0. { 0. } else { activate(y) }
                } else {
                    y
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn scale_lookup_covers_all_packets() {
        for (i, &v) in SCALE.iter().enumerate() {
            assert_eq!(v.to_bits(), quant::half_scale(i as u8).to_bits());
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn extra_helpers_only_join_grouped_work() {
        if !quant::fast_cpu() {
            return;
        }
        assert!(Workers::with_bulk_threads(3, 2).is_err());
        assert!(Workers::with_bulk_threads(6, 17).is_err());
        for (small, bulk) in [(1, 2), (3, 3), (6, 8)] {
            let workers = Workers::with_bulk_threads(small, bulk).unwrap();
            assert_eq!(workers.thread_counts(), (small, bulk));
            for _ in 0..16 {
                let calls = AtomicUsize::new(0);
                workers.pool.run(|_| {
                    calls.fetch_add(1, Ordering::Relaxed);
                });
                assert_eq!(calls.load(Ordering::Relaxed), small);
                workers.run_groups(|| {
                    calls.fetch_add(1, Ordering::Relaxed);
                });
                assert_eq!(calls.load(Ordering::Relaxed), small + bulk);
            }
        }
    }

    #[test]
    fn host_products_agree_and_reject_bad_routes() {
        if !quant::fast_cpu() {
            return;
        }
        let mut seed = 35u32;
        let mut w = vec![0u8; PLANE * 2];
        for packet in w.as_chunks_mut::<17>().0 {
            packet[0] = 118 + (seed % 4) as u8;
            for x in &mut packet[1..] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *x = (seed >> 24) as u8;
            }
        }
        let input: Vec<_> = (0..2 * LATENT)
            .map(|i| (i % 37) as f32 / 64. - 0.25)
            .collect();
        let mut expected = vec![0f32; LATENT];
        super::super::Expert {
            up: &w[..PLANE],
            down: &w[PLANE..],
        }
        .apply(&input[LATENT..], &mut expected, false);
        let mut out = vec![0f32; LATENT];
        let mut p = Workers::new(2).unwrap();
        p.execute(
            &w,
            &input,
            &[Job {
                expert: 0,
                output: 12,
            }],
            &mut out,
        )
        .unwrap();
        let e = out
            .iter()
            .zip(&expected)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>();
        let m = expected.iter().map(|x| x * x).sum::<f32>();
        assert!((e / m).sqrt() < 2e-6);
        let mut first = vec![0f32; LATENT];
        p.execute(
            &w,
            &input,
            &[Job {
                expert: 0,
                output: 0,
            }],
            &mut first,
        )
        .unwrap();
        let jobs = (0..17)
            .map(|i| Job {
                expert: 0,
                output: (i % 2) * SELECT,
            })
            .collect::<Vec<_>>();
        let mut both = vec![0f32; jobs.len() * LATENT];
        p.execute(&w, &input, &jobs, &mut both).unwrap();
        for (i, y) in both.as_chunks::<LATENT>().0.iter().enumerate() {
            let expected = if i % 2 == 0 { &first } else { &out };
            assert!(
                y.iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        for bad in [
            Job {
                expert: 1,
                output: 0,
            },
            Job {
                expert: 0,
                output: 20,
            },
        ] {
            assert!(p.execute(&w, &input, &[bad], &mut out).is_err());
        }
    }
}
