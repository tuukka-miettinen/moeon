//! Optional CPU execution of cold expert routes. All weights stay in
//! MXFP4. SIMD accumulates float dot products in a different order than
//! HIP, so CPU dispatch is opt-in and checked separately against a scalar
//! implementation. No worker holds a device handle or pointer.
use super::{EXPANDED, LATENT, PLANE, SELECT, activate, quant};
use anyhow::{Result, ensure};
use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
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

mod compact;
pub use compact::{COMPACT_UP, pack_up};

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
// SAFETY: the unique owner publishes `task` before advancing `epoch`.
// The closure is Sync and stays alive until every helper increments `done`.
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
        // Join any helpers already started if spawning a later one fails.
        let mut pool = Self {
            threads,
            shared,
            handles: Vec::with_capacity(threads.saturating_sub(1)),
        };
        for id in 1..threads {
            let s = pool.shared.clone();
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
                            // Pair this announcement and recheck with the
                            // owner's epoch increment and sleeper check.
                            s.sleeping.fetch_add(1, Ordering::SeqCst);
                            loop {
                                g = s.epoch.load(Ordering::SeqCst);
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
            pool.handles.push(h);
        }
        Ok(pool)
    }

    fn run<F: Fn(usize) + Sync>(&mut self, f: F) {
        self.run_with(&f, || f(0));
    }

    fn run_with(&mut self, helper: impl Fn(usize) + Sync, caller: impl FnOnce()) {
        let helpers = self.handles.len();
        if helpers == 0 {
            caller();
            return;
        }
        // Neither the caller nor a helper may unwind past the completion
        // barrier while other workers can still access borrowed data.
        let failures = Mutex::new(Vec::new());
        let dispatch = |id| {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| helper(id))) {
                failures.lock().unwrap().push(payload);
            }
        };
        let erased: &(dyn Fn(usize) + Sync) = &dispatch;
        // SAFETY: exclusive access prevents concurrent dispatches. All
        // paths wait for every helper before dropping the borrowed closure.
        let ptr: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(erased) };
        unsafe {
            *self.shared.task.get() = Some(ptr);
        }
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        if self.shared.sleeping.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.mu.lock().unwrap();
            self.shared.cv.notify_all();
        }
        let result = catch_unwind(AssertUnwindSafe(caller));
        while self.shared.done.load(Ordering::Acquire) < helpers {
            std::hint::spin_loop();
        }
        unsafe {
            *self.shared.task.get() = None;
        }
        if let Some(payload) = result
            .err()
            .or_else(|| failures.into_inner().unwrap().pop())
        {
            resume_unwind(payload);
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

    /// Use up to `bulk` workers for grouped sparse experts.
    /// Both counts include the calling thread. Only the difference is
    /// created as extra helpers, which sleep through single-expert work.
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
    fn run_groups(&mut self, work: impl Fn() + Sync) {
        if let Some(extra) = &mut self.extra {
            // Only the caller enters the main pool. All helpers draw
            // independent expert groups from the same atomic cursor.
            extra.run_with(|_| work(), || self.pool.run(|_| work()));
        } else {
            self.pool.run(|_| work());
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
        self.execute_layout::<false, { 2 * PLANE }>(weights, columns, x, jobs, output)
    }

    /// The up plane is the output of a successful pack_up call. The
    /// down plane uses the same pack_columns layout as sparse workers.
    pub fn execute_compact(
        &mut self,
        weights: &[u8],
        x: &[f32],
        jobs: &[Job],
        output: &mut [f32],
    ) -> Result<()> {
        self.execute_layout::<true, { COMPACT_UP + PLANE }>(weights, true, x, jobs, output)
    }

    fn execute_layout<const COMPACT: bool, const STRIDE: usize>(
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
        let (w, tail) = weights.as_chunks::<STRIDE>();
        ensure!(!COMPACT || tail.is_empty(), "truncated compact expert pair");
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
            return self.execute_sparse::<COMPACT, STRIDE>(w, inputs, jobs, output);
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
    fn execute_sparse<const COMPACT: bool, const STRIDE: usize>(
        &mut self,
        w: &[[u8; STRIDE]],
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
                    let plane = &w[batch[0].expert][..STRIDE - PLANE];
                    let dst = &mut local_mid[..len * EXPANDED];
                    let inp = |i: usize| &inputs[batch[i].output / SELECT][..];
                    match len {
                        1 => up_product::<COMPACT, 1>(plane, 0, [inp(0)], dst),
                        2 => up_product::<COMPACT, 2>(plane, 0, [inp(0), inp(1)], dst),
                        3 => up_product::<COMPACT, 3>(plane, 0, [inp(0), inp(1), inp(2)], dst),
                        4 => up_product::<COMPACT, 4>(
                            plane,
                            0,
                            [inp(0), inp(1), inp(2), inp(3)],
                            dst,
                        ),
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
                                &w[batch[k].expert][STRIDE - PLANE..],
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

        // Few expert groups (e.g. 1-4 jobs in single-stream decode): fuse UP,
        // per-chunk L1-hot mask extraction, and DOWN into a single pool.run()
        // so helpers never sleep/wake between UP and DOWN. Each group releases
        // its DOWN stripes as soon as its final UP chunk finishes.
        self.mid.resize(jobs.len() * EXPANDED, 0.);
        self.masks.resize(jobs.len(), [0u32; columns::BLOCKS]);
        const UP: usize = 64;
        const CHUNKS: usize = EXPANDED / UP;
        const _: () = assert!(2 * CHUNKS == columns::BLOCKS);
        const STRIPES: usize = LATENT / columns::STRIPE;
        let up_tasks = groups.len() * CHUNKS;
        let mid_ptr = self.mid.as_mut_ptr() as usize;
        let masks_ptr = self.masks.as_mut_ptr() as usize;
        let up_cursor = AtomicUsize::new(0);
        debug_assert!(groups.len() <= 48 && jobs.len() <= 192);
        let group_rem: [AtomicUsize; 48] = std::array::from_fn(|_| AtomicUsize::new(CHUNKS));
        let stripe_cursor: [AtomicUsize; 192] = std::array::from_fn(|_| AtomicUsize::new(0));
        let job_ready: [AtomicBool; 192] = std::array::from_fn(|_| AtomicBool::new(false));
        let aborted = AtomicBool::new(false);
        struct AbortGuard<'a>(&'a AtomicBool, bool);
        impl Drop for AbortGuard<'_> {
            fn drop(&mut self) {
                if !self.1 {
                    self.0.store(true, Ordering::Release);
                }
            }
        }
        let work = || {
            let mut guard = AbortGuard(&aborted, false);
            // Phase 1: claim UP chunks, compute their 2 mask words while L1-hot.
            loop {
                let idx = up_cursor.fetch_add(1, Ordering::Relaxed);
                if idx >= up_tasks {
                    break;
                }
                let g = idx / CHUNKS;
                let (start, len) = groups[g];
                let chunk = idx % CHUNKS;
                // Other workers can be filling adjacent chunks of this same
                // job. Only this pair of mask words is exclusive until ready.
                let mask_pair =
                    |job: usize| (masks_ptr as *mut [u32; 2]).wrapping_add(job * CHUNKS + chunk);
                let batch = &jobs[start..start + len];
                let src = &w[batch[0].expert][..STRIDE - PLANE];
                let first = chunk * UP;
                let inp = |i: usize| &inputs[batch[i].output / SELECT][..];
                if len == 1 {
                    // SAFETY: disjoint UP slice inside job `start` and disjoint
                    // 2-word mask slice `[chunk*2 .. chunk*2+2]`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (mid_ptr as *mut f32).add(start * EXPANDED + chunk * UP),
                            UP,
                        )
                    };
                    up_product::<COMPACT, 1>(src, first, [inp(0)], dst);
                    let m = columns::compute_mask_pair(dst);
                    // SAFETY: this worker owns (start, chunk) until the
                    // release below. No reference spans another chunk.
                    unsafe {
                        mask_pair(start).write(m);
                    }
                } else {
                    let mut tmp = [0f32; 4 * UP];
                    let dst = &mut tmp[..len * UP];
                    match len {
                        2 => up_product::<COMPACT, 2>(src, first, [inp(0), inp(1)], dst),
                        3 => up_product::<COMPACT, 3>(src, first, [inp(0), inp(1), inp(2)], dst),
                        4 => up_product::<COMPACT, 4>(
                            src,
                            first,
                            [inp(0), inp(1), inp(2), inp(3)],
                            dst,
                        ),
                        _ => unreachable!(),
                    }
                    for k in 0..len {
                        let slice = &dst[k * UP..(k + 1) * UP];
                        let m = columns::compute_mask_pair(slice);
                        // SAFETY: disjoint UP slice and disjoint 2-word mask slice
                        // inside job `start + k`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                slice.as_ptr(),
                                (mid_ptr as *mut f32).add((start + k) * EXPANDED + chunk * UP),
                                UP,
                            );
                            mask_pair(start + k).write(m);
                        }
                    }
                }
                if group_rem[g].fetch_sub(1, Ordering::AcqRel) == 1 {
                    for k in 0..len {
                        job_ready[start + k].store(true, Ordering::Release);
                    }
                }
            }
            // Phase 2: claim DOWN stripes for any job whose UP chunks completed.
            // Exit immediately once every job is ready and all its stripes are claimed.
            loop {
                let mut all_claimed = true;
                let mut did_work = false;
                for j in 0..jobs.len() {
                    if !job_ready[j].load(Ordering::Acquire) {
                        all_claimed = false;
                        continue;
                    }
                    loop {
                        let stripe = stripe_cursor[j].fetch_add(1, Ordering::Relaxed);
                        if stripe >= STRIPES {
                            break;
                        }
                        did_work = true;
                        // SAFETY: job `j` published all UP outputs and masks via
                        // `job_ready[j]` Release/Acquire; each `(j, stripe)` owns
                        // a disjoint STRIPE slice in `output`.
                        unsafe {
                            let mid_j = std::slice::from_raw_parts(
                                (mid_ptr as *const f32).add(j * EXPANDED),
                                EXPANDED,
                            );
                            let mask_j = &*(masks_ptr as *const [u32; columns::BLOCKS]).add(j);
                            let y = std::slice::from_raw_parts_mut(
                                (out_ptr as *mut f32).add((j * STRIPES + stripe) * columns::STRIPE),
                                columns::STRIPE,
                            );
                            columns::apply_stripe(
                                &w[jobs[j].expert][STRIDE - PLANE..],
                                stripe,
                                mid_j,
                                mask_j,
                                y,
                            );
                        }
                    }
                }
                if all_claimed || aborted.load(Ordering::Acquire) {
                    break;
                }
                if !did_work {
                    std::hint::spin_loop();
                }
            }
            guard.1 = true;
        };
        // One cold expert normally finishes while attention runs.
        // For multiple groups in a short batch, enlist the existing
        // bulk helpers so the GPU spends less time waiting to combine.
        if inputs.len() <= 8 && groups.len() >= 2 {
            self.run_groups(work);
        } else {
            self.pool.run(|_| work());
        }
        Ok(())
    }
}

// A short job distributes 64-row pieces across workers. Keep the
// original plane in scope so each piece can also reach its headers.
#[cfg(target_arch = "x86_64")]
fn up_product<const COMPACT: bool, const N: usize>(
    plane: &[u8],
    first: usize,
    x: [&[f32]; N],
    out: &mut [f32],
) {
    assert_eq!(plane.len(), if COMPACT { COMPACT_UP } else { PLANE });
    assert!(out.len().is_multiple_of(N));
    let end = first + out.len() / N;
    assert!(end <= EXPANDED);
    if COMPACT {
        assert!(x.iter().all(|v| v.len() == LATENT));
        // SAFETY: Workers checks AVX2, FMA and F16C on construction.
        // The entire code and header regions are present, including
        // the header for the last row of the last chunk.
        unsafe {
            rows::<LATENT, true, N, true>(plane, x, out, first);
        }
    } else {
        const ROW: usize = PLANE / EXPANDED;
        product::<LATENT, true, N>(&plane[first * ROW..end * ROW], x, out);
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
        rows::<WIDTH, UP, N, false>(w, x, out, 0);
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
unsafe fn rows<const WIDTH: usize, const UP: bool, const N: usize, const COMPACT: bool>(
    w: &[u8],
    x: [&[f32]; N],
    out: &mut [f32],
    first: usize,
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
        // The 5700X benefits from keeping the two alternating sums in
        // registers. Process an even number of blocks together so their
        // accumulator indices are constant after unrolling. Reusing the
        // weights across inputs leaves fewer registers for each input.
        let unroll = if N == 1 { 4 } else { 2 };
        assert!(WIDTH.is_multiple_of(32 * unroll));
        let stride = if COMPACT {
            compact::ROW_BYTES
        } else {
            WIDTH / 32 * 17
        };
        for row in 0..pitch {
            let ptr = w.as_ptr().add((first + row) * stride);
            let header = if COMPACT {
                let p = w.as_ptr().add(compact::CODES + 8 * (first + row));
                std::ptr::read_unaligned(p.cast::<u64>())
            } else {
                0
            };
            if row + 2 < pitch {
                let ahead = ptr.add(2 * stride);
                let mut off = 0usize;
                while off < stride {
                    _mm_prefetch::<_MM_HINT_T0>(ahead.add(off).cast());
                    off += 64;
                }
            }
            let mut acc = [[_mm256_setzero_ps(); 2]; N];
            for group in 0..WIDTH / (32 * unroll) {
                for offset in 0..unroll {
                    let block = group * unroll + offset;
                    let (codes, exponent) = if COMPACT {
                        let delta = ((header >> (8 + 2 * block)) & 3) as u8;
                        (ptr.add(16 * block), (header as u8).wrapping_add(delta))
                    } else {
                        let p = ptr.add(17 * block);
                        (p.add(1), *p)
                    };
                    let q = _mm_loadu_si128(codes.cast());
                    let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, mask));
                    let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(q), mask));
                    let levels = [
                        _mm256_cvtph_ps(_mm_unpacklo_epi8(zero, lo)),
                        _mm256_cvtph_ps(_mm_unpackhi_epi8(zero, lo)),
                        _mm256_cvtph_ps(_mm_unpacklo_epi8(zero, hi)),
                        _mm256_cvtph_ps(_mm_unpackhi_epi8(zero, hi)),
                    ];
                    let scale = _mm256_set1_ps(SCALE[exponent as usize]);
                    for (&v, acc) in x.iter().zip(&mut acc) {
                        let vals = v.as_ptr().add(32 * block);
                        let mut dot = _mm256_mul_ps(levels[0], _mm256_loadu_ps(vals));
                        for (i, &v) in levels.iter().enumerate().skip(1) {
                            dot = _mm256_fmadd_ps(v, _mm256_loadu_ps(vals.add(8 * i)), dot);
                        }
                        acc[block % 2] = _mm256_fmadd_ps(dot, scale, acc[block % 2]);
                    }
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

    #[test]
    fn caller_and_helper_failures_wait_for_all_borrowers() {
        let mut pool = Pool::new(4, 0).unwrap();
        for fail in 0..4 {
            let finished = AtomicUsize::new(0);
            let result = catch_unwind(AssertUnwindSafe(|| {
                pool.run(|id| {
                    if id == fail {
                        std::panic::panic_any(id);
                    }
                    std::thread::yield_now();
                    finished.fetch_or(1 << id, Ordering::Relaxed);
                });
            }));
            assert_eq!(result.unwrap_err().downcast_ref::<usize>(), Some(&fail));
            assert_eq!(finished.load(Ordering::Relaxed), 0b1111 ^ (1 << fail));
        }
        pool.run(|_| {});
    }

    #[test]
    fn both_pools_finish_before_a_nested_panic_escapes() {
        let mut small = Pool::new(3, 0).unwrap();
        let mut extra = Pool::new(3, 2).unwrap();
        let completed = AtomicUsize::new(0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            extra.run_with(
                |_| {
                    completed.fetch_add(1, Ordering::Relaxed);
                },
                || {
                    small.run(|id| {
                        assert_ne!(id, 1);
                        completed.fetch_add(1, Ordering::Relaxed);
                    })
                },
            );
        }));
        assert!(result.is_err());
        assert_eq!(completed.load(Ordering::Relaxed), 4);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_rows_cover_every_block_at_each_group_size() {
        if !quant::fast_cpu() {
            return;
        }
        // Small binary fractions make the scalar reference exact even
        // though its reduction order differs from the AVX2 kernel.
        fn check<const WIDTH: usize, const UP: bool, const N: usize>() {
            let mut weights = vec![0u8; 3 * WIDTH / 32 * 17];
            for (i, packet) in weights.as_chunks_mut::<17>().0.iter_mut().enumerate() {
                packet[0] = 116 + (i % 5) as u8;
                for (j, w) in packet[1..].iter_mut().enumerate() {
                    *w = (i * 43 + j * 17 + 3) as u8;
                }
            }
            let inputs: [Vec<f32>; N] = std::array::from_fn(|r| {
                (0..WIDTH)
                    .map(|i| (((i * (r + 3) + 15 * r) % 31) as f32 - 15.) / 64.)
                    .collect()
            });
            let mut out = vec![f32::NAN; 3 * N];
            product::<WIDTH, UP, N>(&weights, inputs.each_ref().map(Vec::as_slice), &mut out);
            for (x, group) in inputs.iter().zip(out.as_chunks::<3>().0) {
                assert!(group.iter().any(|&v| v != 0.));
                for (row, &got) in weights.chunks_exact(WIDTH / 32 * 17).zip(group) {
                    let y = quant::scalar(row, x);
                    assert_eq!(got, if UP { activate(y) } else { y });
                }
            }
        }
        check::<LATENT, true, 1>();
        check::<LATENT, true, 2>();
        check::<LATENT, true, 3>();
        check::<LATENT, true, 4>();
        check::<EXPANDED, false, 1>();
        check::<EXPANDED, false, 2>();
    }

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
            let mut workers = Workers::with_bulk_threads(small, bulk).unwrap();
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
