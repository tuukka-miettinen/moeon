//! Transfer activations instead of complete weight pairs for selected
//! routes. A fence after the activation copy protects the CPU reader.
//! Only the engine thread can enqueue work or access these mappings.
mod am4;

use super::{Device, Host, Pass, Result, SHORT_ROWS};
use crate::residency::{Bank, DecodeShare};
use anyhow::{Context, ensure};
use moeon_router::{
    LATENT, SELECT,
    host::{Job, Workers},
};
use std::cell::RefCell;

const LEGACY_ROWS: usize = 2048;
// The prefill budget bounds the CPU rows even if every input uses a
// different expert. Small batches need at most 8 * 10 results.
const MAX_JOBS: usize = moeon_router::EXPERTS;

// GPU results are already in rank order. CPU results are packed in
// job order so workers can share weight reads across several inputs.
fn rank_addresses(dst: &mut [u64], gpu: u64, cpu: u64, jobs: &[Job]) {
    const BYTES: u64 = size_of::<[f32; LATENT]>() as u64;
    for (i, addr) in dst.iter_mut().enumerate() {
        *addr = gpu + i as u64 * BYTES;
    }
    for (i, job) in jobs.iter().enumerate() {
        dst[job.output] = cpu + i as u64 * BYTES;
    }
}

fn input_rows(jobs: &[Job], count: usize) -> Result<Vec<u32>> {
    ensure!(
        jobs.len() <= MAX_JOBS && jobs.iter().all(|j| j.output < count * SELECT),
        "host job outside the current batch"
    );
    // One token may use several CPU experts. Give each destination
    // exactly one writer, keeping the original token index on the host.
    let mut rows: Vec<_> = jobs.iter().map(|j| (j.output / SELECT) as u32).collect();
    rows.sort_unstable();
    rows.dedup();
    Ok(rows)
}

// Keep the long-prompt budget independent so older profiles can keep
// GPU-only placement above 4K. Stable placement ignores both budgets.
#[derive(Clone, Copy, Default)]
struct Prefill {
    rows: usize,
    long_rows: usize,
}

impl Prefill {
    fn read(dynamic: bool) -> Result<Self> {
        if !dynamic {
            return Ok(Self::default());
        }
        let limit = |name| -> Result<usize> {
            let n = number(name, 0)?;
            ensure!(n <= MAX_JOBS, "{name} needs a value from 0 to {MAX_JOBS}");
            Ok(n)
        };
        Ok(Self {
            rows: limit("MOEON_PREFILL_CPU_ROWS")?,
            long_rows: limit("MOEON_LONG_PREFILL_CPU_ROWS")?,
        })
    }

    fn budget(self, count: usize) -> usize {
        if count > 4096 {
            self.long_rows
        } else {
            self.rows
        }
    }

    fn capacity(self, batch: usize) -> usize {
        if self.long_rows > 0 && batch > 4096 {
            batch
        } else if self.rows > 0 {
            batch.min(4096)
        } else {
            batch.min(LEGACY_ROWS)
        }
    }

    fn eligible(self, count: usize) -> bool {
        count <= LEGACY_ROWS || self.budget(count) > 0
    }
}

pub(super) struct Transport {
    workers: RefCell<Workers>,
    input: Host,
    output: Host,
    share: usize,
    decode_share: DecodeShare,
    prefill: Prefill,
    pub(super) busy_cache: bool,
}
fn number(option: &str, fallback: usize) -> Result<usize> {
    std::env::var(option).map_or(Ok(fallback), |v| {
        v.parse().with_context(|| format!("invalid {option}"))
    })
}
impl Transport {
    pub(super) fn thread_counts(&self) -> (usize, usize) {
        self.workers.borrow().thread_counts()
    }

    pub(super) fn prefill_limits(&self) -> (usize, usize) {
        (self.prefill.rows, self.prefill.long_rows)
    }

    pub(super) fn open(d: &Device, columns: bool, batch: usize) -> Result<Option<Self>> {
        let (threads, bulk) = match std::env::var("MOEON_CPU_WORKERS").as_deref() {
            Ok("am4") => {
                let (small, large) = am4::workers();
                eprintln!(
                    "AM4 profile uses {small} CPU workers and up to {large} for grouped experts"
                );
                (small, large)
            }
            Ok(s) => {
                let n = s
                    .parse()
                    .context("MOEON_CPU_WORKERS expects am4 or an integer from 0 to 16")?;
                (n, n)
            }
            Err(_) => (0, 0),
        };
        if threads == 0 {
            return Ok(None);
        }
        let share = number("MOEON_CPU_SHARE", 35)?;
        ensure!(
            (1..=100).contains(&share),
            "MOEON_CPU_SHARE needs an integer percentage from 1 to 100"
        );
        let decode_share = DecodeShare::parse(
            &std::env::var("MOEON_DECODE_CPU_SHARE").unwrap_or_else(|_| "0".into()),
        )?;
        let workers = RefCell::new(Workers::with_bulk_threads(threads, bulk)?);
        let dynamic = columns && std::env::var("MOEON_CPU_STABLE").as_deref() != Ok("1");
        let prefill = Prefill::read(dynamic)?;
        let input = d.mapped(prefill.capacity(batch) * LATENT * 4)?;
        let output = d.mapped(MAX_JOBS * (LATENT + 1) * 4)?;
        // SAFETY: private allocations. Initialize all bytes before
        // forming references or exposing either mapping to device code.
        unsafe {
            std::ptr::write_bytes(input.cpu(), 0, input.size());
            std::ptr::write_bytes(output.cpu(), 0, output.size());
        }
        Ok(Some(Self {
            workers,
            input,
            output,
            share,
            decode_share,
            prefill,
            busy_cache: dynamic && std::env::var("MOEON_BUSY_CACHE").as_deref() == Ok("1"),
        }))
    }
}

impl Pass<'_> {
    fn host(&self) -> Option<&Transport> {
        self.b.host.as_ref().filter(|h| {
            self.b.host_allowed
                && self.use_tiles
                && h.prefill.eligible(self.count)
                && self.count <= h.input.size() / (LATENT * 4)
        })
    }
    pub(super) fn host_share(&self) -> usize {
        self.host().map_or(0, |h| h.share)
    }
    pub(super) fn busy_cache(&self) -> bool {
        self.seq >= 6 && self.host().is_some_and(|h| h.busy_cache)
    }
    pub(super) fn decode_share(&self) -> DecodeShare {
        if self.b.columns && self.count <= super::SHORT_ROWS {
            self.host().map_or(DecodeShare::Fixed(0), |h| {
                h.decode_share.for_sessions(self.seq)
            })
        } else {
            DecodeShare::Fixed(0)
        }
    }
    pub(super) fn prefill_rows(&self) -> usize {
        if self.count <= super::SHORT_ROWS {
            return 0;
        }
        self.host().map_or(0, |h| h.prefill.budget(self.count))
    }
    pub(super) fn host_latent(&self) -> Option<u64> {
        self.host().map(|h| h.input.addr())
    }
    pub(super) fn direct_results(&self, jobs: &[Job]) -> bool {
        self.count <= SHORT_ROWS && !jobs.is_empty()
    }

    pub(super) fn result_addresses(&self, dst: &mut [u64], jobs: &[Job]) -> Result<()> {
        let h = self.host().context("missing CPU result buffer")?;
        // The first MAX_JOBS words are slot indices for larger batches.
        // calculate_host writes the packed vectors immediately after them.
        let cpu = h.output.addr() + (MAX_JOBS * 4) as u64;
        rank_addresses(dst, self.scratch.x, cpu, jobs);
        Ok(())
    }
    pub(super) fn selective_inputs(&self) -> bool {
        self.count >= 1024 && self.prefill_rows() != 0
    }

    // The routing fence lets the CPU choose experts while the GPU
    // projects the latent rows. Only selected rows need to cross PCIe.
    pub(super) fn gather_inputs(&self, jobs: &[Job]) -> Result<bool> {
        if jobs.is_empty() || !self.selective_inputs() {
            return Ok(false);
        }
        let h = self.host().context("missing host buffers")?;
        let rows = input_rows(jobs, self.count)?;
        // SAFETY: the previous layer finished reading the output slots
        // before the routing fence. These indices fit in the MAX_JOBS
        // slots, which calculate_host reuses only after the new fence.
        unsafe {
            std::ptr::copy_nonoverlapping(rows.as_ptr(), h.output.cpu().cast(), rows.len());
        }
        self.run(
            "gather_latent",
            rows.len(),
            1,
            &[self.b.latent.addr(), h.input.addr(), h.output.addr()],
            &[],
        )?;
        self.b.routed.record(&self.d.stream)?;
        Ok(true)
    }

    pub(super) fn save_inputs(&self) -> Result<()> {
        if let Some(h) = self.host() {
            self.run(
                "save_latent",
                self.count,
                1,
                &[self.b.latent.addr(), h.input.addr()],
                &[],
            )?;
        }
        Ok(())
    }
    // At most one host calculation is live. In the large prompt path
    // submit attention and the shared FFN while the workers read experts.
    // The calling thread retains every HIP resource and stream operation.
    pub(super) fn calculate_host(
        &self,
        bank: &Bank,
        jobs: &[Job],
        during: Option<impl FnOnce() -> Result<()>>,
    ) -> Result<()> {
        if jobs.is_empty() {
            return during.map_or(Ok(()), |f| f());
        }
        let h = self.host().context("unexpected host jobs")?;
        ensure!(
            jobs.len() <= MAX_JOBS && jobs.iter().all(|j| j.output < self.count * SELECT),
            "host response does not fit"
        );
        let mut workers = h.workers.borrow_mut();
        // SAFETY: stage synchronized the direct or selective copy. The
        // previous layer consumed any earlier output on that same stream.
        // Each of these slices is disjoint, aligned and bounded above.
        let (x, slots, dest) = unsafe {
            (
                std::slice::from_raw_parts(h.input.cpu().cast::<f32>(), self.count * LATENT),
                std::slice::from_raw_parts_mut(h.output.cpu().cast::<u32>(), jobs.len()),
                std::slice::from_raw_parts_mut(
                    h.output.cpu().cast::<f32>().add(MAX_JOBS),
                    jobs.len() * LATENT,
                ),
            )
        };
        if !self.direct_results(jobs) {
            for (slot, j) in slots.iter_mut().zip(jobs) {
                *slot = j.output as u32;
            }
        }
        let weights = bank.pairs();
        let columns = bank.columns;
        let compact = bank.compact_up;
        let workers = &mut *workers;
        let mut work = move || {
            if compact {
                workers.execute_compact(weights, x, jobs, dest)
            } else {
                workers.execute_with_columns(weights, columns, x, jobs, dest)
            }
        };
        if let Some(submit) = during {
            std::thread::scope(|scope| {
                let active = std::thread::Builder::new().spawn_scoped(scope, work)?;
                let result = submit();
                let join = self.host_start();
                active
                    .join()
                    .map_err(|_| anyhow::anyhow!("prefill worker panicked"))??;
                self.host_mark("prefill_join", join);
                result
            })
        } else {
            work()
        }
    }

    pub(super) fn merge_host(&self, jobs: &[Job]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        self.tick("host_experts")?;
        if self.direct_results(jobs) {
            return Ok(());
        }
        let h = self.host().context("missing CPU result buffer")?;
        self.run(
            "merge_host",
            jobs.len(),
            1,
            &[h.output.addr(), self.scratch.x],
            &[MAX_JOBS],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_host_results_return_to_their_original_ranks() {
        let gpu = 1u64 << 34;
        let cpu = 1u64 << 39;
        let mut sources = [0; SHORT_ROWS * SELECT];
        let ranks = [SHORT_ROWS * SELECT - 1, 0, SELECT + 1, 3];
        let jobs = ranks.map(|output| Job { expert: 7, output });
        rank_addresses(&mut sources, gpu, cpu, &jobs);
        for (rank, address) in sources.into_iter().enumerate() {
            let expected = match ranks.iter().position(|&i| i == rank) {
                Some(i) => cpu + (i * 768 * 4) as u64,
                None => gpu + (rank * 768 * 4) as u64,
            };
            assert_eq!(address, expected);
        }
    }

    #[test]
    fn prefill_budgets_are_independent_across_the_4k_boundary() {
        for rows in [0, 384] {
            for long_rows in [0, 512] {
                let p = Prefill { rows, long_rows };
                for batch in [1, 128, 2048, 2049, 4096, 4097, 8192, 16384] {
                    let capacity = p.capacity(batch);
                    assert!(capacity > 0 && capacity <= batch);
                    for n in 1..=batch {
                        if p.eligible(n) {
                            assert!(n <= capacity);
                        }
                    }
                }
                assert!(p.eligible(2048));
                assert_eq!(p.eligible(2049), rows > 0);
                assert_eq!(p.budget(4096), rows);
                assert_eq!(p.eligible(4097), long_rows > 0);
                assert_eq!(p.budget(16384), long_rows);
            }
        }
    }

    #[test]
    fn selected_inputs_have_one_writer_per_token() {
        for count in [4096, 4097, 16384] {
            let last = (count - 1) * SELECT;
            let jobs = [last + 9, 9, 0, 37, last, 39].map(|output| Job { expert: 0, output });
            assert_eq!(
                input_rows(&jobs, count).unwrap(),
                [0, 3, (count - 1) as u32]
            );
            assert!(input_rows(&jobs, count - 1).is_err());
            assert!(input_rows(&[jobs[0]; MAX_JOBS + 1], count).is_err());
            assert!(input_rows(&[], count).unwrap().is_empty());
        }
    }
}
