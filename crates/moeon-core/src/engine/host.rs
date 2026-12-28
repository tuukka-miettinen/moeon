//! Transfer activations instead of complete weight pairs for selected
//! routes. A fence after the activation copy protects the CPU reader.
//! Only the engine thread can enqueue work or access these mappings.
mod am4;

use super::{Device, Host, Pass, Result};
use crate::residency::{Bank, DecodeShare};
use anyhow::{Context, ensure};
use moeon_router::{
    LATENT, SELECT,
    host::{Job, Workers},
};
use std::cell::RefCell;

const MAX_ROWS: usize = 2048;
// The prefill budget bounds the CPU rows even if every input uses a
// different expert. Small batches need at most 8 * 10 results.
const MAX_JOBS: usize = moeon_router::EXPERTS;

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

pub(super) struct Transport {
    workers: RefCell<Workers>,
    input: Host,
    output: Host,
    share: usize,
    decode_share: DecodeShare,
    prefill_rows: usize,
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

    pub(super) fn open(d: &Device, columns: bool) -> Result<Option<Self>> {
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
        // Stable placement replays a virtual cache. It must not depend
        // on the live cache or the size of this prefill budget.
        let prefill_rows = if columns && std::env::var("MOEON_CPU_STABLE").as_deref() != Ok("1") {
            number("MOEON_PREFILL_CPU_ROWS", 0)?
        } else {
            0
        };
        ensure!(
            prefill_rows <= MAX_JOBS,
            "MOEON_PREFILL_CPU_ROWS needs a value from 0 to {MAX_JOBS}"
        );
        let max_rows = if prefill_rows > 0 { 4096 } else { MAX_ROWS };
        let input = d.mapped(max_rows * LATENT * 4)?;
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
            prefill_rows,
        }))
    }
}

impl Pass<'_> {
    fn host(&self) -> Option<&Transport> {
        self.b.host.as_ref().filter(|h| {
            self.b.host_allowed && self.use_tiles && self.count <= h.input.size() / (LATENT * 4)
        })
    }
    pub(super) fn host_share(&self) -> usize {
        self.host().map_or(0, |h| h.share)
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
        self.host().map_or(0, |h| h.prefill_rows)
    }
    pub(super) fn host_latent(&self) -> Option<u64> {
        self.host().map(|h| h.input.addr())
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
        for (slot, j) in slots.iter_mut().zip(jobs) {
            *slot = j.output as u32;
        }
        let weights = bank.pairs();
        let columns = bank.columns;
        let workers = &mut *workers;
        let mut work = move || workers.execute_with_columns(weights, columns, x, jobs, dest);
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
        let h = self.host().context("missing CPU result buffer")?;
        self.tick("host_experts")?;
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
    fn selected_inputs_have_one_writer_per_token() {
        let jobs = [40959, 9, 0, 37, 40950, 39].map(|output| Job { expert: 0, output });
        assert_eq!(input_rows(&jobs, 4096).unwrap(), [0, 3, 4095]);
        assert!(input_rows(&jobs, 4095).is_err());
        assert!(input_rows(&[jobs[0]; MAX_JOBS + 1], 4096).is_err());
        assert!(input_rows(&[], 4096).unwrap().is_empty());
    }
}
