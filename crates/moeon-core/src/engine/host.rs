//! Transfer activations instead of complete weight pairs for selected
//! routes. A fence after the latent projection protects the CPU reader.
//! Only the engine thread can enqueue work or access these mappings.
use super::{Device, Host, Pass, Result};
use crate::residency::Bank;
use anyhow::{Context, ensure};
use moeon_router::{
    LATENT, SELECT,
    host::{Job, Workers},
};
use std::cell::RefCell;

const MAX_ROWS: usize = 2048;
// Short batches can use up to 80 CPU jobs. Tiled batches can assign
// up to 64 experts with two tokens each.
const MAX_JOBS: usize = moeon_router::EXPERTS;

pub(super) struct Transport {
    workers: RefCell<Workers>,
    input: Host,
    output: Host,
    share: usize,
    decode_share: usize,
}
fn number(option: &str, fallback: usize) -> Result<usize> {
    std::env::var(option).map_or(Ok(fallback), |v| {
        v.parse().with_context(|| format!("invalid {option}"))
    })
}
impl Transport {
    pub(super) fn open(d: &Device) -> Result<Option<Self>> {
        let threads = number("MOEON_CPU_WORKERS", 0)?;
        if threads == 0 {
            return Ok(None);
        }
        let share = number("MOEON_CPU_SHARE", 35)?;
        ensure!(
            (1..=100).contains(&share),
            "MOEON_CPU_SHARE needs an integer percentage from 1 to 100"
        );
        let decode_share = number("MOEON_DECODE_CPU_SHARE", 0)?;
        ensure!(
            decode_share <= 100,
            "MOEON_DECODE_CPU_SHARE needs a percentage from 0 to 100"
        );
        let workers = RefCell::new(Workers::new(threads)?);
        let input = d.mapped(MAX_ROWS * LATENT * 4)?;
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
        }))
    }
}

impl Pass<'_> {
    fn host(&self) -> Option<&Transport> {
        self.b
            .host
            .as_ref()
            .filter(|_| self.b.host_allowed && self.use_tiles && self.count <= MAX_ROWS)
    }
    pub(super) fn host_share(&self) -> usize {
        self.host().map_or(0, |h| h.share)
    }
    pub(super) fn decode_share(&self) -> usize {
        if self.b.columns && self.count <= super::SHORT_ROWS {
            self.host().map_or(0, |h| h.decode_share)
        } else {
            0
        }
    }
    pub(super) fn host_latent(&self) -> Option<u64> {
        self.host().map(|h| h.input.addr())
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
    pub(super) fn host_jobs(&self, bank: &Bank, jobs: &[Job]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let h = self.host().context("unexpected host jobs")?;
        ensure!(
            jobs.len() <= MAX_JOBS && jobs.iter().all(|j| j.output < self.count * SELECT),
            "host response does not fit"
        );
        let mut workers = h.workers.borrow_mut();
        // SAFETY: stage synchronized the shortcut after save_latent. The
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
        workers.execute_with_columns(bank.pairs(), bank.columns, x, jobs, dest)?;
        self.tick("host_experts")?;
        self.run(
            "merge_host",
            jobs.len(),
            1,
            &[h.output.addr(), self.b.z.addr()],
            &[MAX_JOBS],
        )
    }
}
