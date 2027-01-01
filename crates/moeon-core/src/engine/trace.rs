//! Coarse stream timestamps. Never insert a per-kernel synchronization.
//! Use only for diagnosis, since recording events adds some launch cost.
use super::{Fence, Pass, Result, Traffic};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

#[derive(Default)]
pub(super) struct Trace {
    events: Vec<(Fence, &'static str)>,
    used: usize,
    host: BTreeMap<&'static str, Duration>,
}
impl Pass<'_> {
    // Host times overlap the GPU clock. In particular, waiting for the
    // route fence includes outstanding work from the previous layer.
    #[inline]
    pub(super) fn host_start(&self) -> Option<Instant> {
        self.b.trace.as_ref().map(|_| Instant::now())
    }
    #[inline]
    pub(super) fn host_mark(&self, label: &'static str, start: Option<Instant>) {
        if let (Some(t), Some(start)) = (&self.b.trace, start) {
            *t.borrow_mut().host.entry(label).or_default() += start.elapsed();
        }
    }

    pub(super) fn report_host(
        &self,
        begin: Instant,
        paused: Duration,
        initial: Traffic,
        after: Traffic,
        verify: bool,
    ) {
        let Some(t) = &self.b.trace else {
            return;
        };
        let total = begin.elapsed();
        let host = std::mem::take(&mut t.borrow_mut().host);
        let host_us: BTreeMap<_, _> = host
            .into_iter()
            .map(|(key, value)| (key, value.as_secs_f64() * 1e6))
            .collect();
        let copies = after.pairs_copied - initial.pairs_copied;
        let metrics = serde_json::json!({
            "verify": verify,
            "elapsed_us": total.as_secs_f64() * 1e6,
            "paused_us": paused.as_secs_f64() * 1e6,
            "host_us": host_us,
            "routed": after.routed - initial.routed,
            "resident": after.resident - initial.resident,
            "cpu_jobs": after.cpu_jobs - initial.cpu_jobs,
            "promotions": after.promotions - initial.promotions,
            "pairs_copied": copies,
            "up_only_copied": after.up_only_copied - initial.up_only_copied,
            "down_only_copied": after.down_only_copied - initial.down_only_copied,
            "compact_copies": after.compact_copies - initial.compact_copies,
            "expert_bytes": after.expert_bytes() - initial.expert_bytes(),
        });
        eprintln!("host target {} {metrics}", self.count);
    }

    pub(super) fn tick(&self, name: &'static str) -> Result<()> {
        let Some(t) = &self.b.trace else {
            return Ok(());
        };
        let mut t = t.borrow_mut();
        let i = t.used;
        if i == t.events.len() {
            t.events.push((self.d.timestamp()?, name));
        }
        t.events[i].0.record(&self.d.stream)?;
        t.events[i].1 = name;
        t.used += 1;
        Ok(())
    }
    pub(super) fn report(&self, group: &str) -> Result<()> {
        let Some(t) = &self.b.trace else {
            return Ok(());
        };
        let mut t = t.borrow_mut();
        let mut timings = BTreeMap::<_, f32>::new();
        for pair in t.events[..t.used].windows(2) {
            *timings.entry(pair[1].1).or_default() += pair[1].0.micros_since(&pair[0].0)?;
        }
        t.used = 0;
        eprintln!(
            "trace {group} {} {}",
            self.count,
            serde_json::to_string(&timings)?
        );
        Ok(())
    }
}
