//! Coarse stream timestamps. Never insert a per-kernel synchronization.
//! Use only for diagnosis, since recording events adds some launch cost.
use super::{Fence, Pass, Result};
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Trace {
    events: Vec<(Fence, &'static str)>,
    used: usize,
}
impl Pass<'_> {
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
