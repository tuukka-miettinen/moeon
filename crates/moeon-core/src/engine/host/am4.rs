//! Size the expert pool once, before any helper threads are created.
//! CPU affinity can expose part of a core or disjoint ranges of CPUs.
use std::{collections::BTreeSet, fs};

fn cores(status: &str, siblings: impl Fn(usize) -> Option<String>) -> Option<usize> {
    let allowed = status
        .lines()
        .find_map(|s| s.strip_prefix("Cpus_allowed_list:"))?;
    let mut groups = BTreeSet::new();
    for range in allowed.trim().split(',') {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        let first = first.parse::<usize>().ok()?;
        let last = last.parse::<usize>().ok()?;
        if first > last {
            return None;
        }
        for cpu in first..=last {
            // Siblings share the same list even when the process can
            // only run on one of them. Count that core exactly once.
            let group = siblings(cpu)?;
            if group.trim().is_empty() {
                return None;
            }
            groups.insert(group);
        }
    }
    Some(groups.len())
}

fn pool_sizes(physical: Option<usize>, available: usize) -> (usize, usize) {
    // On the 5700X six workers sustain the busy decode rate. Two more
    // help with the much larger groups during prompt processing.
    // If topology is hidden, budget two logical CPUs per physical core.
    let bulk = physical
        .unwrap_or_else(|| available.div_ceil(2))
        .min(available)
        .clamp(1, 8);
    (bulk.min(6), bulk)
}

pub(super) fn workers() -> (usize, usize) {
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    if cfg!(windows) {
        return pool_sizes(None, available);
    }
    let physical = fs::read_to_string("/proc/thread-self/status")
        .ok()
        .and_then(|status| {
            cores(&status, |cpu| {
                fs::read_to_string(format!(
                    "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
                ))
                .ok()
            })
        });
    pool_sizes(physical, available)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affinity_can_include_one_or_both_threads_of_a_core() {
        let smt = |cpu: usize| Some(format!("{},{}\n", cpu % 8, cpu % 8 + 8));
        for (mask, count) in [
            ("0-15", 8),
            ("8-15", 8),
            ("0-3,8-11", 4),
            ("0,2,8,11", 3),
            ("9", 1),
        ] {
            let status = format!("Cpus_allowed:\tffff\nCpus_allowed_list:\t{mask}\n");
            assert_eq!(cores(&status, smt), Some(count));
        }
        assert_eq!(
            cores("Cpus_allowed_list: 0-5", |i| Some(i.to_string())),
            Some(6)
        );
    }

    #[test]
    fn incomplete_topology_uses_a_bounded_fallback() {
        assert_eq!(cores("Cpus_allowed_list: 0-7", |_| None), None);
        for mask in ["", "4-2", "0-x", "0,"] {
            assert_eq!(
                cores(&format!("Cpus_allowed_list: {mask}"), |i| Some(
                    i.to_string()
                )),
                None
            );
        }
        assert_eq!(pool_sizes(Some(8), 16), (6, 8));
        assert_eq!(pool_sizes(Some(16), 32), (6, 8));
        assert_eq!(pool_sizes(Some(4), 8), (4, 4));
        assert_eq!(pool_sizes(Some(8), 3), (3, 3));
        assert_eq!(pool_sizes(None, 8), (4, 4));
        assert_eq!(pool_sizes(None, 1), (1, 1));
    }
}
