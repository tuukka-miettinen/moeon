//! Measure CPU cost of waiting for a real prefill kernel, including ROCm
//! helper threads. No model is required. Run with MOEON_QUIET=1.
mod kv;

use anyhow::{Context, Result};
use moeon_core::thermal::Monitor;
use moeon_hip::{Device, Launch};
use std::time::{Duration, Instant};

// Linux /proc/self/stat fields 14 and 15, after the parenthesized comm.
fn cpu_ticks() -> Result<u64> {
    let stat = std::fs::read_to_string("/proc/self/stat")?;
    let (_, suffix) = stat.rsplit_once(')').context("malformed /proc/self/stat")?;
    let mut fields = suffix.split_whitespace().skip(11);
    let user: u64 = fields.next().context("missing utime")?.parse()?;
    let kernel: u64 = fields.next().context("missing stime")?.parse()?;
    Ok(user + kernel)
}

fn main() -> Result<()> {
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    const N: usize = 256;
    const HISTORY: usize = 65536;
    const REPS: usize = 128;
    let pages = kv::upload(&dev, &vec![0x3000u16; HISTORY * 640])?;
    let table = dev.upload(
        &(0..HISTORY / 256)
            .map(|p| {
                pages.addr() + ((13 * p) % (HISTORY / 256) * 256 * 640 * moeon_hip::KV_BYTES) as u64
            })
            .collect::<Vec<_>>(),
    )?;
    let data = dev.upload(&vec![0.4f32; N * 512])?;
    let seq = dev.upload(&[0u64, table.addr(), (N as u64) << 32, (HISTORY - N) as u64])?;
    let rows = dev.upload(&(0..N as u32).map(|t| [0, t]).collect::<Vec<_>>())?;
    let gate = dev.upload(&vec![1f32; N * 4])?;
    let scratch = dev.allocate(4 * N * HISTORY)?;
    // SAFETY: this is one sequence with N queries. Every key lies in a
    // valid 256-token page from the table and has a column in scratch.
    let launch = || unsafe {
        dev.run(
            "index_pair_keys",
            [1024, N.div_ceil(12) as u32, 1],
            256,
            Launch::args(
                &[
                    seq.addr(),
                    rows.addr(),
                    data.addr(),
                    gate.addr(),
                    scratch.addr(),
                ],
                &[0, 1024, HISTORY as u32, N as u32],
            ),
        )
    };
    let event = dev.fence()?;
    launch()?;
    dev.stream.park()?;
    let names = ["stream", "event", "blocking", "prefill"];
    println!("wait pass cpu_ticks wall_ms mean_active_us cooling_ms peak_rpm");
    for pass in 0..names.len() {
        for offset in 0..names.len() {
            let mode = (pass + offset) % names.len();
            let tick = cpu_ticks()?;
            let start = Instant::now();
            let mut active = 0;
            let pause = monitor.paused;
            for _ in 0..REPS {
                monitor.pace(&dev, true)?;
                let begin = Instant::now();
                launch()?;
                match mode {
                    0 => dev.stream.rest()?,
                    1 => dev.stream.park()?,
                    _ => {
                        event.record(&dev.stream)?;
                        if mode == 2 {
                            event.sync()?;
                        } else {
                            event.rest()?;
                        }
                    }
                }
                active += begin.elapsed().as_micros();
                std::thread::sleep(Duration::from_micros(1800));
            }
            println!(
                "{} {pass} {} {} {} {} {}",
                names[mode],
                cpu_ticks()? - tick,
                start.elapsed().as_millis(),
                active / REPS as u128,
                (monitor.paused - pause).as_millis(),
                monitor.peak_rpm
            );
        }
    }
    Ok(())
}
