//! Measure short decode dispatches and mapped-memory traffic on an idle
//! device. Uses synthetic matrices. No model checkpoint is required.
use anyhow::Result;
use moeon_core::thermal::Monitor;
use moeon_hip::{Device, Launch};
const PLANE: usize = 768 * 4096 / 32 * 17;
use std::time::Instant;

fn main() -> Result<()> {
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    let transfer = dev.extra_stream()?;
    let size = PLANE * 128;
    let mut pinned = dev.mapped(size)?;
    // SAFETY: private allocation, fully initialized before first dispatch.
    unsafe {
        pinned.as_bytes_mut().fill(0x75);
    }
    let gpu = dev.allocate(size)?;
    let v = dev.upload(&vec![0.004f32; 4096 * 8])?;
    let y = dev.allocate(4 * 262144 * 8)?;
    let hidden = dev.allocate(4 * 80 * 4096)?;
    let weights = dev.upload(&vec![0x21u8; 3072 * 262144 / 32 * 34])?;
    let mut measure =
        |name: &str, bytes: usize, n: usize, run: &dyn Fn() -> Result<()>| -> Result<()> {
            monitor.poll(&dev)?;
            run()?;
            dev.sync()?;
            let mut times = vec![];
            for _ in 0..5 {
                monitor.poll(&dev)?;
                let start = Instant::now();
                for _ in 0..n {
                    run()?;
                }
                dev.sync()?;
                times.push(start.elapsed().as_secs_f64() * 1e6 / (n as f64));
            }
            times.sort_by(|x, y| x.total_cmp(y));
            println!(
                "{name:>22} {:>9.2} us {:>7.1} GB/s",
                times[2],
                bytes as f64 / (times[2] * 1e3)
            );
            Ok(())
        };
    for block in [1, 2, 4, 8, 16, 64] {
        let bytes = PLANE * block;
        let size = PLANE * 64;
        measure(&format!("copy / {block} planes"), size, 1, &|| {
            for i in (0..size).step_by(bytes) {
                // SAFETY: each transfer is within the two disjoint buffers.
                unsafe {
                    transfer.copy(gpu.addr() + i as u64, pinned.addr() + i as u64, bytes)?;
                }
            }
            transfer.sync()
        })?;
    }
    let kernel = |name, x, y, p: &[u64], n: &[u32]| unsafe {
        dev.run(name, [x, y, 1], 256, Launch::args(p, n))
    };
    for k in [1, 2, 4, 8] {
        let name = match k {
            1 => "mat8",
            2 => "pack2",
            4 => "pack4",
            _ => "pack8",
        };
        for (height, count) in [(12288, 12), (262144, 1)] {
            measure(
                &format!("{name} 3072 x {height}"),
                3072 * height / 32 * 34,
                count,
                &|| {
                    kernel(
                        name,
                        (height / 8) as u32,
                        1,
                        &[weights.addr(), v.addr(), y.addr()],
                        &[3072, height as u32, height as u32, 0, k],
                    )
                },
            )?;
        }
    }
    for (where_, base) in [("VRAM", gpu.addr()), ("PCIe", pinned.addr())] {
        for n in [1u32, 3, 10, 20, 30] {
            let tasks = dev.upload(
                &(0..n as u64)
                    .map(|i| {
                        let p = base + i * 2 * PLANE as u64;
                        [p, p + PLANE as u64, i << 32]
                    })
                    .collect::<Vec<_>>(),
            )?;
            let runs = if where_ == "VRAM" { 32 } else { 1 };
            let up = || {
                kernel(
                    "mx_up",
                    512,
                    n,
                    &[tasks.addr(), v.addr(), hidden.addr()],
                    &[],
                )
            };
            let down = || {
                kernel(
                    "mx_down",
                    96,
                    n,
                    &[tasks.addr(), hidden.addr(), y.addr()],
                    &[],
                )
            };
            measure(&format!("{where_} {n} up"), n as usize * PLANE, runs, &up)?;
            measure(
                &format!("{where_} {n} down"),
                n as usize * PLANE,
                runs,
                &down,
            )?;
        }
    }
    Ok(())
}
