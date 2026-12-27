//! Cross-check both long-context attention paths on the same artificial
//! KV pages, including partial tiles and a non-contiguous set of positions.
use anyhow::{Result, ensure};
use moeon_core::thermal::Monitor;
use moeon_hip::{Device, Launch};
use std::time::Instant;

fn main() -> Result<()> {
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    let mut seed = 2147u32;
    let mut rng = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let page_bytes = 256 * 640 * 2;
    let raw = (0..128 * 256 * 640)
        .map(|_| {
            let x = rng();
            ((x >> 16) as u16 & 0x8000) | (0x2a00 + (x % 5120) as u16)
        })
        .collect::<Vec<_>>();
    let pages = dev.upload(&raw)?;
    let table = dev.upload(
        &(0..128)
            .map(|i| pages.addr() + i * page_bytes)
            .collect::<Vec<_>>(),
    )?;
    for (count, history) in [
        (1usize, 2usize),
        (4, 127),
        (1, 30720),
        (315, 0),
        (512, 1853),
        (512, 16000),
    ] {
        let seq = dev.upload(&[0u64, table.addr(), (count as u64) << 32, history as u64])?;
        let rows = dev.upload(&(0..count as u32).map(|i| [0u32, i]).collect::<Vec<_>>())?;
        let query = dev.upload(
            &(0..count * 4096)
                .map(|_| (rng() as i32 as f32) * 8e-10)
                .collect::<Vec<_>>(),
        )?;
        let top = dev.upload(
            &(0..count)
                .flat_map(|t| (0..2048).map(move |j| ((j * 2027 + 29) % (history + t + 1)) as u32))
                .collect::<Vec<_>>(),
        )?;
        let dest = dev.allocate(4 * 4096 * count)?;
        let scratch = dev.allocate(4 * 16 * 16 * 260 * count)?;
        let mut reference = vec![0f32; count * 4096];
        let mut p = vec![];
        for kind in ["direct", "split", "matrix"] {
            monitor.poll(&dev)?;
            let run = |key, x: usize, y: usize, args: &[u64]| unsafe {
                dev.run(key, [x as u32, y as u32, 1], 256, Launch::args(args, &[0]))
            };
            let s = seq.addr();
            let r = rows.addr();
            let q = query.addr();
            let a = top.addr();
            let z = scratch.addr();
            let d = dest.addr();
            let launch = || -> Result<()> {
                match kind {
                    "direct" => run("attend", 16, count, &[s, r, q, d, a])?,
                    "split" => {
                        run(
                            "attend_part",
                            16 * (history + count).min(2048).div_ceil(128),
                            count,
                            &[s, r, q, z, a],
                        )?;
                        run("attend_reduce", 16, count, &[s, r, z, d])?;
                    }
                    _ => {
                        run(
                            "mqa_logits",
                            (history + count).min(2048).div_ceil(128),
                            count,
                            &[s, r, q, z, a],
                        )?;
                        run("mqa_prob", 16, count, &[s, r, z])?;
                        run("mqa_sum", count, 1, &[s, r, z, d, a])?;
                    }
                }
                Ok(())
            };
            unsafe {
                dev.stream.zero(d, dest.size())?;
            }
            launch()?;
            dev.sync()?;
            let mut observed = vec![0f32; reference.len()];
            dest.read(0, &mut observed)?;
            if kind == "direct" {
                reference.copy_from_slice(&observed);
            }
            let mut sq = 0.;
            let mut err = 0.;
            for (&a, &b) in reference.iter().zip(&observed) {
                sq += f64::from(a) * f64::from(a);
                err += f64::from(a - b) * f64::from(a - b);
            }
            let rel = (err / sq).sqrt();
            if !rel.is_finite() {
                let mut packed = vec![0u16; 16 * 4096];
                scratch.read(0, &mut packed)?;
                for (i, h) in observed.as_chunks::<256>().0.iter().take(16).enumerate() {
                    let bad = h.iter().position(|f| !f.is_finite());
                    eprintln!(
                        "head {i} bad={bad:?} alpha={:?}",
                        &packed[4096 * i..4096 * i + 16]
                    );
                }
            }
            ensure!(
                rel < 0.003,
                "{kind} history={history}, relative L2 {rel}, {:?} vs {:?}",
                &observed[..3],
                &reference[..3]
            );
            let iters = if count < 10 { 50 } else { 3 };
            let now = Instant::now();
            for _ in 0..iters {
                launch()?;
            }
            dev.sync()?;
            p.push(format!(
                "{kind} {:.1} µs ({rel:.6})",
                now.elapsed().as_secs_f64() * 1e6 / iters as f64
            ));
        }
        println!(
            "{count} queries, {history} earlier positions. {}",
            p.join(", ")
        );
    }
    Ok(())
}
