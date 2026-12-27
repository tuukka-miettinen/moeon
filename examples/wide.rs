//! Check both projections of wide expert panels against the 32-row
//! implementation with the same MXFP4 weights. Include small tails,
//! long runs of a single expert and a nonzero starting descriptor.
use anyhow::{Result, ensure};
use moeon_core::{gguf::Weights, thermal::Monitor};
use moeon_hip::{Device, Launch};
use std::time::Instant;

fn main() -> Result<()> {
    let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let d = Device::open()?;
    let mut monitor = Monitor::new(&d.info.pci)?;
    const EXPERTS: usize = 144;
    const PLANE: usize = 4096 * 768 / 32 * 17;
    const OFFSET: usize = 7;
    let up = d.upload(&w.data("blk.3.ffn_up_exps.weight")?[..PLANE * EXPERTS])?;
    let down = d.upload(&w.data("blk.3.ffn_down_exps.weight")?[..PLANE * EXPERTS])?;
    let mut rng = 31870u32;
    for m in [12usize, 24, 32, 48, 64, 128, 0] {
        let mut jobs = vec![[0u64; 3]; OFFSET];
        let mut wide = vec![];
        let mut narrow = vec![];
        for i in 0..EXPERTS {
            let width = if m > 0 {
                m
            } else if i < 64 {
                i + 1
            } else {
                20_000 / (i - 64 + 4).pow(2) + 100
            };
            let first = jobs.len();
            let p = (i * PLANE) as u64;
            for k in (0..width).step_by(32) {
                narrow.push([(first + k) as u32, (width - k).min(32) as u32]);
            }
            for k in (0..width).step_by(64) {
                wide.push([(first + k) as u32, (width - k).min(64) as u32]);
            }
            for _ in 0..width {
                jobs.push([up.addr() + p, down.addr() + p, 0]);
            }
        }
        let n = jobs.len() - OFFSET;
        for (i, j) in jobs[OFFSET..].iter_mut().enumerate() {
            j[2] = (((n - 1 - i) as u64) << 32) | i as u64;
        }
        let data = (0..n * 768)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng as i32 as f32) * 4.656613e-10
            })
            .collect::<Vec<_>>();
        let x = d.upload(&data)?;
        let mid = d.allocate(n * 4096 * 2)?;
        let dst = d.allocate(n * 768 * 4)?;
        let jobs = d.upload(&jobs)?;
        let mut reference = vec![0f32; n * 768];
        let mut summary = vec![];
        for (a, b, grid, groups) in [
            ("thin_up", "thin_down", 32, &narrow),
            ("pair_up", "pair_down", 16, &narrow),
            ("spread_up", "spread_down", 8, &wide),
        ] {
            let g = d.upload(groups)?;
            let grid_y = groups.len() as u32;
            let launch = || unsafe {
                d.run(
                    a,
                    [grid, if a == "spread_up" { 2 * grid_y } else { grid_y }, 1],
                    256,
                    Launch::args(
                        &[jobs.addr(), x.addr(), mid.addr(), g.addr()],
                        &[OFFSET as u32],
                    ),
                )?;
                d.run(
                    b,
                    [if a == "spread_up" { 6 } else { grid / 16 * 3 }, grid_y, 1],
                    256,
                    Launch::args(
                        &[jobs.addr(), mid.addr(), dst.addr(), g.addr()],
                        &[OFFSET as u32],
                    ),
                )
            };
            monitor.pace(&d, true)?;
            unsafe {
                d.stream.zero(dst.addr(), dst.size())?;
                d.stream.zero(mid.addr(), mid.size())?;
            }
            launch()?;
            d.sync()?;
            let mut observed = vec![0f32; n * 768];
            dst.read(0, &mut observed)?;
            if a == "thin_up" {
                ensure!(
                    observed.chunks(768).all(
                        |row| row.iter().all(|v| v.is_finite()) && row.iter().any(|&v| v != 0.)
                    )
                );
                reference.copy_from_slice(&observed);
            }
            let errors = observed
                .iter()
                .zip(&reference)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(errors == 0, "{a} {m} had {errors} different values");
            let mut times = vec![];
            for _ in 0..5 {
                monitor.pace(&d, true)?;
                let begin = Instant::now();
                launch()?;
                d.sync()?;
                times.push(begin.elapsed().as_nanos() / 1000);
            }
            times.sort_unstable();
            summary.push(format!("{a} {} us", times[2]));
        }
        println!("rows {m}, {n} total, bitwise match, {}", summary.join(", "));
    }
    Ok(())
}
