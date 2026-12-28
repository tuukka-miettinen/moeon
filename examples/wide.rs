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
    for m in [6usize, 8, 12, 16, 24, 32, 48, 64, 128, 0] {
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
            j[2] = (((n - 1 - i) as u64) << 32) | ((179 * i + 71) % n.div_ceil(10)) as u64;
        }
        let data = (0..n.div_ceil(10) * 768)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng as i32 as f32) * 4.656613e-10
            })
            .collect::<Vec<_>>();
        let x = d.upload(&data)?;
        let pack = d.allocate(n * 768 * 2)?;
        let mid = d.allocate(n * 4096 * 2)?;
        let dst = d.allocate(n * 768 * 4)?;
        let jobs = d.upload(&jobs)?;
        let mut reference = vec![0f32; n * 768];
        let thin = d.upload(&narrow)?;
        let spread = d.upload(&wide)?;
        let shapes = [
            ("thin_up", "thin_down", 32, &thin, narrow.len()),
            ("pair_up", "pair_down", 16, &thin, narrow.len()),
            ("spread_up", "spread_down", 8, &spread, wide.len()),
            ("staged_up", "staged_down", 16, &spread, wide.len()),
        ];
        // SAFETY: the tables cover n valid rows and all expert addresses
        // point into the live uploads. All four variants use matching
        // output and scratch extents, including the last partial group.
        let launch = |variant: usize| unsafe {
            let (a, b, grid, g, groups) = shapes[variant];
            let grid_y = groups as u32;
            let input = if a == "staged_up" {
                d.run(
                    "pack_expert",
                    [8, grid_y, 1],
                    256,
                    Launch::args(
                        &[jobs.addr(), x.addr(), pack.addr(), g.addr()],
                        &[OFFSET as u32],
                    ),
                )?;
                pack.addr()
            } else {
                x.addr()
            };
            d.run(
                a,
                [grid, if a == "spread_up" { 2 * grid_y } else { grid_y }, 1],
                256,
                Launch::args(
                    &[jobs.addr(), input, mid.addr(), g.addr()],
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
        for (i, &(a, ..)) in shapes.iter().enumerate() {
            monitor.pace(&d, true)?;
            unsafe {
                d.stream.zero(pack.addr(), pack.size())?;
                d.stream.zero(dst.addr(), dst.size())?;
                d.stream.zero(mid.addr(), mid.size())?;
            }
            launch(i)?;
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
        }
        // The last variant left both the packed inputs and the reference
        // half panels in place. Compare before the down projection can
        // mask a misplaced row. Splitting a run exercises the stripe bound.
        let mut expected = vec![0u16; n * 4096];
        mid.read(0, &mut expected)?;
        let mut actual = vec![0xffffu16; expected.len()];
        mid.write(0, &actual)?;
        monitor.pace(&d, true)?;
        let mut first = 0;
        for stripe in wide.chunks(63) {
            let base = stripe[0][0];
            let row = base as usize - OFFSET;
            // SAFETY: the two packed buffers are offset to the start of
            // this stripe. The group descriptors use absolute job indices.
            unsafe {
                d.run(
                    "staged_pairs",
                    [32, stripe.len() as u32, 1],
                    128,
                    Launch::args(
                        &[
                            jobs.addr(),
                            pack.addr() + (row * 768 * 2) as u64,
                            mid.addr() + (row * 4096 * 2) as u64,
                            spread.addr() + (first * 8) as u64,
                        ],
                        &[base, stripe.len() as u32],
                    ),
                )?;
            }
            first += stripe.len();
        }
        d.sync()?;
        mid.read(0, &mut actual)?;
        ensure!(actual == expected, "staged_pairs {m} changed a half panel");
        // Rotate the starting kernel every round so frequency changes
        // and warm cache lines do not systematically favor one shape.
        let mut times = shapes.map(|_| Vec::with_capacity(12));
        for round in 0..12 {
            for j in 0..shapes.len() {
                let i = (round + j) % shapes.len();
                monitor.pace(&d, true)?;
                let begin = Instant::now();
                launch(i)?;
                d.sync()?;
                times[i].push(begin.elapsed().as_micros());
            }
        }
        let mut summary = vec![];
        for ((a, ..), mut samples) in shapes.into_iter().zip(times) {
            samples.sort_unstable();
            summary.push(format!("{a} {} us", (samples[5] + samples[6]) / 2));
        }
        println!("rows {m}, {n} total, bitwise match, {}", summary.join(", "));
    }
    Ok(())
}
