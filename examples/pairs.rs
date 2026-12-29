//! MXFP4 routes with and without two-token expert reuse.
use anyhow::{Result, ensure};
use moeon_core::{gguf::Weights, thermal::Monitor};
use moeon_hip::{Device, Launch};
use std::time::Instant;

fn main() -> Result<()> {
    let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    let mut seed = 193u32;
    const N: usize = 80;
    const PLANE: usize = 768 * 4096 / 32 * 17;
    let up = dev.upload(&w.data("blk.3.ffn_up_exps.weight")?[..PLANE * N])?;
    let down = dev.upload(&w.data("blk.3.ffn_down_exps.weight")?[..PLANE * N])?;
    let x = dev.upload(
        &(0..N * 768)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) * 8e-10
            })
            .collect::<Vec<_>>(),
    )?;
    let tmp = dev.allocate(4 * 4096 * N)?;
    let y = dev.allocate(4 * 768 * N)?;
    for (n, pairs) in [
        (1usize, 0usize),
        (2, 1),
        (4, 2),
        (5, 1),
        (8, 2),
        (12, 4),
        (12, 5),
        (16, 6),
        (20, 2),
        (24, 6),
        (24, 9),
        (30, 13),
        (40, 12),
        (50, 20),
        (64, 24),
        (N, 34),
        (N, 40),
    ] {
        let jobs = dev.upload(
            &(0..n)
                .map(|i| {
                    let p = ((if i < 2 * pairs { i / 2 } else { i - pairs }) * PLANE) as u64;
                    [
                        up.addr() + p,
                        down.addr() + p,
                        (((n - i - 1) as u64) << 32) | i as u64,
                    ]
                })
                .collect::<Vec<_>>(),
        )?;
        for (keys, dim, input, output) in [
            (&["single_up4", "paired_up"][..], 4096, &x, &tmp),
            (&["fast_down", "paired_down"][..], 768, &tmp, &y),
        ] {
            let call = |i: usize| unsafe {
                dev.run(
                    keys[i],
                    [
                        // Eight waves per group, four or eight outputs per wave.
                        match keys[i] {
                            "single_up4" => 128,
                            "paired_up" => 64,
                            _ => 96,
                        },
                        (if dim == 4096 {
                            [n, n - pairs][i]
                        } else {
                            [n, n - 2 * pairs + pairs.div_ceil(2)][i]
                        }) as u32,
                        1,
                    ],
                    256,
                    Launch::args(&[jobs.addr(), input.addr(), output.addr()], &[pairs as u32]),
                )
            };
            let mut reference = vec![0f32; n * dim];
            let mut observed = vec![0f32; n * dim];
            for (i, label) in keys.iter().enumerate() {
                monitor.pace(&dev, true)?;
                unsafe {
                    dev.stream.zero(output.addr(), output.size())?;
                }
                call(i)?;
                dev.sync()?;
                output.read(0, &mut observed)?;
                if i == 0 {
                    reference.copy_from_slice(&observed);
                }
                ensure!(
                    reference
                        .iter()
                        .zip(&observed)
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                    "mismatch {label}"
                );
            }
            let mut times = vec![vec![]; keys.len()];
            let repeats = (120 / n).clamp(2, 30);
            for round in 0..9 {
                for j in 0..keys.len() {
                    let i = (round + j) % keys.len();
                    monitor.pace(&dev, true)?;
                    let now = Instant::now();
                    for _ in 0..repeats {
                        call(i)?;
                    }
                    dev.sync()?;
                    times[i].push(now.elapsed().as_nanos() / repeats as u128);
                }
            }
            let us = times
                .iter_mut()
                .map(|t| {
                    t.sort_unstable();
                    t[t.len() / 2] as f64 / 1000.
                })
                .collect::<Vec<_>>();
            println!("{n} jobs, {pairs} pairs {keys:?} µs {us:?}");
            std::thread::sleep(std::time::Duration::from_millis(35));
        }
    }
    Ok(())
}
