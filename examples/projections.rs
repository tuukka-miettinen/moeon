//! Check all six short GDP projections against independent Q8 kernels.
use anyhow::{Result, ensure};
use moeon_core::{gguf::Weights, thermal::Monitor};
use moeon_hip::{Device, Launch};
use std::time::Instant;

fn main() -> Result<()> {
    let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    let mut rng = 8571u32;
    const K: usize = 3072;
    const OUT: usize = 18528;
    let dims = [3072, 9216, 4608, 24, 72, 1536];
    let mut matrices = vec![];
    let mut args = vec![];
    for (name, n) in [
        "attn_q",
        "attn_k",
        "attn_v",
        "ssm_alpha",
        "ssm_beta",
        "attn_gate",
    ]
    .into_iter()
    .zip(dims)
    {
        let size = n * K / 32 * 34;
        let matrix = dev.upload(&w.data(&format!("blk.0.{name}.weight"))?[..size])?;
        args.push(matrix.addr());
        matrices.push(matrix);
    }
    let x = dev.upload(
        &(0..16 * K)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng as i32 as f32) * 8e-10
            })
            .collect::<Vec<_>>(),
    )?;
    let y = dev.allocate(16 * OUT * 4)?;
    args.push(x.addr());
    for rows in 1usize..=16 {
        args.truncate(7);
        for at in [0, 16896, 16920, 16992] {
            args.push(y.addr() + (rows * at * 4) as u64);
        }
        let mut reference = vec![0f32; OUT * rows];
        let mut observed = vec![0f32; OUT * rows];
        let key = ["gdp1", "gdp2", "gdp3", "gdp4", "gdp5", "gdp6", "gdp8"][(rows - 1).min(6)];
        let outputs = match rows {
            1..=3 => 8,
            4..=6 => 16,
            _ => 32,
        };
        let keys = ["mat8", key];
        let run = |id: usize| -> Result<()> {
            let key = keys[id];
            if id == 0 {
                for (i, n) in dims.into_iter().enumerate() {
                    let (p, stride) = if i < 3 {
                        (args[7] + 4 * [0, 3072, 12288][i], 16896)
                    } else {
                        (args[i + 5], n)
                    };
                    unsafe {
                        dev.run(
                            key,
                            [(n / 8) as u32, rows as u32, 1],
                            256,
                            Launch::args(
                                &[matrices[i].addr(), x.addr(), p],
                                &[K as u32, n as u32, stride as u32, 0, rows as u32],
                            ),
                        )?;
                    }
                }
            } else {
                unsafe {
                    dev.run(
                        key,
                        [(OUT / outputs) as u32, rows.div_ceil(8) as u32, 1],
                        256,
                        Launch::args(&args, &[0, 0, 0, 0, rows as u32]),
                    )?;
                }
            }
            Ok(())
        };
        for (i, label) in keys.iter().enumerate() {
            monitor.pace(&dev, true)?;
            unsafe {
                dev.stream.zero(y.addr(), y.size())?;
            }
            run(i)?;
            dev.sync()?;
            y.read(0, &mut observed)?;
            if i == 0 {
                reference.copy_from_slice(&observed);
            }
            let errors = reference
                .iter()
                .zip(&observed)
                .filter(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                .count();
            ensure!(errors == 0, "{label} had {errors} errors at {rows} rows");
        }
        let mut sums = vec![vec![]; keys.len()];
        for r in 0..9 {
            for j in 0..keys.len() {
                let i = (j + r) % keys.len();
                monitor.pace(&dev, true)?;
                let start = Instant::now();
                for _ in 0..3 {
                    run(i)?;
                }
                dev.sync()?;
                sums[i].push(start.elapsed().as_nanos() / 3);
            }
        }
        let us = sums
            .iter_mut()
            .map(|t| {
                t.sort_unstable();
                t[t.len() / 2] as f64 / 1000.
            })
            .collect::<Vec<_>>();
        println!("{rows} {keys:?} µs {us:?}");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    Ok(())
}
