//! Q8 vector timing at multiple decode widths.
use anyhow::{Result, ensure};
use moeon_core::{gguf::Weights, thermal::Monitor};
use moeon_hip::{Device, Launch};
use std::time::Instant;

fn main() -> Result<()> {
    let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    let mut rng = 417u32;
    for (name, k, n) in [
        ("blk.0.attn_k", 3072usize, 9216usize),
        ("blk.3.ffn_down_shexp", 4096, 3072),
        ("blk.3.ffn_latent_up", 768, 3072),
        ("output", 3072, 65536),
    ] {
        let elements = n * k;
        let size = elements / 32 * 34;
        let source = dev.upload(&w.data(&format!("{name}.weight"))?[..size])?;

        let x = dev.upload(
            &(0..16 * k)
                .map(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    (rng as i32 as f32) * 8e-10
                })
                .collect::<Vec<_>>(),
        )?;
        let y = dev.allocate(16 * n * 4)?;
        for rows in [1, 2, 3, 4, 5, 6, 7, 8, 11, 16] {
            let mut reference = vec![0f32; n * rows];
            let mut observed = vec![0f32; n * rows];
            let key = match rows {
                1 => "pack1",
                2 => "pack2",
                3 => "pack3",
                4 => "pack4",
                5 => "pack5",
                6 => "pack6",
                _ => "pack8",
            };
            let duo = [
                "duo1", "duo2", "duo3", "duo4", "duo5", "duo6", "duo7", "duo8",
            ];
            let keys = ["mat8", key, duo[rows.min(8) - 1]];
            let run = |id: usize| {
                let key = keys[id];
                let weight = source.addr();
                unsafe {
                    dev.run(
                        key,
                        [
                            n.div_ceil(if id == 2 { 16 } else { 8 }) as u32,
                            if id == 0 {
                                rows as u32
                            } else {
                                rows.div_ceil(8) as u32
                            },
                            1,
                        ],
                        256,
                        Launch::args(
                            &[weight, x.addr(), y.addr()],
                            &[k as u32, n as u32, n as u32, 0, rows as u32],
                        ),
                    )
                }
            };
            for (i, label) in keys.iter().enumerate() {
                monitor.poll(&dev)?;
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
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                ensure!(errors == 0, "{label} had {errors} errors");
            }
            let mut sums = vec![vec![]; keys.len()];
            let repeats = if n > 10000 { 1 } else { 4 };
            for r in 0..7 {
                for j in 0..keys.len() {
                    let i = (j + r) % keys.len();
                    monitor.pace(&dev, true)?;
                    let start = Instant::now();
                    for _ in 0..repeats {
                        run(i)?;
                    }
                    dev.sync()?;
                    sums[i].push(start.elapsed().as_nanos() / repeats);
                }
            }
            let us = sums
                .iter_mut()
                .map(|t| {
                    t.sort_unstable();
                    t[t.len() / 2] as f64 / 1000.
                })
                .collect::<Vec<_>>();
            println!("{name} x{rows} µs {us:?}, (reference, packed, paired)");
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
    }
    Ok(())
}
