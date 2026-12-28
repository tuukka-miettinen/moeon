//! Check reordered output weights against the direct Q8 kernel.
//! H lines give vocabulary size, batch and median µs [ordinary, interleaved].
use anyhow::{Result, ensure};
use moeon_core::{gguf::Weights, thermal::Monitor};
use moeon_hip::{Device, Launch};
use std::time::Instant;

fn main() -> Result<()> {
    let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    let mut rng = 417u32;
    for n in [65536usize, 262144] {
        let name = "output";
        let k = 3072usize;
        let elements = n * k;
        let size = elements / 32 * 34;
        let source = dev.upload(&w.data(&format!("{name}.weight"))?[..size])?;

        let packed = dev.upload(&w.data("output.weight")?[..size])?;
        // SAFETY: each workgroup owns a full row, and rows do not overlap.
        unsafe {
            dev.run(
                "head_pack",
                [n as u32, 1, 1],
                256,
                Launch::args(&[packed.addr()], &[]),
            )?;
        }
        dev.sync()?;
        let x = dev.upload(
            &(0..16 * k)
                .map(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    (rng as i32 as f32) * 8e-10
                })
                .collect::<Vec<_>>(),
        )?;
        let y = dev.allocate(16 * n * 4)?;
        for rows in 1usize..=16 {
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
            let current = if rows <= 2 { key } else { duo[rows.min(8) - 1] };
            let heads = [
                "head1", "head2", "head3", "head4", "head5", "head6", "head7", "head8",
            ];
            let keys = [
                "mat8",
                current,
                heads[if rows > 8 {
                    rows.div_ceil(2) - 1
                } else {
                    rows - 1
                }],
            ];
            let run = |id: usize| {
                let key = keys[id];
                let weight = if id == 2 {
                    packed.addr()
                } else {
                    source.addr()
                };
                // SAFETY: both weight allocations hold a full matrix.
                // All inputs and outputs have room for 16 complete rows.
                unsafe {
                    dev.run(
                        key,
                        [
                            n.div_ceil(if id == 0 || rows <= 2 { 8 } else { 16 }) as u32,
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
                // SAFETY: fill the entire output allocation before reuse.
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
            if rows == 1 {
                // Check the minimum search size and the normal AM4 size.
                // Exercise both contiguous rows and a strided high-ID tail.
                let width = if n == 65536 { 1024 } else { 65536 };
                let prefix = width - 512;
                let tail: Vec<u32> = (0..512).map(|i| (n - 1 - 71 * (511 - i)) as u32).collect();
                let ids = dev.upload(&tail)?;
                // SAFETY: width is a multiple of eight. Each tail ID
                // and each prefix row indexes an uploaded Q8 row.
                unsafe {
                    dev.stream.zero(y.addr(), y.size())?;
                    dev.run(
                        "head_recent",
                        [(width / 8) as u32, 1, 1],
                        256,
                        Launch::args(
                            &[packed.addr(), x.addr(), y.addr(), ids.addr()],
                            &[k as u32, width as u32, width as u32, 0, 1, prefix as u32],
                        ),
                    )?;
                }
                dev.sync()?;
                y.read(0, &mut observed)?;
                for (i, &v) in observed[..width].iter().enumerate() {
                    let source = if i < prefix {
                        i
                    } else {
                        tail[i - prefix] as usize
                    };
                    ensure!(
                        v.to_bits() == reference[source].to_bits(),
                        "draft score {i} for token {source}"
                    );
                }
                ensure!(observed[width..].iter().all(|v| v.to_bits() == 0));
            }
            let mut sums = vec![vec![]; 2];
            for r in 0..11 {
                for j in 0..2 {
                    let i = (j + r) % 2;
                    monitor.pace(&dev, true)?;
                    let start = Instant::now();
                    run(i + 1)?;
                    dev.sync()?;
                    sums[i].push(start.elapsed().as_nanos());
                }
            }
            let us = sums
                .iter_mut()
                .map(|t| {
                    t.sort_unstable();
                    t[t.len() / 2] as f64 / 1000.
                })
                .collect::<Vec<_>>();
            println!("H {n} {rows} {us:?}");
            std::thread::sleep(std::time::Duration::from_millis(180));
        }
    }
    Ok(())
}
