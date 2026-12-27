//! Exact sparse index comparison on artificial pages. The new selector
//! must reproduce both membership and ordering, including all-tie rows.
use anyhow::{Result, ensure};
use moeon_core::thermal::Monitor;
use moeon_hip::{Device, Launch};
use std::time::Instant;

fn main() -> Result<()> {
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    let mut seed = 417u32;
    let mut rng = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    const LEN: usize = 131072;
    let pages = dev.upload(
        &(0..LEN * 640)
            .map(|_| {
                let r = rng();
                ((r >> 16) as u16 & 0x8000) | (0x2600 + (r % 4096) as u16)
            })
            .collect::<Vec<_>>(),
    )?;
    let table = dev.upload(
        &(0..LEN as u64 / 256)
            .map(|i| pages.addr() + ((i * 13) % 512) * 256 * 640 * 2)
            .collect::<Vec<_>>(),
    )?;
    let data = dev.upload(
        &(0..512 * 512)
            .map(|_| (rng() as i32 as f32) * 8e-10)
            .collect::<Vec<_>>(),
    )?;
    for (count, len, tied) in [
        (7usize, 2052usize, false),
        (3, 4096, false),
        (1, 16384, false),
        (1, LEN, false),
        (3, LEN, true),
        (16, 32768, false),
        (509, 4096, false),
        (256, 16384, false),
        (128, 32768, false),
        (32, LEN, false),
    ] {
        let seq = dev.upload(&[
            0u64,
            table.addr(),
            (count as u64) << 32,
            (len - count) as u64,
        ])?;
        let rows = dev.upload(&(0..count as u32).map(|t| [0, t]).collect::<Vec<_>>())?;
        let gate = dev.upload(
            &(0..count * 4)
                .map(|_| {
                    if tied {
                        0.
                    } else {
                        (rng() as i32 as f32) * 8e-10
                    }
                })
                .collect::<Vec<_>>(),
        )?;
        let scratch = dev.allocate(4 * count * len)?;
        let dst = dev.allocate(4 * 2048 * count)?;
        let mut times = vec![];
        let grid = len.div_ceil(8).min(1024);
        let mut reference = vec![];
        let mut chosen = vec![];
        let iterations = if count <= 16 { 12 } else { 2 };
        for (key, tile) in [
            ("index_scores", 1),
            ("index_two", 2),
            ("index_four", 4),
            ("index_choose", 0),
            ("index_scan", 0),
            ("index_banks", 0),
        ] {
            monitor.poll(&dev)?;
            let launch = || unsafe {
                if tile > 0 {
                    dev.run(
                        key,
                        [grid as u32, count.div_ceil(tile) as u32, 1],
                        256,
                        Launch::args(
                            &[
                                seq.addr(),
                                rows.addr(),
                                data.addr(),
                                gate.addr(),
                                scratch.addr(),
                            ],
                            &[0, grid as u32, len as u32, count as u32],
                        ),
                    )
                } else {
                    dev.run(
                        key,
                        [count as u32, 1, 1],
                        256,
                        Launch::args(
                            &[seq.addr(), rows.addr(), scratch.addr(), dst.addr()],
                            &[len as u32],
                        ),
                    )
                }
            };
            let output = if tile > 0 { &scratch } else { &dst };
            unsafe {
                dev.stream.zero(output.addr(), output.size())?;
            }
            launch()?;
            dev.sync()?;
            let mut observed = vec![0u32; output.size() / 4];
            output.read(0, &mut observed)?;
            let baseline = if tile > 0 {
                &mut reference
            } else {
                &mut chosen
            };
            if baseline.is_empty() {
                *baseline = observed;
            } else if let Some((i, (a, b))) = observed
                .iter()
                .zip(baseline.iter())
                .enumerate()
                .find(|(_, (a, b))| a != b)
            {
                anyhow::bail!("{count} queries over {len}: {key} mismatch at {i}, {a} versus {b}");
            }
            if key == "index_choose" {
                for (i, picks) in chosen.as_chunks::<2048>().0.iter().enumerate() {
                    let live = len - count + i + 1;
                    if live <= 2048 {
                        continue;
                    }
                    let scores = &reference[i * len..i * len + live];
                    let mut seen = vec![false; live];
                    let mut floor = u32::MAX;
                    for &p in picks {
                        let p = p as usize;
                        ensure!(p < live && !seen[p], "invalid position");
                        floor = floor.min(scores[p]);
                        seen[p] = true;
                    }
                    ensure!(
                        scores
                            .iter()
                            .zip(&seen)
                            .all(|(&v, &used)| used || v <= floor),
                        "wrong top-k"
                    );
                }
            }
            let mut elapsed = vec![];
            for _ in 0..5 {
                monitor.poll(&dev)?;
                let begin = Instant::now();
                for _ in 0..iterations {
                    launch()?;
                }
                dev.sync()?;
                elapsed.push(begin.elapsed().as_nanos() / iterations);
            }
            elapsed.sort_unstable();
            times.push(format!(
                "{} {:.1}",
                key.trim_start_matches("index_"),
                elapsed[2] as f64 / 1000.
            ));
        }
        println!("{count}x{len} ties={tied} match, µs {}", times.join(" "));
    }
    Ok(())
}
