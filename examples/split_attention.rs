//! Check every partial score and value sum, then measure split attention
//! and the final reduction together. The last case packs eight histories.
mod kv;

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
    let page_bytes = 256 * 640 * moeon_hip::KV_BYTES as u64;
    let raw = (0..128 * 256 * 640)
        .map(|_| {
            let x = rng();
            ((x >> 16) as u16 & 0x8000) | (0x2a00 + (x % 5120) as u16)
        })
        .collect::<Vec<_>>();
    let pages = kv::upload(&dev, &raw)?;
    let table = dev.upload(
        &(0..128)
            .map(|i| pages.addr() + i * page_bytes)
            .collect::<Vec<_>>(),
    )?;
    // Each entry describes the queries per sequence and the lengths
    // of previous history. Rows within a sequence are consecutive.
    let cases: &[(usize, &[usize])] = &[
        (1, &[128]),
        (1, &[197]),
        (1, &[512]),
        (2, &[1023]),
        (3, &[2046]),
        (1, &[4096]),
        (2, &[4096]),
        (3, &[4096]),
        (4, &[4096]),
        (8, &[4096]),
        (16, &[4096]),
        (3, &[16380]),
        (8, &[30853]),
        (2, &[0, 126, 255, 514, 1024, 2047, 2048, 30901]),
    ];
    for &(n, histories) in cases {
        let count = n * histories.len();
        let history = *histories.iter().max().unwrap();
        let mut descriptors = vec![];
        let mut row_ids = vec![];
        let mut selected = vec![];
        for (i, &prior) in histories.iter().enumerate() {
            ensure!(prior + n <= 32768);
            descriptors.push([
                0u64,
                table.addr(),
                (n as u64) << 32 | row_ids.len() as u64,
                prior as u64,
            ]);
            for offset in 0..n {
                row_ids.push([i as u32, offset as u32]);
                selected.extend((0..2048).map(|j| ((j * 2027 + 29) % (prior + offset + 1)) as u32));
            }
        }
        let seq = dev.upload(&descriptors)?;
        let rows = dev.upload(&row_ids)?;
        let query = dev.upload(
            &(0..count * 4096)
                .map(|_| (rng() as i32 as f32) * 8e-10)
                .collect::<Vec<_>>(),
        )?;
        let top = dev.upload(&selected)?;
        let dest = dev.allocate(4 * 4096 * count)?;
        let scratch = dev.allocate(4 * 16 * 16 * 260 * count)?;
        let packed = dev.allocate(moeon_hip::KV_BYTES * 512 * 2048 * count)?;
        let counters = dev.upload(&[0_u32; 16 * 16])?;
        let mut reference = vec![0f32; count * 4096];
        let names = [
            "attend_part",
            "attend_one",
            "attend_two",
            "attend_four",
            "attend_two_reduce",
            "attend_two_gathered",
            "attend_four_gathered",
        ];
        let div = [16, 16, 8, 4, 8, 8, 4];
        let mut timings = vec![vec![]; names.len()];
        let launch = |i: usize| -> Result<()> {
            // SAFETY: layer zero has a complete page table, every
            // selected index is causal, and scratch holds all parts.
            unsafe {
                let gathered = names[i].ends_with("_gathered");
                if gathered {
                    dev.run(
                        "attend_gather",
                        [256, count as u32, 1],
                        256,
                        Launch::args(&[seq.addr(), rows.addr(), top.addr(), packed.addr()], &[0]),
                    )?;
                }
                if gathered || names[i].ends_with("_reduce") {
                    let parts = (history + count).min(2048).div_ceil(128);
                    return dev.run(
                        names[i],
                        [(div[i] * parts) as u32, count as u32, 1],
                        256,
                        Launch::args(
                            &[
                                seq.addr(),
                                rows.addr(),
                                query.addr(),
                                scratch.addr(),
                                if gathered { packed.addr() } else { top.addr() },
                                dest.addr(),
                                counters.addr(),
                            ],
                            &[0],
                        ),
                    );
                }
                dev.run(
                    names[i],
                    [
                        (div[i] * (history + count).min(2048).div_ceil(128)) as u32,
                        count as u32,
                        1,
                    ],
                    256,
                    Launch::args(
                        &[
                            seq.addr(),
                            rows.addr(),
                            query.addr(),
                            scratch.addr(),
                            top.addr(),
                        ],
                        &[0],
                    ),
                )?;
                dev.run(
                    "attend_reduce",
                    [16, count as u32, 1],
                    256,
                    Launch::args(&[seq.addr(), rows.addr(), scratch.addr(), dest.addr()], &[]),
                )?;
            }
            Ok(())
        };
        let mut partial = vec![0f32; 260 * 16 * 16 * count];
        for (i, &name) in names.iter().enumerate() {
            monitor.pace(&dev, true)?;
            // SAFETY: the previous run completed and both allocations
            // belong exclusively to this benchmark.
            unsafe {
                dev.stream.zero(scratch.addr(), scratch.size())?;
                dev.stream.zero(dest.addr(), dest.size())?;
            }
            launch(i)?;
            dev.sync()?;
            let mut observed = vec![0f32; reference.len()];
            let mut reduced = vec![0f32; partial.len()];
            dest.read(0, &mut observed)?;
            scratch.read(0, &mut reduced)?;
            if i == 0 {
                reference.clone_from(&observed);
                partial.clone_from(&reduced);
            }
            if let Some(j) = observed
                .iter()
                .zip(&reference)
                .position(|(a, b)| a.to_bits() != b.to_bits() || !a.is_finite())
            {
                anyhow::bail!(
                    "{} {count} {history} index {j} {} vs {}",
                    name,
                    observed[j],
                    reference[j]
                );
            }
            ensure!(
                partial
                    .iter()
                    .zip(&reduced)
                    .all(|(a, b)| a.to_bits() == b.to_bits() && a.is_finite()),
                "partial mismatch {} {count} {history}",
                name
            );
        }
        // Rotate launch order and report the median of 19 timings.
        for r in 0..19 {
            for j in 0..names.len() {
                let i = (r * 5 + j) % names.len();
                monitor.pace(&dev, true)?;
                let begin = Instant::now();
                for _ in 0..15 {
                    launch(i)?;
                }
                dev.sync()?;
                timings[i].push(begin.elapsed().as_nanos() / 15);
            }
        }
        let us = timings
            .iter_mut()
            .map(|t| {
                t.sort();
                t[9] as f64 / 1000.
            })
            .collect::<Vec<_>>();
        println!("{count} rows, histories {histories:?}, µs {us:?} {names:?}");
    }
    Ok(())
}
