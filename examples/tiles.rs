//! Check native Q8 prompt kernels against the scalar-in-token HIP reference.
use anyhow::{Result, ensure};
use moeon_core::{
    gguf::{Kind, Weights},
    thermal::Monitor,
};
use moeon_hip::{Device, Launch};
use std::time::Instant;

fn main() -> Result<()> {
    let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let d = Device::open()?;
    let mut monitor = Monitor::new(&d.info.pci)?;
    let mut seed = 1234567u32;
    for (name, k, n) in [
        ("blk.0.ssm_alpha.weight", 3072, 24),
        ("blk.0.ssm_beta.weight", 3072, 72),
        ("blk.3.indexer.attn_k.weight", 3072, 128),
        ("blk.3.attn_k.weight", 3072, 256),
        ("blk.0.attn_k.weight", 3072, 9216),
        ("blk.3.ffn_latent_down.weight", 3072, 768),
        ("blk.3.ffn_down_shexp.weight", 4096, 3072),
    ] {
        let weight = d.upload(w.checked(name, Kind::Q8, &[k, n])?)?;
        let kernels: &[(&str, usize, usize)] = match n {
            24 | 72 => &[("mat8", 8, 1), ("pack8", 8, 8), ("prefill_rates", 24, 12)],
            128 | 256 => &[("mat8", 8, 1), ("duo8", 16, 8), ("prefill_keys", 32, 12)],
            _ => &[
                ("mat8", 8, 1),
                ("pack8", 8, 8),
                ("tile12", 128, 32),
                ("tile22", 128, 64),
                ("tile24", 256, 64),
                ("tile42", 128, 128),
                ("tile41", 64, 128),
            ],
        };
        // Check the dispatch boundary, a complete tile and a one-token tail.
        let batches = if n <= 256 {
            [1024usize, 1032, 1033]
        } else {
            [17, 256, 1024]
        };
        for m in batches {
            let x = (0..m * k)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32 as f32) * 4.656613e-10
                })
                .collect::<Vec<_>>();
            let input = d.upload(&x)?;
            // Include the unused tail in the comparison to catch stray stores.
            let len = if n <= 256 { m.next_multiple_of(12) } else { m } * n;
            let output = d.allocate(len * 4)?;
            let mut reference = vec![0f32; len];
            let mut tmp = vec![0f32; len];
            let mut perf = vec![];
            for &(key, tile_n, tile_m) in kernels {
                monitor.poll(&d)?;
                let launch = || unsafe {
                    d.run(
                        key,
                        [n.div_ceil(tile_n) as u32, m.div_ceil(tile_m) as u32, 1],
                        256,
                        Launch::args(
                            &[weight.addr(), input.addr(), output.addr()],
                            &[k as u32, n as u32, n as u32, 0, m as u32],
                        ),
                    )
                };
                unsafe {
                    d.stream.zero(output.addr(), output.size())?;
                }
                launch()?;
                d.sync()?;
                output.read(0, &mut tmp)?;
                if key == "mat8" {
                    reference.copy_from_slice(&tmp);
                }
                if n <= 256 {
                    ensure!(
                        reference
                            .iter()
                            .zip(&tmp)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{key} {m}x{k}x{n} differs from mat8"
                    );
                }
                let (mut sq, mut err) = (0f64, 0f64);
                for (&a, &b) in reference.iter().zip(&tmp) {
                    sq += f64::from(a) * f64::from(a);
                    err += f64::from(a - b) * f64::from(a - b);
                }
                let rel = (err / sq).sqrt();
                ensure!(
                    rel < 0.002,
                    "{key} {m}x{k}x{n} relative L2 {rel}, first values {:?} vs {:?}",
                    &reference[..4],
                    &tmp[..4]
                );
                let loops = (8_000_000_000usize / (m * k * n)).clamp(2, 30);
                let before = Instant::now();
                for _ in 0..loops {
                    launch()?;
                }
                d.sync()?;
                let seconds = before.elapsed().as_secs_f64() / loops as f64;
                perf.push(format!(
                    "{key}={:.2}",
                    (2 * m * n * k) as f64 / seconds / 1e12
                ));
            }
            println!("{m}x{k}x{n} TFLOP/s {}", perf.join(" "));
        }
    }
    let bytes = 768 * 4096 / 32 * 17;
    let count = 32;
    let up = d.upload(&w.data("blk.3.ffn_up_exps.weight")?[..bytes * count])?;
    let down = d.upload(&w.data("blk.3.ffn_down_exps.weight")?[..bytes * count])?;
    for m in [6usize, 11, 16] {
        let n = count * m;
        let x = (0..n * 768)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) * 4.656613e-10
            })
            .collect::<Vec<_>>();
        let input = d.upload(&x)?;
        let mid = d.allocate(n * 4096 * 4)?;
        let dest = d.allocate(n * 768 * 4)?;
        let tasks = (0..n)
            .map(|i| {
                let p = (i / m * bytes) as u64;
                [
                    up.addr() + p,
                    down.addr() + p,
                    (((n - 1 - i) as u64) << 32) | i as u64,
                ]
            })
            .collect::<Vec<_>>();
        let jobs = d.upload(&tasks)?;
        let groups = d.upload(
            &(0..count)
                .map(|i| [(i * m) as u32, m as u32])
                .collect::<Vec<_>>(),
        )?;
        let mut reference = vec![0f32; n * 768];
        for (u, v, ux, vx, y) in [
            ("mx_up", "mx_down", 512, 96, n),
            ("tile_up", "tile_down", 16, 3, count),
        ] {
            monitor.poll(&d)?;
            let launch = || unsafe {
                d.run(
                    u,
                    [ux, y as u32, 1],
                    256,
                    Launch::args(&[jobs.addr(), input.addr(), mid.addr(), groups.addr()], &[]),
                )?;
                d.run(
                    v,
                    [vx, y as u32, 1],
                    256,
                    Launch::args(&[jobs.addr(), mid.addr(), dest.addr(), groups.addr()], &[]),
                )
            };
            unsafe {
                d.stream.zero(mid.addr(), mid.size())?;
                d.stream.zero(dest.addr(), dest.size())?;
            }
            launch()?;
            d.sync()?;
            let mut observed = vec![0f32; reference.len()];
            dest.read(0, &mut observed)?;
            if u == "mx_up" {
                reference.copy_from_slice(&observed);
            }
            let mut sq = 0.;
            let mut err = 0.;
            for (&a, &b) in reference.iter().zip(&observed) {
                sq += f64::from(a) * f64::from(a);
                err += f64::from(a - b) * f64::from(a - b);
            }
            let rel = (err / sq).sqrt();
            ensure!(
                rel < 0.003,
                "{u} relative L2 {rel}, {:?} vs {:?}",
                &observed[..3],
                &reference[..3]
            );
            let now = Instant::now();
            for _ in 0..6 {
                launch()?;
            }
            d.sync()?;
            println!(
                "{m} {u} relative L2 {rel:.6}, {:.1} µs",
                now.elapsed().as_secs_f64() * 1e6 / 6.
            );
        }
    }
    Ok(())
}
