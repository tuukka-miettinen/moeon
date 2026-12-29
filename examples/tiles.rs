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
    check_split_panels(&w, &d, &mut monitor)?;
    check_params(&w, &d, &mut monitor)?;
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
            24 | 72 => &[("mat8", 8, 1), ("pack8", 8, 8)],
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

// Exercise partial input and output tiles, the GDP stride and the
// longest dense contraction. Compare the packed product with the bytes
// of the checkpoint expanded independently in double precision.
fn check_split_panels(w: &Weights, dev: &Device, monitor: &mut Monitor) -> Result<()> {
    const ROWS: usize = 67;
    const COLS: usize = 96;
    let mut seed = 193305u32;
    for (name, width, height, stride, activate) in [
        ("blk.0.attn_q.weight", 3072_usize, 3072, 16896_usize, false),
        ("blk.0.ffn_up.weight", 3072, 12288, 12288, true),
        ("blk.0.ffn_down.weight", 12288, 3072, COLS, false),
    ] {
        monitor.poll(dev)?;
        let bytes = width / 32 * 34;
        let src = &w.checked(name, Kind::Q8, &[width, height])?[..COLS * bytes];
        let weights = dev.upload(src)?;
        let input: Vec<f32> = (0..ROWS * width)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) * 5e-10
            })
            .collect();
        let x = dev.upload(&input)?;
        let wp = dev.allocate(4 * COLS * width)?;
        let xp = dev.allocate(4 * ROWS.next_multiple_of(64) * width)?;
        let empty = vec![0x7fc0_0000u32; (ROWS + 1) * stride];
        let dest = dev.upload(&empty)?;
        let run = || -> Result<Vec<u32>> {
            // SAFETY: Panels hold two halves per element. Input packing
            // pads the final tile. Only COLS of each stride are writable.
            unsafe {
                for (key, from, to, n, padded) in [
                    ("panel_split_w", weights.addr(), wp.addr(), COLS, COLS),
                    (
                        "panel_split_x",
                        x.addr(),
                        xp.addr(),
                        ROWS,
                        ROWS.next_multiple_of(64),
                    ),
                ] {
                    dev.run(
                        key,
                        [width.div_ceil(64) as u32, padded as u32 / 16, 1],
                        256,
                        Launch::args(&[from, to], &[width as u32, n as u32]),
                    )?;
                }
                dev.run(
                    "panel_split",
                    [COLS.div_ceil(128) as u32, ROWS.div_ceil(64) as u32, 1],
                    256,
                    Launch::args(
                        &[wp.addr(), xp.addr(), dest.addr()],
                        &[
                            width as u32,
                            COLS as u32,
                            stride as u32,
                            u32::from(activate),
                            ROWS as u32,
                        ],
                    ),
                )?;
            }
            dev.sync()?;
            let mut observed = vec![0u32; empty.len()];
            dest.read(0, &mut observed)?;
            Ok(observed)
        };
        let observed = run()?;
        for _ in 1..8 {
            ensure!(observed == run()?, "split projection changed between runs");
        }
        for (i, row) in observed.chunks_exact(stride).enumerate() {
            let start = if i < ROWS { COLS } else { 0 };
            ensure!(row[start..].iter().all(|&x| x == empty[0]), "stray store");
        }
        if activate {
            // Write the same activation as two separate weight stripes.
            // The final wave pads through 96 rows. Everything outside
            // the two stripes, including a guard tile, must stay intact.
            let padded = ROWS.next_multiple_of(32);
            let mut expected = vec![u16::MAX; (padded + 16) * stride * 2];
            let packed = dev.upload(&expected)?;
            for (base, cols) in [(0, 64), (64, 32)] {
                // SAFETY: all offsets start on 32-column packet boundaries.
                // Each packed column spans 16 rows of high and low halves.
                unsafe {
                    dev.run(
                        "panel_split_up",
                        [1, ROWS.div_ceil(64) as u32, 1],
                        256,
                        Launch::args(
                            &[
                                wp.addr() + (4 * base * width) as u64,
                                xp.addr(),
                                packed.addr() + (4 * 16 * base) as u64,
                            ],
                            &[width as u32, cols, stride as u32, 0, ROWS as u32],
                        ),
                    )?;
                }
            }
            for t in 0..padded {
                for r in 0..COLS {
                    let value = if t < ROWS {
                        f32::from_bits(observed[t * stride + r])
                    } else {
                        0.
                    };
                    let hi = half::f16::from_f32(value);
                    let lo = half::f16::from_f32((value - hi.to_f32()) * 2048.);
                    let i = (t / 16 * stride * 2 + r / 32 * 64 + r % 32 / 16 * 16 + t % 16) * 16
                        + r % 16;
                    expected[i] = hi.to_bits();
                    expected[i + 512] = lo.to_bits();
                }
            }
            dev.sync()?;
            let mut actual = vec![0u16; expected.len()];
            packed.read(0, &mut actual)?;
            ensure!(
                actual == expected,
                "split FFN activation or padding changed"
            );
        }
        // Check the rounded operands independently of the matrix
        // product, including all padding visible to a final wave.
        let check = |packed: &[u16], row: usize, col: usize, v: f32| -> Result<()> {
            let at = (row / 16 * width * 2 + col / 32 * 64 + col % 32 / 16 * 16 + row % 16) * 16
                + col % 16;
            let hi = half::f16::from_f32(v);
            let lo = half::f16::from_f32((v - hi.to_f32()) * 2048.);
            ensure!(
                hi.to_bits() == packed[at] && lo.to_bits() == packed[at + 32 * 16],
                "{name} packed element {row},{col} for {v:e}, got {:04x} {:04x}, expected {:04x} {:04x}",
                packed[at],
                packed[at + 32 * 16],
                hi.to_bits(),
                lo.to_bits()
            );
            Ok(())
        };
        let mut packed = vec![0u16; xp.size() / 2];
        xp.read(0, &mut packed)?;
        for i in 0..ROWS.next_multiple_of(64) * width {
            check(
                &packed,
                i / width,
                i % width,
                input.get(i).copied().unwrap_or(0.),
            )?;
        }
        packed.resize(wp.size() / 2, 0);
        wp.read(0, &mut packed)?;
        // The ordinary packer uses a different signed-byte conversion.
        // Its only fragment must match the leading half of the split packer.
        // SAFETY: wp has room for twice the requested number of halves.
        unsafe {
            dev.run(
                "panel_w",
                [width.div_ceil(64) as u32, COLS as u32 / 16, 1],
                256,
                Launch::args(&[weights.addr(), wp.addr()], &[width as u32, COLS as u32]),
            )?;
        }
        dev.sync()?;
        let mut plain = vec![0u16; COLS * width];
        wp.read(0, &mut plain)?;
        let (mut sq, mut err) = (0., 0.);
        for (j, row) in src.chunks_exact(bytes).enumerate() {
            let mut expanded = Vec::with_capacity(width);
            for packet in row.as_chunks::<34>().0 {
                let scale = half::f16::from_le_bytes([packet[0], packet[1]]).to_f64();
                expanded.extend(packet[2..].iter().map(|&q| f64::from(q as i8) * scale));
            }
            for (i, &v) in expanded.iter().enumerate() {
                check(&packed, j, i, v as f32)?;
                let at = (j / 16 * width + i / 16 * 16 + j % 16) * 16 + i % 16;
                ensure!(
                    plain[at] == half::f16::from_f64(v).to_bits(),
                    "{name} ordinary packed weight differs at {j},{i}"
                );
            }
            for (i, x) in input.chunks_exact(width).enumerate() {
                let dot: f64 = x
                    .iter()
                    .zip(&expanded)
                    .map(|(&v, w)| f64::from(v) * w)
                    .sum();
                let dot = if activate {
                    (16. * (dot.max(0.) / 16.).tanh()).powi(2)
                } else {
                    dot
                };
                let result = f64::from(f32::from_bits(observed[i * stride + j]));
                sq += dot * dot;
                err += (result - dot).powi(2);
            }
        }
        let relative = (err / sq).sqrt();
        ensure!(relative < 0.000004, "{name} relative L2 {relative}");
        println!("{name} split panel relative L2 {relative:.7}");
    }
    Ok(())
}

// Compare the fused GDP parameters with independent scalar-in-token
// projections, including a complete 9-token batch and every possible tail.
fn check_params(w: &Weights, dev: &Device, monitor: &mut Monitor) -> Result<()> {
    const D: usize = 3072;
    const PAD: usize = 1044;
    let a = dev.upload(w.checked("blk.0.ssm_alpha.weight", Kind::Q8, &[D, 24])?)?;
    let b = dev.upload(w.checked("blk.0.ssm_beta.weight", Kind::Q8, &[D, 72])?)?;
    let dt = dev.upload(w.checked("blk.0.ssm_dt.bias", Kind::F32, &[24])?)?;
    let rate = dev.upload(w.checked("blk.0.ssm_a.weight", Kind::F32, &[24])?)?;
    let mut seed = 1641u32;
    let x = dev.upload(
        &(0..D * PAD)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) * 4.656613e-10
            })
            .collect::<Vec<_>>(),
    )?;
    let out = dev.allocate(PAD * 96 * 4)?;
    let alpha = out.addr();
    let beta = out.addr() + (PAD * 24 * 4) as u64;
    let mut expected = vec![0u32; PAD * 96];
    let mut observed = vec![0u32; expected.len()];
    for n in 1024u32..=1032 {
        monitor.pace(dev, true)?;
        // SAFETY: PAD covers every token, even in the final partial
        // workgroup. Each projection has a separate padded destination.
        unsafe {
            dev.stream.zero(out.addr(), out.size())?;
            for (w, y, cols) in [(a.addr(), alpha, 24), (b.addr(), beta, 72)] {
                dev.run(
                    "mat8",
                    [cols / 8, n, 1],
                    256,
                    Launch::args(&[w, x.addr(), y], &[D as u32, cols, cols, 0, n]),
                )?;
            }
            dev.run(
                "delta_params",
                [n, 1, 1],
                256,
                Launch::args(&[alpha, beta, dt.addr(), rate.addr()], &[]),
            )?;
        }
        dev.sync()?;
        out.read(0, &mut expected)?;
        // SAFETY: the same inputs and padded destinations remain live.
        unsafe {
            dev.stream.zero(out.addr(), out.size())?;
            dev.run(
                "prefill_params",
                [4, n.div_ceil(9), 1],
                256,
                Launch::args(
                    &[
                        a.addr(),
                        x.addr(),
                        alpha,
                        b.addr(),
                        beta,
                        dt.addr(),
                        rate.addr(),
                    ],
                    &[0, 0, 0, 0, n],
                ),
            )?;
        }
        dev.sync()?;
        out.read(0, &mut observed)?;
        ensure!(expected == observed, "GDP parameter mismatch at {n} rows");
    }
    Ok(())
}
