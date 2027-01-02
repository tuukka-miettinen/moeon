//! Check short GDP, MQA, FFN, and vocabulary projections on real Q8 weights.
use anyhow::{Result, ensure};
use moeon_core::{
    gguf::{Kind, Weights},
    thermal::Monitor,
};
use moeon_hip::{Buffer, Device, Launch};
use std::time::Instant;

fn check_short(dev: &Device, w: &Weights, x: &Buffer, monitor: &mut Monitor) -> Result<()> {
    let matrix = |name, width, height| {
        dev.upload(w.checked(&format!("blk.3.{name}.weight"), Kind::Q8, &[width, height])?)
    };
    let q = matrix("attn_q", 3072, 4096)?;
    let k = matrix("attn_k", 3072, 256)?;
    let v = matrix("attn_v", 3072, 256)?;
    let idx = matrix("indexer.attn_k", 3072, 128)?;
    let proj = matrix("indexer.proj", 3072, 4)?;
    let up = matrix("ffn_up_shexp", 3072, 4096)?;
    let down = matrix("ffn_down_shexp", 4096, 3072)?;
    let keys = [
        ("mqa_proj1", "q8_r1_1", "duo1"),
        ("mqa_proj2", "q8_r1_2", "duo2"),
        ("mqa_proj3", "q8_r1_3", "duo3"),
        ("mqa_proj4", "q8_r1_4", "duo4"),
    ];
    for (i, (mqa, expand, reduce)) in keys.into_iter().enumerate() {
        let rows = i + 1;
        let words = rows * (4740 + 4096 + 3072);
        let reference = dev.allocate(4 * words)?;
        let actual = dev.allocate(4 * words)?;
        let at = |offset: usize| actual.addr() + (4 * rows * offset) as u64;
        monitor.pace(dev, true)?;
        ensure!(x.size() >= 4 * rows * 4096);
        // SAFETY: Each output has a disjoint region of rows * height
        // words. The same random input supplies both FFN widths.
        unsafe {
            dev.stream.zero(actual.addr(), actual.size())?;
            dev.run(
                mqa,
                [593, 1, 1],
                256,
                Launch::args(
                    &[
                        q.addr(),
                        x.addr(),
                        k.addr(),
                        v.addr(),
                        idx.addr(),
                        proj.addr(),
                        at(0),
                        at(4096),
                        at(4352),
                        at(4608),
                        at(4736),
                    ],
                    &[4, 0, 0, 0, rows as u32],
                ),
            )?;
            let mut offset = 0;
            for (matrix, width, height, activation) in [
                (&q, 3072, 4096, 0),
                (&k, 3072, 256, 0),
                (&v, 3072, 256, 0),
                (&idx, 3072, 128, 0),
                (&proj, 3072, 4, 0),
                (&up, 3072, 4096, 1),
                (&down, 4096, 3072, 0),
            ] {
                let shape = [width, height, height, activation, rows as u32];
                let args = |p| Launch::args(&[matrix.addr(), x.addr(), p], &shape);
                let dst = reference.addr() + (4 * rows * offset) as u64;
                dev.run("mat8", [height.div_ceil(8), rows as u32, 1], 256, args(dst))?;
                if activation != 0 {
                    dev.run(expand, [height / 8, 1, 1], 256, args(at(offset)))?;
                } else if width == 4096 {
                    dev.run(reduce, [height / 16, 1, 1], 256, args(at(offset)))?;
                }
                offset += height as usize;
            }
        }
        dev.sync()?;
        let mut a = vec![0u32; words];
        let mut b = a.clone();
        actual.read(0, &mut a)?;
        reference.read(0, &mut b)?;
        if let Some(pos) = a.iter().zip(b).position(|(&a, b)| a != b) {
            anyhow::bail!("short projections differ at word {pos}, {rows} rows");
        }
        println!("MQA and shared FFN match {words} words at {rows} rows");
    }
    Ok(())
}

// Compare the staged kernels against the four-input kernel that reads
// activations directly.
fn check_head(dev: &Device, w: &Weights, x: &Buffer, monitor: &mut Monitor) -> Result<()> {
    const VOCAB: usize = 262144;
    let weights = dev.upload(w.checked("output.weight", Kind::Q8, &[3072, VOCAB])?)?;
    let logits = dev.allocate(4 * VOCAB * 4)?;
    ensure!(x.size() >= 4 * 3072 * 4);
    let mut reference = vec![0_u32; 4 * VOCAB];
    let mut actual = vec![0_u32; 3 * VOCAB];
    let blank = vec![f32::NAN; 4 * VOCAB];
    // SAFETY: head_pack reorders each checked Q8 row in place. Four
    // complete rows of input and output are available for every launch.
    unsafe {
        dev.run(
            "head_pack",
            [VOCAB as u32, 1, 1],
            256,
            Launch::args(&[weights.addr()], &[]),
        )?;
    }
    for (name, n, rows) in [
        ("head4", 4, 16),
        ("head1", 1, 8),
        ("head2", 2, 8),
        ("head3", 3, 8),
    ] {
        monitor.pace(dev, true)?;
        logits.write(0, &blank[..n * VOCAB])?;
        // SAFETY: head4 writes 16 rows per group, the narrow kernels
        // write eight. The checked buffers cover all n inputs.
        unsafe {
            dev.run(
                name,
                [(VOCAB / rows) as u32, 1, 1],
                256,
                Launch::args(
                    &[weights.addr(), x.addr(), logits.addr()],
                    &[3072, VOCAB as u32, VOCAB as u32, 0, n as u32],
                ),
            )?;
        }
        dev.sync()?;
        if n == 4 {
            logits.read(0, &mut reference)?;
            ensure!(
                reference
                    .iter()
                    .all(|&bits| f32::from_bits(bits).is_finite())
            );
        } else {
            logits.read(0, &mut actual[..n * VOCAB])?;
            ensure!(
                actual[..n * VOCAB] == reference[..n * VOCAB],
                "{name} differs from head4"
            );
        }
    }
    println!("Narrow vocabulary projections matched");
    Ok(())
}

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
    check_short(&dev, &w, &x, &mut monitor)?;
    check_head(&dev, &w, &x, &mut monitor)?;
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
