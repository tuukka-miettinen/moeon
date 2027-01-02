//! Time packing and matrix work separately against the existing WMMA path.
use anyhow::{Result, ensure};
use moeon_core::{
    gguf::{Kind, Weights},
    thermal::Monitor,
};
use moeon_hip::{Device, Launch};
fn main() -> Result<()> {
    let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let d = Device::open()?;
    let mut mon = Monitor::new(&d.info.pci)?;
    let markers = [d.timestamp()?, d.timestamp()?, d.timestamp()?];
    let mut seed = 1234567u32;
    for (name, k, n, m) in [
        ("blk.0.attn_k.weight", 3072usize, 9216usize, 2048usize),
        ("blk.3.ffn_latent_down.weight", 3072, 768, 96),
        ("blk.0.attn_k.weight", 3072, 9216, 97),
        ("blk.3.ffn_down_shexp.weight", 4096, 3072, 159),
        ("blk.3.ffn_up_shexp.weight", 3072, 4096, 160),
        ("blk.3.ffn_latent_down.weight", 3072, 768, 257),
        ("blk.0.attn_gate.weight", 3072, 1536, 319),
        ("blk.3.ffn_latent_down.weight", 3072, 768, 4096),
        ("blk.3.ffn_down_shexp.weight", 4096, 3072, 2048),
        ("blk.3.ffn_down_shexp.weight", 4096, 3072, 514),
        ("blk.0.attn_k.weight", 3072, 9216, 4096),
        ("blk.0.ffn_up.weight", 3072, 12288, 2048),
        ("blk.3.ffn_up_shexp.weight", 3072, 4096, 2049),
        ("blk.3.ffn_up_shexp.weight", 3072, 4096, 4096),
    ] {
        let weight = d.upload(w.checked(name, Kind::Q8, &[k, n])?)?;
        let x = (0..m * k)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) * 4.656613e-10
            })
            .collect::<Vec<_>>();
        let input = d.upload(&x)?;
        let dest = d.allocate(m * n * 4)?;
        let wp = d.allocate((n + 96) * k * 2)?;
        let xp = d.allocate((m + 96) * k * 2)?;
        unsafe {
            d.stream.zero(wp.addr(), wp.size())?;
            d.stream.zero(xp.addr(), xp.size())?;
        }
        let mut reference = vec![0f32; n * m];
        let mut res = vec![0f32; n * m];
        let pack = || unsafe {
            for (method, src, out, rows) in [
                ("panel_w", weight.addr(), wp.addr(), n),
                ("panel_x", input.addr(), xp.addr(), m),
            ] {
                d.run(
                    method,
                    [
                        k.div_ceil(64) as u32,
                        (rows.next_multiple_of(96) / 16) as u32,
                        1,
                    ],
                    256,
                    Launch::args(&[src, out], &[k as u32, rows as u32]),
                )?;
            }
            Ok::<_, anyhow::Error>(())
        };
        println!("m={m} k={k} n={n}");
        let mut variants = vec![
            ("tile22", 64usize, 128usize),
            ("tile12", 32usize, 128usize),
            ("tile42", 128, 128),
            ("panel22", 64, 128),
            ("panel33", 96, 192),
            ("panel24", 128, 128),
        ];
        if m.is_multiple_of(32) && n.is_multiple_of(64) {
            variants.push(("panel24_full", 128, 128));
        }
        let mut results = vec![vec![]; variants.len()];
        for round in 0..=9 {
            for step in 0..variants.len() {
                let idx = (step + round) % variants.len();
                let (name, tm, tn) = variants[idx];
                let use_panels = name.starts_with("panel");
                let run = || unsafe {
                    let (u, v) = if use_panels {
                        (wp.addr(), xp.addr())
                    } else {
                        (weight.addr(), input.addr())
                    };
                    d.run(
                        name,
                        [n.div_ceil(tn) as u32, m.div_ceil(tm) as u32, 1],
                        256,
                        Launch::args(
                            &[u, v, dest.addr()],
                            &[k as u32, n as u32, n as u32, 1, m as u32],
                        ),
                    )
                };
                if round == 0 {
                    mon.pace(&d, true)?;
                    if use_panels {
                        pack()?;
                    }
                    unsafe {
                        d.stream.zero(dest.addr(), dest.size())?;
                    }
                    run()?;
                    d.sync()?;
                    dest.read(0, &mut res)?;
                    if name == "tile22" {
                        reference.copy_from_slice(&res);
                    }
                    let wrong = res
                        .iter()
                        .zip(&reference)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    ensure!(
                        wrong == 0,
                        "{name} mismatched {wrong} values on {m}x{k}x{n}"
                    );
                    continue;
                }
                mon.pace(&d, true)?;
                markers[0].record(&d.stream)?;
                if use_panels {
                    pack()?;
                }
                markers[1].record(&d.stream)?;
                run()?;
                markers[2].record(&d.stream)?;
                d.sync()?;
                let prep = markers[1].micros_since(&markers[0])?;
                let gemm = markers[2].micros_since(&markers[1])?;
                results[idx].push((prep + gemm, prep, gemm));
            }
        }
        if name.contains("ffn_up") {
            let key = "panel_up24";
            let padded = m.next_multiple_of(32);
            let compact = d.allocate(2 * padded * n)?;
            let mut expected = vec![0u16; padded * n];
            let mut actual = vec![0u16; padded * n];
            mon.pace(&d, true)?;
            // SAFETY: dest holds the last checked FP32 activation.
            // Both packs write full tiles including the final padding.
            unsafe {
                d.run(
                    "panel_x",
                    [n.div_ceil(64) as u32, (padded / 16) as u32, 1],
                    256,
                    Launch::args(&[dest.addr(), compact.addr()], &[n as u32, m as u32]),
                )?;
            }
            d.sync()?;
            compact.read(0, &mut expected)?;
            unsafe {
                d.stream.zero(compact.addr(), compact.size())?;
                d.run(
                    key,
                    [(n / 128) as u32, m.div_ceil(128) as u32, 1],
                    256,
                    Launch::args(
                        &[wp.addr(), xp.addr(), compact.addr()],
                        &[k as u32, n as u32, n as u32, 0, m as u32],
                    ),
                )?;
            }
            d.sync()?;
            compact.read(0, &mut actual)?;
            ensure!(actual == expected, "{key} changed activations at {m} rows");
        }
        for ((name, _, _), mut times) in variants.into_iter().zip(results) {
            times.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (total, prep, gemm) = times[times.len() / 2];
            let work = (2 * m * k * n) as f32 / 1e6;
            println!(
                "{name:11} {prep:6.1} +{gemm:7.1}us   {:5.2}TF/s   all {:5.2}TF/s",
                work / gemm,
                work / total
            );
        }
    }
    Ok(())
}
