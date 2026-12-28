//! Measure the router and latent projection using twelve routed blocks.
//! Run with an idle GPU. The buffered inputs, scores, selected experts
//! and normalized routing weights are checked bit for bit before timing.
use anyhow::{Result, ensure};
use moeon_core::{
    gguf::{Kind, Weights},
    thermal::Monitor,
};
use moeon_hip::{Device, Launch};
fn main() -> Result<()> {
    let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let d = Device::open()?;
    let mut m = Monitor::new(&d.info.pci)?;
    let (a, b) = (d.timestamp()?, d.timestamp()?);
    let mut weights = vec![];
    for block in [3usize, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17] {
        let gate = d.upload(w.checked(
            &format!("blk.{block}.ffn_gate_inp.weight"),
            Kind::F32,
            &[3072, 512],
        )?)?;
        let bias =
            d.upload(w.checked(&format!("blk.{block}.exp_probs_b.bias"), Kind::F32, &[512])?)?;
        let shrink = d.upload(w.checked(
            &format!("blk.{block}.ffn_latent_down.weight"),
            Kind::Q8,
            &[3072, 768],
        )?)?;
        weights.push((gate, bias, shrink));
    }
    let mut seed = 1234567u32;
    let gate_out = d.allocate(8 * 512 * 4)?;
    let low = d.allocate(8 * 768 * 4)?;
    let routes = d.mapped(8 * 10 * 8)?;
    let saved = d.mapped(8 * 768 * 4)?;
    let x = (0..8 * 3072)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) * 4.656613e-10
        })
        .collect::<Vec<_>>();
    let input = d.upload(&x)?;
    let packs = [
        "pack1", "pack2", "pack3", "duo4", "duo5", "duo6", "duo7", "duo8",
    ];
    let keys = [
        "twin1", "twin2", "twin3", "twin4", "twin5", "twin6", "twin7", "twin8",
    ];
    for rows in 1usize..=8 {
        let n = rows as u32;
        let run = |id: usize, i: usize| -> Result<()> {
            let (gate, bias, q) = &weights[i];
            let regular = id < 2;
            // SAFETY: all addresses live through synchronization. Each
            // weight set has 512 gate rows, 768 latent rows and 512 biases.
            // The host mappings reserve ten results and 768 floats per token.
            unsafe {
                if regular {
                    if n >= 8 {
                        d.run(
                            "gate4x4",
                            [16, n.div_ceil(4), 1],
                            256,
                            Launch::args(&[gate.addr(), input.addr(), gate_out.addr()], &[n]),
                        )?;
                    } else {
                        d.run(
                            "mat32",
                            [64, n, 1],
                            256,
                            Launch::args(
                                &[gate.addr(), input.addr(), gate_out.addr()],
                                &[3072, 512, 512, 0],
                            ),
                        )?;
                    }
                    if id == 0 {
                        d.run(
                            "routes",
                            [n, 1, 1],
                            256,
                            Launch::args(&[gate_out.addr(), bias.addr(), routes.addr()], &[]),
                        )?;
                    }
                    d.run(
                        packs[rows - 1],
                        [if n >= 4 { 48 } else { 96 }, 1, 1],
                        256,
                        Launch::args(
                            &[q.addr(), input.addr(), low.addr()],
                            &[3072, 768, 768, 0, n],
                        ),
                    )?;
                } else {
                    let groups = if n == 2 || n >= 7 { 224 } else { 160 };
                    d.run(
                        keys[rows - 1],
                        [groups, 1, 1],
                        256,
                        Launch::args(
                            &[
                                gate.addr(),
                                input.addr(),
                                gate_out.addr(),
                                q.addr(),
                                low.addr(),
                            ],
                            &[],
                        ),
                    )?;
                }
                if id == 0 {
                    d.run(
                        "save_latent",
                        [n, 1, 1],
                        256,
                        Launch::args(&[low.addr(), saved.addr()], &[]),
                    )?;
                } else {
                    d.run(
                        if id == 3 {
                            "route_input_wave"
                        } else {
                            "route_input"
                        },
                        [n * 2, 1, 1],
                        256,
                        Launch::args(
                            &[
                                gate_out.addr(),
                                bias.addr(),
                                routes.addr(),
                                low.addr(),
                                saved.addr(),
                            ],
                            &[n],
                        ),
                    )?;
                }
            }
            Ok(())
        };
        let count = 4;
        for i in 0..weights.len() {
            let mut baseline = vec![];
            for id in 0..count {
                m.pace(&d, true)?;
                // SAFETY: all prior work completed. Clear exactly the active
                // rows to detect missing writes in the following launch.
                unsafe {
                    d.stream.zero(gate_out.addr(), rows * 512 * 4)?;
                    d.stream.zero(low.addr(), rows * 768 * 4)?;
                    std::ptr::write_bytes(routes.cpu(), 0, rows * 10 * 8);
                    std::ptr::write_bytes(saved.cpu(), 0, rows * 768 * 4);
                }
                run(id, i)?;
                d.sync()?;
                let mut out = vec![0u32; rows * (512 + 768)];
                gate_out.read(0, &mut out[..rows * 512])?;
                low.read(0, &mut out[rows * 512..])?;
                // SAFETY: both initialized host views are read between
                // completion of this launch and submission of any further work.
                let cp =
                    unsafe { std::slice::from_raw_parts(saved.cpu().cast::<u32>(), rows * 768) };
                ensure!(cp == &out[rows * 512..], "mismatched latent copy");
                out.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(routes.cpu().cast::<u32>(), rows * 20)
                });
                if id == 0 {
                    baseline = out;
                } else {
                    let diffs = out
                        .iter()
                        .zip(&baseline)
                        .enumerate()
                        .filter(|(_, (x, y))| x != y)
                        .map(|p| p.0)
                        .take(4)
                        .collect::<Vec<_>>();
                    ensure!(
                        diffs.is_empty(),
                        "diffs in {rows} rows variant {id} at {diffs:?}"
                    );
                }
            }
        }
        // Deliberate ties include all 512 experts, two equal values
        // inside one lane, every lane boundary and both ends of a row.
        if rows == 8 {
            let zero = d.upload(&[0.0f32; 512])?;
            let logits = (0..rows * 512)
                .map(|idx| {
                    let i = idx % 512;
                    let chosen = match idx / 512 {
                        0 => false,
                        1 => i < 16,
                        2 => i >= 496,
                        3 => i.is_multiple_of(16),
                        4 => i % 16 == 15,
                        5 => i % 16 < 2,
                        6 => i % 3 == 2,
                        _ => i.is_multiple_of(19),
                    };
                    if chosen { 1.0f32 } else { 0.0 }
                })
                .collect::<Vec<_>>();
            let equal = d.upload(&logits)?;
            let mut reference = Vec::new();
            for key in ["routes", "routes_wave"] {
                // SAFETY: eight rows of 512 logits and one bias vector
                // remain live until sync. Each row emits ten id/weight pairs.
                unsafe {
                    std::ptr::write_bytes(routes.cpu(), 0, rows * 10 * 8);
                    d.run(
                        key,
                        [n, 1, 1],
                        if key == "routes_wave" { 32 } else { 256 },
                        Launch::args(&[equal.addr(), zero.addr(), routes.addr()], &[]),
                    )?;
                }
                d.sync()?;
                // SAFETY: the writer above completed before this read.
                let pairs =
                    unsafe { std::slice::from_raw_parts(routes.cpu().cast::<u32>(), rows * 20) };
                for (i, row) in pairs.as_chunks::<20>().0.iter().enumerate() {
                    let mut order: Vec<_> = (0..512).collect();
                    order.sort_by(|&a, &b| logits[i * 512 + b].total_cmp(&logits[i * 512 + a]));
                    for (&id, pair) in order.iter().zip(row.as_chunks::<2>().0.iter()) {
                        ensure!(
                            pair[0] == id as u32,
                            "{key} returned the wrong expert in row {i}"
                        );
                    }
                }
                if key == "routes" {
                    reference.extend_from_slice(pairs);
                } else {
                    ensure!(
                        reference == pairs,
                        "the wave reduction changed weights on ties"
                    );
                }
            }
        }
        let mut times = vec![Vec::<f32>::new(); count];
        for trial in 0..21 {
            for index in 0..count {
                let id = (trial + index) % count;
                m.pace(&d, true)?;
                a.record(&d.stream)?;
                for i in 0..weights.len() {
                    run(id, i)?;
                }
                b.record(&d.stream)?;
                d.sync()?;
                times[id].push(b.micros_since(&a)? / weights.len() as f32);
            }
        }
        let mut median = vec![];
        for v in times.iter_mut() {
            v.sort_by(f32::total_cmp);
            median.push(v[v.len() / 2]);
        }
        println!(
            "{rows} rows, µs separate={:.2} combined_output={:.2} combined_both={:.2} wave={:.2}",
            median[0], median[1], median[2], median[3]
        );
    }
    Ok(())
}
