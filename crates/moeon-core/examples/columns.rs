//! Real-weight checks for the CPU/GPU column layout. The decode kernel
//! rearranges FP32 sums, so compare it numerically. The WMMA projection
//! keeps the original multiplication order and must match bit for bit.
use anyhow::{Result, ensure};
use moeon_core::{gguf::Weights, thermal::Monitor};
use moeon_hip::{Device, Launch};
use moeon_router::{EXPANDED, LATENT, PLANE, host::pack_columns};

const OFFSET: usize = 7;

// Independent double-precision dot on the original quantized rows.
fn dot(w: &[u8], x: &[f64]) -> f64 {
    let mut acc = 0.;
    const LEVELS: [f64; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    for (p, g) in w.as_chunks::<17>().0.iter().zip(x.as_chunks::<32>().0) {
        let scale = 2f64.powi(i32::from(p[0]) - 127);
        for j in 0..32 {
            let code = p[1 + j % 16] >> (4 * (j / 16));
            let level = LEVELS[usize::from(code & 7)];
            let f = level * if code & 8 == 0 { scale } else { -scale };
            acc = f.mul_add(g[j], acc);
        }
    }
    acc
}

// Follow the wave and partition reductions in the sparse GPU kernels,
// reading the untouched GGUF rows. This catches changes in addition order
// that a tolerance check against the dense kernel would miss.
fn sparse_dot(row: &[u8], x: &[f32], parts: usize) -> f32 {
    use moeon_router::quant::{LEVELS, half_scale};
    let mut total = 0.0f32;
    for part in 0..parts {
        let mut tile = 0.0f32;
        for wave in 0..8 {
            let mut partial = 0.0f32;
            for k in (8 * part + wave..EXPANDED / 32).step_by(8 * parts) {
                let packet = &row[17 * k..][..17];
                let mut dot = 0.0f32;
                for (i, &value) in x[k * 32..][..32].iter().enumerate() {
                    if value != 0.0 {
                        let byte = packet[1 + i % 16] >> (i / 16 * 4);
                        dot = f32::from(LEVELS[usize::from(byte & 15)]).mul_add(value, dot);
                    }
                }
                partial = dot.mul_add(half_scale(packet[0]), partial);
            }
            tile += partial;
        }
        total += tile;
    }
    total
}

fn main() -> Result<()> {
    let weights = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;
    // Cover every tail length, two pairs sharing weights, a full pair
    // of different experts and an unpaired final group in the stripe.
    let widths: [usize; 71] = std::array::from_fn(|i| (i + 1).min(64));
    let expert_id = |i: usize| match i {
        64 | 65 => 63,
        66 => 61,
        67..=70 => 62,
        _ => i,
    };
    let n: usize = widths.iter().sum();
    let raw = &weights.data("blk.3.ffn_down_exps.weight")?[..PLANE * 64];
    let rows = dev.upload(raw)?;
    let up_raw = &weights.data("blk.3.ffn_up_exps.weight")?[..PLANE * 64];
    let up = dev.upload(up_raw)?;
    let input_id = |i: usize| (i * 11 + 23) % n;
    let mut packed = vec![0u8; raw.len()];
    for (a, b) in raw
        .as_chunks::<PLANE>()
        .0
        .iter()
        .zip(packed.as_chunks_mut::<PLANE>().0.iter_mut())
    {
        pack_columns(a, b)?;
    }
    let columns = dev.upload(&packed)?;
    let mut tasks = vec![[0u64; 3]; OFFSET];
    let mut groups = Vec::new();
    for (bank, base) in [rows.addr(), columns.addr()].into_iter().enumerate() {
        let mut i = 0;
        for (expert, count) in widths.into_iter().enumerate() {
            if bank == 0 {
                groups.push([(i + OFFSET) as u32, count as u32]);
            }
            for _ in 0..count {
                // Both kernels must honor noncontiguous result ranks.
                tasks.push([
                    up.addr() + (expert_id(expert) * PLANE) as u64,
                    base + (expert_id(expert) * PLANE) as u64,
                    (((n - 1 - i) as u64) << 32) | input_id(i) as u64,
                ]);
                i += 1;
            }
        }
        if bank == 0 {
            tasks.extend([[0; 3]; OFFSET]);
        }
    }
    let descriptors = dev.upload(&tasks)?;
    let table = dev.upload(&groups)?;
    let mut seed = 0x5f715u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut input = vec![0f32; n * EXPANDED];
    let x = dev.allocate(input.len() * 4)?;
    let dst = dev.allocate(n * LATENT * 4)?;
    let scratch = dev.allocate(n * LATENT * 8 * 4)?;
    let flags = dev.upload(&[0_u32; 1024])?;
    let mut reference = vec![0f32; n * LATENT];
    let mut out = reference.clone();
    for pct in [0, 1, 16, 50, 100] {
        for v in &mut input {
            *v = if next() % 100 < pct {
                (next() >> 8) as f32 / 16777216.
            } else {
                0.
            };
        }

        // Include bit 31 and both sides of each read-ahead boundary.
        // Packets 64 apart should often exhaust their masks separately.
        if pct == 16 {
            let counts = [0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32];
            for (i, v) in input[..EXPANDED].iter_mut().enumerate() {
                let count = counts[(i / 32) % counts.len()];
                *v = if i % 32 >= 32 - count { 0.25 } else { 0.0 };
            }
        }
        x.write(0, &input)?;
        for (kernel, grid) in [("fast_down", 96), ("column_parts", 48), ("column_down", 6)] {
            monitor.pace(&dev, true)?;
            let id = usize::from(kernel != "fast_down");
            let list = descriptors.addr() + ((id * (n + OFFSET) + OFFSET) * 24) as u64;
            let split = kernel == "column_parts";
            let dest = if split { scratch.addr() } else { dst.addr() };
            // SAFETY: n valid descriptors point at complete expert planes.
            // Each writes either eight private partials or one unique rank.
            unsafe {
                dev.stream.zero(dst.addr(), dst.size())?;
                dev.run(
                    kernel,
                    [grid, n as u32, 1],
                    256,
                    Launch::args(&[list, x.addr(), dest], &[]),
                )?;
                if split {
                    dev.run(
                        "column_sum",
                        [3, n as u32, 1],
                        256,
                        Launch::args(&[scratch.addr(), dst.addr(), list], &[]),
                    )?;
                }
            }
            dev.sync()?;
            dst.read(0, &mut out)?;
            if id == 0 {
                ensure!(out.iter().all(|v| v.is_finite()));
                reference.copy_from_slice(&out);
                continue;
            }

            if split {
                // Compare every fused result with the separate reduction.
                // The first descriptors write the last ranks in reverse order.
                for jobs in [170, 1, 25, 80] {
                    monitor.pace(&dev, true)?;
                    let start = (n - jobs) * LATENT;
                    let mut fused = vec![f32::NAN; jobs * LATENT];
                    dst.write(4 * start, &fused)?;
                    // SAFETY: jobs <= n. Each job uses eight partials per
                    // output and six counters, at most 1,020 of 1,024.
                    unsafe {
                        dev.run(
                            "column_parts_sum",
                            [48, jobs as u32, 1],
                            256,
                            Launch::args(
                                &[list, x.addr(), scratch.addr(), dst.addr(), flags.addr()],
                                &[],
                            ),
                        )?;
                    }
                    dev.sync()?;
                    dst.read(4 * start, &mut fused)?;
                    ensure!(
                        fused
                            .iter()
                            .zip(&out[start..])
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "fused sum changed at {pct}% active with {jobs} jobs"
                    );
                    let mut counters = [0_u32; 1024];
                    flags.read(0, &mut counters)?;
                    ensure!(counters == [0; 1024], "fused sum left stale counters");
                }
            }

            // The last four groups use the same expert for 256 rows.
            // Start one group earlier to cross a change in expert, then
            // cover paired prefixes and the unpaired suffix in one launch.
            if !split {
                let jobs = 5 * 64;
                let start = n - jobs;
                let mut paired = vec![f32::NAN; jobs * LATENT];
                for pairs in [1, 31, 32, 33, 127, 159, 160] {
                    dst.write(0, &paired)?;
                    // SAFETY: all groups have even length. Each pair reads
                    // two rows of one expert. These descriptors write the
                    // first jobs output ranks in reverse order.
                    unsafe {
                        dev.run(
                            "column_paired_down",
                            [6, (jobs - pairs) as u32, 1],
                            256,
                            Launch::args(
                                &[
                                    list + (start * 24) as u64,
                                    x.addr() + (start * EXPANDED * 4) as u64,
                                    dst.addr(),
                                ],
                                &[pairs as u32],
                            ),
                        )?;
                    }
                    dev.sync()?;
                    dst.read(0, &mut paired)?;
                    ensure!(
                        paired
                            .iter()
                            .zip(&out)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "paired down changed at {pct}% active with {pairs} pairs"
                    );
                    paired.fill(f32::NAN);
                }
            }

            let mut first = 0;
            for (expert, &width) in widths.iter().enumerate() {
                for r in [0, 7, 8, 15, 127, 128, LATENT - 1] {
                    let start = expert_id(expert) * PLANE + r * (PLANE / LATENT);
                    let row = &raw[start..][..PLANE / LATENT];
                    let expected = sparse_dot(
                        row,
                        &input[first * EXPANDED..][..EXPANDED],
                        if split { 8 } else { 1 },
                    );
                    let actual = out[(n - 1 - first) * LATENT + r];
                    ensure!(
                        expected.to_bits() == actual.to_bits(),
                        "{kernel} expert {expert} row {r}: {actual} vs {expected}"
                    );
                }
                first += width;
            }
            let mut max_error = 0f64;
            for (a, b) in reference
                .as_chunks::<LATENT>()
                .0
                .iter()
                .zip(out.as_chunks::<LATENT>().0)
            {
                let error: f64 = a
                    .iter()
                    .zip(b)
                    .map(|(&x, &y)| f64::from(x - y).powi(2))
                    .sum();
                let signal: f64 = a.iter().map(|&v| f64::from(v).powi(2)).sum();
                let delta = (error / signal.max(1e-20)).sqrt();
                ensure!(delta < 2e-6, "{kernel} relative error {delta}");
                max_error = max_error.max(delta);
            }
            println!("{kernel} {pct}% active, maximum relative error {max_error:.2e}");
        }
    }
    let halves: Vec<u16> = input
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect();
    x.write(0, &halves)?;
    for (id, (key, grid, threads)) in [("staged_down", 3, 256), ("column_prefill", 6, 128)]
        .into_iter()
        .enumerate()
    {
        monitor.pace(&dev, true)?;
        let base = descriptors.addr() + (id * (n + OFFSET) * 24) as u64;
        // SAFETY: all groups fit in the activation buffer and exactly
        // partition n output rows, in panels of at most 64 tokens.
        unsafe {
            dev.stream.zero(dst.addr(), dst.size())?;
            dev.run(
                key,
                [grid, widths.len() as u32, 1],
                threads,
                Launch::args(
                    &[base, x.addr(), dst.addr(), table.addr()],
                    &[OFFSET as u32, widths.len() as u32],
                ),
            )?;
        }
        dev.sync()?;
        dst.read(0, &mut out)?;
        if id == 0 {
            ensure!(out.iter().all(|v| v.is_finite()) && out.iter().any(|&v| v != 0.));
            reference.copy_from_slice(&out);
        } else {
            ensure!(
                out.iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "WMMA scores changed"
            );
        }
    }
    println!("{} panels and {n} rows matched bit for bit", widths.len());

    let mut seed = 0x5f715u32;
    let latent_input: Vec<_> = (0..n * LATENT)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 8388608. - 1.
        })
        .collect();
    let latent = dev.upload(&latent_input)?;
    // Reuse scratch for the input gather and x for expanded activations.
    // Two half fragments occupy the same space as one FP32 element.
    let mut accurate = Vec::new();
    let mut legacy = Vec::new();
    for pass in 0..10 {
        // Compare standard panels and compensated panels using
        // identical inputs. Repeat the column layout to detect drift.
        let old = pass == 0;
        let col = pass != 1;
        let base = descriptors.addr() + if col { ((n + OFFSET) * 24) as u64 } else { 0 };
        let spec = &[OFFSET as u32, widths.len() as u32];
        monitor.pace(&dev, true)?;
        // SAFETY: descriptors cover n inputs and output ranks. The
        // latent and expanded rows each fit an FP16 pair per element.
        // The last group and the padded leading task offsets stay in bounds.
        unsafe {
            dev.stream.zero(dst.addr(), dst.size())?;
            dev.run(
                if old {
                    "pack_expert"
                } else {
                    "pack_expert_split"
                },
                [8, widths.len() as u32, 1],
                256,
                Launch::args(&[base, latent.addr(), scratch.addr(), table.addr()], spec),
            )?;
            dev.run(
                if old { "staged_up" } else { "staged_split_up" },
                [16, widths.len() as u32, 1],
                256,
                Launch::args(&[base, scratch.addr(), x.addr(), table.addr()], spec),
            )?;
            dev.run(
                if old {
                    "column_prefill"
                } else if col {
                    "column_split"
                } else {
                    "staged_split_down"
                },
                [if col { 6 } else { 3 }, widths.len() as u32, 1],
                if col { 128 } else { 256 },
                Launch::args(&[base, x.addr(), dst.addr(), table.addr()], spec),
            )?;
        }
        dev.sync()?;
        dst.read(0, &mut out)?;
        ensure!(
            out.as_chunks::<LATENT>()
                .0
                .iter()
                .all(|s| s.iter().all(|v| v.is_finite()) && s.iter().any(|&v| v != 0.))
        );
        if old {
            legacy.clone_from(&out);
        } else if !col {
            accurate.clone_from(&out);
        } else {
            let bad = out
                .iter()
                .zip(&accurate)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            ensure!(bad == 0, "pass {pass} {bad} differences");
        }
    }
    println!(
        "{} panels, {n} token rows, all {} output values bit-exact across layouts and 8 repeats",
        widths.len(),
        accurate.len()
    );
    // Evaluate the last real row of every group with FP64 weights,
    // inputs, activation and both matrix products.
    let mut errs = [0.; 2];
    let mut mag = 0.;
    let mut improved = 0;
    for (expert, &[first, count]) in groups.iter().enumerate() {
        let i = first as usize - OFFSET + count as usize - 1;
        let row: Vec<f64> = latent_input[input_id(i) * LATENT..][..LATENT]
            .iter()
            .map(|&x| x as f64)
            .collect();
        let start = expert_id(expert) * PLANE;
        let u = &up_raw[start..start + PLANE];
        let d = &raw[start..start + PLANE];
        let expanded: Vec<f64> = u
            .as_chunks::<{ LATENT / 32 * 17 }>()
            .0
            .iter()
            .map(|r| (16. * (dot(r, &row).max(0.) / 16.).tanh()).powi(2))
            .collect();
        let mut totals = [0.0; 2];
        for (j, w) in d.as_chunks::<{ EXPANDED / 32 * 17 }>().0.iter().enumerate() {
            let v = dot(w, &expanded);
            let off = (n - 1 - i) * LATENT + j;
            mag += v * v;
            for (p, buf) in [&legacy, &accurate].into_iter().enumerate() {
                totals[p] += (buf[off] as f64 - v).powi(2);
            }
        }
        improved += usize::from(totals[1] < totals[0]);
        for k in 0..2 {
            errs[k] += totals[k];
        }
    }
    println!(
        "direct FP64 relative L2 ordinary {:.7e}, split {:.7e}, better rows {}/{}",
        (errs[0] / mag).sqrt(),
        (errs[1] / mag).sqrt(),
        improved,
        widths.len()
    );
    ensure!(
        (errs[1] / mag).sqrt() < 1e-5 && errs[1] < errs[0] * 0.1 && improved == widths.len(),
        "inaccurate split expert output"
    );
    Ok(())
}
