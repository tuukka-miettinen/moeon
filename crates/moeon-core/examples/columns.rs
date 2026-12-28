//! Real-weight checks for the CPU/GPU column layout. The decode kernel
//! rearranges FP32 sums, so compare it numerically. The WMMA projection
//! keeps the original multiplication order and must match bit for bit.
use anyhow::{Result, ensure};
use moeon_core::{gguf::Weights, thermal::Monitor};
use moeon_hip::{Device, Launch};
use moeon_router::{EXPANDED, LATENT, PLANE, host::pack_columns};

const OFFSET: usize = 7;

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
                    0,
                    base + (expert_id(expert) * PLANE) as u64,
                    ((n - 1 - i) as u64) << 32,
                ]);
                i += 1;
            }
        }
        if bank == 0 {
            tasks.extend([[0; 3]; OFFSET]);
        }
    }
    let descriptors = dev.upload(&tasks)?;
    let groups = dev.upload(&groups)?;
    let mut seed = 0x5f715u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut input = vec![0f32; n * EXPANDED];
    let x = dev.allocate(input.len() * 4)?;
    let dst = dev.allocate(n * LATENT * 4)?;
    let scratch = dev.allocate(n * LATENT * 8 * 4)?;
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

        // One active high bit, then exactly eight active lanes, then
        // one beyond a full group. Keep the dense case for WMMA below.
        if pct == 16 {
            for (i, v) in input[..EXPANDED].iter_mut().enumerate() {
                let count = [1, 8, 9][(i / 32) % 3];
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
                    &[base, x.addr(), dst.addr(), groups.addr()],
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
    Ok(())
}
