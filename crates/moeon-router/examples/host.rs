//! CPU-only throughput of cold MXFP4 jobs with one or two tokens.
//! Set MOEON_SPARSE_EXPERTS=1 for packed columns and about 16% active rows.
use anyhow::Result;
use moeon_router::{
    EXPANDED, LATENT, PLANE, SELECT,
    host::{Job, Workers, pack_columns},
};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn main() -> Result<()> {
    let threads = std::env::args()
        .nth(1)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(4);
    let columns = std::env::var("MOEON_SPARSE_EXPERTS").as_deref() == Ok("1");
    let mut pool = Workers::new(threads)?;
    let len = 48;
    let mut w = vec![0x75u8; len * 2 * PLANE];
    let mut seed = 23u32;
    for block in w.as_chunks_mut::<17>().0 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        block[0] = 114 + (seed % 5) as u8;
        block[1..5].copy_from_slice(&seed.to_ne_bytes());
    }
    let mut input: Vec<_> = (0..4 * LATENT)
        .map(|i| (i % 29) as f32 / 64. - 0.25)
        .collect();
    if columns {
        // With nonnegative inputs, choosing the sign of a whole up row
        // gives a known, scattered pattern of exact zeros after activation.
        // Keep the exponent and both nibble magnitudes intact.
        input.iter_mut().for_each(|x| *x = x.abs());
        let mut packed = vec![0u8; PLANE];
        let mut active = 0;
        for pair in w.as_chunks_mut::<{ 2 * PLANE }>().0 {
            let (up, down) = pair.split_at_mut(PLANE);
            for row in up.as_chunks_mut::<{ PLANE / EXPANDED }>().0 {
                let keep = row[4] < 41;
                active += usize::from(keep);
                let sign = if keep { 0 } else { 0x88 };
                for block in row.as_chunks_mut::<17>().0 {
                    for b in &mut block[1..] {
                        *b = (*b & 0x77) | sign;
                    }
                }
            }
            pack_columns(down, &mut packed)?;
            down.copy_from_slice(&packed);
        }
        println!("packed columns, {active}/{} active rows", len * EXPANDED);
    }
    for count in [1, 2, 4, 8, 12, 16, 24] {
        let mut jobs = (0..count)
            .map(|i| Job {
                expert: i,
                output: i,
            })
            .collect::<Vec<_>>();
        let mut y = vec![0f32; count * LATENT];
        let mut times = vec![];
        for _ in 0..5 {
            let before = Instant::now();
            let trials = 48 / count;
            for j in 0..trials {
                for (i, p) in jobs.iter_mut().enumerate() {
                    p.expert = i + j * count;
                }
                pool.execute_with_columns(&w, columns, &input, &jobs, &mut y)?;
                black_box(&y);
            }
            times.push(before.elapsed().as_secs_f64() * 1e6 / 48.);
            std::thread::sleep(Duration::from_millis(6));
        }
        times.sort_by(|x, y| x.total_cmp(y));
        print!("{threads} workers, {count} jobs, {:.2} us/expert", times[2]);
        if !columns {
            print!(", {:.2} GB/s", 2. * PLANE as f64 / 1000. / times[2]);
        }
        println!();
    }
    // Same 24 weights, same two inputs per expert. The control orders
    // jobs by token so only the grouped run can share a weight decode.
    let mut warm = vec![0f32; 48 * LATENT];
    let mut y = warm.clone();
    let mut times = [Vec::new(), Vec::new()];
    let mut jobs = vec![
        Job {
            expert: 0,
            output: 0
        };
        48
    ];
    for run in 0..12 {
        let pairs = matches!(run % 4, 1 | 2);
        for (i, j) in jobs.iter_mut().enumerate() {
            let expert = if pairs { i / 2 } else { i % 24 };
            let t = if pairs { i % 2 } else { i / 24 };
            *j = Job {
                expert,
                output: t * SELECT,
            };
        }
        let start = Instant::now();
        for range in [0, 24] {
            for j in &mut jobs {
                j.expert += range;
            }
            pool.execute_with_columns(&w, columns, &input, &jobs, &mut y)?;
            black_box(&y);
        }
        times[pairs as usize].push(start.elapsed().as_secs_f64() * 1e6 / 96.);
        if run == 0 {
            warm.copy_from_slice(&y);
        }
        for (i, row) in y.as_chunks::<LATENT>().0.iter().enumerate() {
            let k = if pairs { i / 2 + (i % 2) * 24 } else { i };
            let expected = &warm[k * LATENT..(k + 1) * LATENT];
            assert!(
                row.iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        std::thread::sleep(Duration::from_millis(12));
    }
    for (label, mut t) in ["separate", "grouped"].into_iter().zip(times) {
        t.sort_by(f64::total_cmp);
        println!(
            "{threads} workers, 24 {label} pairs, {:.2} us/token per expert",
            (t[2] + t[3]) * 0.5
        );
    }
    Ok(())
}
