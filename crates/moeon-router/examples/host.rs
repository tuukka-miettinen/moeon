//! CPU-only throughput of cold, single-token MXFP4 jobs.
use anyhow::Result;
use moeon_router::{
    LATENT, PLANE,
    host::{Job, Workers},
};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn main() -> Result<()> {
    let threads = std::env::args()
        .nth(1)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(4);
    let mut pool = Workers::new(threads)?;
    let len = 48;
    let mut w = vec![0x75u8; len * 2 * PLANE];
    let mut seed = 23u32;
    for block in w.as_chunks_mut::<17>().0 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        block[0] = 114 + (seed % 5) as u8;
        block[1..5].copy_from_slice(&seed.to_ne_bytes());
    }
    let input: Vec<_> = (0..4 * LATENT)
        .map(|i| (i % 29) as f32 / 64. - 0.25)
        .collect();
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
                pool.execute(&w, &input, &jobs, &mut y)?;
                black_box(&y);
            }
            times.push(before.elapsed().as_secs_f64() * 1e6 / 48.);
            std::thread::sleep(Duration::from_millis(6));
        }
        times.sort_by(|x, y| x.total_cmp(y));
        println!(
            "{threads} workers, {count} jobs, {:.2} us/expert, {:.2} GB/s",
            times[2],
            2. * PLANE as f64 / 1000. / times[2]
        );
    }
    Ok(())
}
