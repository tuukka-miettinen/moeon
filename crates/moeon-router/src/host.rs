//! Optional CPU execution of cold expert routes. All weights stay in
//! MXFP4. SIMD accumulates float dot products in a different order than
//! HIP, so CPU dispatch is opt-in and checked separately against a scalar
//! implementation. No worker holds a device handle or pointer.
use super::{EXPANDED, LATENT, PLANE, SELECT, activate, quant};
use anyhow::{Result, ensure};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub expert: usize,
    /// Position in the token-major, rank-minor result array.
    pub output: usize,
}

#[cfg(target_arch = "x86_64")]
// The complete E8M0 scale map fits in one KiB for a broadcast load.
const SCALE: [f32; 256] = {
    let mut table = [0f32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = quant::half_scale(i as u8);
        i += 1;
    }
    table
};

#[cfg(target_arch = "x86_64")]
mod columns;
#[cfg(target_arch = "x86_64")]
pub use columns::pack_columns;
#[cfg(not(target_arch = "x86_64"))]
pub fn pack_columns(_: &[u8], _: &mut [u8]) -> Result<()> {
    anyhow::bail!("sparse columns require AVX2, FMA and F16C")
}

pub struct Workers {
    pool: rayon::ThreadPool,
    mid: Vec<f32>,
}

impl Workers {
    pub fn new(threads: usize) -> Result<Self> {
        ensure!(quant::fast_cpu(), "host offload needs AVX2, FMA and F16C");
        ensure!((1..=16).contains(&threads), "expected 1 to 16 host workers");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("moeon-expert-{i}"))
            .build()?;
        Ok(Self {
            pool,
            mid: Vec::new(),
        })
    }

    /// Divide a single expert among the workers even if a layer has only
    /// one cold route. Input is indexed by token, output by job.
    pub fn execute(
        &mut self,
        weights: &[u8],
        x: &[f32],
        jobs: &[Job],
        output: &mut [f32],
    ) -> Result<()> {
        self.execute_with_columns(weights, false, x, jobs, output)
    }
    /// With columns enabled, the input must contain unmodified first
    /// projections paired with down projections from pack_columns.
    pub fn execute_with_columns(
        &mut self,
        weights: &[u8],
        columns: bool,
        x: &[f32],
        jobs: &[Job],
        output: &mut [f32],
    ) -> Result<()> {
        ensure!(
            !columns || cfg!(target_arch = "x86_64"),
            "invalid sparse worker architecture"
        );
        let w = weights.as_chunks::<{ 2 * PLANE }>().0;
        let inputs = x.as_chunks::<LATENT>().0;
        ensure!(
            jobs.len() == output.len() / LATENT
                && output.len().is_multiple_of(LATENT)
                && jobs
                    .iter()
                    .all(|j| j.expert < w.len() && j.output / SELECT < inputs.len()),
            "host job exceeds input, weight or result allocation"
        );
        if jobs.is_empty() {
            return Ok(());
        }

        // Large batches may start with a run of pairs. Split these
        // between workers by expert. The output rank stays in job order.
        let paired = if !columns && jobs.len() >= 16 {
            jobs.as_chunks::<2>()
                .0
                .iter()
                .take_while(|j| j[0].expert == j[1].expert)
                .count()
                * 2
        } else {
            0
        };
        let (pairs, jobs) = jobs.split_at(paired);
        let (both, output) = output.split_at_mut(paired * LATENT);
        self.mid.resize(jobs.len() * EXPANDED, 0.);
        let mid = &mut self.mid;
        self.pool.install(|| {
            if !pairs.is_empty() {
                pairs
                    .par_chunks_exact(2)
                    .zip(both.par_chunks_exact_mut(2 * LATENT))
                    .for_each(|(j, y)| {
                        let p = &w[j[0].expert];
                        let x = [
                            &inputs[j[0].output / SELECT][..],
                            &inputs[j[1].output / SELECT][..],
                        ];
                        let mut a = [0f32; 2 * EXPANDED];
                        product::<LATENT, true, 2>(&p[..PLANE], x, &mut a);
                        product::<EXPANDED, false, 2>(
                            &p[PLANE..],
                            [&a[..EXPANDED], &a[EXPANDED..]],
                            y,
                        );
                    });
            }
            // Schedule a whole first projection per job when there is
            // enough work for every thread. Nearby rows using the same
            // sparse expert can share decoding of the MXFP4 packets.
            #[cfg(target_arch = "x86_64")]
            if columns && inputs.len() >= 64 && jobs.len() >= 16 {
                grouped_up(w, inputs, jobs, mid);
                return columns::apply(weights, jobs, mid, output);
            }
            const UP: usize = 64;
            const DOWN: usize = 32;
            mid.par_chunks_mut(UP).enumerate().for_each(|(i, dst)| {
                let job = jobs[i / (EXPANDED / UP)];
                let off = (i * UP % EXPANDED) * (PLANE / EXPANDED);
                let src = &w[job.expert][off..off + UP * (PLANE / EXPANDED)];
                product::<LATENT, true, 1>(src, [&inputs[job.output / SELECT][..]], dst);
            });
            #[cfg(target_arch = "x86_64")]
            if columns {
                return columns::apply(weights, jobs, mid, output);
            }
            output
                .par_chunks_mut(DOWN)
                .enumerate()
                .for_each(|(i, dst)| {
                    let j = i / (LATENT / DOWN);
                    let off = PLANE + (i * DOWN % LATENT) * (PLANE / LATENT);
                    let src = &w[jobs[j].expert][off..off + DOWN * (PLANE / LATENT)];
                    product::<EXPANDED, false, 1>(
                        src,
                        [&mid[j * EXPANDED..(j + 1) * EXPANDED]],
                        dst,
                    );
                });
        });
        Ok(())
    }
}

#[cfg(target_arch = "x86_64")]
fn grouped_up(
    weights: &[[u8; 2 * PLANE]],
    inputs: &[[f32; LATENT]],
    jobs: &[Job],
    mid: &mut [f32],
) {
    // Split destinations on the scheduling thread. Each worker receives
    // disjoint storage for up to four outputs, in the original job order.
    let mut groups = Vec::with_capacity(jobs.len());
    let mut rest = mid;
    let mut left = jobs;
    while let Some(first) = left.first() {
        let n = left
            .iter()
            .take(4)
            .take_while(|j| j.expert == first.expert)
            .count();
        let (dst, tail) = rest.split_at_mut(n * EXPANDED);
        groups.push((&left[..n], dst));
        left = &left[n..];
        rest = tail;
    }
    groups.into_par_iter().for_each(|(batch, dst)| {
        let plane = &weights[batch[0].expert][..PLANE];
        let input = |i: usize| &inputs[batch[i].output / SELECT][..];
        match batch.len() {
            1 => product::<LATENT, true, 1>(plane, [input(0)], dst),
            2 => product::<LATENT, true, 2>(plane, [input(0), input(1)], dst),
            3 => product::<LATENT, true, 3>(plane, [input(0), input(1), input(2)], dst),
            4 => product::<LATENT, true, 4>(plane, [input(0), input(1), input(2), input(3)], dst),
            _ => unreachable!(),
        }
    });
}

fn product<const WIDTH: usize, const UP: bool, const N: usize>(
    w: &[u8],
    x: [&[f32]; N],
    out: &mut [f32],
) {
    assert!(out.len().is_multiple_of(N));
    assert_eq!(w.len(), out.len() / N * (WIDTH / 32 * 17));
    assert!(x.iter().all(|v| v.len() == WIDTH));
    #[cfg(target_arch = "x86_64")]
    // SAFETY: private call from Workers, which checks CPU capabilities on
    // construction. Length checks above cover each 16-byte and 8-float load.
    unsafe {
        rows::<WIDTH, UP, N>(w, x, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    for (x, y) in x.into_iter().zip(out.chunks_exact_mut(out.len() / N)) {
        for (row, dst) in w.chunks_exact(WIDTH / 32 * 17).zip(y) {
            let y = quant::scalar(row, x);
            *dst = if UP { activate(y) } else { y };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn rows<const WIDTH: usize, const UP: bool, const N: usize>(
    w: &[u8],
    x: [&[f32]; N],
    out: &mut [f32],
) {
    // The high bytes of binary16 encode twice the E2M1 magnitude, plus
    // the sign. Multiplying by the half-scale restores the true value.
    const MX: [u8; 16] = [
        0, 60, 64, 66, 68, 70, 72, 74, 128, 188, 192, 194, 196, 198, 200, 202,
    ];
    let mask = _mm_set1_epi8(15);
    let zero = _mm_setzero_si128();
    unsafe {
        let table = _mm_loadu_si128(MX.as_ptr().cast());
        let pitch = out.len() / N;
        for row in 0..pitch {
            let ptr = w.as_ptr().add(row * (WIDTH / 32 * 17));
            let mut acc = [[_mm256_setzero_ps(); 2]; N];
            for block in 0..WIDTH / 32 {
                let p = ptr.add(17 * block);
                let q = _mm_loadu_si128(p.add(1).cast());
                let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, mask));
                let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(q), mask));
                let levels = [
                    _mm256_cvtph_ps(_mm_unpacklo_epi8(zero, lo)),
                    _mm256_cvtph_ps(_mm_unpackhi_epi8(zero, lo)),
                    _mm256_cvtph_ps(_mm_unpacklo_epi8(zero, hi)),
                    _mm256_cvtph_ps(_mm_unpackhi_epi8(zero, hi)),
                ];
                let scale = _mm256_set1_ps(SCALE[*p as usize]);
                for (&v, acc) in x.iter().zip(&mut acc) {
                    let vals = v.as_ptr().add(32 * block);
                    let mut dot = _mm256_mul_ps(levels[0], _mm256_loadu_ps(vals));
                    for (i, &v) in levels.iter().enumerate().skip(1) {
                        dot = _mm256_fmadd_ps(v, _mm256_loadu_ps(vals.add(8 * i)), dot);
                    }
                    acc[block % 2] = _mm256_fmadd_ps(dot, scale, acc[block % 2]);
                }
            }
            for (j, acc) in acc.iter().enumerate() {
                let v = _mm256_add_ps(acc[0], acc[1]);
                let h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
                let s = _mm_add_ps(h, _mm_movehl_ps(h, h));
                let y = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s)));
                out[j * pitch + row] = if UP {
                    if y <= 0. { 0. } else { activate(y) }
                } else {
                    y
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn scale_lookup_covers_all_packets() {
        for (i, &v) in SCALE.iter().enumerate() {
            assert_eq!(v.to_bits(), quant::half_scale(i as u8).to_bits());
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn grouped_up_preserves_rows_and_tails() {
        if !quant::fast_cpu() {
            return;
        }
        let mut bytes = vec![0u8; 4 * PLANE];
        let mut seed = 33417u32;
        for packet in bytes.as_chunks_mut::<17>().0 {
            packet[0] = 114 + (seed % 7) as u8;
            for x in &mut packet[1..] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *x = (seed >> 24) as u8;
            }
        }
        let weights = bytes.as_chunks::<{ 2 * PLANE }>().0;
        let mut inputs = vec![[0f32; LATENT]; 5];
        for (i, x) in inputs.as_flattened_mut().iter_mut().enumerate() {
            *x = ((i * 7) % 29) as f32 / 64. - 0.25;
        }
        let jobs = [1usize, 2, 3, 4, 7]
            .into_iter()
            .enumerate()
            .flat_map(|(i, n)| {
                (0..n).map(move |j| Job {
                    expert: i % 2,
                    output: (j % 5) * SELECT,
                })
            })
            .collect::<Vec<_>>();
        let mut expected = vec![0f32; EXPANDED * jobs.len()];
        let mut result = vec![f32::NAN; expected.len()];
        for (dst, j) in expected.as_chunks_mut::<EXPANDED>().0.iter_mut().zip(&jobs) {
            product::<LATENT, true, 1>(
                &weights[j.expert][..PLANE],
                [&inputs[j.output / SELECT]],
                dst,
            );
        }
        grouped_up(weights, &inputs, &jobs, &mut result);
        assert!(
            expected
                .iter()
                .zip(&result)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn host_products_agree_and_reject_bad_routes() {
        if !quant::fast_cpu() {
            return;
        }
        let mut seed = 35u32;
        let mut w = vec![0u8; PLANE * 2];
        for packet in w.as_chunks_mut::<17>().0 {
            packet[0] = 118 + (seed % 4) as u8;
            for x in &mut packet[1..] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *x = (seed >> 24) as u8;
            }
        }
        let input: Vec<_> = (0..2 * LATENT)
            .map(|i| (i % 37) as f32 / 64. - 0.25)
            .collect();
        let mut expected = vec![0f32; LATENT];
        super::super::Expert {
            up: &w[..PLANE],
            down: &w[PLANE..],
        }
        .apply(&input[LATENT..], &mut expected, false);
        let mut out = vec![0f32; LATENT];
        let mut p = Workers::new(2).unwrap();
        p.execute(
            &w,
            &input,
            &[Job {
                expert: 0,
                output: 12,
            }],
            &mut out,
        )
        .unwrap();
        let e = out
            .iter()
            .zip(&expected)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>();
        let m = expected.iter().map(|x| x * x).sum::<f32>();
        assert!((e / m).sqrt() < 2e-6);
        // Reference each of the two inputs separately. Mix a pair
        // prefix with an odd remainder to exercise the split boundary.
        let mut first = vec![0f32; LATENT];
        p.execute(
            &w,
            &input,
            &[Job {
                expert: 0,
                output: 0,
            }],
            &mut first,
        )
        .unwrap();
        let jobs = (0..17)
            .map(|i| Job {
                expert: 0,
                output: (i % 2) * SELECT,
            })
            .collect::<Vec<_>>();
        let mut both = vec![0f32; jobs.len() * LATENT];
        p.execute(&w, &input, &jobs, &mut both).unwrap();
        for (i, y) in both.as_chunks::<LATENT>().0.iter().enumerate() {
            let expected = if i % 2 == 0 { &first } else { &out };
            assert!(
                y.iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        for bad in [
            Job {
                expert: 1,
                output: 0,
            },
            Job {
                expert: 0,
                output: 20,
            },
        ] {
            assert!(p.execute(&w, &input, &[bad], &mut out).is_err());
        }
    }
}
