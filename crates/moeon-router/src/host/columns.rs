//! Optional transposed MXFP4 down projection with exact-zero input masks.
#[cfg(test)]
use super::Job;
use super::{EXPANDED, LATENT, PLANE, SCALE, quant};
use anyhow::{Result, ensure};
use std::arch::x86_64::*;

pub(super) const STRIPE: usize = 128;
pub(super) const BLOCKS: usize = EXPANDED / 32;
/// Pack 128 rows of one 32-feature block at a time. The 128 scales
/// precede 32 cache lines, one for each input feature. Byte k holds
/// the low row and the row eight places later within a group of 16.
/// The GPU's vector and matrix kernels read this exact representation.
pub fn pack_columns(down: &[u8], output: &mut [u8]) -> Result<()> {
    ensure!(
        quant::fast_cpu() && down.len() == PLANE && output.len() == PLANE,
        "bad sparse plane"
    );
    // SAFETY: gated AVX2 feature detection and a complete plane.
    unsafe {
        pack_fast::<STRIPE>(down, output);
    }
    Ok(())
}

#[inline]
pub(super) fn compute_mask(x: &[f32; EXPANDED]) -> [u32; BLOCKS] {
    // SAFETY: callers check AVX2 support in Workers::new.
    unsafe { indices(x) }
}

/// Compute exact-zero masks for a 64-element UP chunk (2 blocks of 32 floats)
/// while the chunk is still hot in L1 cache.
#[inline]
pub(super) fn compute_mask_pair(chunk: &[f32]) -> [u32; 2] {
    debug_assert_eq!(chunk.len(), 64);
    // SAFETY: callers check AVX2 support in Workers::new.
    unsafe { [mask32(chunk.as_ptr()), mask32(chunk.as_ptr().add(32))] }
}

#[inline]
pub(super) fn apply_stripe(
    weights: &[u8],
    expert: usize,
    stripe: usize,
    input: &[f32],
    mask: &[u32; BLOCKS],
    y: &mut [f32],
) {
    let start = (expert * 2 + 1) * PLANE + stripe * (BLOCKS * STRIPE * 17);
    let w = &weights[start..start + BLOCKS * STRIPE * 17];
    // SAFETY: columns validated at construction, stripe and input bounds fixed.
    unsafe {
        cols::<STRIPE, 4>(w, input, mask, y);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn mask32(ptr: *const f32) -> u32 {
    // All four comparisons include unordered values, just like != 0.0.
    // Either sign of zero can be skipped.
    let zero = _mm256_setzero_ps();
    let mut mask = 0u32;
    for i in 0..4 {
        let v = unsafe { _mm256_loadu_ps(ptr.add(i * 8)) };
        let bits = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(v, zero));
        mask |= (bits as u32) << (i * 8);
    }
    mask
}

#[target_feature(enable = "avx2")]
unsafe fn indices(x: &[f32; EXPANDED]) -> [u32; BLOCKS] {
    std::array::from_fn(|b| unsafe { mask32(x.as_ptr().add(b * 32)) })
}
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn cols<const R: usize, const N: usize>(
    w: &[u8],
    x: &[f32],
    masks: &[u32; BLOCKS],
    dst: &mut [f32],
) {
    const MX: [u8; 16] = [
        0, 60, 64, 66, 68, 70, 72, 74, 128, 188, 192, 194, 196, 198, 200, 202,
    ];
    let mask = _mm_set1_epi8(15);
    let zero = _mm_setzero_si128();
    // SAFETY: apply supplies a complete stripe, 4096 activations and
    // exactly one bit per activation. N=4 covers 32 rows in 16-row pairs.
    unsafe {
        let table = _mm_loadu_si128(MX.as_ptr().cast());
        // Finish a short run of blocks for all rows while their sparse
        // cache lines are still hot. Keep the per-row sum in the same order.
        const TILE: usize = 16;
        const LEAD: usize = 6;
        const { assert!(BLOCKS.is_multiple_of(TILE)) };
        for start in (0..BLOCKS).step_by(TILE) {
            for sub in (0..R).step_by(N * 8) {
                let mut all: [__m256; N] = std::array::from_fn(|j| {
                    if start == 0 {
                        _mm256_setzero_ps()
                    } else {
                        _mm256_loadu_ps(dst.as_ptr().add(sub + j * 8))
                    }
                });
                for b in start..start + TILE {
                    let bits = *masks.get_unchecked(b);
                    if bits == 0 {
                        continue;
                    }
                    let src = w.as_ptr().add(b * R * 17);
                    // One 64-byte line contains a column for the entire stripe,
                    // while the 128 scale bytes span two 64-byte cache lines.
                    // Issue hints once, on the first group of output rows.
                    if sub == 0 && b + LEAD < BLOCKS {
                        let data = src.add(LEAD * R * 17);
                        let mut active = *masks.get_unchecked(b + LEAD);
                        if active != 0 {
                            _mm_prefetch::<_MM_HINT_T0>(data.cast());
                            _mm_prefetch::<_MM_HINT_T0>(data.add(64).cast());
                            while active != 0 {
                                let j = active.trailing_zeros() as usize;
                                active &= active - 1;
                                _mm_prefetch::<_MM_HINT_T0>(data.add(R + j * (R / 2)).cast());
                            }
                        }
                    }
                    let mut lanes = [_mm256_setzero_ps(); N];
                    let mut set = bits;
                    while set != 0 {
                        let k = set.trailing_zeros() as usize;
                        set &= set - 1;
                        let a = _mm256_set1_ps(*x.get_unchecked(b * 32 + k));
                        let line = src.add(R + k * (R / 2) + sub / 2);
                        for pair in 0..N / 2 {
                            let j = pair * 2;
                            let q = _mm_loadl_epi64(line.add(pair * 8).cast());
                            let nibble =
                                _mm_and_si128(_mm_unpacklo_epi64(q, _mm_srli_epi16::<4>(q)), mask);
                            let f = _mm_shuffle_epi8(table, nibble);
                            let left = _mm256_cvtph_ps(_mm_unpacklo_epi8(zero, f));
                            let right = _mm256_cvtph_ps(_mm_unpackhi_epi8(zero, f));
                            lanes[j] = _mm256_fmadd_ps(left, a, lanes[j]);
                            lanes[j + 1] = _mm256_fmadd_ps(right, a, lanes[j + 1]);
                        }
                    }
                    for j in 0..N {
                        let e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(src.add(sub + j * 8).cast()));
                        let f = _mm256_slli_epi32::<23>(_mm256_sub_epi32(e, _mm256_set1_epi32(1)));
                        let s = if _mm256_movemask_epi8(_mm256_or_si256(
                            _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e),
                            _mm256_cmpeq_epi32(e, _mm256_set1_epi32(255)),
                        )) == 0
                        {
                            _mm256_castsi256_ps(f)
                        } else {
                            _mm256_i32gather_ps::<4>(SCALE.as_ptr(), e)
                        };
                        all[j] = _mm256_fmadd_ps(lanes[j], s, all[j]);
                    }
                }
                for (j, &item) in all.iter().enumerate() {
                    _mm256_storeu_ps(dst.as_mut_ptr().add(sub + j * 8), item);
                }
            }
        }
    }
}
#[target_feature(enable = "avx2")]
unsafe fn pack_fast<const R: usize>(w: &[u8], dst: &mut [u8]) {
    assert!(
        R.is_multiple_of(16) && LATENT.is_multiple_of(R) && w.len() == PLANE && dst.len() == PLANE
    );
    let mask = _mm_set1_epi8(15);
    // SAFETY: R divides LATENT and only full 16-row groups are used.
    // Every 17-byte source contains one scale and exactly 16 data bytes.
    // Each store writes eight packed bytes of the destination cache line.
    unsafe {
        for i in 0..LATENT / R {
            for b in 0..BLOCKS {
                let base = dst.as_mut_ptr().add((i * BLOCKS + b) * R * 17);
                for k in (0..R).step_by(16) {
                    let values: [__m128i; 16] = std::array::from_fn(|r| {
                        let p = w.as_ptr().add(((i * R + k + r) * BLOCKS + b) * 17);
                        *base.add(k + r) = *p;
                        _mm_loadu_si128(p.add(1).cast())
                    });
                    for high in [false, true] {
                        let a: [__m128i; 8] = std::array::from_fn(|j| {
                            let l = values[j];
                            let h = values[j + 8];
                            if high {
                                _mm_or_si128(
                                    _mm_and_si128(mask, _mm_srli_epi16::<4>(l)),
                                    _mm_andnot_si128(mask, h),
                                )
                            } else {
                                _mm_or_si128(
                                    _mm_and_si128(mask, l),
                                    _mm_slli_epi16::<4>(_mm_and_si128(mask, h)),
                                )
                            }
                        });
                        for part in 0..2 {
                            let tmp: [__m128i; 4] = std::array::from_fn(|j| {
                                if part == 0 {
                                    _mm_unpacklo_epi8(a[j * 2], a[j * 2 + 1])
                                } else {
                                    _mm_unpackhi_epi8(a[j * 2], a[j * 2 + 1])
                                }
                            });
                            for half in 0..2 {
                                let l = if half == 0 {
                                    _mm_unpacklo_epi16(tmp[0], tmp[1])
                                } else {
                                    _mm_unpackhi_epi16(tmp[0], tmp[1])
                                };
                                let h = if half == 0 {
                                    _mm_unpacklo_epi16(tmp[2], tmp[3])
                                } else {
                                    _mm_unpackhi_epi16(tmp[2], tmp[3])
                                };
                                let p = base.add(
                                    R + k / 2
                                        + (16 * (high as usize) + 8 * part + 4 * half) * R / 2,
                                );
                                let lo = _mm_unpacklo_epi32(l, h);
                                let hi = _mm_unpackhi_epi32(l, h);
                                _mm_storel_epi64(p.cast(), lo);
                                _mm_storel_epi64(p.add(R / 2).cast(), _mm_srli_si128::<8>(lo));
                                _mm_storel_epi64(p.add(R).cast(), hi);
                                _mm_storel_epi64(p.add(R + R / 2).cast(), _mm_srli_si128::<8>(hi));
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SELECT, host::Workers};

    #[test]
    fn transpose_preserves_every_scale_and_nibble() {
        if !quant::fast_cpu() {
            return;
        }
        let mut seed = 125u32;
        let mut src = vec![0u8; PLANE];
        for byte in &mut src {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *byte = (seed >> 24) as u8;
        }
        let mut dst = vec![0; PLANE];
        assert!(pack_columns(&src[1..], &mut dst).is_err());
        assert!(pack_columns(&src, &mut dst[1..]).is_err());
        pack_columns(&src, &mut dst).unwrap();
        for row in 0..LATENT {
            for block in 0..BLOCKS {
                let base = ((row / 128) * BLOCKS + block) * 128 * 17;
                let start = (row * BLOCKS + block) * 17;
                assert_eq!(dst[base + row % 128], src[start]);
                for i in 0..32 {
                    let byte = base + 128 + i * 64 + row % 128 / 16 * 8 + row % 8;
                    let actual = (dst[byte] >> (4 * (row / 8 % 2))) & 15;
                    let want = (src[start + 1 + i % 16] >> (4 * (i / 16))) & 15;
                    assert_eq!(actual, want);
                }
            }
        }
    }

    #[test]
    fn masks_keep_every_nonzero_lane_in_order() {
        if !quant::fast_cpu() {
            return;
        }
        let mut x = [0f32; EXPANDED];
        for (i, dst) in x.iter_mut().enumerate() {
            *dst = match (13 * i + i / 32) % 17 {
                1 => f32::NAN,
                2 => -1.,
                4 => f32::from_bits(1),
                6 => 1.,
                7 => -0.,
                _ => 0.,
            };
        }
        // SAFETY: checked AVX2 support above.
        let masks = unsafe { indices(&x) };
        for (i, v) in x.into_iter().enumerate() {
            assert_eq!(masks[i / 32] >> (i % 32) & 1, u32::from(v != 0.));
        }
    }

    #[test]
    fn sparse_cpu_agrees_with_a_row_expert_including_empty_inputs() {
        if !quant::fast_cpu() {
            return;
        }
        let mut weights = vec![0u8; PLANE * 2];
        let mut seed = 775u32;
        for packet in weights.as_chunks_mut::<17>().0.iter_mut() {
            packet[0] = 114 + (seed % 7) as u8;
            for x in &mut packet[1..] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *x = (seed >> 24) as u8;
            }
        }
        let mut packed = weights.clone();
        pack_columns(&weights[PLANE..], &mut packed[PLANE..]).unwrap();
        let mut x = vec![0.; LATENT * 2];
        for (i, v) in x[LATENT..].iter_mut().enumerate() {
            *v = (i % 29) as f32 / 64. - 0.25;
        }
        let jobs = [
            Job {
                expert: 0,
                output: SELECT,
            },
            Job {
                expert: 0,
                output: 0,
            },
            Job {
                expert: 0,
                output: SELECT + 1,
            },
        ];
        let mut p = Workers::new(2).unwrap();
        let mut reference = vec![0.; LATENT * jobs.len()];
        let mut got = vec![f32::NAN; reference.len()];
        p.execute(&weights, &x, &jobs, &mut reference).unwrap();
        p.execute_with_columns(&packed, true, &x, &jobs, &mut got)
            .unwrap();
        assert!(got[LATENT..2 * LATENT].iter().all(|&v| v == 0.));
        assert_eq!(&got[..LATENT], &got[2 * LATENT..]);
        let error = reference
            .iter()
            .zip(&got)
            .map(|(r, y)| (r - y).powi(2))
            .sum::<f32>();
        let signal = reference.iter().map(|r| r * r).sum::<f32>();
        assert!((error / signal).sqrt() < 2e-6);

        // Compare masks produced by independent 64-value chunks against
        // the full-row mask path, including a final singleton group.
        let mut serial = Workers::new(1).unwrap();
        let mut parallel = Workers::new(4).unwrap();
        let jobs = (0..9)
            .map(|i| Job {
                expert: 0,
                output: ((i + 1) % 2) * SELECT + i,
            })
            .collect::<Vec<_>>();
        let mut expected = vec![0.; LATENT * jobs.len()];
        let mut actual = vec![f32::NAN; expected.len()];
        serial
            .execute_with_columns(&packed, true, &x, &jobs, &mut expected)
            .unwrap();
        parallel
            .execute_with_columns(&packed, true, &x, &jobs, &mut actual)
            .unwrap();
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
