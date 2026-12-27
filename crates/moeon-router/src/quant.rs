//! Direct MXFP4 and Q8_0 row products. Integer values here represent twice
//! the E2M1 value. The missing factor of two is applied to the E8M0 scale.
use half::f16;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const LEVELS: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[inline]
pub const fn half_scale(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(1 << 21),
        1 => f32::from_bits(1 << 22),
        255 => f32::NAN,
        _ => f32::from_bits((e as u32 - 1) << 23),
    }
}

pub fn scalar(row: &[u8], x: &[f32]) -> f32 {
    assert!(x.len().is_multiple_of(32) && row.len() == x.len() / 32 * 17);
    let mut total = 0.;
    for (q, v) in row
        .as_chunks::<17>()
        .0
        .iter()
        .zip(x.as_chunks::<32>().0.iter())
    {
        let mut sum = 0.;
        for j in 0..16 {
            let code = q[1 + j];
            sum += LEVELS[(code & 15) as usize] as f32 * v[j]
                + LEVELS[(code >> 4) as usize] as f32 * v[16 + j];
        }
        total = half_scale(q[0]).mul_add(sum, total);
    }
    total
}

pub fn q8_scalar(row: &[u8], x: &[f32]) -> f32 {
    assert!(x.len().is_multiple_of(32) && row.len() == x.len() / 32 * 34);
    let mut total = 0.;
    for (q, v) in row
        .as_chunks::<34>()
        .0
        .iter()
        .zip(x.as_chunks::<32>().0.iter())
    {
        let scale = f16::from_le_bytes([q[0], q[1]]).to_f32();
        let sum = q[2..]
            .iter()
            .zip(v)
            .map(|(&w, &s)| w as i8 as f32 * s)
            .sum::<f32>();
        total = scale.mul_add(sum, total);
    }
    total
}

pub fn fast_cpu() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub type Dot = fn(&[u8], &[f32]) -> f32;
pub fn mx_kernel(fast: bool) -> Dot {
    #[cfg(target_arch = "x86_64")]
    if fast && fast_cpu() {
        return |row, x| {
            assert!(x.len().is_multiple_of(32) && row.len() == x.len() / 32 * 17);
            // SAFETY: dispatch tests the CPU, and each 32 values has a complete packet.
            unsafe { dot::<true>(row, x) }
        };
    }
    scalar
}
pub fn q8_kernel(fast: bool) -> Dot {
    #[cfg(target_arch = "x86_64")]
    if fast && fast_cpu() {
        return |row, x| {
            assert!(x.len().is_multiple_of(32) && row.len() == x.len() / 32 * 34);
            // SAFETY: as for MXFP4, here with 34 bytes per packet.
            unsafe { dot::<false>(row, x) }
        };
    }
    q8_scalar
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot<const MX: bool>(q: &[u8], x: &[f32]) -> f32 {
    // Four independent accumulators hide FMA latency. Stay in registers
    // from the nibble lookup through the multiply. No unpacked weight array.
    unsafe {
        let table = _mm_loadu_si128(LEVELS.as_ptr().cast());
        let mask = _mm_set1_epi8(15);
        let mut acc = [_mm256_setzero_ps(); 4];
        for i in 0..x.len() / 32 {
            let p = q.as_ptr().add(i * if MX { 17 } else { 34 });
            let (lo, hi, d) = if MX {
                let b = _mm_loadu_si128(p.add(1).cast());
                let lo = _mm_shuffle_epi8(table, _mm_and_si128(b, mask));
                let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(b), mask));
                (lo, hi, _mm256_set1_ps(half_scale(*p)))
            } else {
                let d = _mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([*p, *p.add(1)]) as i32));
                (
                    _mm_loadu_si128(p.add(2).cast()),
                    _mm_loadu_si128(p.add(18).cast()),
                    _mm256_broadcastss_ps(d),
                )
            };
            let parts = [lo, _mm_srli_si128::<8>(lo), hi, _mm_srli_si128::<8>(hi)];
            for j in 0..4 {
                let w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(parts[j]));
                let v = _mm256_loadu_ps(x.as_ptr().add(32 * i + 8 * j));
                acc[j] = _mm256_fmadd_ps(_mm256_mul_ps(w, d), v, acc[j]);
            }
        }
        let y = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let h = _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps::<1>(y));
        let m = _mm_add_ps(h, _mm_movehl_ps(h, h));
        _mm_cvtss_f32(_mm_add_ss(m, _mm_shuffle_ps::<0x55>(m, m)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nibbles() {
        let mut row = [0u8; 17];
        row[0] = 127;
        for i in 0..16 {
            row[i + 1] = (i as u8) | (((15 - i) as u8) << 4);
        }
        for i in 0..32 {
            let mut x = [0.; 32];
            x[i] = 1.;
            let expected = LEVELS[if i < 16 { i } else { 31 - i }] as f32 / 2.;
            for fast in [true, false] {
                assert_eq!(mx_kernel(fast)(&row, &x), expected);
            }
        }
    }
    #[test]
    fn matches_scalar() {
        for n in [32, 768, 3072, 4096, 12288] {
            let x: Vec<f32> = (0..n).map(|i| ((i * 3 % 71) as f32 - 31.) / 64.).collect();
            let packet = |m: usize| {
                (0..n / 32 * m)
                    .map(|j| (j * 37 % 256) as u8)
                    .collect::<Vec<_>>()
            };
            let mut mx = packet(17);
            let mut q8 = packet(34);
            for (i, p) in mx.chunks_mut(17).enumerate() {
                p[0] = 120 + (i % 6) as u8;
            }
            for (i, p) in q8.chunks_mut(34).enumerate() {
                p[..2].copy_from_slice(&f16::from_f32((1 + i % 3) as f32 / 128.).to_le_bytes());
            }
            assert_eq!(mx_kernel(true)(&mx, &x), scalar(&mx, &x));
            assert_eq!(q8_kernel(true)(&q8, &x), q8_scalar(&q8, &x));
        }
    }
}
