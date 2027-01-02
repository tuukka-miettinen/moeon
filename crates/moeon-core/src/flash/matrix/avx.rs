//! Direct AVX2 products for the most common routed expert formats.
//! Keep the eight accumulators, 256-element tiles and final reduction
//! in the same order as the portable implementation.
use super::{Kind, quant};
use crate::flash::{BATCH, grids};
use std::arch::x86_64::*;

// _mm_sign_epi8 selects one sign per byte. IQ3_XXS stores seven bits
// and derives the last sign from even parity. IQ2_S stores all eight.
const fn sign_table(parity: bool) -> [u64; 256] {
    let mut t = [0u64; 256];
    let mut i = 0;
    while i < 256 {
        let s = if parity {
            quant::parity(i as u8)
        } else {
            i as u8
        };
        let mut j = 0;
        while j < 8 {
            let sign = if (s >> j) & 1 == 0 { 1 } else { 255 };
            t[i] |= sign << (8 * j);
            j += 1;
        }
        i += 1;
    }
    t
}

const Q6K: u32 = Kind::Q6K as u32;
const Q8: u32 = Kind::Q8 as u32;
const IQ3: u32 = Kind::Iq3Xxs as u32;
const IQ2: u32 = Kind::Iq2S as u32;
const NL: u32 = Kind::Iq4Nl as u32;
const XS: u32 = Kind::Iq4Xs as u32;
const Q5: u32 = Kind::Q5_0 as u32;

#[target_feature(enable = "avx2,f16c")]
pub(super) fn apply<const FORMAT: u32, const SINGLE: bool>(
    src: &[u8],
    x: &[f32],
    y: &mut [f32],
    cols: usize,
) {
    const SIGNS: [u64; 256] = sign_table(false);
    const PARITY: [u64; 256] = sign_table(true);
    let kind = match FORMAT {
        Q6K => Kind::Q6K,
        Q8 => Kind::Q8,
        IQ3 => Kind::Iq3Xxs,
        IQ2 => Kind::Iq2S,
        XS => Kind::Iq4Xs,
        NL => Kind::Iq4Nl,
        Q5 => Kind::Q5_0,
        _ => unreachable!(),
    };
    let (n, stride) = kind.block();
    // SAFETY: the lookup table holds exactly sixteen signed bytes.
    let codebook = unsafe { _mm_loadu_si128(quant::IQ4.as_ptr().cast()) };
    let nibble = _mm_set1_epi8(15);
    let batch = if SINGLE { 1 } else { x.len() / cols };
    let mut tile = [_mm256_setzero_ps(); BATCH];
    for (out, row) in y
        .chunks_exact_mut(batch)
        .zip(src.chunks_exact(stride * (cols / n)))
    {
        for (i, b) in row.chunks(stride * (256 / n)).enumerate() {
            tile[..batch].fill(_mm256_setzero_ps());
            let groups = b.len() / stride * (n / 32);
            for g in 0..groups {
                let w: [__m256; 4] = if matches!(FORMAT, Q6K | Q8) {
                    let (q, scales) = if FORMAT == Q6K {
                        // Each group of 32 values shares 32 high-bit bytes
                        // with three other groups, and the low nibbles with one.
                        let low = (g / 4) * 64 + (g & 1) * 32;
                        let high = 128 + (g / 4) * 32;
                        // SAFETY: both slices contain exactly 32 packed bytes.
                        let (lo, hi) = unsafe {
                            (
                                _mm256_loadu_si256(b[low..low + 32].as_ptr().cast()),
                                _mm256_loadu_si256(b[high..high + 32].as_ptr().cast()),
                            )
                        };
                        let lo = if g & 2 == 0 {
                            lo
                        } else {
                            _mm256_srli_epi16::<4>(lo)
                        };
                        let hi = match g & 3 {
                            0 => _mm256_slli_epi16::<4>(hi),
                            1 => _mm256_slli_epi16::<2>(hi),
                            2 => hi,
                            _ => _mm256_srli_epi16::<2>(hi),
                        };
                        let bits = _mm256_or_si256(
                            _mm256_and_si256(lo, _mm256_set1_epi8(15)),
                            _mm256_and_si256(hi, _mm256_set1_epi8(48)),
                        );
                        let d = quant::scale(b, 208);
                        let scales =
                            std::array::from_fn(|half| d * b[192 + g * 2 + half] as i8 as f32);
                        (_mm256_sub_epi8(bits, _mm256_set1_epi8(32)), scales)
                    } else {
                        let at = stride * g;
                        // SAFETY: a Q8_0 block has 32 signed bytes after its scale.
                        let q = unsafe { _mm256_loadu_si256(b[at + 2..at + 34].as_ptr().cast()) };
                        (q, [quant::scale(b, at); 2])
                    };
                    let a = _mm256_castsi256_si128(q);
                    let b = _mm256_extracti128_si256::<1>(q);
                    let parts = [a, _mm_srli_si128::<8>(a), b, _mm_srli_si128::<8>(b)];
                    std::array::from_fn(|j| {
                        _mm256_mul_ps(
                            _mm256_set1_ps(scales[j / 2]),
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(parts[j])),
                        )
                    })
                } else if matches!(FORMAT, IQ3 | IQ2) {
                    let bits = if FORMAT == IQ3 {
                        u32::from_le_bytes(b[66 + 4 * g..70 + 4 * g].try_into().unwrap())
                    } else {
                        0
                    };
                    let d = quant::scale(b, 0);
                    std::array::from_fn(|j| {
                        let factor = if FORMAT == IQ3 {
                            ((bits >> 28) as f32 + 0.5) * 0.5
                        } else {
                            (((b[74 + g] >> (4 * (j / 2))) & 15) as f32 + 0.5) * 0.25
                        };
                        let scale = _mm256_set1_ps(d * factor);
                        let (code, mask) = if FORMAT == IQ3 {
                            let at = 2 + 8 * g + 2 * j;
                            let code = grids::IQ3XXS[b[at] as usize] as u64
                                | (grids::IQ3XXS[b[at + 1] as usize] as u64) << 32;
                            (code, PARITY[((bits >> (7 * j)) & 127) as usize])
                        } else {
                            let hi = (b[66 + g] >> (2 * j)) & 3;
                            let at = 4 * g + j;
                            (
                                grids::IQ2S[b[2 + at] as usize + 256 * hi as usize],
                                SIGNS[b[34 + at] as usize],
                            )
                        };
                        let signed = _mm_sign_epi8(
                            _mm_cvtsi64_si128(code as i64),
                            _mm_cvtsi64_si128(mask as i64),
                        );
                        _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(signed)))
                    })
                } else {
                    let (scale, at) = if FORMAT == XS {
                        let hi = (u16::from_le_bytes([b[2], b[3]]) >> (2 * g)) & 3;
                        let lo = (b[4 + g / 2] >> (4 * (g % 2))) & 15;
                        (
                            quant::scale(b, 0) * (lo as f32 + 16. * hi as f32 - 32.),
                            8 + 16 * g,
                        )
                    } else {
                        (quant::scale(b, stride * g), stride * (g + 1) - 16)
                    };
                    let scale = _mm256_set1_ps(scale);
                    // SAFETY: the bounded slice holds a full group of 32 nibbles.
                    let idx = unsafe { _mm_loadu_si128(b[at..at + 16].as_ptr().cast()) };
                    let lo = _mm_and_si128(nibble, idx);
                    let hi = _mm_and_si128(nibble, _mm_srli_epi16::<4>(idx));
                    let (lo, hi) = if FORMAT == Q5 {
                        // A clear fifth bit sign-extends the four low bits.
                        // SAFETY: four high-bit bytes and twelve low-bit bytes.
                        let bits = unsafe { _mm_loadu_si128(b[at - 4..at + 12].as_ptr().cast()) };
                        let bit = _mm_set1_epi64x(0x8040201008040201u64 as i64);
                        let extend = |indices, values| {
                            let high = _mm_and_si128(bit, _mm_shuffle_epi8(bits, indices));
                            let sign = _mm_cmpeq_epi8(high, _mm_setzero_si128());
                            _mm_or_si128(values, _mm_andnot_si128(nibble, sign))
                        };
                        let a = _mm_set_epi64x(0x0101010101010101, 0);
                        (extend(a, lo), extend(_mm_add_epi8(a, _mm_set1_epi8(2)), hi))
                    } else {
                        (
                            _mm_shuffle_epi8(codebook, lo),
                            _mm_shuffle_epi8(codebook, hi),
                        )
                    };
                    [lo, _mm_srli_si128::<8>(lo), hi, _mm_srli_si128::<8>(hi)]
                        .map(|q| _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q))))
                };
                for (t, acc) in tile[..batch].iter_mut().enumerate() {
                    let at = t * cols + i * 256 + g * 32;
                    let values = &x[at..at + 32];
                    for (q, v) in w.iter().zip(values.as_chunks::<8>().0) {
                        // SAFETY: v holds exactly eight contiguous f32s.
                        let a = unsafe { _mm256_loadu_ps(v.as_ptr()) };
                        *acc = _mm256_add_ps(*acc, _mm256_mul_ps(*q, a));
                    }
                }
            }
            for t in 0..batch {
                let mut values = [0.; 8];
                // SAFETY: values has room for all eight lanes.
                unsafe { _mm256_storeu_ps(values.as_mut_ptr(), tile[t]) };
                out[t] += values.iter().sum::<f32>();
            }
        }
    }
}
