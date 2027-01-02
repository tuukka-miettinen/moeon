//! GGML blocks stay in their original file format, including the cold PLE
//! table. Decode only a requested row or a small tile of a matrix product.
//! Layouts and codebooks follow ggml (see third_party/ggml-LICENSE).
use super::grids::*;
use crate::gguf::Kind::{self, *};
use half::f16;

pub(super) const IQ4: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[inline(always)]
fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
#[inline(always)]
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
#[inline(always)]
pub(super) fn scale(b: &[u8], i: usize) -> f32 {
    f16::from_bits(u16_at(b, i)).to_f32()
}
#[inline(always)]
fn nibble(b: &[u8], i: usize) -> u8 {
    (b[i / 2] >> (4 * (i % 2))) & 15
}
#[inline(always)]
fn signed_grid(out: &mut [f32], code: u64, signs: u8, d: f32) {
    for (j, v) in out.iter_mut().enumerate() {
        let q = (code >> (8 * j)) as u8;
        *v = if signs & (1 << j) == 0 { d } else { -d } * q as f32;
    }
}
// The restricted IQ sign table stores seven sign bits plus even parity.
pub(super) const fn parity(s: u8) -> u8 {
    let v = s & 127;
    v | (((v.count_ones() & 1) as u8) << 7)
}

#[inline(always)]
fn iq(kind: Kind, b: &[u8], y: &mut [f32]) {
    let d = scale(b, 0);
    for (i, dst) in y.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let g = i / 4;
        let l = i % 4;
        let (grid, signs, factor) = match kind {
            Iq2Xxs | Iq3Xxs => {
                let (grid, bits, unit) = if kind == Iq2Xxs {
                    (
                        IQ2XXS[b[2 + 8 * g + l] as usize],
                        u32_at(b, 6 + 8 * g),
                        0.25,
                    )
                } else {
                    let a = IQ3XXS[b[2 + 2 * i] as usize];
                    let c = IQ3XXS[b[3 + 2 * i] as usize];
                    (a as u64 | (c as u64) << 32, u32_at(b, 66 + 4 * g), 0.5)
                };
                (
                    grid,
                    parity((bits >> (7 * l)) as u8),
                    ((bits >> 28) as f32 + 0.5) * unit,
                )
            }
            Iq2Xs => {
                let word = u16_at(b, 2 + 2 * i);
                (
                    IQ2XS[(word & 511) as usize],
                    parity((word >> 9) as u8),
                    (nibble(&b[66..], i / 2) as f32 + 0.5) * 0.25,
                )
            }
            Iq2S => {
                let hi = (b[66 + g] >> (2 * l)) & 3;
                (
                    IQ2S[b[2 + i] as usize + 256 * hi as usize],
                    b[34 + i],
                    (nibble(&b[74..], i / 2) as f32 + 0.5) * 0.25,
                )
            }
            Iq3S => {
                let get = |j| {
                    let hi = (b[66 + g] >> (2 * l + j)) & 1u8;
                    IQ3S[b[2 + 2 * i + j] as usize + 256 * hi as usize] as u64
                };
                (
                    get(0) | (get(1) << 32),
                    b[74 + i],
                    (1 + 2 * nibble(&b[106..], g)) as f32,
                )
            }
            _ => unreachable!(),
        };
        signed_grid(dst, grid, signs, factor * d);
    }
}

#[inline(always)]
fn quants4(b: &[u8], y: &mut [f32], d: f32, table: &[i8; 16]) {
    for i in 0..16 {
        y[i] = d * table[(b[i] & 15) as usize] as f32;
        y[i + 16] = d * table[(b[i] >> 4) as usize] as f32;
    }
}

// One 256-weight super-block. Q2_K and Q3_K share the low two
// bitplanes. Q3_K carries an inverted sign bit in a separate plane.
#[inline(always)]
fn low_k(kind: Kind, b: &[u8], y: &mut [f32]) {
    let three = kind == Q3K;
    let d = scale(b, if three { 108 } else { 80 });
    let min = if three { 0. } else { scale(b, 82) };
    for (g, dst) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let (s, m) = if three {
            let lo = (b[96 + g % 8] >> (4 * (g / 8))) & 15;
            let hi = (b[104 + g % 4] >> (2 * (g / 4))) & 3;
            (d * ((lo + 16 * hi) as f32 - 32.), 0.)
        } else {
            (d * (b[g] & 15) as f32, min * (b[g] >> 4) as f32)
        };
        let idx = 16 * (g % 2);
        let at = (if three { 32 } else { 16 }) + 32 * (g / 8) + idx;
        let shift = 2 * ((g / 2) % 4);
        for j in 0..16 {
            let q = (b[at + j] >> shift) & 3;
            let sign = if three && b[idx + j] & (1 << (g / 2)) == 0 {
                4.
            } else {
                0.
            };
            dst[j] = s * (q as f32 - sign) - m;
        }
    }
}

#[inline(always)]
fn mid_k(kind: Kind, b: &[u8], y: &mut [f32]) {
    let five = kind == Q5K;
    let d = scale(b, 0);
    let min = scale(b, 2);
    for (g, dst) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let (s, m) = if g < 4 {
            (b[4 + g] & 63, b[8 + g] & 63)
        } else {
            (
                (b[8 + g] & 15) | ((b[g] >> 6) << 4),
                (b[8 + g] >> 4) | ((b[4 + g] >> 6) << 4),
            )
        };
        let (s, m) = (d * s as f32, min * m as f32);
        let at = (if five { 48 } else { 16 }) + 32 * (g / 2);
        for j in 0..32 {
            let lo = (b[at + j] >> (4 * (g % 2))) & 15;
            let hi = if five { ((b[16 + j] >> g) & 1) << 4 } else { 0 };
            dst[j] = s * (lo | hi) as f32 - m;
        }
    }
}

#[inline(always)]
fn high_k(b: &[u8], y: &mut [f32]) {
    let d = scale(b, 208);
    for (g, dst) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let s = d * b[192 + g] as i8 as f32;
        let lo = 64 * (g / 8) + 16 * (g % 4);
        let hi = 128 + 32 * (g / 8) + 16 * (g % 2);
        for j in 0..16 {
            let ql = (b[lo + j] >> (4 * ((g / 4) % 2))) & 15;
            let qh = ((b[hi + j] >> (2 * ((g / 2) % 4))) & 3) << 4;
            dst[j] = s * ((ql | qh) as f32 - 32.);
        }
    }
}

#[inline(always)]
pub(super) fn decode(kind: Kind, src: &[u8], dst: &mut [f32]) {
    let (n, stride) = kind.block();
    debug_assert_eq!(src.len() * n, dst.len() * stride);
    for (b, y) in src.chunks_exact(stride).zip(dst.chunks_exact_mut(n)) {
        match kind {
            F32 => y[0] = f32::from_bits(u32_at(b, 0)),
            Bf16 => y[0] = f32::from_bits((u16_at(b, 0) as u32) << 16),
            F16 => y[0] = scale(b, 0),
            Q8 => {
                let d = scale(b, 0);
                for i in 0..32 {
                    y[i] = d * b[2 + i] as i8 as f32;
                }
            }
            Q2_0 => {
                let d = scale(b, 0);
                for i in 0..64 {
                    y[i] = d * (((b[2 + i / 4] >> (2 * (i % 4))) & 3) as f32 - 1.);
                }
            }
            Q4_0 | Q4_1 | Q5_0 | Q5_1 => {
                let d = scale(b, 0);
                let five = matches!(kind, Q5_0 | Q5_1);
                let affine = matches!(kind, Q4_1 | Q5_1);
                let m = if affine { scale(b, 2) } else { 0. };
                let offset = if affine {
                    0.
                } else if five {
                    16.
                } else {
                    8.
                };
                let hi = if five {
                    u32_at(b, if affine { 4 } else { 2 })
                } else {
                    0
                };
                for i in 0..32 {
                    let lo = (b[stride - 16 + i % 16] >> (4 * (i / 16))) & 15;
                    let q = lo | ((((hi >> i) & 1) as u8) << 4);
                    y[i] = d * (q as f32 - offset) + m;
                }
            }
            Q2K | Q3K => low_k(kind, b, y),
            Q4K | Q5K => mid_k(kind, b, y),
            Q6K => high_k(b, y),
            Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S => iq(kind, b, y),
            Iq4Nl => quants4(&b[2..], y, scale(b, 0), &IQ4),
            Iq4Xs => {
                let d = scale(b, 0);
                for (i, dst) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let lo = nibble(&b[4..], i);
                    let hi = (u16_at(b, 2) >> (2 * i)) & 3;
                    let s = (lo as f32 + 16. * hi as f32) - 32.;
                    quants4(&b[8 + i * 16..], dst, d * s, &IQ4);
                }
            }
            Mx4 => {
                let exp = b[0] as u32;
                let d = f32::from_bits(if exp < 2 {
                    0x20_0000 << exp
                } else {
                    (exp - 1) << 23
                });
                quants4(&b[1..], y, d, &FP4);
            }
        }
    }
}

#[test]
fn matches_ggml_dequantization() {
    // Fingerprints of 1024 floats per format from ggml b13762's
    // dequantize_row_* functions on this deterministic block pattern.
    for (id, expected) in [
        (2, 0x896ea58485833699),
        (3, 0x35bc947d0f89bc02),
        (6, 0xcdd25e6cbed46536),
        (7, 0x70ab4fbc04808b80),
        (8, 0xb20f269e75d922f5),
        (10, 0xa7b0545ff539c42b),
        (11, 0xb63e30f9234e8541),
        (12, 0x86c982e6f3663688),
        (13, 0x4bf79b8dc978c350),
        (14, 0xc64b29bab0f327b5),
        (16, 0xde6063d270a8b199),
        (17, 0x7d09a312446df0c3),
        (18, 0x9a0651465d6f65d3),
        (20, 0x862415437489807f),
        (21, 0xb2b623e2c4fba8ce),
        (22, 0xd7a4136053c4f5d8),
        (23, 0xa6415fd3cc6dab29),
        (39, 0x9863797439ad8d86),
        (42, 0x64bafc83b7d5521d),
    ] {
        let kind = Kind::parse(id, true).unwrap();
        let mut bytes: Vec<_> = (0..kind.bytes(1024).unwrap())
            .map(|i| ((i * 97 + 11) ^ (i >> 2)) as u8)
            .collect();
        for b in bytes.iter_mut().skip(1).step_by(2) {
            if *b & 0x7c == 0x7c {
                *b ^= 0x40;
            }
        }
        if kind == Mx4 {
            for b in bytes.iter_mut().step_by(17) {
                *b = *b / 4 + 95;
            }
        }
        let mut vals = [0.; 1024];
        decode(kind, &bytes, &mut vals);
        let got = vals.iter().fold(0u64, |h, &v| {
            h.rotate_left(7) ^ if v == 0. { 0 } else { v.to_bits() as u64 }
        });
        assert_eq!(got, expected, "{kind:?}");
    }
}
