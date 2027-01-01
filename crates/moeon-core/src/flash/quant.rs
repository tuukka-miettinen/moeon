//! GGML blocks stay in their original file format, including the cold PLE
//! table. Decode only a requested row or a small tile of a matrix product.
//! Layouts and codebooks follow ggml (see third_party/ggml-LICENSE).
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
fn quants4(b: &[u8], y: &mut [f32], d: f32, table: &[i8; 16]) {
    for i in 0..16 {
        y[i] = d * table[(b[i] & 15) as usize] as f32;
        y[i + 16] = d * table[(b[i] >> 4) as usize] as f32;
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
            Q4K | Q5K => mid_k(kind, b, y),
            Q6K => high_k(b, y),
            Iq4Nl => quants4(&b[2..], y, scale(b, 0), &IQ4),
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
        (8, 0xb20f269e75d922f5),
        (12, 0x86c982e6f3663688),
        (13, 0x4bf79b8dc978c350),
        (14, 0xc64b29bab0f327b5),
        (20, 0x862415437489807f),
        (39, 0x9863797439ad8d86),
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
