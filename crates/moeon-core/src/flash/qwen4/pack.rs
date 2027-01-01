//! Lossless transformation of GGML K blocks to the wave32 tile layout in
//! kernels/qwen4/{gemv,gemm}.h. Only the small draft uses Q5-to-Q8 conversion.
use super::{H, M, Matrix};
use crate::gguf::Kind;
use anyhow::{Result, ensure};
use half::f16;
use rayon::prelude::*;

pub(super) fn pair(row: usize, which: usize) -> usize {
    (row / 32 * 2 + which) * 32 + row % 32
}

pub(super) fn stream(row: usize) -> usize {
    row % H / 16 * 64 + row / H * 16 + row % 16
}

pub(super) fn q8(
    parts: &[Matrix<'_>],
    order: impl Fn(usize) -> usize,
    draft: bool,
) -> Result<Vec<u8>> {
    let n: usize = parts.iter().map(|m| m.cols * m.rows).sum();
    let mut dst = vec![0; n + n / 16];
    let (codes, scales) = dst.split_at_mut(n);
    let mut start = 0;
    for &m in parts {
        ensure!(
            m.kind == Kind::Q8 || (draft && m.kind == Kind::Q5K),
            "expected Q8_0 or a Q5_K draft projection, found {}",
            m.kind
        );
        let mut row = vec![0.0; m.cols];
        for i in 0..m.rows {
            let at = order(start + i) * m.cols;
            if m.kind == Kind::Q8 {
                for (j, b) in m.data[i * m.stride..][..m.stride]
                    .as_chunks::<34>()
                    .0
                    .iter()
                    .enumerate()
                {
                    let k = at + j * 32;
                    codes[k..k + 32].copy_from_slice(&b[2..]);
                    scales[k / 16..k / 16 + 2].copy_from_slice(&b[..2]);
                }
            } else {
                m.row(i, &mut row);
                for (j, b) in row.as_chunks::<32>().0.iter().enumerate() {
                    let k = at + j * 32;
                    let scale = f16::from_f32(b.iter().fold(0f32, |v, x| v.max(x.abs())) / 127.);
                    scales[k / 16..k / 16 + 2].copy_from_slice(&scale.to_le_bytes());
                    let inv = if scale == f16::ZERO {
                        0.
                    } else {
                        scale.to_f32().recip()
                    };
                    for (dst, x) in codes[k..k + 32].iter_mut().zip(b) {
                        *dst = (x * inv).round().clamp(-127., 127.) as i8 as u8;
                    }
                }
            }
        }
        start += m.rows;
    }
    Ok(dst)
}

pub(super) fn half(parts: &[Matrix<'_>]) -> Result<(Vec<u16>, f32)> {
    let mut values = Vec::new();
    for &m in parts {
        ensure!(
            matches!(m.kind, Kind::Bf16 | Kind::F32),
            "expected BF16 or F32, found {}",
            m.kind
        );
        values.extend(m.values());
    }
    let peak = values.iter().fold(0f32, |m, v| m.max(v.abs()));
    ensure!(peak.is_finite() && peak > 0., "invalid projection scale");
    let scale = 2f32.powi(peak.log2().floor() as i32 - 14);
    let mul = scale.recip();
    ensure!(mul.is_finite() && mul > 0., "invalid scale range");
    let converted = values
        .par_iter()
        .map(|v| f16::from_f32(v * mul).to_bits())
        .collect();
    Ok((converted, scale))
}

/// Lossless expert tiles at the checkpoint's byte count. Q4/5 store
/// two half scales and sixteen six-bit values in one 128-bit load.
/// Q6 needs one half and sixteen signed bytes per superblock.
pub(super) const fn bytes(bits: usize, count: usize) -> usize {
    count / 256
        * if bits == 6 {
            210
        } else {
            144 + (bits - 4) * 32
        }
}

pub(super) fn kind(gate: Kind, up: Kind, down: Kind) -> Result<u32> {
    ensure!(
        gate == up
            && matches!(gate, Kind::Q4K | Kind::Q5K)
            && matches!(down, Kind::Q5K | Kind::Q6K),
        "Qwen4 fast path needs UD-Q4_K_XL expert tensors, found {gate}/{up}/{down}"
    );
    Ok(u32::from(gate == Kind::Q5K) + 2 * u32::from(down == Kind::Q6K))
}

pub(super) const fn stride(kind: u32) -> usize {
    bytes(4 + (kind & 1) as usize, 2 * M * H) + bytes(5 + (kind >> 1) as usize, M * H)
}

#[inline(always)]
fn read128(b: &[u8]) -> u128 {
    u128::from_le_bytes(b[..16].try_into().unwrap())
}
#[inline(always)]
fn pack_bits(v: u128, shift: u32) -> u32 {
    // Lanes read four adjacent values at once. One bit from each byte,
    // transposed into the four low nibbles of a word.
    let x = (v >> shift) & (u128::MAX / 255);
    x as u32 | ((x >> 32) as u32) << 1 | ((x >> 64) as u32) << 2 | ((x >> 96) as u32) << 3
}

#[inline(always)]
fn block<const B: usize>(
    src: &[u8],
    dst: &mut [u8],
    size: usize,
    sup: usize,
    at: impl Fn(usize) -> usize,
) {
    let s = size / 2;
    let h = s + size / 16;
    let ext = if B == 6 { h + size / 128 } else { h };
    let a = if B == 6 { h + sup * 2 } else { s + sup * 16 };
    if B == 6 {
        dst[a..a + 2].copy_from_slice(&src[208..210]);
    } else {
        dst[a..a + 4].copy_from_slice(&src[..4]);
        dst[a + 12..a + 16].fill(0);
    }
    for c in 0..8 {
        let k = at(c);
        if B == 6 {
            let d = s + k * 2;
            dst[d..d + 2].copy_from_slice(&src[192 + c * 2..194 + c * 2]);
        } else {
            let sc = &src[4..16];
            let (scale, min) = if c < 4 {
                (sc[c] & 63, sc[c + 4] & 63)
            } else {
                (
                    (sc[c + 4] & 15) | ((sc[c - 4] >> 6) << 4),
                    (sc[c + 4] >> 4) | ((sc[c] >> 6) << 4),
                )
            };
            // Adjacent lanes use opposite parities through all four
            // column steps. Each can discard the other parity at load.
            dst[a + 4 + (c % 2) * 4 + c / 2] = scale | (min << 6);
            dst[a + 12 + c / 2] |= (min >> 2) << ((c % 2) * 4);
        }
        let (offset, shift) = if B == 6 {
            (c / 4 * 64 + c % 2 * 32, c / 2 % 2 * 4)
        } else {
            (16 + (B - 4) * 32 + c / 2 * 32, c % 2 * 4)
        };
        let mask = u128::MAX / 17;
        let x = (read128(&src[offset..]) >> shift) & mask;
        let y = (read128(&src[offset + 16..]) >> shift) & mask;
        dst[k * 16..k * 16 + 16].copy_from_slice(&(x | y << 4).to_le_bytes());
        if B > 4 {
            let (q, bits) = if B == 6 {
                (128 + c / 4 * 32, c % 4 * 2)
            } else {
                (16, c)
            };
            let (x, y) = (read128(&src[q..]), read128(&src[q + 16..]));
            for j in 0..B - 4 {
                let code = pack_bits(x, (bits + j) as u32) | (pack_bits(y, (bits + j) as u32) << 4);
                let a = ext + (k * (B - 4) + j) * 4;
                dst[a..a + 4].copy_from_slice(&code.to_le_bytes());
            }
        }
    }
}

fn plane<const B: usize>(m: Matrix<'_>, dst: &mut [u8], which: Option<usize>) {
    let cols = m.cols;
    let size = m.rows * cols * if which.is_some() { 2 } else { 1 };
    let width = if B == 6 { 210 } else { 144 + (B - 4) * 32 };
    for (r, row) in m.data.chunks_exact(m.stride).enumerate() {
        let row_id = which.map_or(r, |p| pair(r, p));
        let base = row_id / 256 * 256 * (cols / 32) + row_id % 256 * 2;
        for (j, group) in row.chunks_exact(width).enumerate() {
            block::<B>(
                group,
                dst,
                size,
                row_id / 256 * cols + j * 256 + row_id % 256,
                |c| base + (j * 4 + c / 2) * 512 + c % 2,
            );
        }
    }
}

pub(super) fn experts(
    gate: Matrix<'_>,
    up: Matrix<'_>,
    down: Matrix<'_>,
    dst: &mut [u8],
    kind: u32,
) {
    dst.par_chunks_exact_mut(stride(kind))
        .enumerate()
        .for_each(|(e, buf)| {
            let (d, gu) = buf.split_at_mut(bytes(5 + (kind >> 1) as usize, M * H));
            if kind & 2 == 0 {
                plane::<5>(down.plane(e), d, None)
            } else {
                plane::<6>(down.plane(e), d, None)
            }
            for (i, w) in [gate, up].into_iter().enumerate() {
                if kind & 1 == 0 {
                    plane::<4>(w.plane(e), gu, Some(i))
                } else {
                    plane::<5>(w.plane(e), gu, Some(i))
                }
            }
        });
}

pub(super) fn head(m: Matrix<'_>) -> Result<Vec<u8>> {
    ensure!(
        m.kind == Kind::Q6K,
        "expected Q6_K output, found {}",
        m.kind
    );
    let size = m.rows * m.cols;
    let mut dst = vec![0; bytes(6, size)];
    for (i, src) in m.data.as_chunks::<210>().0.iter().enumerate() {
        block::<6>(src, &mut dst, size, i, |c| i * 8 + c);
    }
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::super::super::quant;
    use super::*;
    #[test]
    fn tile_k_preserves_every_weight() {
        for (kind, bits) in [(Kind::Q4K, 4), (Kind::Q5K, 5), (Kind::Q6K, 6)] {
            let mut src: Vec<u8> = (0..kind.bytes(256).unwrap())
                .map(|i| (37 * i + i / 7 + 17) as u8)
                .collect();
            if bits == 6 {
                src[208..].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
            } else {
                src[..4].copy_from_slice(&[0, 48, 0, 45]);
            }
            let mut packed = vec![0; bytes(bits, 256)];
            match bits {
                4 => block::<4>(&src, &mut packed, 256, 0, |i| i),
                5 => block::<5>(&src, &mut packed, 256, 0, |i| i),
                _ => block::<6>(&src, &mut packed, 256, 0, |i| i),
            }
            let mut reference = [0.; 256];
            quant::decode(kind, &src, &mut reference);
            let d = |i: usize| f16::from_le_bytes(packed[i..i + 2].try_into().unwrap()).to_f32();
            for (i, &expect) in reference.iter().enumerate() {
                let k = i / 32;
                let l = i % 32;
                let mut q = (packed[k * 16 + l % 16] >> (l / 16 * 4)) & 15;
                for b in 0..bits - 4 {
                    let pos = if bits == 6 { 146 } else { 144 } + (k * (bits - 4) + b) * 4 + l % 4;
                    q |= ((packed[pos] >> (l / 4)) & 1) << (4 + b);
                }
                let actual = if bits == 6 {
                    (q as f32 - 32.) * (packed[128 + i / 16] as i8 as f32) * d(144)
                } else {
                    let lo = packed[132 + (k % 2) * 4 + k / 2];
                    let hi = packed[140 + k / 2] >> ((k % 2) * 4);
                    let min = (lo >> 6) | ((hi & 15) << 2);
                    q as f32 * (lo & 63) as f32 * d(128) - min as f32 * d(130)
                };
                assert_eq!(actual, expect, "{kind:?} at {i}");
            }
        }
    }
}
