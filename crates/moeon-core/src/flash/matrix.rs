use super::quant;
use crate::gguf::{Kind, Weights};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
mod avx;

/// Rows are contiguous within each expert plane. A combined projection
/// splits into two views of the original bytes, without requantization.
#[derive(Clone, Copy)]
pub(super) struct Matrix<'a> {
    pub kind: Kind,
    pub cols: usize,
    pub rows: usize,
    pub data: &'a [u8],
    pub stride: usize,
    /// Byte distance between experts, including the other projection
    /// when a fused gate/up tensor is split into two views.
    pub plane_stride: usize,
}

impl<'a> Matrix<'a> {
    pub fn read(w: &'a Weights, name: &str, shape: &[usize]) -> Result<Self> {
        let t = w
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            t.matches(t.kind, shape),
            "{name} has shape {:?}, expected {shape:?}",
            t.shape
        );
        let [cols, rows, _, _] = t.shape;
        let stride = t.kind.bytes(cols)?;
        Ok(Self {
            kind: t.kind,
            cols,
            rows,
            data: w.data(name)?,
            stride,
            plane_stride: rows * stride,
        })
    }

    pub fn split(self, n: usize) -> (Self, Self) {
        let a = &self.data[..self.data.len() - (self.rows - n) * self.stride];
        let b = &self.data[n * self.stride..];
        (
            Self {
                data: a,
                rows: n,
                ..self
            },
            Self {
                data: b,
                rows: self.rows - n,
                ..self
            },
        )
    }

    pub fn plane(self, index: usize) -> Self {
        let len = self.stride * self.rows;
        let start = index * self.plane_stride;
        Self {
            data: &self.data[start..start + len],
            plane_stride: len,
            ..self
        }
    }

    pub fn row(self, index: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        quant::decode(
            self.kind,
            &self.data[index * self.stride..(index + 1) * self.stride],
            out,
        );
    }

    pub fn values(self) -> Vec<f32> {
        let mut v = vec![0.; self.cols * self.rows];
        quant::decode(self.kind, self.data, &mut v);
        v
    }

    /// Input and output have one contiguous vector per token. Assign
    /// disjoint weight rows to workers to decode each row just once.
    pub fn mul(self, x: &[f32]) -> Vec<f32> {
        assert!(!x.is_empty() && x.len().is_multiple_of(self.cols));
        let batch = x.len() / self.cols;
        let mut y = vec![0.; self.rows * batch];
        y.par_chunks_mut(32 * batch)
            .enumerate()
            .for_each(|(i, part)| {
                let at = i * 32 * self.stride;
                let src = &self.data[at..at + (part.len() / batch) * self.stride];
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
                    // SAFETY: the CPU supports both features. All buffers are bounded slices.
                    unsafe { rows_avx2(self.kind, src, x, part, self.cols) }
                    return;
                }
                rows(self.kind, src, x, part, self.cols);
            });
        if batch == 1 {
            return y;
        }
        let mut out = vec![0.; y.len()];
        for (i, row) in y.chunks_exact(batch).enumerate() {
            for (t, &v) in row.iter().enumerate() {
                out[t * self.rows + i] = v;
            }
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn rows_avx2(kind: Kind, src: &[u8], x: &[f32], part: &mut [f32], cols: usize) {
    use Kind::*;
    macro_rules! packed {
        ($kind:ident) => {
            if x.len() == cols {
                avx::apply::<{ $kind as u32 }, true>(src, x, part, cols)
            } else {
                avx::apply::<{ $kind as u32 }, false>(src, x, part, cols)
            }
        };
    }
    if x.len() / cols <= super::BATCH {
        match kind {
            Q6K => return packed!(Q6K),
            Q8 => return packed!(Q8),
            Iq3Xxs => return packed!(Iq3Xxs),
            Iq2S => return packed!(Iq2S),
            Iq4Nl => return packed!(Iq4Nl),
            Iq4Xs => return packed!(Iq4Xs),
            Q5_0 => return packed!(Q5_0),
            _ => (),
        }
    }
    macro_rules! rows {
        ($($format:ident),*)=>{
            match kind {
                $($format=>rows($format,src,x,part,cols),)*
            }
        };
    }
    rows!(
        F32, F16, Bf16, Q8, Q2K, Q3K, Q4K, Q5K, Q6K, Iq2S, Iq2Xs, Iq2Xxs, Iq3Xxs, Iq3S, Iq4Xs,
        Iq4Nl, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Mx4
    );
}

#[inline(always)]
fn rows(kind: Kind, src: &[u8], x: &[f32], part: &mut [f32], cols: usize) {
    let (n, stride) = kind.block();
    let packed = src.chunks_exact(stride * (cols / n));
    if x.len() == cols {
        for (dst, row) in part.iter_mut().zip(packed) {
            *dst = row_dot(kind, row, x);
        }
        return;
    }
    let mut tile = [0.; 256];
    let batch = x.len() / cols;
    for (dst, row) in part.chunks_exact_mut(batch).zip(packed) {
        for (block, src) in row.chunks(stride * (256 / n)).enumerate() {
            let at = block * 256;
            let len = 256.min(cols - at);
            quant::decode(kind, src, &mut tile[..len]);
            for (y, v) in dst.iter_mut().zip(x.chunks_exact(cols)) {
                *y += dot(&tile[..len], &v[at..at + len]);
            }
        }
    }
}

#[inline(always)]
fn row_dot(kind: Kind, bytes: &[u8], x: &[f32]) -> f32 {
    let (n, stride) = kind.block();
    let mut tile = [0.; 256];
    let mut s = 0.;
    let packed = (256 / n) * stride;
    let (main, tail) = x.as_chunks::<256>();
    let (bytes, rest) = bytes.split_at(main.len() * packed);
    for (row, v) in bytes.chunks_exact(packed).zip(main) {
        quant::decode(kind, row, &mut tile);
        s += dot(&tile, v);
    }
    if !tail.is_empty() {
        quant::decode(kind, rest, &mut tile[..tail.len()]);
        s += dot(&tile[..tail.len()], tail);
    }
    s
}

#[inline(always)]
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut partial = [0.; 8];
    let (left, la) = a.as_chunks::<8>();
    let (right, lb) = b.as_chunks::<8>();
    for (x, y) in left.iter().zip(right) {
        for j in 0..8 {
            partial[j] += x[j] * y[j];
        }
    }
    partial.iter().sum::<f32>() + la.iter().zip(lb).map(|(&x, &y)| x * y).sum::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use Kind::*;

    #[test]
    fn fused_expert_planes_keep_their_original_spacing() {
        let data: Vec<_> = (0..60).collect();
        let fused = Matrix {
            cols: 5,
            rows: 4,
            kind: F32,
            stride: 20,
            plane_stride: 80,
            data: bytemuck::cast_slice::<i32, u8>(&data),
        };
        let (gate, up) = fused.split(2);
        for i in 0..3 {
            let plane = fused.plane(i);
            assert_eq!(gate.plane(i).data, &plane.data[..40]);
            assert_eq!(up.plane(i).data, &plane.data[40..]);
        }
    }

    #[test]
    fn products_match_unpacked_reference_including_short_down_rows() {
        for kind in [
            Q8, Q3K, Q4K, Q5K, Q6K, Iq2S, Iq3Xxs, Iq3S, Iq4Xs, Iq4Nl, Q2_0, Q4_0, Q5_0, Q5_1,
        ] {
            let cols = if kind.block().0 == 256 { 2560 } else { 640 };
            let rows = 35;
            let stride = kind.bytes(cols).unwrap();
            // Exercise negative scales, signed Q8 values and both high bits
            // of every Q6_K group. Keep all generated f16 scales finite.
            let mask = if matches!(kind, Q8 | Q6K) { 0xfb } else { 0x7b };
            let data: Vec<_> = (0..stride * rows)
                .map(|i| ((i * 97 + 11) ^ (i >> 2)) as u8 & mask)
                .collect();
            let x: Vec<_> = (0..cols).map(|i| (i % 101) as f32 * 0.01 - 0.44).collect();
            let m = Matrix {
                cols,
                rows,
                kind,
                data: &data,
                stride,
                plane_stride: stride * rows,
            };
            let y = m.mul(&x);
            let mut many = x.repeat(super::super::BATCH);
            for (i, v) in many.iter_mut().enumerate() {
                *v *= 1. + (i / cols) as f32;
            }
            let alone: Vec<_> = many.chunks_exact(cols).flat_map(|v| m.mul(v)).collect();
            assert_eq!(m.mul(&many), alone, "batched {kind}");
            if matches!(kind, Q8 | Q6K) {
                for n in [2, 7, 15] {
                    assert_eq!(
                        m.mul(&many[..cols * n]),
                        alone[..rows * n],
                        "{kind} batch {n}"
                    );
                }
            }
            // Compare the entire tile against portable decoding, including
            // the two independently scaled halves of each IQ2_S group.
            let mut reference = vec![0.; alone.len()];
            super::rows(kind, &data, &many, &mut reference, cols);
            for (t, values) in alone.chunks_exact(rows).enumerate() {
                for (i, &value) in values.iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        reference[i * super::super::BATCH + t].to_bits(),
                        "{kind} token {t} row {i}"
                    );
                }
            }
            let mut row = vec![0.; cols];
            for (r, got) in y.iter().enumerate() {
                m.row(r, &mut row);
                let expected = row
                    .chunks(256)
                    .zip(x.chunks(256))
                    .map(|(w, v)| dot(w, v))
                    .sum::<f32>();
                assert_eq!(*got, expected, "{kind} row {r}");
            }
            let (a, b) = m.split(17);
            assert_eq!(a.mul(&x), y[..17]);
            assert_eq!(b.mul(&x), y[17..]);
        }
    }
}
