use super::quant;
use crate::gguf::{Kind, Weights};
use anyhow::{Context, Result, ensure};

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
}
