//! Validate the complete BF16 sidecar before packing it. Each frame has
//! one copy in host RAM. Only two frames need to fit on the device.
use super::{
    D, FF, HEADS, ImageFormat, LAYERS, OUT, Projector,
    image::{EDGE, PATCH, PIXELS},
};
use crate::gguf::{Kind, Weights};
use anyhow::{Context, Result, ensure};
use moeon_hip::{Device, Host};
use std::path::Path;

const PROJECTIONS: [(&str, usize, usize); 7] = [
    ("attn_q", D, D),
    ("attn_k", D, D),
    ("attn_v", D, D),
    ("attn_out", D, D),
    ("ffn_gate", D, FF),
    ("ffn_up", D, FF),
    ("ffn_down", FF, D),
];

pub(super) struct Frame {
    pub data: Host,
    pub offsets: Vec<u64>,
}

enum Tensor<'a> {
    Bytes(&'a [u8]),
    Matrix { data: &'a [u8], width: usize },
}

impl Tensor<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Bytes(b) | Self::Matrix { data: b, .. } => b.len(),
        }
    }
}

// Transpose the two middle axes of [row-tile, row, k-tile, k].
// GPU lanes can then read one whole contraction interval contiguously.
fn pack(dst: &mut [u8], src: &[u8], width: usize) {
    let group = 16 * width * 2;
    for (to, from) in dst.chunks_exact_mut(group).zip(src.chunks_exact(group)) {
        for (k, tile) in to.as_chunks_mut::<512>().0.iter_mut().enumerate() {
            for (row, v) in tile.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                let at = row * width * 2 + k * 32;
                v.copy_from_slice(&from[at..at + 32]);
            }
        }
    }
}

impl Frame {
    fn new(d: &Device, tensors: &[Tensor<'_>]) -> Result<Self> {
        let mut data = d.registered(tensors.iter().map(Tensor::len).sum())?;
        // SAFETY: this is a fresh allocation, filled before its first transfer.
        let bytes = unsafe { data.as_bytes_mut() };
        let mut offsets = Vec::new();
        let mut start = 0;
        for t in tensors {
            let dst = &mut bytes[start..start + t.len()];
            offsets.push(start as u64);
            match t {
                Tensor::Bytes(src) => dst.copy_from_slice(src),
                Tensor::Matrix { data, width } => pack(dst, data, *width),
            }
            start += t.len();
        }
        Ok(Self { data, offsets })
    }
}

fn layer(w: &Weights, i: usize) -> Result<Vec<Tensor<'_>>> {
    let mut list = Vec::new();
    for (name, width, rows) in PROJECTIONS {
        let data = w.checked(
            &format!("v.blk.{i}.{name}.weight"),
            Kind::Bf16,
            &[width, rows],
        )?;
        list.push(Tensor::Matrix { data, width });
    }
    for j in [1, 2] {
        list.push(Tensor::Bytes(w.checked(
            &format!("v.blk.{i}.ln{j}.weight"),
            Kind::F32,
            &[D],
        )?));
    }
    Ok(list)
}

impl Projector {
    pub(crate) fn open(d: &Device, path: &Path) -> Result<Self> {
        let w = Weights::single(path)?;
        for (key, expected) in [
            ("general.architecture", "clip"),
            ("general.type", "mmproj"),
            ("clip.projector_type", "pixtral"),
            ("clip.vision.image_resize_algo", "bicubic_opencv"),
        ] {
            ensure!(
                w.meta.text.get(key).map(String::as_str) == Some(expected),
                "expected {key} = {expected}"
            );
        }
        for (field, size) in [
            ("projection_dim", OUT),
            ("embedding_length", D),
            ("attention.head_count", HEADS),
            ("feed_forward_length", FF),
            ("block_count", LAYERS),
            ("patch_size", PATCH),
            ("preproc_image_size", EDGE),
            ("spatial_merge_size", 2),
        ] {
            w.meta
                .require(&format!("clip.vision.{field}"), size as u64)?;
        }
        w.meta.require("clip.has_vision_encoder", 1)?;
        w.meta.require("clip.use_silu", 1)?;
        w.meta.require(
            "clip.vision.attention.layer_norm_epsilon",
            1e-5f32.to_bits() as u64,
        )?;
        w.meta
            .require("clip.rope.freq_base", 10000f32.to_bits() as u64)?;
        let mean = *w
            .meta
            .rgb
            .get("clip.vision.image_mean")
            .context("missing RGB means")?;
        let std = *w
            .meta
            .rgb
            .get("clip.vision.image_std")
            .context("missing RGB deviations")?;
        ensure!(
            std.into_iter().all(|x| x > 0.),
            "invalid image standard deviation"
        );
        let format = ImageFormat { mean, std };
        let floats = |name, shape: &[usize]| -> Result<&[f32]> {
            bytemuck::try_cast_slice(w.checked(name, Kind::F32, shape)?)
                .map_err(|_| anyhow::anyhow!("misaligned tensor {name}"))
        };
        let row_break = floats("v.token_embd.img_break", &[OUT])?.to_vec();
        let conv = floats("v.patch_embd.weight", &[PATCH, PATCH, 3, D])?;
        let before = w.checked("v.pre_ln.weight", Kind::F32, &[D])?;
        let blocks = (0..LAYERS)
            .map(|i| layer(&w, i))
            .collect::<Result<Vec<_>>>()?;
        let norm = w.checked("mm.input_norm.weight", Kind::F32, &[D])?;
        let merger = floats("mm.patch_merger.weight", &[4 * D, D])?;
        let first = w.checked("mm.1.weight", Kind::Bf16, &[D, OUT])?;
        let last = w.checked("mm.2.weight", Kind::Bf16, &[OUT, OUT])?;
        // The GGUF labels the merger F32, but the original values are BF16.
        // Require an exact conversion instead of silently rounding a new file.
        let mut compact = Vec::with_capacity(merger.len());
        for v in merger {
            ensure!(
                v.to_bits() & 65535 == 0,
                "expected an exact BF16 patch merger"
            );
            compact.push((v.to_bits() >> 16) as u16);
        }
        let mut kernel = vec![0f32; PIXELS * D];
        for (o, weights) in conv.as_chunks::<PIXELS>().0.iter().enumerate() {
            for (k, &v) in weights.iter().enumerate() {
                kernel[k * D + o] = v;
            }
        }
        let mut frames = Vec::with_capacity(LAYERS + 2);
        frames.push(Frame::new(
            d,
            &[
                Tensor::Bytes(bytemuck::cast_slice(&kernel)),
                Tensor::Bytes(before),
            ],
        )?);
        for block in blocks {
            frames.push(Frame::new(d, &block)?);
        }
        frames.push(Frame::new(
            d,
            &[
                Tensor::Bytes(norm),
                Tensor::Matrix {
                    data: bytemuck::cast_slice(&compact),
                    width: 4 * D,
                },
                Tensor::Matrix {
                    data: first,
                    width: D,
                },
                Tensor::Matrix {
                    data: last,
                    width: OUT,
                },
            ],
        )?);
        w.release_sidecar();
        let frame_bytes = frames.iter().map(|f| f.data.size()).max().unwrap();
        Ok(Self {
            format,
            frames,
            frame_bytes,
            row_break,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn weight_tiles_keep_both_bytes_in_row_order() {
        let src: Vec<_> = (0..48 * 64).map(|i| i as u16).collect();
        let mut packed = vec![0u16; src.len()];
        pack(
            bytemuck::cast_slice_mut(&mut packed),
            bytemuck::cast_slice(&src),
            64,
        );
        for r in 0..48 {
            for k in 0..64 {
                let i = ((r / 16 * 4 + k / 16) * 16 + r % 16) * 16 + k % 16;
                assert_eq!(packed[i], src[r * 64 + k]);
            }
        }
    }
}
