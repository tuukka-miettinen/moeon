//! Pack the checked Qwen4 BF16 projector once in page-locked RAM.
//! Offsets are relative to the temporary copy in the shared GPU arena.
use super::{D, F, H, HEADS, LAYERS, PATCH, PX};
use crate::gguf::{Kind, Weights};
use anyhow::{Result, ensure};
use moeon_hip::{Device, Host};
use std::path::Path;

#[derive(Clone, Copy)]
pub(super) struct Linear {
    pub offset: u64,
    pub cols: usize,
    pub rows: usize,
}
pub(super) struct Block {
    pub qkv: Linear,
    pub out: Linear,
    pub up: Linear,
    pub down: Linear,
    pub norm: u64,
}
pub(super) struct Model {
    pub packed: Host,
    pub blocks: Vec<Block>,
    pub merge: Linear,
    pub project: Linear,
    pub final_norm: u64,
}
const fn size(cols: usize, rows: usize) -> usize {
    (cols.next_multiple_of(32) * 2 + 4) * rows.next_multiple_of(32)
}
const EARLY: usize = (PX + 1 + 48 * 48) * D * 4;
const BLOCK: usize = size(D, 3 * D) + size(D, D) + size(D, F) + size(F, D) + 4 * D * 4;
const END: usize = size(4 * D, 4 * D) + size(4 * D, H) + 2 * D * 4;
const TOTAL: usize = EARLY + LAYERS * BLOCK + END;

struct Loader<'a> {
    weights: &'a Weights,
    data: &'a mut [u8],
    at: usize,
}
impl Loader<'_> {
    fn floats(&mut self, name: &str, shape: &[usize]) -> Result<()> {
        let src = self.weights.checked(name, Kind::F32, shape)?;
        self.data[self.at..self.at + src.len()].copy_from_slice(src);
        self.at += src.len();
        Ok(())
    }
    fn matrix(&mut self, name: &str, cols: usize, rows: usize) -> Result<Linear> {
        let src = self
            .weights
            .checked(&format!("{name}.weight"), Kind::Bf16, &[cols, rows])?;
        let dst = Linear {
            offset: self.at as u64,
            cols: cols.next_multiple_of(32),
            rows: rows.next_multiple_of(32),
        };
        // Newly registered anonymous pages start at zero, including any
        // padded rows and columns. The feed-forward width is 4304.
        for (row, data) in self.data[self.at..]
            .chunks_exact_mut(2 * dst.cols)
            .zip(src.chunks_exact(2 * cols))
        {
            row[..data.len()].copy_from_slice(data);
        }
        self.at += 2 * dst.cols * dst.rows;
        self.floats(&format!("{name}.bias"), &[rows])?;
        self.at += (dst.rows - rows) * 4;
        Ok(dst)
    }
    fn norm(&mut self, name: &str) -> Result<u64> {
        let at = self.at as u64;
        self.floats(&format!("{name}.weight"), &[D])?;
        self.floats(&format!("{name}.bias"), &[D])?;
        Ok(at)
    }
}

impl Model {
    pub fn load(d: &Device, path: &Path) -> Result<Self> {
        let weights = Weights::single(path)?;
        let m = &weights.meta;
        for (field, expect) in [
            ("general.architecture", "clip"),
            ("general.type", "mmproj"),
            ("clip.projector_type", "qwen3vl_merger"),
        ] {
            ensure!(
                m.text.get(field).map(String::as_str) == Some(expect),
                "expected {field} = {expect} for Qwen4"
            );
        }
        for (key, n) in [
            ("block_count", LAYERS),
            ("projection_dim", H),
            ("embedding_length", D),
            ("attention.head_count", HEADS),
            ("feed_forward_length", F),
            ("patch_size", PATCH),
            ("spatial_merge_size", 2),
            (
                "attention.layer_norm_epsilon",
                super::EPS.to_bits() as usize,
            ),
        ] {
            m.require(&format!("clip.vision.{key}"), n as u64)?;
        }
        for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
            ensure!(
                m.rgb.get(key) == Some(&[0.5; 3]),
                "unsupported Qwen4 image normalization"
            );
        }
        m.require("clip.has_vision_encoder", 1)?;
        m.require("clip.use_gelu", 1)?;
        let mut packed = d.registered(TOTAL)?;
        // SAFETY: this is a newly allocated, zero-filled anonymous mapping.
        let data = unsafe { packed.as_bytes_mut() };
        let frames = |name| -> Result<&[f32]> {
            let src = weights.checked(name, Kind::F32, &[PATCH, PATCH, 3, D])?;
            Ok(bytemuck::cast_slice(src))
        };
        let a = frames("v.patch_embd.weight")?;
        let b = frames("v.patch_embd.weight.1")?;
        let patch: &mut [f32] = bytemuck::cast_slice_mut(&mut data[..PX * D * 4]);
        for row in 0..D {
            for col in 0..PX {
                patch[col * D + row] = a[row * PX + col] + b[row * PX + col];
            }
        }
        let mut w = Loader {
            weights: &weights,
            data,
            at: PX * D * 4,
        };
        w.floats("v.patch_embd.bias", &[D])?;
        w.floats("v.position_embd.weight", &[D, 48 * 48])?;
        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let name = |suffix: &str| format!("v.blk.{i}.{suffix}");
            blocks.push(Block {
                qkv: w.matrix(&name("attn_qkv"), D, 3 * D)?,
                out: w.matrix(&name("attn_out"), D, D)?,
                up: w.matrix(&name("ffn_up"), D, F)?,
                down: w.matrix(&name("ffn_down"), F, D)?,
                norm: w.norm(&name("ln1"))?,
            });
            w.norm(&name("ln2"))?;
        }
        let merge = w.matrix("mm.0", 4 * D, 4 * D)?;
        let project = w.matrix("mm.2", 4 * D, H)?;
        let final_norm = w.norm("v.post_ln")?;
        ensure!(w.at == TOTAL, "unexpected Qwen4 projector layout");
        Ok(Self {
            packed,
            blocks,
            merge,
            project,
            final_norm,
        })
    }
}
