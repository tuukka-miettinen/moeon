//! CPU evaluator for the 40-block NemoChonk MXFP4 checkpoint. We share
//! only the GGUF reader and token list with the engine. Weights are
//! expanded directly to f64, including inside the routed experts.
mod attention;
mod blas;
mod experts;
mod recurrent;

use super::{VOCAB, read_ids};
use anyhow::{Context, Result, ensure};
use blas::Blas;
use half::f16;
use moeon_core::gguf::{Kind, Weights};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const D: usize = 3072;
type Rows = Vec<Vec<f64>>;

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum IndexTies {
    /// Prefer the earlier position in the sequence.
    Position,
    /// Prefer the lower GPU lane (position modulo 256), then the earlier position.
    Lane,
}

#[derive(clap::Args)]
pub(super) struct Reference {
    #[arg(long)]
    ids: PathBuf,
    /// Number of initial input tokens to process without saving scores.
    #[arg(long)]
    from: usize,
    /// Number of inputs to consume, excluding any extra next-token label.
    #[arg(long)]
    end: Option<usize>,
    /// How to break exact ties at the sparse attention cutoff.
    #[arg(long, value_enum, default_value = "position")]
    index_ties: IndexTies,
    #[arg(long)]
    out: PathBuf,
}

pub(super) fn evaluate(args: Reference) -> Result<()> {
    let ids = read_ids(&args.ids)?;
    let end = args.end.unwrap_or(ids.len());
    ensure!(
        args.from < end && end <= 65536 && matches!(ids.len().checked_sub(end), Some(0 | 1)),
        "expected 0 <= from < end <= 65536 and zero or one extra label"
    );
    let blas = Blas::load()?;
    let weights = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let mut dst = BufWriter::new(File::create_new(args.out)?);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
    pool.install(|| {
        let root = Layer {
            weights: &weights,
            blas: &blas,
            prefix: String::new(),
            index_ties: args.index_ties,
        };
        let mut streams = root.embed(&ids[..end])?;
        for i in 0..40 {
            let layer = Layer {
                prefix: format!("blk.{i}."),
                ..root
            };
            layer
                .advance(i, &mut streams)
                .with_context(|| format!("block {i}"))?;
            eprintln!("Evaluated block {}/40", i + 1);
        }
        // Keep the large vocabulary projection bounded even for long inputs.
        let mut bytes = Vec::with_capacity(4 * VOCAB);
        for chunk in streams[args.from..].chunks(128) {
            let hidden = root.read(chunk, "head", "output_norm")?;
            for row in root.q8("output", &hidden, VOCAB)? {
                bytes.clear();
                for x in row {
                    let y = x as f32;
                    ensure!(y.is_finite(), "non-finite reference score");
                    bytes.extend_from_slice(&y.to_le_bytes());
                }
                dst.write_all(&bytes)?;
            }
        }
        dst.flush()?;
        println!(
            "Saved {} CPU reference rows of {VOCAB} FP32 logits",
            end - args.from
        );
        Ok(())
    })
}

fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn activation(x: f64) -> f64 {
    let y = 16. * (x.max(0.) / 16.).tanh();
    y * y
}

fn rms(x: &mut [f64], weights: &[f64]) {
    assert_eq!(x.len(), weights.len());
    let ss = x.iter().map(|v| v * v).sum::<f64>();
    let inv = 1. / (ss / x.len() as f64 + 1e-5).sqrt();
    for (v, w) in x.iter_mut().zip(weights) {
        *v = *v * inv * w;
    }
}
fn unq(w: &[u8], out: &mut [f64]) {
    assert_eq!(w.len() * 32, out.len() * 34);
    for (b, d) in w
        .as_chunks::<34>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<32>().0)
    {
        let scale = f16::from_le_bytes([b[0], b[1]]).to_f64();
        for (x, &v) in d.iter_mut().zip(&b[2..]) {
            *x = scale * (v as i8 as f64);
        }
    }
}

struct Layer<'a> {
    weights: &'a Weights,
    blas: &'a Blas,
    prefix: String,
    index_ties: IndexTies,
}

impl Layer<'_> {
    fn tensor(&self, name: &str, kind: Kind, shape: &[usize]) -> Result<&[u8]> {
        let suffix = if name.ends_with(".bias") {
            ""
        } else {
            ".weight"
        };
        self.weights
            .checked(&format!("{}{name}{suffix}", self.prefix), kind, shape)
    }
    fn vector(&self, name: &str, size: usize) -> Result<Vec<f64>> {
        Ok(self
            .tensor(name, Kind::F32, &[size])?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b) as f64)
            .collect())
    }
    fn embed(&self, ids: &[u32]) -> Result<Rows> {
        let weights = self.tensor("token_embd", Kind::Q8, &[D, VOCAB])?;
        let stride = D / 32 * 34;
        Ok(ids
            .iter()
            .map(|&id| {
                let mut x = vec![0.; D];
                let start = id as usize * stride;
                unq(&weights[start..start + stride], &mut x);
                x.repeat(3)
            })
            .collect())
    }
    fn q8(&self, name: &str, x: &[Vec<f64>], height: usize) -> Result<Rows> {
        self.project(name, x, height, Kind::Q8)
    }
    fn project(&self, name: &str, x: &[Vec<f64>], height: usize, kind: Kind) -> Result<Rows> {
        let n = x.len();
        let k = x[0].len();
        let w = self.tensor(name, kind, &[k, height])?;
        let stride = kind.bytes(k)?;
        let inputs = x.concat();
        assert_eq!(inputs.len(), n * k);
        // Multiply 256 weight rows at a time so dequantized weights never
        // need to fit in memory all at once.
        let mut transposed = vec![0.; n * height];
        transposed
            .par_chunks_mut(n * 256)
            .zip(w.par_chunks(stride * 256))
            .for_each(|(dest, weights)| {
                let mut deq = vec![0.; weights.len() / stride * k];
                match kind {
                    Kind::Q8 => unq(weights, &mut deq),
                    Kind::F32 => {
                        for (v, &b) in deq.iter_mut().zip(weights.as_chunks::<4>().0) {
                            *v = f32::from_le_bytes(b) as f64;
                        }
                    }
                    _ => unreachable!(),
                }
                self.blas.gemm(&deq, &inputs, dest, k, true);
            });
        let mut output = vec![vec![0.; height]; n];
        output
            .par_chunks_mut(32)
            .enumerate()
            .for_each(|(i, group)| {
                for (j, src) in transposed.chunks_exact(n).enumerate() {
                    for (row, &v) in group.iter_mut().zip(&src[i * 32..]) {
                        row[j] = v;
                    }
                }
            });
        Ok(output)
    }
    fn read(&self, streams: &[Vec<f64>], part: &str, norm: &str) -> Result<Rows> {
        let coeff = self.vector(&format!("hc_{part}_read"), 3)?;
        let weight = self.vector(norm, D)?;
        Ok(streams
            .par_iter()
            .map(|s| {
                let mut x = (0..D)
                    .map(|i| s[i] * coeff[0] + s[D + i] * coeff[1] + s[2 * D + i] * coeff[2])
                    .collect::<Vec<_>>();
                rms(&mut x, &weight);
                x
            })
            .collect())
    }
    fn write(&self, streams: &mut [Vec<f64>], part: &str, update: &[Vec<f64>]) -> Result<()> {
        let coeff = self.vector(&format!("hc_{part}_write"), 3)?;
        let mix = self
            .tensor(&format!("hc_{part}_mix"), Kind::F16, &[3, 3])?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f64())
            .collect::<Vec<_>>();
        streams.par_iter_mut().zip(update).for_each(|(s, y)| {
            for i in 0..D {
                let (a, b, c) = (s[i], s[D + i], s[2 * D + i]);
                for j in 0..3 {
                    s[j * D + i] =
                        mix[3 * j] * a + mix[3 * j + 1] * b + mix[3 * j + 2] * c + coeff[j] * y[i];
                }
            }
        });
        Ok(())
    }
    fn advance(&self, i: usize, streams: &mut [Vec<f64>]) -> Result<()> {
        let attention_only = [2, 6, 11, 16, 21, 26, 31, 35].contains(&i);
        // A routed block reads its shortcut before the attention update.
        let shortcut = if !attention_only && (2..38).contains(&i) {
            Some(self.read(streams, "moe", "ffn_pre_exp_norm")?)
        } else {
            None
        };
        let x = self.read(streams, "attn", "attn_norm")?;
        let context = if [3, 7, 12, 17, 22, 27, 32, 36].contains(&i) {
            self.attention(&x)?
        } else {
            self.delta(&x)?
        };
        self.write(streams, "attn", &self.q8("attn_output", &context, D)?)?;
        if attention_only {
            return Ok(());
        }
        let (up, down, width) = if shortcut.is_some() {
            ("ffn_up_shexp", "ffn_down_shexp", 4096)
        } else {
            ("ffn_up", "ffn_down", 12288)
        };
        let x = self.read(streams, "ffn", "ffn_norm")?;
        let mut expanded = self.q8(up, &x, width)?;
        expanded
            .par_iter_mut()
            .flatten()
            .for_each(|v| *v = activation(*v));
        let mut y = self.q8(down, &expanded, D)?;
        if let Some(input) = shortcut {
            for (dst, src) in y.iter_mut().zip(self.routed(&input)?) {
                for (a, b) in dst.iter_mut().zip(src) {
                    *a += b;
                }
            }
        }
        self.write(streams, "ffn", &y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q8_uses_signed_levels_and_fp16_scale() {
        let mut w = [0; 34];
        w[0..2].copy_from_slice(&0xb800u16.to_le_bytes());
        w[2..6].copy_from_slice(&[0x80, 0xff, 0x01, 0x7f]);
        let mut x = [0.; 32];
        unq(&w, &mut x);
        assert_eq!(&x[..4], &[64., 0.5, -0.5, -63.5]);
        assert!(x[4..].iter().all(|v| *v == 0.));
    }
}
