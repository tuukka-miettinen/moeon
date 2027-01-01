//! Device weight layout. The text trunk is never requantized. Gate/up rows
//! are interleaved by tile. Normalization vectors and injection rows stay F32.
use super::{Checkpoint, Device, Family, M, MIB, Matrix, layout, pack};
use crate::{gguf::Kind, thermal::Monitor};
use anyhow::{Context, Result, ensure};
use bytemuck::Pod;
use moeon_hip::{Buffer, Host};
use rayon::prelude::*;

#[derive(Clone, Copy, Default)]
pub(super) struct Mat {
    pub w: u64,
    pub scales: u64,
    pub cols: usize,
    pub rows: usize,
    pub factor: f32,
}
#[derive(Clone, Copy)]
pub(super) struct Mix {
    pub norm: u64,
    pub inject: u64,
    pub down: Mat,
    pub up: Mat,
}
#[derive(Clone, Copy)]
pub(super) struct Delta {
    pub proj: Mat,
    pub out: Mat,
    pub conv: u64,
    pub decay: u64,
    pub bias: u64,
    pub norm: u64,
}
#[derive(Clone, Copy)]
pub(super) struct Attention {
    pub proj: Mat,
    pub index: Mat,
    pub out: Mat,
    pub nq: u64,
    pub nk: u64,
    pub niq: u64,
    pub nik: u64,
}
#[derive(Clone, Copy)]
pub(super) enum Mixer {
    Delta(Delta),
    Sparse(Attention),
}
#[derive(Clone, Copy)]
pub(super) struct Ffn {
    pub router: Mat,
    pub gate: u64,
    pub up: Mat,
    pub down: Mat,
    pub kind: u32,
}
#[derive(Clone, Copy)]
pub(super) struct Layer {
    pub first: Mix,
    pub mixer: Mixer,
    pub second: Mix,
    pub ffn: Ffn,
}
#[derive(Clone, Copy)]
pub(super) struct Draft {
    pub en: u64,
    pub hn: u64,
    pub join: Mat,
    pub layer: Layer,
    pub head: Mix,
}
#[derive(Clone, Copy)]
pub(super) struct Ple {
    pub kv: Mat,
    pub nq: u64,
    pub nk: u64,
    pub nc: u64,
    pub conv: u64,
}

pub(super) struct Model {
    pub layers: Vec<Layer>,
    pub draft: Option<Draft>,
    pub head: Mix,
    pub output: u64,
    pub ple: Ple,
    pub table: Host,
    pub embedding: Host,
    pub rot: u64,
    _dense: Buffer,
}

struct Loader {
    storage: Buffer,
    offset: usize,
    draft: bool,
}

impl Loader {
    fn put<T: Pod>(&mut self, data: &[T]) -> Result<u64> {
        // HIP rounds hundreds of separately allocated matrices to large
        // pages. One aligned pool avoids losing almost 900 MiB that way.
        let p = self.storage.addr() + self.offset as u64;
        self.storage.write(self.offset, data)?;
        self.offset += size_of_val(data).next_multiple_of(256);
        Ok(p)
    }
    fn stacked(&mut self, parts: &[Matrix<'_>], order: impl Fn(usize) -> usize) -> Result<Mat> {
        let cols = parts[0].cols;
        let rows: usize = parts.iter().map(|m| m.rows).sum();
        let data = pack::q8(parts, order, self.draft)?;
        let w = self.put(&data)?;
        Ok(Mat {
            w,
            scales: w + (rows * cols) as u64,
            rows,
            cols,
            factor: 1.,
        })
    }
    fn q8(&mut self, parts: &[Matrix<'_>]) -> Result<Mat> {
        self.stacked(parts, |r| r)
    }
    fn half(&mut self, parts: &[Matrix<'_>]) -> Result<Mat> {
        let (data, factor) = pack::half(parts)?;
        Ok(Mat {
            w: self.put(&data)?,
            scales: 0,
            cols: parts[0].cols,
            rows: parts.iter().map(|m| m.rows).sum(),
            factor,
        })
    }
    fn mix(&mut self, m: &layout::Mix<'_>) -> Result<Mix> {
        Ok(Mix {
            norm: self.put(&m.norm)?,
            inject: match m.inject {
                Some(rows) => self.put(&rows.values())?,
                None => 0,
            },
            down: self.q8(&[m.down])?,
            up: self.stacked(&[m.up], pack::stream)?,
        })
    }
    fn layer(&mut self, l: &layout::Layer<'_>) -> Result<Layer> {
        let mixer = match &l.attention {
            layout::Attention::Delta(a) => Mixer::Delta(Delta {
                proj: self.q8(&[a.qkv, a.z, a.beta, a.alpha])?,
                out: self.q8(&[a.out])?,
                conv: self.put(&a.conv)?,
                decay: self.put(&a.a)?,
                bias: self.put(&a.bias)?,
                norm: self.put(&a.norm)?,
            }),
            layout::Attention::Sparse(a) => Mixer::Sparse(Attention {
                proj: self.q8(&[a.q, a.k, a.v])?,
                index: if self.draft {
                    Mat::default()
                } else {
                    self.half(&[a.index_q, a.index_k])?
                },
                out: self.q8(&[a.out])?,
                nq: self.put(&a.q_norm)?,
                nk: self.put(&a.k_norm)?,
                niq: self.put(&a.index_q_norm)?,
                nik: self.put(&a.index_k_norm)?,
            }),
        };
        let ffn = Ffn {
            router: self.half(&[l.router])?,
            gate: self.put(&l.shared_gate.values())?,
            up: self.stacked(&[l.shared.gate, l.shared.up], |i| pack::pair(i % M, i / M))?,
            down: self.q8(&[l.shared.down])?,
            kind: pack::kind(l.experts.gate.kind, l.experts.up.kind, l.experts.down.kind)?,
        };
        Ok(Layer {
            first: self.mix(&l.attn_mix)?,
            mixer,
            second: self.mix(&l.ffn_mix)?,
            ffn,
        })
    }
}

fn table(d: &Device, m: Matrix<'_>) -> Result<Host> {
    ensure!(
        m.kind == Kind::Iq4Nl,
        "Qwen4 fast path requires IQ4_NL embeddings, found {}",
        m.kind
    );
    let mut store = d.registered(m.data.len())?;
    // SAFETY: the DMA address has not been published to a stream yet.
    unsafe { store.as_bytes_mut() }
        .par_chunks_mut(MIB)
        .zip(m.data.par_chunks(MIB))
        .for_each(|(a, b)| a.copy_from_slice(b));
    Ok(store)
}

pub(super) fn check(cp: &Checkpoint) -> Result<()> {
    ensure!(cp.dims.family == Family::Qwen4, "expected Qwen4 35B-A3B");
    // ple_row uses constants to strength-reduce the 16 remainders. Bounds
    // and prefix sums have already been checked by Hashes::validate.
    ensure!(
        cp.hashes.multipliers == [23703573157769, 20109073645365, 8052911324071]
            && cp.hashes.sizes
                == [
                    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
                ],
        "unsupported Qwen4 n-gram parameters"
    );
    Ok(())
}

impl Model {
    pub fn load(
        d: &Device,
        net: &layout::Network<'_>,
        draft: Option<&layout::Draft<'_>>,
        monitor: &mut Monitor,
    ) -> Result<Self> {
        let mut loader = Loader {
            // The checked UD-Q4_K_XL layout uses 2295.50 MiB, plus
            // 53.46 MiB for MTP and 512 KiB for rotary frequencies.
            storage: d.allocate(if draft.is_some() {
                2352 * MIB
            } else {
                2298 * MIB
            })?,
            offset: 0,
            draft: false,
        };
        let mut layers = Vec::new();
        for (i, l) in net.layers.iter().enumerate() {
            layers.push(
                loader
                    .layer(l)
                    .with_context(|| format!("Qwen4 block {i}"))?,
            );
            monitor.poll(d)?;
        }
        let p = &net.ple;
        let ple = Ple {
            kv: loader.half(&[p.key, p.value])?,
            nq: loader.put(&p.query_norm)?,
            nk: loader.put(&p.key_norm)?,
            nc: loader.put(&p.conv_norm)?,
            conv: loader.put(&p.conv)?,
        };
        let head = loader.mix(&net.head)?;
        let output = loader.put(&pack::head(net.output)?)?;
        loader.draft = true;
        let draft = match draft {
            None => None,
            Some(t) => Some(Draft {
                en: loader.put(&t.embed_norm)?,
                hn: loader.put(&t.hidden_norm)?,
                join: loader.q8(&[t.join])?,
                layer: loader.layer(&t.block)?,
                head: loader.mix(&t.head)?,
            }),
        };
        let mut angles = Vec::with_capacity(2048 * 64);
        for n in 0..2048 {
            let position = if n < 1024 { n } else { (n - 1024) * 1024 };
            for i in 0..32 {
                let v = (position as f64) * 10_000_000_f64.powf(-(i as f64) / 32.);
                angles.extend([v.cos() as f32, v.sin() as f32]);
            }
        }
        let rot = loader.put(&angles)?;
        let embedding = table(d, net.embedding)?;
        let table = table(d, p.table)?;
        Ok(Self {
            layers,
            draft,
            head,
            output,
            ple,
            table,
            embedding,
            rot,
            _dense: loader.storage,
        })
    }
}
