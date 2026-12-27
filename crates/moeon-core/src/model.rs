//! Typed checkpoint layout. Widths are checked before a device address
//! is used, including the eight attention-only layers and the four dense FFNs.
use crate::{
    gguf::{Kind, Weights},
    residency::Bank,
};
use anyhow::{Context, Result, ensure};
use moeon_hip::{Buffer, Device};

pub(crate) const D: usize = 3072;
pub const VOCAB: usize = 262144;

pub(crate) struct Read {
    pub coeff: Buffer,
    pub norm: Buffer,
}
pub(crate) struct Write {
    pub mix: Buffer,
    pub coeff: Buffer,
}
pub(crate) struct Gdp {
    pub conv: Buffer,
    pub alpha: Buffer,
    pub beta: Buffer,
    pub rate: Buffer,
    pub dt: Buffer,
    pub gate: Buffer,
    pub norm: Buffer,
    pub index: usize,
}
pub(crate) struct Mqa {
    pub key: Buffer,
    pub query: Buffer,
    pub proj: Buffer,
    pub kn: Buffer,
    pub kb: Buffer,
    pub qn: Buffer,
    pub qb: Buffer,
    pub index: usize,
}
pub(crate) enum Attention {
    Delta(Gdp),
    Sparse(Mqa),
}

pub(crate) struct Routed {
    pub read: Read,
    pub gate: Buffer,
    pub bias: Vec<f32>,
    pub shrink: Buffer,
    pub norm: Buffer,
    pub expand: Buffer,
    pub bank: Bank,
}
pub(crate) struct Ffn {
    pub read: Read,
    pub write: Write,
    pub up: Buffer,
    pub down: Buffer,
    pub routed: Option<Box<Routed>>,
}
pub(crate) struct Block {
    pub read: Read,
    pub write: Write,
    pub q: Buffer,
    pub k: Buffer,
    pub v: Buffer,
    pub out: Buffer,
    pub attention: Attention,
    pub ffn: Option<Ffn>,
}
pub(crate) struct Model {
    pub embed: Buffer,
    pub blocks: Vec<Block>,
    pub head: Read,
    pub output: Buffer,
}

struct Loader<'a> {
    d: &'a Device,
    w: &'a Weights,
    prefix: String,
}
impl Loader<'_> {
    fn tensor(&self, name: &str, kind: Kind, dims: &[usize]) -> Result<&[u8]> {
        let suffix = if name.ends_with(".bias") {
            ""
        } else {
            ".weight"
        };
        self.w
            .checked(&format!("{}{name}{suffix}", self.prefix), kind, dims)
    }
    fn upload(&self, name: &str, kind: Kind, dims: &[usize]) -> Result<Buffer> {
        self.d.upload(self.tensor(name, kind, dims)?)
    }
    fn vector(&self, key: &str, len: usize) -> Result<Buffer> {
        self.upload(key, Kind::F32, &[len])
    }
    fn q(&self, key: &str, n: usize, m: usize) -> Result<Buffer> {
        self.upload(key, Kind::Q8, &[n, m])
    }
    fn read(&self, which: &str, norm: &str) -> Result<Read> {
        Ok(Read {
            coeff: self.vector(&format!("hc_{which}_read"), 3)?,
            norm: self.vector(norm, D)?,
        })
    }
    fn write(&self, which: &str) -> Result<Write> {
        Ok(Write {
            mix: self.upload(&format!("hc_{which}_mix"), Kind::F16, &[3, 3])?,
            coeff: self.vector(&format!("hc_{which}_write"), 3)?,
        })
    }
    fn gdp(&self, index: usize) -> Result<Gdp> {
        Ok(Gdp {
            conv: self.upload("ssm_conv1d", Kind::F32, &[4, 16896])?,
            alpha: self.q("ssm_alpha", D, 24)?,
            beta: self.q("ssm_beta", D, 72)?,
            rate: self.vector("ssm_a", 24)?,
            dt: self.vector("ssm_dt.bias", 24)?,
            gate: self.q("attn_gate", D, 1536)?,
            norm: self.vector("ssm_norm", 1536)?,
            index,
        })
    }
    fn mqa(&self, index: usize) -> Result<Mqa> {
        Ok(Mqa {
            key: self.q("indexer.attn_k", D, 128)?,
            query: self.q("indexer.attn_q_b", D, 512)?,
            proj: self.q("indexer.proj", D, 4)?,
            kn: self.vector("indexer.k_norm", 128)?,
            kb: self.vector("indexer.k_norm.bias", 128)?,
            qn: self.vector("indexer.q_norm", D)?,
            qb: self.vector("indexer.q_norm.bias", D)?,
            index,
        })
    }
    fn routed(&self, hot: usize) -> Result<Routed> {
        let bias = self
            .tensor("exp_probs_b.bias", Kind::F32, &[512])?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect();
        Ok(Routed {
            read: self.read("moe", "ffn_pre_exp_norm")?,
            gate: self.upload("ffn_gate_inp", Kind::F32, &[D, 512])?,
            bias,
            shrink: self.q("ffn_latent_down", D, 768)?,
            norm: self.vector("ffn_routed_norm", 768)?,
            expand: self.q("ffn_latent_up", 768, D)?,
            bank: Bank::new(
                self.d,
                hot,
                self.tensor("ffn_up_exps", Kind::Mx4, &[768, 4096, 512])?,
                self.tensor("ffn_down_exps", Kind::Mx4, &[4096, 768, 512])?,
            )?,
        })
    }
    fn ffn(&self, dense: bool, hot: usize) -> Result<Ffn> {
        let (up, down, routed) = if dense {
            (
                self.q("ffn_up", D, 12288)?,
                self.q("ffn_down", 12288, D)?,
                None,
            )
        } else {
            (
                self.q("ffn_up_shexp", D, 4096)?,
                self.q("ffn_down_shexp", 4096, D)?,
                Some(Box::new(self.routed(hot)?)),
            )
        };
        Ok(Ffn {
            read: self.read("ffn", "ffn_norm")?,
            write: self.write("ffn")?,
            up,
            down,
            routed,
        })
    }
    fn block(&self, i: usize, ng: &mut usize, nm: &mut usize, hot: usize) -> Result<Block> {
        let (q, k, v, out, attention) = if [3, 7, 12, 17, 22, 27, 32, 36].contains(&i) {
            let m = self.mqa(*nm)?;
            *nm += 1;
            (4096, 256, 256, 4096, Attention::Sparse(m))
        } else {
            let g = self.gdp(*ng)?;
            *ng += 1;
            (3072, 9216, 4608, 1536, Attention::Delta(g))
        };
        let ffn = if [2, 6, 11, 16, 21, 26, 31, 35].contains(&i) {
            None
        } else {
            Some(self.ffn(!(2..38).contains(&i), hot)?)
        };
        Ok(Block {
            read: self.read("attn", "attn_norm")?,
            write: self.write("attn")?,
            q: self.q("attn_q", D, q)?,
            k: self.q("attn_k", D, k)?,
            v: self.q("attn_v", D, v)?,
            out: self.q("attn_output", out, D)?,
            attention,
            ffn,
        })
    }
}
impl Model {
    pub fn load(d: &Device, w: &Weights, hot: usize) -> Result<Self> {
        let mut l = Loader {
            d,
            w,
            prefix: String::new(),
        };
        let head = l.read("head", "output_norm")?;
        let embed = l.q("token_embd", D, VOCAB)?;
        let output = l.q("output", D, VOCAB)?;
        let mut blocks = Vec::with_capacity(40);
        let (mut ng, mut nm) = (0, 0);
        let start = std::time::Instant::now();
        for i in 0..40 {
            l.prefix = format!("blk.{i}.");
            blocks.push(
                l.block(i, &mut ng, &mut nm, hot)
                    .with_context(|| format!("loading block {i}"))?,
            );
            if i % 5 == 4 {
                eprintln!(
                    "loaded {:2}/40 blocks in {:.1}s",
                    i + 1,
                    start.elapsed().as_secs_f32()
                );
            }
        }
        ensure!(ng == 32 && nm == 8, "invalid attention layout");
        Ok(Model {
            embed,
            head,
            output,
            blocks,
        })
    }
}
