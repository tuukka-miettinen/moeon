//! Typed checkpoint layout. Widths are checked before a device address
//! is used, including the eight attention-only layers and the four dense FFNs.
use crate::{
    gguf::{Kind, Weights},
    residency::{Bank, BankLoader},
};
use anyhow::{Context, Result, ensure};
use moeon_hip::{Buffer, Device, Host};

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

pub(crate) struct Gate {
    pub weights: Buffer,
    pub bf16: bool,
}
impl Gate {
    pub fn addr(&self) -> u64 {
        self.weights.addr()
    }
}

pub(crate) struct Routed {
    pub read: Read,
    pub gate: Gate,
    pub bias: Buffer,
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
    pub draft: Option<Draft>,
    /// Only one 3,264-byte row is touched per token. Map this table
    /// into the GPU address space and keep expert weights in its place.
    pub embed: Host,
    pub blocks: Vec<Block>,
    pub head: Read,
    pub output: Buffer,
    pub interleaved: bool,
}

/// A single prediction block. It has one residual stream and shares
/// the token embedding and vocabulary head with the target.
pub(crate) struct Draft {
    pub eh: Buffer,
    pub en: Buffer,
    pub hn: Buffer,
    pub head: Buffer,
    pub attn: Buffer,
    pub q: Buffer,
    pub k: Buffer,
    pub v: Buffer,
    pub out: Buffer,
    pub indexer: Mqa,
    pub ffn: Buffer,
    pub shortcut: Buffer,
    pub gate: Gate,
    pub bias: Buffer,
    pub shrink: Buffer,
    pub expand: Buffer,
    pub norm: Buffer,
    pub up: Buffer,
    pub down: Buffer,
    pub shared_up: Buffer,
    pub shared_down: Buffer,
    // Keep the validated, read-only mapping for restoring the two expert
    // matrices. The file cache can reclaim its pages while they are idle.
    source: Weights,
}

impl Draft {
    pub fn load(dev: &Device, w: Weights) -> Result<Self> {
        let l = Loader {
            d: dev,
            w: &w,
            prefix: "blk.40.".into(),
        };
        let [q, k, v, out] = l.projections(4096, 256, 256, 4096)?;
        let (gate, shrink, expand) = l.route_weights()?;
        let [shared_up, shared_down] = l.feed_forward(false)?;
        let mut draft = Self {
            eh: l.q("nextn.eh_proj", D * 2, D)?,
            en: l.vector("nextn.enorm", D)?,
            hn: l.vector("nextn.hnorm", D)?,
            head: l.vector("nextn.shared_head_norm", D)?,
            attn: l.vector("attn_norm", D)?,
            q,
            k,
            v,
            out,
            indexer: l.mqa(8)?,
            ffn: l.vector("ffn_norm", D)?,
            shortcut: l.vector("ffn_pre_exp_norm", D)?,
            gate,
            bias: l.vector("exp_probs_b.bias", 512)?,
            shrink,
            expand,
            norm: l.vector("ffn_routed_norm", 768)?,
            up: l.upload("ffn_up_exps", Kind::Mx4, &[768, 4096, 512])?,
            down: l.upload("ffn_down_exps", Kind::Mx4, &[4096, 768, 512])?,
            shared_up,
            shared_down,
            source: w,
        };
        draft.source.release_window();
        Ok(draft)
    }

    pub fn restore_experts(&self, mut poll: impl FnMut() -> Result<()>) -> Result<()> {
        const CHUNK: usize = 64 << 20;
        for (name, buffer) in [
            ("blk.40.ffn_up_exps.weight", &self.up),
            ("blk.40.ffn_down_exps.weight", &self.down),
        ] {
            let data = self.source.data(name)?;
            ensure!(data.len() == buffer.size(), "invalid draft expert size");
            for (i, chunk) in data.chunks(CHUNK).enumerate() {
                poll()?;
                buffer.write(i * CHUNK, chunk)?;
            }
        }
        Ok(())
    }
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
    /// Store FP32 router weights losslessly as BF16 only when every
    /// element has zero low bits. Group them with the latent projections.
    fn route_weights(&self) -> Result<(Gate, Buffer, Buffer)> {
        let bytes = self.tensor("ffn_gate_inp", Kind::F32, &[D, 512])?;
        let words: &[u32] = bytemuck::cast_slice(bytes);
        let bf16 = words.iter().all(|&w| w & 0xffff == 0);
        let packed: Vec<u16>;
        let gate = if bf16 {
            packed = words.iter().map(|&w| (w >> 16) as u16).collect();
            bytemuck::cast_slice(&packed)
        } else {
            bytes
        };
        let [weights, shrink, expand] = self.d.upload_group([
            gate,
            self.tensor("ffn_latent_down", Kind::Q8, &[D, 768])?,
            self.tensor("ffn_latent_up", Kind::Q8, &[768, D])?,
        ])?;
        Ok((Gate { weights, bf16 }, shrink, expand))
    }
    fn projections(&self, q: usize, k: usize, v: usize, out: usize) -> Result<[Buffer; 4]> {
        self.d.upload_group([
            self.tensor("attn_q", Kind::Q8, &[D, q])?,
            self.tensor("attn_k", Kind::Q8, &[D, k])?,
            self.tensor("attn_v", Kind::Q8, &[D, v])?,
            self.tensor("attn_output", Kind::Q8, &[out, D])?,
        ])
    }
    fn feed_forward(&self, dense: bool) -> Result<[Buffer; 2]> {
        let (up, down, n) = if dense {
            ("ffn_up", "ffn_down", 12288)
        } else {
            ("ffn_up_shexp", "ffn_down_shexp", 4096)
        };
        self.d.upload_group([
            self.tensor(up, Kind::Q8, &[D, n])?,
            self.tensor(down, Kind::Q8, &[n, D])?,
        ])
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
            proj: if index == 8 {
                self.upload("indexer.proj", Kind::F32, &[D, 4])?
            } else {
                self.q("indexer.proj", D, 4)?
            },
            kn: self.vector("indexer.k_norm", 128)?,
            kb: self.vector("indexer.k_norm.bias", 128)?,
            qn: self.vector("indexer.q_norm", D)?,
            qb: self.vector("indexer.q_norm.bias", D)?,
            index,
        })
    }
    fn routed(&self, banks: &mut BankLoader<'_>) -> Result<Routed> {
        let bias = self.vector("exp_probs_b.bias", 512)?;
        let (gate, shrink, expand) = self.route_weights()?;
        Ok(Routed {
            read: self.read("moe", "ffn_pre_exp_norm")?,
            gate,
            bias,
            shrink,
            norm: self.vector("ffn_routed_norm", 768)?,
            expand,
            bank: banks.load(
                self.d,
                self.tensor("ffn_up_exps", Kind::Mx4, &[768, 4096, 512])?,
                self.tensor("ffn_down_exps", Kind::Mx4, &[4096, 768, 512])?,
            )?,
        })
    }
    fn ffn(&self, dense: bool, banks: &mut BankLoader<'_>) -> Result<Ffn> {
        let [up, down] = self.feed_forward(dense)?;
        let routed = if dense {
            None
        } else {
            Some(Box::new(self.routed(banks)?))
        };
        Ok(Ffn {
            read: self.read("ffn", "ffn_norm")?,
            write: self.write("ffn")?,
            up,
            down,
            routed,
        })
    }
    fn block(
        &self,
        i: usize,
        ng: &mut usize,
        nm: &mut usize,
        banks: &mut BankLoader<'_>,
    ) -> Result<Block> {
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
            Some(self.ffn(!(2..38).contains(&i), banks)?)
        };
        let [q, k, v, out] = self.projections(q, k, v, out)?;
        Ok(Block {
            read: self.read("attn", "attn_norm")?,
            write: self.write("attn")?,
            q,
            k,
            v,
            out,
            attention,
            ffn,
        })
    }
}
impl Model {
    /// Permanent slabs and workspace loans use the same bank order.
    pub fn banks_mut(&mut self) -> impl Iterator<Item = &mut Bank> {
        self.blocks
            .iter_mut()
            .filter_map(|b| Some(&mut b.ffn.as_mut()?.routed.as_mut()?.bank))
    }

    pub fn load(
        d: &Device,
        w: &mut Weights,
        per_layer: &[usize; 28],
        columns: bool,
        workers: usize,
        headroom: usize,
    ) -> Result<Self> {
        let l = Loader {
            d,
            w,
            prefix: String::new(),
        };
        let head = l.read("head", "output_norm")?;
        let rows = l.tensor("token_embd", Kind::Q8, &[D, VOCAB])?;
        let mut embed = d.mapped(rows.len())?;
        // SAFETY: this new allocation has not been submitted to the GPU.
        unsafe {
            embed.as_bytes_mut().copy_from_slice(rows);
        }
        let output = l.q("output", D, VOCAB)?;
        let interleaved = std::env::var_os("MOEON_REFERENCE").is_none();
        if interleaved {
            // SAFETY: the loader checked the whole 262144 by 3072 Q8
            // matrix. Each group reorders one row in place, once.
            unsafe {
                d.run(
                    "head_pack",
                    [VOCAB as u32, 1, 1],
                    256,
                    moeon_hip::Launch::args(&[output.addr()], &[]),
                )?;
            }
            d.sync()?;
        }
        w.release_window();
        let mut blocks = Vec::with_capacity(40);
        let (mut ng, mut nm) = (0, 0);
        let mut banks = BankLoader::new(per_layer, columns, workers);
        let start = std::time::Instant::now();
        for i in 0..40 {
            let l = Loader {
                d,
                w,
                prefix: format!("blk.{i}."),
            };
            // The first two FFNs are dense. Start reading the first
            // expert bank at block 1, then stay one bank ahead. Join the
            // readers before release_block takes the mapping exclusively.
            let block = std::thread::scope(|_scope| {
                #[cfg(target_os = "linux")]
                let routed = |j| {
                    w.tensors
                        .contains_key(&format!("blk.{j}.ffn_up_exps.weight"))
                };
                #[cfg(target_os = "linux")]
                if workers >= 6
                    && (i == 1 || routed(i))
                    && let Some(next) = (i + 1..40).find(|&j| routed(j))
                {
                    let weights = &*w;
                    for name in ["ffn_up_exps", "ffn_down_exps"] {
                        let _ = std::thread::Builder::new().spawn_scoped(_scope, move || {
                            weights.read_ahead(&format!("blk.{next}.{name}.weight"));
                        });
                    }
                }
                l.block(i, &mut ng, &mut nm, &mut banks)
            });
            blocks.push(block.with_context(|| format!("loading block {i}"))?);
            w.release_block(i, headroom);
            if i % 5 == 4 {
                eprintln!(
                    "loaded {:2}/40 blocks in {:.1}s",
                    i + 1,
                    start.elapsed().as_secs_f32()
                );
            }
        }
        ensure!(
            ng == 32 && nm == 8 && banks.complete(),
            "invalid block layout"
        );
        Ok(Model {
            draft: None,
            embed,
            head,
            output,
            interleaved,
            blocks,
        })
    }
}
