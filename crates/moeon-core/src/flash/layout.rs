//! Resolve every matrix and check its shape before allocating inference state.
use super::{
    Dimensions, HEAD, KEY_HEADS, KV_HEADS, LINEAR, QSA_HEADS, STREAMS, VOCAB, matrix::Matrix,
};
use crate::gguf::Weights;
use anyhow::{Result, ensure};

pub(super) struct Network<'a> {
    pub embedding: Matrix<'a>,
    pub ple: Ple<'a>,
    pub layers: Vec<Layer<'a>>,
    pub head: Mix<'a>,
    pub output: Matrix<'a>,
}
pub(super) struct Layer<'a> {
    pub attn_mix: Mix<'a>,
    pub attention: Attention<'a>,
    pub ffn_mix: Mix<'a>,
    pub router: Matrix<'a>,
    pub shared_gate: Matrix<'a>,
    pub shared: Experts<'a>,
    pub experts: Experts<'a>,
}
pub(super) struct Mix<'a> {
    pub norm: Vec<f32>,
    pub down: Matrix<'a>,
    pub up: Matrix<'a>,
    pub inject: Option<Matrix<'a>>,
}
pub(super) struct Ple<'a> {
    pub table: Matrix<'a>,
    pub key: Matrix<'a>,
    pub value: Matrix<'a>,
    pub key_norm: Vec<f32>,
    pub query_norm: Vec<f32>,
    pub conv_norm: Vec<f32>,
    pub conv: Vec<f32>,
}
pub(super) struct Experts<'a> {
    pub gate: Matrix<'a>,
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
}

pub(super) enum Attention<'a> {
    Delta(Delta<'a>),
    Sparse(Sparse<'a>),
}
pub(super) struct Delta<'a> {
    pub qkv: Matrix<'a>,
    pub z: Matrix<'a>,
    pub alpha: Matrix<'a>,
    pub beta: Matrix<'a>,
    pub a: Vec<f32>,
    pub bias: Vec<f32>,
    pub conv: Vec<f32>,
    pub norm: Vec<f32>,
    pub out: Matrix<'a>,
}
pub(super) struct Sparse<'a> {
    pub q: Matrix<'a>,
    pub k: Matrix<'a>,
    pub v: Matrix<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub index_q: Matrix<'a>,
    pub index_k: Matrix<'a>,
    pub index_q_norm: Vec<f32>,
    pub index_k_norm: Vec<f32>,
    pub out: Matrix<'a>,
}

struct Block<'a> {
    w: &'a Weights,
    prefix: String,
    d: Dimensions,
}

impl<'a> Block<'a> {
    fn weight(&self, name: &str, shape: &[usize]) -> Result<Matrix<'a>> {
        Matrix::read(self.w, &format!("{}{name}.weight", self.prefix), shape)
    }
    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        Ok(self.weight(name, &[len])?.values())
    }
    fn dual(
        &self,
        fused: &str,
        a: &str,
        b: &str,
        cols: usize,
        (na, nb): (usize, usize),
        planes: usize,
    ) -> Result<(Matrix<'a>, Matrix<'a>)> {
        let has = |s: &str| {
            self.w
                .tensors
                .contains_key(&format!("{}{s}.weight", self.prefix))
        };
        if has(fused) {
            ensure!(
                !has(a) && !has(b),
                "ambiguous {}{fused} and split projections",
                self.prefix
            );
            Ok(self.weight(fused, &[cols, na + nb, planes])?.split(na))
        } else {
            Ok((
                self.weight(a, &[cols, na, planes])?,
                self.weight(b, &[cols, nb, planes])?,
            ))
        }
    }
    fn mix(&self, prefix: &str, head: bool) -> Result<Mix<'a>> {
        let wide = STREAMS * self.d.width;
        let low = self.d.low_rank();
        let name = |s: &str| format!("{prefix}_{s}");
        let (down, inject) = if head {
            (self.weight(&name("down"), &[wide, low])?, None)
        } else {
            let (down, inj) = self.dual(
                &name("down_inject"),
                &name("down"),
                &name("inject"),
                wide,
                (low, STREAMS),
                1,
            )?;
            (down, Some(inj))
        };
        Ok(Mix {
            down,
            inject,
            up: self.weight(&name("up"), &[low, wide])?,
            norm: self.vector(&name("norm"), wide)?,
        })
    }

    fn ple(&self) -> Result<Ple<'a>> {
        let w = self.d.width;
        let wide = STREAMS * w;
        Ok(Ple {
            table: Matrix::read(
                self.w,
                "per_layer_token_embd.weight",
                &[w / 16, self.d.ple_rows()],
            )?,
            key: self.weight("ple_key", &[w, wide])?,
            value: self.weight("ple_value", &[w, w])?,
            key_norm: self.vector("ple_norm_key", wide)?,
            query_norm: self.vector("ple_norm_query", wide)?,
            conv_norm: self.vector("ple_norm_conv", wide)?,
            conv: self.weight("ple_conv1d", &[4, wide])?.values(),
        })
    }

    fn experts(&self, shared: bool) -> Result<Experts<'a>> {
        let n = if shared { 1 } else { self.d.experts };
        let suffix = if shared { "shexp" } else { "exps" };
        let (w, h) = (self.d.width, self.d.inner());
        let (gate, up) = self.dual(
            &format!("ffn_gate_up_{suffix}"),
            &format!("ffn_gate_{suffix}"),
            &format!("ffn_up_{suffix}"),
            w,
            (h, h),
            n,
        )?;
        Ok(Experts {
            gate,
            up,
            down: self.weight(&format!("ffn_down_{suffix}"), &[h, w, n])?,
        })
    }

    fn delta(&self) -> Result<Delta<'a>> {
        let w = self.d.width;
        let heads = self.d.value_heads();
        let v = heads * LINEAR;
        let channels = v + 2 * KEY_HEADS * LINEAR;
        let (qkv, z) = self.dual(
            "attn_qkv_gate",
            "attn_qkv",
            "attn_gate",
            w,
            (channels, v),
            1,
        )?;
        let (beta, alpha) = self.dual(
            "ssm_beta_alpha",
            "ssm_beta",
            "ssm_alpha",
            w,
            (heads, heads),
            1,
        )?;
        let param = |name: &str| Matrix::read(self.w, &format!("{}{name}", self.prefix), &[heads]);
        Ok(Delta {
            qkv,
            z,
            beta,
            alpha,
            a: param("ssm_a")?.values(),
            bias: param("ssm_dt.bias")?.values(),
            conv: self.weight("ssm_conv1d", &[4, channels])?.values(),
            norm: self.vector("ssm_norm", LINEAR)?,
            out: self.weight("ssm_out", &[v, w])?,
        })
    }
    fn layer(&self, sparse: bool) -> Result<Layer<'a>> {
        Ok(Layer {
            attn_mix: self.mix("hc_attn", false)?,
            attention: if sparse {
                Attention::Sparse(self.sparse()?)
            } else {
                Attention::Delta(self.delta()?)
            },
            ffn_mix: self.mix("hc_ffn", false)?,
            router: self.weight("ffn_gate_inp", &[self.d.width, self.d.experts])?,
            shared_gate: self.weight("ffn_gate_inp_shexp", &[self.d.width])?,
            shared: self.experts(true)?,
            experts: self.experts(false)?,
        })
    }
    fn sparse(&self) -> Result<Sparse<'a>> {
        let w = self.d.width;
        let v = HEAD * self.d.heads;
        Ok(Sparse {
            q: self.weight("attn_q", &[w, 2 * v])?,
            k: self.weight("attn_k", &[w, HEAD * KV_HEADS])?,
            v: self.weight("attn_v", &[w, HEAD * KV_HEADS])?,
            q_norm: self.vector("attn_q_norm", HEAD)?,
            k_norm: self.vector("attn_k_norm", HEAD)?,
            index_q: self.weight("indexer.q_proj", &[w, LINEAR * QSA_HEADS])?,
            index_k: self.weight("indexer.k_proj", &[w, LINEAR])?,
            index_q_norm: self.vector("indexer.q_norm", LINEAR)?,
            index_k_norm: self.vector("indexer.k_norm", LINEAR)?,
            out: self.weight("attn_output", &[v, w])?,
        })
    }
}

impl<'a> Network<'a> {
    pub fn read(w: &'a Weights, d: Dimensions) -> Result<Self> {
        let block = |i| Block {
            w,
            d,
            prefix: format!("blk.{i}."),
        };
        let root = Block {
            w,
            d,
            prefix: String::new(),
        };
        let mut layers = Vec::with_capacity(d.layers);
        for i in 0..d.layers {
            let l = block(i);
            layers.push(l.layer(i % 4 == 3)?);
        }
        Ok(Self {
            embedding: root.weight("token_embd", &[d.width, VOCAB])?,
            ple: block(1).ple()?,
            layers,
            head: root.mix("output_hc", true)?,
            output: root.weight("output", &[d.width, VOCAB])?,
        })
    }
}

/// The optional next-token predictor has one extra attention block. Its
/// head reads the same token embeddings and output matrix as the target.
pub(super) struct Draft<'a> {
    pub block: Layer<'a>,
    pub embed_norm: Vec<f32>,
    pub hidden_norm: Vec<f32>,
    pub join: Matrix<'a>,
    pub head: Mix<'a>,
}

impl<'a> Draft<'a> {
    pub fn read(w: &'a Weights, d: Dimensions) -> Result<Self> {
        let b = Block {
            w,
            d,
            prefix: format!("blk.{}.", d.layers),
        };
        let h = d.width;
        Ok(Self {
            block: b.layer(true)?,
            embed_norm: b.vector("nextn.enorm", h)?,
            hidden_norm: b.vector("nextn.hnorm", h * STREAMS)?,
            join: b.weight("nextn.eh_proj", &[h * 2, h])?,
            head: b.mix("nextn.hc_head", true)?,
        })
    }
}
