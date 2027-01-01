//! Native text inference for the qwen4exp family.
//!
//! The architecture is selected explicitly. Files are immutable for the
//! lifetime of the checkpoint. Large tensors, especially the n-gram table,
//! stay memory mapped. No model-supplied code or templates are executed.
mod layout;
mod matrix;
mod quant;
pub mod qwen4;
mod tokenizer;

use crate::gguf::{Metadata, Weights};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};

pub use tokenizer::{END, END_THINK, START, THINK, Tokenizer, Turn};

const VOCAB: usize = 248_320;
const STREAMS: usize = 4;
const HEAD: usize = 256;
const LINEAR: usize = 128;
const KEY_HEADS: usize = 16;
const QSA_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const BUDGET: usize = 2048;
const GROUP: usize = 4;
pub const EOS: u32 = 248044;
const EPS: f32 = 1e-6;

/// Chat allows the ordinary byte-level vocabulary and only these
/// template controls. In particular, never emit padding or vision IDs.
pub fn chat_controls(thinking: bool) -> &'static [u32] {
    if thinking {
        &[EOS, END, END_THINK]
    } else {
        &[EOS, END]
    }
}

/// A shared architecture tag alone cannot distinguish these checkpoints.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Family {
    Qwen4,
}

impl Family {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "qwen4" | "qwen4-35b-a3b" => Some(Self::Qwen4),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4-35b-a3b",
        }
    }

    fn dimensions(self) -> Dimensions {
        Dimensions {
            family: self,
            layers: 40,
            context: 1048576,
            width: 2048,
            heads: 16,
            experts: 256,
            active: 8,
        }
    }
}

#[derive(Clone, Copy)]
struct Dimensions {
    family: Family,
    layers: usize,
    context: usize,
    width: usize,
    heads: usize,
    experts: usize,
    active: usize,
}

impl Dimensions {
    fn value_heads(self) -> usize {
        2 * self.heads
    }
    fn inner(self) -> usize {
        self.width / 4
    }
    fn low_rank(self) -> usize {
        self.width / 8
    }
    fn ple_rows(self) -> usize {
        160003584
    }
    fn validate(self, m: &Metadata) -> Result<Hashes> {
        let arch = m
            .text
            .get("general.architecture")
            .context("missing general.architecture")?;
        ensure!(
            arch == "qwen4exp",
            "expected qwen4exp layout for {}, found {arch}",
            self.family.name()
        );
        let key = |s: &str| format!("{arch}.{s}");
        let optional = |s: &str| m.numbers.get(&key(s)).copied();
        let arr = |s: &str| {
            m.arrays
                .get(&key(s))
                .map(Vec::as_slice)
                .with_context(|| format!("missing {}", key(s)))
        };
        let extra = optional("nextn_predict_layers").unwrap_or(0);
        ensure!(extra <= 1, "unsupported MTP layer count");
        let blocks = self.layers + extra as usize;
        for (s, n) in [
            ("block_count", blocks),
            ("embedding_length", self.width),
            ("context_length", self.context),
            ("attention.head_count", self.heads),
            ("attention.head_count_kv", KV_HEADS),
            ("attention.key_length", HEAD),
            ("attention.value_length", HEAD),
            ("attention.layer_norm_rms_epsilon", EPS.to_bits() as usize),
            ("attention.indexer.head_count", QSA_HEADS),
            ("attention.indexer.key_length", LINEAR),
            ("attention.indexer.top_k", BUDGET),
            ("expert_count", self.experts),
            ("expert_used_count", self.active),
            ("expert_feed_forward_length", self.inner()),
            ("expert_shared_feed_forward_length", self.inner()),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", LINEAR),
            ("ssm.group_count", KEY_HEADS),
            ("ssm.time_step_rank", self.value_heads()),
            ("ssm.inner_size", self.value_heads() * LINEAR),
            ("hyper_connection.count", STREAMS),
            ("hyper_connection.low_rank", self.low_rank()),
            ("rope.dimension_count", 64),
            ("rope.freq_base", 10_000_000f32.to_bits() as usize),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("ple.eos_token_id", EOS as usize),
            ("embedding_length_per_layer_input", self.width / 16),
        ] {
            m.require(&key(s), n as u64)?;
        }
        ensure!(
            optional("full_attention_interval").is_none_or(|n| n == 4),
            "expected full attention every fourth block"
        );
        let full = |i: usize| i % 4 == 3 || i == self.layers;
        let ratios = arr("attention.compress_ratios")?;
        ensure!(
            ratios.len() == blocks
                && ratios
                    .iter()
                    .enumerate()
                    .all(|(i, &r)| r == if full(i) { GROUP as u64 } else { 0 }),
            "unexpected sparse attention schedule"
        );
        if let Some(recur) = m.arrays.get(&key("attention.recurrent_layers")) {
            ensure!(
                recur.len() == blocks
                    && recur
                        .iter()
                        .enumerate()
                        .all(|(i, &v)| v == u64::from(!full(i))),
                "unexpected recurrent layer schedule"
            );
        }
        ensure!(
            matches!(
                arr("rope.dimension_sections")?,
                [11, 11, 10] | [11, 11, 10, 0]
            ),
            "unexpected mRoPE sections"
        );
        let scaling = m.text.get(&key("rope.scaling.type")).map(String::as_str);
        ensure!(
            matches!(scaling, None | Some("none" | "default")),
            "unexpected RoPE scaling"
        );
        ensure!(arr("ple.layers")? == [1], "expected PLE in block 1");
        let hash = Hashes {
            multipliers: arr("ple.layer_multipliers")?
                .try_into()
                .context("expected three PLE multipliers")?,
            offsets: arr("ple.head_offsets")?
                .try_into()
                .context("expected 16 PLE offsets")?,
            sizes: arr("ple.head_vocab_sizes")?
                .try_into()
                .context("expected 16 PLE sizes")?,
        };
        hash.validate(self.ple_rows())?;
        Ok(hash)
    }
}

struct Hashes {
    multipliers: [u64; 3],
    offsets: [u64; 16],
    sizes: [u64; 16],
}
impl Hashes {
    fn validate(&self, rows: usize) -> Result<()> {
        let mut next = 0;
        for (&start, &size) in self.offsets.iter().zip(&self.sizes) {
            ensure!(
                start == next && size > 0 && size <= rows as u64 - next,
                "invalid PLE head range"
            );
            next += size;
        }
        ensure!(
            rows as u64 - next < 512
                && self
                    .multipliers
                    .iter()
                    .all(|&x| x > 0 && x <= i64::MAX as u64 / VOCAB as u64),
            "invalid PLE hash parameters"
        );
        Ok(())
    }
}

fn paths(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        let stem = path
            .file_stem()
            .and_then(|x| x.to_str())
            .unwrap_or_default();
        if let Some((head, n)) = stem.rsplit_once("-of-")
            && let Some((name, index)) = head.rsplit_once('-')
            && index.len() == 5
            && n.len() == 5
            && index.bytes().chain(n.bytes()).all(|b| b.is_ascii_digit())
        {
            let count = n.parse::<usize>()?;
            ensure!(
                (1..=128).contains(&count) && (1..=count).contains(&index.parse::<usize>()?),
                "invalid GGUF split name"
            );
            return Ok((1..=count)
                .map(|i| path.with_file_name(format!("{name}-{i:05}-of-{n}.gguf")))
                .collect());
        }
        return Ok(vec![path.to_owned()]);
    }
    let mut files = vec![];
    for entry in path
        .read_dir()
        .with_context(|| format!("opening {}", path.display()))?
    {
        let entry = entry?;
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if p.is_file()
            && name.ends_with(".gguf")
            && !["mmproj", "mtp-", "dflash-"]
                .iter()
                .any(|x| name.starts_with(x))
        {
            files.push(p);
        }
    }
    files.sort();
    ensure!(
        !files.is_empty(),
        "no GGUF model found in {}",
        path.display()
    );
    if files.len() > 1 && files[0].to_string_lossy().contains("-00001-of-") {
        ensure!(
            paths(&files[0])? == files,
            "incomplete or mixed GGUF set, pass a shard of a single quant with --model-dir"
        );
    }
    Ok(files)
}

pub struct Checkpoint {
    dims: Dimensions,
    weights: Weights,
    hashes: Hashes,
    files: usize,
    pub tokenizer: std::sync::Arc<Tokenizer>,
}

impl Checkpoint {
    pub fn open(path: &Path, family: Family) -> Result<Self> {
        let paths = paths(path)?;
        let weights = Weights::map_shards(&paths, true)?;
        let dims = family.dimensions();
        let hashes = dims.validate(&weights.meta)?;
        layout::Network::read(&weights, dims)?;
        let tokenizer = Tokenizer::new(&weights.meta)?;
        Ok(Self {
            dims,
            weights,
            hashes,
            files: paths.len(),
            tokenizer: tokenizer.into(),
        })
    }

    pub fn max_context(&self) -> usize {
        self.dims.context
    }

    pub fn summary(&self) -> String {
        let d = self.dims;
        let mut formats = std::collections::BTreeMap::new();
        for t in self.weights.tensors.values() {
            *formats.entry(t.kind).or_insert(0usize) += 1;
        }
        let formats = formats
            .into_iter()
            .map(|(k, n)| format!("{k} × {n}"))
            .collect::<Vec<_>>()
            .join(", ");
        let table = self.weights.tensors["per_layer_token_embd.weight"].size;
        let gib = 1073741824.;
        let suffix = if self.files == 1 { "" } else { "s" };
        format!(
            "{} · {} blocks, {} of {} experts, {} tokens in vocabulary\n{} shard{suffix}, {} tensors, {:.2} GiB including {:.2} GiB mapped n-gram table\n{formats}",
            d.family.name(),
            d.layers,
            d.active,
            d.experts,
            VOCAB,
            self.files,
            self.weights.tensors.len(),
            self.weights.bytes() as f64 / gib,
            table as f64 / gib,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn family_selection_is_explicit() {
        assert_eq!(Family::from_name("QWEN4"), Some(Family::Qwen4));
        assert_eq!(Family::from_name(Family::Qwen4.name()), Some(Family::Qwen4));
        assert!(Family::from_name("nemochonk").is_none());
        assert!(Family::from_name("qwen").is_none());
    }
    #[test]
    fn ple_head_ranges_must_cover_the_table_without_overlap() {
        let mut hash = Hashes {
            multipliers: [1, 2, 3],
            offsets: std::array::from_fn(|i| i as u64 * 100),
            sizes: [100; 16],
        };
        assert!(hash.validate(1600).is_ok());
        hash.offsets[1] -= 1;
        assert!(hash.validate(1600).is_err());
        hash.offsets[1] += 1;
        assert!(hash.validate(1599).is_err());
    }
}
