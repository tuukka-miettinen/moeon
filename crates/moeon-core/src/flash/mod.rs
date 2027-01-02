//! Native text inference for the qwen4exp family.
//!
//! The architecture is selected explicitly. Files are immutable for the
//! lifetime of the checkpoint. Large tensors, especially the n-gram table,
//! stay memory mapped. No model-supplied code or templates are executed.
mod gpu;
mod grids;
mod inference;
mod layout;
mod matrix;
mod quant;
pub mod qwen4;
mod tokenizer;

use crate::gguf::{Metadata, Weights};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};

pub use inference::Session;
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
/// Limit prompt work between cancellation and thermal checkpoints.
pub const BATCH: usize = 16;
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
    FlashNext,
    AgnesPro,
    Qwen4,
}

impl Family {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "qwen3.8fn" | "qwen3.8-flash-next" => Some(Self::FlashNext),
            "agnes-3.1-pro" | "agnes3.1-pro" | "agnes3.1pro" => Some(Self::AgnesPro),
            "qwen4" | "qwen4-35b-a3b" => Some(Self::Qwen4),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::FlashNext => "qwen3.8fn",
            Self::AgnesPro => "agnes-3.1-pro",
            Self::Qwen4 => "qwen4-35b-a3b",
        }
    }

    fn dimensions(self) -> Dimensions {
        let small = self == Self::Qwen4;
        let (layers, context) = match self {
            Self::FlashNext => (48, 262144),
            Self::AgnesPro => (56, 1000000),
            Self::Qwen4 => (40, 1048576),
        };
        Dimensions {
            family: self,
            layers,
            context,
            width: if small { 2048 } else { 2560 },
            heads: if small { 16 } else { 24 },
            experts: if small { 256 } else { 512 },
            active: if small { 8 } else { 10 },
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
        if self.family == Family::Qwen4 {
            160003584
        } else {
            320001536
        }
    }
    fn validate(self, m: &Metadata) -> Result<Hashes> {
        let arch = m
            .text
            .get("general.architecture")
            .context("missing general.architecture")?;
        ensure!(
            arch == "qwen4exp" || (arch == "agnes_pro" && self.family == Family::AgnesPro),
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
        if self.family == Family::AgnesPro {
            ensure!(
                scaling == Some("yarn"),
                "Agnes 3.1 Pro requires YaRN scaling metadata"
            );
            m.require(&key("rope.scaling.factor"), 4.0f32.to_bits() as u64)?;
            m.require(&key("rope.scaling.original_context_length"), 262144)?;
            for (name, expected) in [
                ("rope.scaling.yarn_beta_fast", 32.0f32),
                ("rope.scaling.yarn_beta_slow", 1.0),
                ("rope.scaling.yarn_ext_factor", 1.0),
            ] {
                ensure!(
                    optional(name).is_none_or(|v| v == expected.to_bits() as u64),
                    "unsupported Agnes {name}"
                );
            }
            ensure!(
                optional("rope.scaling.yarn_truncate").is_none_or(|v| v == 1),
                "expected truncated YaRN correction bounds"
            );
        } else {
            ensure!(
                matches!(scaling, None | Some("none" | "default")),
                "unexpected RoPE scaling"
            );
        }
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
    device_bytes: usize,
    expert_bytes: Option<usize>,
    pub tokenizer: std::sync::Arc<Tokenizer>,
}

impl Checkpoint {
    pub fn open(path: &Path, family: Family) -> Result<Self> {
        let paths = paths(path)?;
        let weights = Weights::map_shards(&paths, true)?;
        let dims = family.dimensions();
        let hashes = dims.validate(&weights.meta)?;
        let network = layout::Network::read(&weights, dims)?;
        let device_bytes = network.device_bytes();
        let expert_bytes = network.expert_bytes(1).ok();
        let tokenizer = Tokenizer::new(&weights.meta, family)?;
        Ok(Self {
            dims,
            weights,
            hashes,
            files: paths.len(),
            device_bytes,
            expert_bytes,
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
        let hot = self.expert_bytes.map_or_else(
            || "--hot unavailable for these formats".to_string(),
            |bytes| {
                format!(
                    "--hot 1 adds {:.2} MiB across all layers",
                    bytes as f64 / 1048576.
                )
            },
        );
        let suffix = if self.files == 1 { "" } else { "s" };
        format!(
            "{} · {} blocks, {} of {} experts, {} tokens in vocabulary\n{} shard{suffix}, {} tensors, {:.2} GiB including {:.2} GiB mapped n-gram table\n{formats}\nOptional Radeon dense weights use {} MiB. {hot}",
            d.family.name(),
            d.layers,
            d.active,
            d.experts,
            VOCAB,
            self.files,
            self.weights.tensors.len(),
            self.weights.bytes() as f64 / gib,
            table as f64 / gib,
            self.device_bytes >> 20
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
        assert!(Family::from_name("qwen").is_none());
        let qwen = Family::from_name("Qwen3.8-Flash-Next").unwrap();
        let agnes = Family::from_name("Agnes-3.1-Pro").unwrap();
        assert_eq!(Family::from_name("qwen3.8fn"), Some(qwen));
        assert_eq!(qwen.dimensions().layers, 48);
        assert_eq!(Family::from_name("agnes3.1pro"), Some(agnes));
        assert_eq!(agnes.dimensions().layers, 56);
        assert_eq!(agnes.dimensions().context, 1_000_000);
        assert!(Family::from_name("qwen3.5").is_none());
        assert!(Family::from_name("nemochonk").is_none());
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

    #[test]
    fn agnes_checks_scaling_and_the_optional_prediction_block() {
        // A metadata-only fixture for the published text configuration.
        // Use equal synthetic head ranges here. Actual hash constants
        // and row indices are covered by the PLE tests.
        let d = Family::AgnesPro.dimensions();
        let mut m = Metadata::default();
        m.text
            .insert("general.architecture".into(), "qwen4exp".into());
        let key = |s: &str| format!("qwen4exp.{s}");
        for (name, value) in [
            ("block_count", 56),
            ("context_length", 1_000_000),
            ("embedding_length", 2560),
            ("attention.head_count", 24),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("attention.layer_norm_rms_epsilon", 1e-6f32.to_bits() as u64),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("expert_count", 512),
            ("expert_used_count", 10),
            ("expert_feed_forward_length", 640),
            ("expert_shared_feed_forward_length", 640),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", 48),
            ("ssm.inner_size", 6144),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 320),
            ("rope.dimension_count", 64),
            ("rope.freq_base", 10_000_000f32.to_bits() as u64),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("ple.eos_token_id", 248044),
            ("embedding_length_per_layer_input", 160),
            ("rope.scaling.factor", 4f32.to_bits() as u64),
            ("rope.scaling.original_context_length", 262144),
        ] {
            m.numbers.insert(key(name), value);
        }
        for (name, values) in [
            ("attention.compress_ratios", [0, 0, 0, 4].repeat(14)),
            ("rope.dimension_sections", vec![11, 11, 10, 0]),
            ("ple.layers", vec![1]),
            ("ple.layer_multipliers", vec![1, 3, 5]),
            (
                "ple.head_offsets",
                (0..16).map(|i| i * 20_000_096).collect(),
            ),
            ("ple.head_vocab_sizes", vec![20_000_096; 16]),
        ] {
            m.arrays.insert(key(name), values);
        }
        assert!(d.validate(&m).is_err());
        m.text.insert(key("rope.scaling.type"), "yarn".into());
        d.validate(&m).unwrap();
        assert!(Family::FlashNext.dimensions().validate(&m).is_err());
        m.numbers.insert(key("nextn_predict_layers"), 1);
        m.numbers.insert(key("block_count"), 57);
        assert!(d.validate(&m).is_err());
        m.arrays
            .get_mut(&key("attention.compress_ratios"))
            .unwrap()
            .push(4);
        d.validate(&m).unwrap();
        m.numbers
            .insert(key("rope.scaling.yarn_beta_fast"), 16f32.to_bits() as u64);
        assert!(d.validate(&m).is_err());
    }

    #[test]
    #[ignore = "requires a complete Agnes checkpoint in MOEON_FLASH_MODEL"]
    fn agnes_cached_chat_matches_fresh_prompt() -> Result<()> {
        let root = std::env::var("MOEON_FLASH_MODEL")?;
        let cp = Checkpoint::open(Path::new(&root), Family::AgnesPro)?;
        for (gpu, hot, pin) in [
            (false, 1, 1),
            (true, 0, 1),
            (true, 512, 1),
            (true, 1, usize::MAX),
            (true, usize::MAX, 0),
        ] {
            assert!(cp.session_with_pinned(gpu, hot, pin).is_err());
        }
        let gpu = std::env::var("MOEON_FLASH_GPU").as_deref() == Ok("1");
        let hot = std::env::var("MOEON_FLASH_HOT").map_or(Ok(0), |n| n.parse())?;
        let pin = std::env::var("MOEON_FLASH_PIN").map_or(Ok(0), |n| n.parse())?;
        let mut s = cp.session_with_pinned(gpu, hot, pin)?;
        let encode = |prompt| {
            cp.tokenizer
                .chat(&[Turn::new("user", prompt)], false, false)
        };
        let first = encode("Respond with only 42.")?;
        let second = cp.tokenizer.chat(
            &[
                Turn::new("system", "Write code."),
                Turn::new("user", "Write a Rust function for incrementing an integer."),
            ],
            false,
            false,
        )?;
        let fixed = cp.tokenizer.fixed_prefix().len();
        assert!(fixed > 0 && fixed < first.len() && fixed < second.len());
        let calls = std::cell::Cell::new(0);
        let interrupted = s.prefill_chat(&first, || {
            calls.set(calls.get() + 1);
            calls.get() > 1
        })?;
        assert!(interrupted.is_none());
        let (_, cached) = s.prefill_chat(&first, || false)?.unwrap();
        assert_eq!(cached, 0);
        s.step(1234, false)?;
        assert!(s.prefill_chat(&first, || true)?.is_none());
        let (restored, cached) = s.prefill_chat(&second, || false)?.unwrap();
        assert_eq!(cached, fixed);
        assert_eq!(s.position(), second.len());
        let next = s.step(1234, true)?;
        s.reset();
        let mut fresh = vec![];
        for chunk in second.chunks(BATCH) {
            fresh = s.forward(chunk, s.position() + chunk.len() == second.len())?;
        }
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        ensure!(
            bits(restored) == bits(fresh),
            "cached prompt changed logits"
        );
        ensure!(
            bits(next) == bits(s.step(1234, true)?),
            "cached continuation changed logits"
        );
        let (_, misses) = s.prefill_chat(&[1, 2, 3], || false)?.unwrap();
        assert_eq!(misses, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires a complete Qwen3.8FN checkpoint in MOEON_FLASH_MODEL"]
    fn flash_next_prompt_reuse_matches_fresh_logits() -> Result<()> {
        let root = std::env::var("MOEON_FLASH_MODEL")?;
        let cp = Checkpoint::open(Path::new(&root), Family::FlashNext)?;
        let gpu = std::env::var("MOEON_FLASH_GPU").as_deref() == Ok("1");
        let hot = std::env::var("MOEON_FLASH_HOT").map_or(Ok(0), |n| n.parse())?;
        let pin = std::env::var("MOEON_FLASH_PIN").map_or(Ok(0), |n| n.parse())?;
        let mut s = cp.session_with_pinned(gpu, hot, pin)?;
        let ids = cp.tokenizer.encode("The capital of Finland is");
        assert_eq!(ids.len(), 5); // one pooled group and a partial group
        let answer = cp.tokenizer.encode(" Helsinki, which");
        let mut follow = ids.clone();
        follow.extend_from_slice(&answer);
        follow.extend_from_slice(&[369, 1048]);
        let mut edited = follow.clone();
        edited[ids.len()] = 1234;
        let compare = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), VOCAB);
            assert!(
                a.iter()
                    .map(|x| x.to_bits())
                    .eq(b.iter().map(|x| x.to_bits()))
            );
        };
        let mut prefill = |tokens: &[u32]| -> Result<(Vec<f32>, usize)> {
            Ok(s.prefill_chat(tokens, || false)?.unwrap())
        };
        let (original, cold) = prefill(&ids)?;
        assert_eq!(cold, 0);
        let (fresh_follow, _) = prefill(&follow)?;
        let (fresh_edit, _) = prefill(&edited)?;
        let fresh_next = s.step(1234, true)?;
        assert!(!s.enable_prompt_cache(1));
        assert!(s.enable_prompt_cache(128));
        let (initial, cached) = s.prefill_chat(&ids, || false)?.unwrap();
        assert_eq!(cached, 0);
        compare(&initial, &original);
        s.forward(&answer, false)?;
        let (retry, cached) = s.prefill_chat(&ids, || false)?.unwrap();
        assert_eq!(cached, ids.len());
        compare(&retry, &original);
        for &id in &answer {
            s.step(id, true)?;
        }
        let (extended, cached) = s.prefill_chat(&follow, || false)?.unwrap();
        assert_eq!(cached, ids.len() + answer.len());
        compare(&extended, &fresh_follow);

        // A shorter prompt needs a reset. Cancel during the next prefill,
        // after at least one full batch has overwritten the active state.
        let (_, cached) = s.prefill_chat(&ids, || false)?.unwrap();
        assert_eq!(cached, 0);
        let mut longer = ids.clone();
        longer.extend([123; BATCH + 1]);
        let calls = std::cell::Cell::new(0);
        assert!(
            s.prefill_chat(&longer, || {
                calls.set(calls.get() + 1);
                calls.get() == 3
            })?
            .is_none()
        );
        assert_eq!(s.position(), ids.len() + BATCH);
        let (retry, cached) = s.prefill_chat(&ids, || false)?.unwrap();
        assert_eq!(cached, ids.len());
        compare(&retry, &original);
        s.forward(&answer, true)?;
        let (changed, cached) = s.prefill_chat(&edited, || false)?.unwrap();
        assert_eq!(cached, ids.len());
        compare(&changed, &fresh_edit);
        compare(&s.step(1234, true)?, &fresh_next);
        assert!(s.step(VOCAB as u32, true).is_err());
        assert_eq!(s.position(), 0);
        assert_eq!(s.prefill_chat(&edited, || false)?.unwrap().1, 0);
        assert!(!s.enable_prompt_cache(0));
        assert_eq!(s.prefill_chat(&edited, || false)?.unwrap().1, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires a complete checkpoint in MOEON_FLASH_MODEL"]
    fn batch_and_serial_logits_agree() -> Result<()> {
        let root = std::env::var("MOEON_FLASH_MODEL")?;
        let name = std::env::var("MOEON_FLASH_FAMILY").unwrap_or_else(|_| "qwen3.8fn".into());
        let family = Family::from_name(&name).context("unknown family")?;
        let cp = Checkpoint::open(Path::new(&root), family)?;
        let gpu = std::env::var("MOEON_FLASH_GPU").as_deref() == Ok("1");
        let hot = std::env::var("MOEON_FLASH_HOT").map_or(Ok(0), |n| n.parse())?;
        let pin = std::env::var("MOEON_FLASH_PIN").map_or(Ok(0), |n| n.parse())?;
        let mut session = cp.session_with_pinned(gpu, hot, pin)?;
        let text = "Hello world! I'm ÅÄØ 1234567. 東京 👋  <|im_end|>";
        let ids = cp.tokenizer.encode(text);
        if family != Family::Qwen4 {
            assert_eq!(
                ids,
                [
                    9419, 1814, 0, 353, 2688, 76533, 83975, 169056, 220, 16, 17, 18, 19, 20, 21,
                    22, 13, 220, 115197, 59720, 233, 220, 79790, 316, 6018, 91, 29
                ]
            );
        }
        let bytes: Vec<_> = ids
            .iter()
            .flat_map(|&t| cp.tokenizer.bytes(t).iter().copied())
            .collect();
        assert_eq!(bytes, text.as_bytes());
        let replay = |session: &mut Session<'_>, n| -> Result<Vec<f32>> {
            session.reset();
            let mut last = vec![];
            for chunk in ids.chunks(n) {
                last = session.forward(chunk, session.position() + chunk.len() == ids.len())?;
            }
            assert_eq!(session.position(), ids.len());
            assert_eq!(last.len(), VOCAB);
            Ok(last)
        };
        let single = replay(&mut session, 1)?;
        let batch = replay(&mut session, BATCH)?;
        let differs = single
            .iter()
            .zip(&batch)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        ensure!(
            differs == 0,
            "{differs} batch logits differ from single-token execution"
        );
        Ok(())
    }
}
