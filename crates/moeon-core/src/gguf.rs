//! Narrow GGUF v3 reader. Nothing is sent to a device before the shard
//! directory, storage sizes and every requested tensor shape are checked.
use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use std::{
    collections::BTreeMap,
    fs::File,
    path::{Path, PathBuf},
};

mod original;

const MAX_STRING: usize = 4 << 20;
const MAX_ARRAY: usize = 1 << 20;
// Token strings and merges are copied out of the mapping. Bound their
// aggregate size as well as each individual length.
const MAX_HEADER: usize = 64 << 20;

// GGML id, elements per block and packed bytes per block.
macro_rules! formats {
    ($($kind:ident = $id:literal, $name:literal, $n:literal, $stride:literal;)*) => {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
        #[repr(u32)]
        pub enum Kind { $($kind = $id,)* }

        impl Kind {
            pub(crate) fn parse(t: u32, flash: bool) -> Result<Self> {
                ensure!(flash || matches!(t, 0 | 1 | 8 | 30 | 39), "unsupported GGML type {t}");
                Ok(match t {
                    $($id => Self::$kind,)*
                    _ => bail!("unsupported GGML type {t}"),
                })
            }
            pub(crate) fn block(self) -> (usize,usize) {
                match self { $(Self::$kind => ($n,$stride),)* }
            }
        }

        impl std::fmt::Display for Kind {
            fn fmt(&self, f:&mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(match self { $(Self::$kind => $name,)* })
            }
        }
    };
}

formats! {
    F32 = 0, "F32", 1, 4;
    F16 = 1, "F16", 1, 2;
    Q4_0 = 2, "Q4_0", 32, 18;
    Q4_1 = 3, "Q4_1", 32, 20;
    Q5_0 = 6, "Q5_0", 32, 22;
    Q5_1 = 7, "Q5_1", 32, 24;
    Q8 = 8, "Q8_0", 32, 34;
    Q2K = 10, "Q2_K", 256, 84;
    Q3K = 11, "Q3_K", 256, 110;
    Q4K = 12, "Q4_K", 256, 144;
    Q5K = 13, "Q5_K", 256, 176;
    Q6K = 14, "Q6_K", 256, 210;
    Iq2Xxs = 16, "IQ2_XXS", 256, 66;
    Iq2Xs = 17, "IQ2_XS", 256, 74;
    Iq3Xxs = 18, "IQ3_XXS", 256, 98;
    Iq4Nl = 20, "IQ4_NL", 32, 18;
    Iq3S = 21, "IQ3_S", 256, 110;
    Iq2S = 22, "IQ2_S", 256, 82;
    Iq4Xs = 23, "IQ4_XS", 256, 136;
    Bf16 = 30, "BF16", 1, 2;
    Mx4 = 39, "MXFP4", 32, 17;
    Q2_0 = 42, "Q2_0", 64, 18;
}

impl Kind {
    pub fn bytes(self, count: usize) -> Result<usize> {
        let (block, stride) = self.block();
        ensure!(
            count > 0 && count.is_multiple_of(block),
            "invalid {self:?} row length {count}"
        );
        (count / block)
            .checked_mul(stride)
            .context("tensor too large")
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).context("offset overflow")?;
        let data = self
            .buf
            .get(self.at..end)
            .context("truncated GGUF header")?;
        self.at = end;
        Ok(data)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn size(&mut self) -> Result<usize> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()).try_into()?)
    }

    fn string(&mut self) -> Result<&'a str> {
        let n = self.size()?;
        ensure!(n <= MAX_STRING, "oversized GGUF string");
        Ok(std::str::from_utf8(self.take(n)?)?)
    }

    fn field(&mut self, name: &str, meta: &mut Metadata, flash: bool) -> Result<()> {
        let ty = self.u32()?;
        if ty == 8 {
            let text = self.string()?;
            if matches!(
                name,
                "general.architecture"
                    | "general.name"
                    | "general.type"
                    | "tokenizer.ggml.pre"
                    | "clip.projector_type"
                    | "clip.vision.image_resize_algo"
            ) || (flash
                && (matches!(name, "tokenizer.ggml.model" | "tokenizer.chat_template")
                    || name.ends_with(".rope.scaling.type")))
            {
                meta.text.insert(name.to_owned(), text.to_owned());
            }
        } else if ty == 9 {
            let item = self.u32()?;
            let n = self.size()?;
            ensure!(n <= MAX_ARRAY, "oversized GGUF array");
            if item == 8 {
                let tokens = name == "tokenizer.ggml.tokens";
                let merges = flash && name == "tokenizer.ggml.merges";
                if tokens {
                    ensure!(
                        n == if flash { 248320 } else { 262144 },
                        "unexpected vocabulary size {n}"
                    );
                }
                for _ in 0..n {
                    let s = self.string()?;
                    if tokens {
                        meta.tokens.push(s.to_owned());
                    } else if merges {
                        meta.merges.push(s.to_owned());
                    }
                }
            } else if flash && (name.starts_with("qwen4exp.") || name.starts_with("agnes_pro.")) {
                ensure!(n <= 4096, "oversized architecture array");
                let mut values = Vec::with_capacity(n);
                for b in self.take(width(item)? * n)?.chunks_exact(width(item)?) {
                    let mut raw = [0; 8];
                    raw[..b.len()].copy_from_slice(b);
                    values.push(u64::from_le_bytes(raw));
                }
                meta.arrays.insert(name.to_owned(), values);
            } else if matches!(name, "clip.vision.image_mean" | "clip.vision.image_std") {
                ensure!(item == 6 && n == 3, "invalid RGB statistics");
                let mut rgb = [0.; 3];
                for v in &mut rgb {
                    *v = f32::from_bits(self.u32()?);
                    ensure!(v.is_finite(), "non-finite RGB statistics");
                }
                meta.rgb.insert(name.to_owned(), rgb);
            } else {
                self.take(width(item)? * n)?;
            }
        } else {
            let b = self.take(width(ty)?)?;
            let mut raw = [0; 8];
            raw[..b.len()].copy_from_slice(b);
            meta.numbers
                .insert(name.to_owned(), u64::from_le_bytes(raw));
        }
        Ok(())
    }
}

fn width(kind: u32) -> Result<usize> {
    Ok(match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => bail!("unsupported GGUF metadata type {kind}"),
    })
}

#[derive(Default)]
pub struct Metadata {
    pub numbers: BTreeMap<String, u64>,
    pub text: BTreeMap<String, String>,
    pub(crate) rgb: BTreeMap<String, [f32; 3]>,
    pub tokens: Vec<String>,
    pub(crate) merges: Vec<String>,
    pub(crate) arrays: BTreeMap<String, Vec<u64>>,
}

impl Metadata {
    pub fn number(&self, key: &str) -> Result<u64> {
        self.numbers
            .get(key)
            .copied()
            .with_context(|| format!("missing {key}"))
    }
    pub fn require(&self, key: &str, expected: u64) -> Result<()> {
        let n = self.number(key)?;
        ensure!(n == expected, "{key} = {n}, expected {expected}");
        Ok(())
    }
}

#[derive(Debug)]
pub struct Tensor {
    pub shape: [usize; 4],
    pub kind: Kind,
    pub size: usize,
    shard: usize,
    offset: usize,
}

impl Tensor {
    pub fn matches(&self, kind: Kind, shape: &[usize]) -> bool {
        shape.len() <= 4
            && self.kind == kind
            && self.shape.starts_with(shape)
            && self.shape[shape.len()..].iter().all(|&x| x == 1)
    }
}

struct Header {
    meta: Metadata,
    tensors: Vec<(String, Tensor)>,
}

fn parse(data: &[u8], shard: usize) -> Result<Header> {
    parse_header(data, shard, false)
}

fn parse_header(data: &[u8], shard: usize, flash: bool) -> Result<Header> {
    let mut r = Cursor {
        buf: &data[..data.len().min(MAX_HEADER)],
        at: 0,
    };
    ensure!(
        r.take(4)? == b"GGUF" && r.u32()? == 3,
        "expected GGUF version 3"
    );
    let (nt, nm) = (r.size()?, r.size()?);
    ensure!(
        (nt > 0 || (flash && shard == 0)) && nt <= 8192 && nm <= 4096,
        "invalid tensor or metadata count"
    );
    let mut meta = Metadata::default();
    let mut keys = std::collections::BTreeSet::new();
    for _ in 0..nm {
        let k = r.string()?;
        ensure!(k.len() <= 256, "metadata key too long");
        ensure!(keys.insert(k), "duplicate metadata key {k}");
        r.field(k, &mut meta, flash)
            .with_context(|| format!("reading {k}"))?;
    }
    let alignment = meta.numbers.get("general.alignment").copied().unwrap_or(32) as usize;
    ensure!(
        alignment.is_power_of_two() && (16..=4096).contains(&alignment),
        "invalid alignment"
    );
    let mut tensors = Vec::with_capacity(nt);
    for _ in 0..nt {
        let name = r.string()?;
        ensure!(!name.is_empty() && name.len() <= 256, "invalid tensor name");
        let rank = r.u32()? as usize;
        ensure!((1..=4).contains(&rank), "{name} has rank {rank}");
        let mut shape = [1; 4];
        for d in &mut shape[..rank] {
            *d = r.size()?;
            ensure!(*d > 0, "empty tensor {name}");
        }
        let kind =
            Kind::parse(r.u32()?, flash).with_context(|| format!("reading tensor {name}"))?;
        let size = shape[1..].iter().try_fold(kind.bytes(shape[0])?, |a, &n| {
            a.checked_mul(n).context("tensor size overflow")
        })?;
        let offset = r.size()?;
        ensure!(offset % alignment == 0, "{name} offset is misaligned");
        tensors.push((
            name.to_owned(),
            Tensor {
                shape,
                kind,
                size,
                shard,
                offset,
            },
        ));
    }
    let start =
        r.at.checked_next_multiple_of(alignment)
            .context("bad tensor start")?;
    tensors.sort_by_key(|(_, t)| t.offset);
    let mut last = start;
    for (name, t) in &mut tensors {
        t.offset = t
            .offset
            .checked_add(start)
            .context("invalid tensor offset")?;
        ensure!(t.offset >= last, "overlapping tensor {name}");
        last = t.offset.checked_add(t.size).context("bad tensor size")?;
        ensure!(last <= data.len(), "{name} exceeds file length");
    }
    Ok(Header { meta, tensors })
}

pub struct Weights {
    pub meta: Metadata,
    pub tensors: BTreeMap<String, Tensor>,
    files: Vec<Mmap>,
    shards: Vec<File>,
    #[cfg(target_os = "linux")]
    copied: std::collections::VecDeque<(usize, usize, usize)>,
}

impl Weights {
    /// The Qwen4 GPU session copies the whole n-gram table to pinned RAM
    /// once. Restore read-ahead for this mapping during that sequential copy.
    #[cfg(target_os = "linux")]
    pub(crate) fn sequential_grams(&self, enable: bool) {
        use memmap2::Advice;
        if let Some(t) = self.tensors.get("per_layer_token_embd.weight") {
            let mode = if enable {
                Advice::Sequential
            } else {
                Advice::Random
            };
            let _ = self.files[t.shard].advise_range(mode, t.offset, t.size);
        }
    }

    /// Keep the GGUFs immutable for the lifetime of the process.
    pub fn open(dir: &Path) -> Result<Self> {
        if dir.join(original::PROJECTIONS).try_exists()? {
            return Self::open_original(dir);
        }
        Self::open_pair(dir)
    }

    fn open_pair(dir: &Path) -> Result<Self> {
        let mut paths = Vec::<PathBuf>::new();
        for entry in dir
            .read_dir()
            .with_context(|| format!("opening {}", dir.display()))?
        {
            let path = entry?.path();
            if path.extension().is_some_and(|s| s == "gguf") && path.is_file() {
                paths.push(path);
            }
        }
        paths.sort();
        ensure!(
            paths.len() == 2,
            "expected the two NemoChonk MXFP4_MOE GGUF files together in one directory, found {}",
            paths.len()
        );
        let w = Self::map_shards(&paths, false)?;
        let meta = &w.meta;
        ensure!(
            meta.text
                .get("general.architecture")
                .is_some_and(|s| s == "nemochonk"),
            "expected nemochonk"
        );
        ensure!(
            meta.text
                .get("tokenizer.ggml.pre")
                .is_some_and(|s| s == "tekken-num3"),
            "expected Tekken num3"
        );
        for (suffix, n) in [
            ("block_count", 40),
            ("embedding_length", 3072),
            ("expert_count", 512),
            ("expert_used_count", 10),
            ("expert_shared_count", 1),
            ("moe_latent_size", 768),
            ("hyper_connection.count", 3),
            ("attention.head_count", 16),
            ("ssm.group_count", 24),
            ("ssm.conv_kernel", 4),
            ("ssm.inner_size", 1536),
            ("ssm.state_size", 128),
            ("attention.indexer.top_k", 2048),
            ("vocab_size", 262144),
        ] {
            meta.require(&format!("nemochonk.{suffix}"), n)?;
        }
        ensure!(meta.tokens.len() == 262144, "missing tokenizer");
        w.checked("token_embd.weight", Kind::Q8, &[3072, 262144])?;
        w.checked("output.weight", Kind::Q8, &[3072, 262144])?;
        let mut count = 0;
        for i in 0..40 {
            if w.tensors
                .contains_key(&format!("blk.{i}.ffn_up_exps.weight"))
            {
                w.checked(
                    &format!("blk.{i}.ffn_up_exps.weight"),
                    Kind::Mx4,
                    &[768, 4096, 512],
                )?;
                w.checked(
                    &format!("blk.{i}.ffn_down_exps.weight"),
                    Kind::Mx4,
                    &[4096, 768, 512],
                )?;
                count += 1;
            }
        }
        ensure!(count == 28, "found {count} expert layers, expected 28");
        Ok(w)
    }

    pub(crate) fn map_shards(paths: &[PathBuf], flash: bool) -> Result<Self> {
        ensure!(
            (1..=128).contains(&paths.len()),
            "expected 1 to 128 GGUF files"
        );
        let mut files = Vec::new();
        let mut shards = Vec::new();
        let mut tensors = BTreeMap::new();
        let mut meta: Option<Metadata> = None;
        for (i, p) in paths.iter().enumerate() {
            let handle = File::open(p).with_context(|| format!("opening {}", p.display()))?;
            // SAFETY: local read-only checkpoint. Replacing or truncating
            // the mapped files while the engine runs is unsupported.
            let file = unsafe { Mmap::map(&handle)? };
            shards.push(handle);
            let h = parse_header(&file, i, flash)
                .with_context(|| format!("parsing {}", p.display()))?;
            if paths.len() > 1 || h.meta.numbers.keys().any(|k| k.starts_with("split.")) {
                h.meta.require("split.count", paths.len() as u64)?;
                h.meta.require("split.no", i as u64)?;
                if let Some(first) = &meta {
                    h.meta
                        .require("split.tensors.count", first.number("split.tensors.count")?)?;
                }
            }
            if i == 0 {
                meta = Some(h.meta);
            }
            for (name, t) in h.tensors {
                ensure!(
                    tensors.insert(name.clone(), t).is_none(),
                    "duplicate tensor {name}"
                );
            }
            files.push(file);
        }
        let meta = meta.unwrap();
        ensure!(!tensors.is_empty(), "empty GGUF checkpoint");
        if paths.len() > 1 || meta.numbers.contains_key("split.count") {
            meta.require("split.tensors.count", tensors.len() as u64)?;
        }
        // The large n-gram table is touched at just 16 hash-selected rows
        // per token. Avoid reading adjacent pages into the expert cache.
        #[cfg(target_os = "linux")]
        if flash && let Some(t) = tensors.get("per_layer_token_embd.weight") {
            let _ = files[t.shard].advise_range(memmap2::Advice::Random, t.offset, t.size);
        }
        Ok(Self {
            files,
            shards,
            #[cfg(target_os = "linux")]
            copied: Default::default(),
            tensors,
            meta,
        })
    }

    /// An unsplit sidecar follows the same tensor bounds as the main shards.
    pub(crate) fn single(path: &Path) -> Result<Self> {
        let handle = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: auxiliary weights have the same immutable lifetime as the target.
        let file = unsafe { Mmap::map(&handle)? };
        let h = parse(&file, 0)?;
        let mut tensors = BTreeMap::new();
        for (name, t) in h.tensors {
            ensure!(tensors.insert(name, t).is_none(), "duplicate GGUF tensor");
        }
        Ok(Self {
            files: vec![file],
            shards: vec![handle],
            #[cfg(target_os = "linux")]
            copied: Default::default(),
            meta: h.meta,
            tensors,
        })
    }

    /// One extra NemoChonk prediction block in a separate, unsplit GGUF.
    /// The two large Q8 vocab matrices are shared only after a byte check.
    pub(crate) fn draft(path: &Path, target: &Self) -> Result<Self> {
        let draft = Self::single(path)?;
        ensure!(
            draft
                .meta
                .text
                .get("general.architecture")
                .is_some_and(|s| s == "nemochonk"),
            "not a NemoChonk draft"
        );
        for (k, v) in [
            ("block_count", 41),
            ("nextn_predict_layers", 1),
            ("embedding_length", 3072),
            ("expert_count", 512),
            ("expert_used_count", 10),
            ("moe_latent_size", 768),
            ("attention.head_count", 16),
            ("attention.indexer.top_k", 2048),
            ("vocab_size", 262144),
        ] {
            draft.meta.require(&format!("nemochonk.{k}"), v)?;
        }
        ensure!(
            draft.meta.tokens == target.meta.tokens,
            "draft tokenizer mismatch"
        );
        for name in ["token_embd.weight", "output.weight"] {
            let matrix = draft.checked(name, Kind::Q8, &[3072, 262144])?;
            ensure!(
                matrix == target.data(name)?,
                "{name} does not match the main checkpoint"
            );
        }
        Ok(draft)
    }

    /// An advisory read does not fault in the entire file. Submit short
    /// ranges so the kernel's read-ahead limit does not truncate a tensor.
    #[cfg(target_os = "linux")]
    pub(crate) fn read_ahead(&self, name: &str) {
        const STEP: usize = 128 << 10;
        let Some(t) = self.tensors.get(name) else {
            return;
        };
        for at in (0..t.size).step_by(STEP) {
            if self.files[t.shard]
                .advise_range(
                    memmap2::Advice::WillNeed,
                    t.offset + at,
                    (t.size - at).min(STEP),
                )
                .is_err()
            {
                break;
            }
        }
    }

    /// Drop this process's stale page-table entries after copying a
    /// block. Linux can reclaim file-backed pages under pressure without
    /// walking a second live mapping of the entire checkpoint.
    pub(crate) fn release_window(&mut self) {
        #[cfg(target_os = "linux")]
        for file in &mut self.files {
            // SAFETY: all tensor views borrow this Weights. Exclusive
            // access excludes outstanding views, and the loader copies
            // each consumed tensor into its own storage synchronously.
            // These are clean shared file mappings. Re-reading a page
            // faults the data back from the same immutable GGUF.
            let _ = unsafe { file.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
        }
    }

    /// Once the projector has been repacked in RAM, the process will
    /// never read that file again. Give up its duplicate file-cache pages
    /// before the large expert allocations start.
    pub(crate) fn release_sidecar(self) {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            drop(self.files);
            for file in self.shards {
                // SAFETY: advisory only, using the original read-only handle.
                let _ = unsafe {
                    libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED)
                };
            }
        }
    }

    /// Keep a small pool of free pages while building the pinned banks.
    /// Drop only previously consumed weights, and only under pressure.
    /// The kernel may ignore this hint. The file contents never change.
    pub(crate) fn release_block(&mut self, block: usize, headroom: usize) {
        self.release_window();
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            // With large optional host stores include dense tensors, too.
            // Embedding and output weights were uploaded before block 0.
            if block == 0 && headroom > 0 {
                for name in ["token_embd.weight", "output.weight"] {
                    let t = &self.tensors[name];
                    self.copied.push_back((t.shard, t.offset, t.size));
                }
            }
            let prefix = format!("blk.{block}.");
            for (name, t) in self.tensors.range(prefix.clone()..) {
                if !name.starts_with(&prefix) {
                    break;
                }
                if headroom == 0
                    && !matches!(
                        &name[prefix.len()..],
                        "ffn_up_exps.weight" | "ffn_down_exps.weight"
                    )
                {
                    continue;
                }
                self.copied.push_back((t.shard, t.offset, t.size));
            }
            let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") else {
                return;
            };
            let mut shortfall = cache_shortfall(&meminfo, headroom);
            while shortfall > 0
                && let Some((i, offset, size)) = self.copied.pop_front()
            {
                // Keep the original open handle even if its path was renamed.
                // SAFETY: this is a valid, read-only descriptor and an already
                // checked, finite tensor range on the same mapping.
                let rc = unsafe {
                    libc::posix_fadvise(
                        self.shards[i].as_raw_fd(),
                        offset as libc::off_t,
                        size as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    )
                };
                if rc == 0 {
                    shortfall = shortfall.saturating_sub(size);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (block, headroom);
    }

    pub fn bytes(&self) -> usize {
        self.files.iter().map(|m| m.len()).sum()
    }
    /// Reclaim whole pages from copies which the GPU can now read from
    /// its own banks. Only advise ranges from this immutable checkpoint.
    /// No file contents or unconsumed pages are changed.
    #[cfg(target_os = "linux")]
    pub(crate) fn release_copies(&self, copies: &mut std::collections::VecDeque<&[u8]>) {
        use std::os::fd::AsRawFd;

        let Ok(info) = std::fs::read_to_string("/proc/meminfo") else {
            return;
        };
        let mut need = cache_shortfall(&info, 0);
        // SAFETY: this configuration query reads no user memory.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 {
            return;
        }
        let page = page as usize;
        while need > 0
            && let Some(data) = copies.pop_front()
        {
            for (file, handle) in self.files.iter().zip(&self.shards) {
                let Some(at) = (data.as_ptr() as usize).checked_sub(file.as_ptr() as usize) else {
                    continue;
                };
                if data.len() > file.len().saturating_sub(at) {
                    continue;
                }
                let first = at.next_multiple_of(page);
                let last = (at + data.len()) / page * page;
                if first >= last {
                    break;
                }
                let n = last - first;
                // SAFETY: a read-only mapping from the same open handle,
                // entirely inside the consumed tensor. Its immutable bytes
                // remain identical if the kernel faults a page back in.
                unsafe {
                    if file
                        .unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, first, n)
                        .is_ok()
                        && libc::posix_fadvise(
                            handle.as_raw_fd(),
                            first as libc::off_t,
                            n as libc::off_t,
                            libc::POSIX_FADV_DONTNEED,
                        ) == 0
                    {
                        need = need.saturating_sub(n);
                    }
                }
                break;
            }
        }
    }

    pub fn data(&self, name: &str) -> Result<&[u8]> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        Ok(&self.files[t.shard][t.offset..t.offset + t.size])
    }
    pub fn checked(&self, name: &str, kind: Kind, shape: &[usize]) -> Result<&[u8]> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            t.matches(kind, shape),
            "{name} is {:?} {:?}, expected {kind:?} {shape:?}",
            t.kind,
            t.shape
        );
        self.data(name)
    }
}

#[cfg(target_os = "linux")]
fn cache_shortfall(info: &str, headroom: usize) -> usize {
    let Some(free) = info
        .lines()
        .find(|line| line.starts_with("MemFree:"))
        .and_then(|line| line.split_ascii_whitespace().nth(1))
        .and_then(|v| v.parse::<usize>().ok())
    else {
        return 0;
    };
    (6usize << 30)
        .saturating_add(headroom)
        .saturating_sub(free.saturating_mul(1024))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(target_os = "linux")]
    fn use_only_free_pages_to_estimate_loader_pressure() {
        assert_eq!(
            cache_shortfall("MemFree: 5242880 kB\nMemAvailable: 65000000 kB", 0),
            1usize << 30
        );
        assert_eq!(cache_shortfall("MemFree: 6291456 kB", 0), 0);
        assert_eq!(cache_shortfall("MemFree: 67108864 kB", 0), 0);
        assert_eq!(cache_shortfall("MemFree: 6291456 kB", 4 << 30), 4 << 30);
        assert_eq!(cache_shortfall("MemFree: unavailable", 0), 0);
        assert_eq!(cache_shortfall("MemAvailable: 12345 kB", 0), 0);
    }

    #[test]
    fn storage() {
        assert_eq!(Kind::Mx4.bytes(768 * 4096).unwrap() * 2, 3342336);
        assert_eq!(Kind::Q8.bytes(3072).unwrap(), 3264);
        assert!(Kind::Mx4.bytes(45).is_err());
        assert!(Kind::F32.bytes(usize::MAX).is_err());
        assert_eq!(Kind::Q4K.bytes(2560).unwrap(), 1440);
        assert!(Kind::Q4K.bytes(640).is_err());
        assert_eq!(Kind::Q5K.bytes(512).unwrap(), 352);
        assert_eq!(Kind::Q3K.bytes(2560).unwrap(), 1100);
        assert!(Kind::Q3K.bytes(640).is_err());
        assert_eq!(Kind::Q4_0.bytes(640).unwrap(), 360);
    }

    fn shard(fields: &[(&str, u32)], tensors: &[(&str, u64)]) -> Vec<u8> {
        fn string(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        }
        let mut doc = b"GGUF\x03\0\0\0".to_vec();
        doc.extend((tensors.len() as u64).to_le_bytes());
        doc.extend((fields.len() as u64).to_le_bytes());
        for &(name, value) in fields {
            string(&mut doc, name);
            doc.extend(4u32.to_le_bytes());
            doc.extend(value.to_le_bytes());
        }
        for &(name, offset) in tensors {
            string(&mut doc, name);
            doc.extend(1u32.to_le_bytes());
            doc.extend(256u64.to_le_bytes());
            doc.extend((Kind::Q3K as u32).to_le_bytes());
            doc.extend(offset.to_le_bytes());
        }
        doc.resize(doc.len().next_multiple_of(32) + 128 * tensors.len(), 0);
        doc
    }

    #[test]
    fn flash_header_checks_are_independent_of_nemochonk() {
        let only_meta = shard(&[("split.no", 0)], &[]);
        assert!(parse_header(&only_meta, 0, true).is_ok());
        assert!(parse_header(&only_meta, 1, true).is_err());
        assert!(parse(&only_meta, 0).is_err());
        let mut q3 = shard(&[], &[("a", 0), ("b", 128)]);
        assert!(parse(&q3, 0).is_err());
        assert_eq!(parse_header(&q3, 0, true).unwrap().tensors[1].1.size, 110);
        q3.truncate(q3.len() - 19);
        assert!(parse_header(&q3, 0, true).is_err());
        let overlap = shard(&[], &[("a", 0), ("b", 64)]);
        assert!(parse_header(&overlap, 0, true).is_err());
        let duplicate = shard(&[("a", 1), ("a", 1)], &[("b", 0)]);
        assert!(parse_header(&duplicate, 0, true).is_err());
    }

    #[test]
    fn flash_split_checks_count_order_and_unique_tensors() -> Result<()> {
        use std::{fs, time::SystemTime};
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)?
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("moeon-gguf-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir)?;
        let paths = ["first", "second", "third"].map(|name| dir.join(name));
        let doc = |i, n, tensors: &[(&str, u64)]| {
            shard(
                &[
                    ("split.no", i),
                    ("split.count", 3),
                    ("split.tensors.count", n),
                ],
                tensors,
            )
        };
        fs::write(&paths[0], doc(0, 2, &[]))?;
        fs::write(&paths[1], doc(1, 2, &[("a", 0)]))?;
        assert!(Weights::map_shards(&paths, true).is_err());
        assert!(Weights::map_shards(&paths[..2], true).is_err());
        for bad in [
            doc(1, 2, &[("b", 0)]),
            doc(2, 3, &[("b", 0)]),
            doc(2, 2, &[("a", 0)]),
        ] {
            fs::write(&paths[2], bad)?;
            assert!(Weights::map_shards(&paths, true).is_err());
        }
        fs::write(&paths[2], doc(2, 2, &[("b", 0)]))?;
        assert_eq!(Weights::map_shards(&paths, true)?.data("b")?.len(), 110);
        fs::remove_dir_all(dir)?;
        Ok(())
    }
    #[test]
    fn directory_bounds() {
        let mut doc = b"GGUF\x03\0\0\0".to_vec();
        for n in [1u64, 0, 1] {
            doc.extend(n.to_le_bytes());
        }
        doc.push(b'x');
        doc.extend(1u32.to_le_bytes());
        doc.extend(32u64.to_le_bytes());
        doc.extend(39u32.to_le_bytes());
        let off = doc.len();
        doc.extend(0u64.to_le_bytes());
        doc.resize(doc.len().next_multiple_of(32) + 17, 0);
        let h = parse(&doc, 3).unwrap();
        assert_eq!(h.tensors[0].1.size, 17);
        for n in 0..doc.len() {
            assert!(parse(&doc[..n], 3).is_err());
        }
        doc[off..off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(parse(&doc, 3).is_err());
    }
}
