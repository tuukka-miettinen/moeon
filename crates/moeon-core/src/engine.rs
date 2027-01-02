//! Compute and transfer streams per engine. Device resources never cross worker threads.
mod draft;
mod host;
mod index;
mod scratch;
mod screen;
mod shortlist;
pub use shortlist::Shortlist;
mod spill;
mod tables;
mod trace;
mod vision;
use crate::{
    gguf::Weights,
    model::*,
    residency::{PAIR, Plan, Staging, Traffic},
    state::{MAX_CONTEXT, MAX_SEQUENCES, SPILL_BLOCK, STATE_BYTES, Spill, State},
    token::Tokenizer,
};
use anyhow::{Context, Result, ensure};
use moeon_hip::{Buffer, Device, Fence, Host, Launch, Stream};
use scratch::Scratch;
use std::{path::Path, sync::Arc};
use tables::Tables;
pub use vision::{Embedding, ImageFormat, ImageGrid, Patches};

/// Prompt arithmetic stays fixed for the lifetime of an engine and its caches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Prefill {
    /// Apply Q8 scales after the product in selected early projections.
    #[default]
    Fast,
    /// Preserve the additional FP16 residuals in the first half of the model.
    Accurate,
}

impl std::str::FromStr for Prefill {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "fast" => Ok(Self::Fast),
            "accurate" => Ok(Self::Accurate),
            _ => anyhow::bail!("expected fast or accurate"),
        }
    }
}

impl Prefill {
    fn resolve(explicit: Option<Self>, env: Option<std::ffi::OsString>) -> Result<Self> {
        if let Some(mode) = explicit {
            return Ok(mode);
        }
        let Some(value) = env else {
            return Ok(Self::default());
        };
        value
            .to_str()
            .context("MOEON_PREFILL must be UTF-8")?
            .parse()
            .context("invalid MOEON_PREFILL")
    }

    fn panel_math(self, layer: usize, layers: usize) -> PanelMath {
        match self {
            Self::Fast if layer < 16 => PanelMath::Scaled,
            Self::Accurate if layer < layers / 2 => PanelMath::Split,
            _ => PanelMath::Rounded,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PanelMath {
    Rounded,
    Scaled,
    Split,
}

impl PanelMath {
    // GDP and MQA output, plus the narrow projections on either side of
    // the routed experts. The shared FFN uses q8 directly, bypassing mat.
    fn scaled_projection(self, rows: usize, width: usize, height: usize) -> bool {
        self == Self::Scaled
            && rows >= 320
            && matches!((width, height), (D, 768) | (768 | 1536 | 4096, D))
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub batch: usize,
    pub context: usize,
    pub hot: usize,
    /// If omitted, read MOEON_PREFILL at startup, defaulting to fast.
    pub prefill: Option<Prefill>,
    /// Maximum GiB of pinned host memory for older live KV pages.
    pub kv_spill: usize,
    /// Number of recent 4096-token blocks kept on the GPU per sequence.
    pub kv_window: usize,
    /// Optional BF16 Pixtral projector for image inputs.
    pub mmproj: Option<std::path::PathBuf>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            batch: 2048,
            context: 65536,
            hot: 144,
            prefill: None,
            kv_spill: 0,
            kv_window: 8,
            mmproj: None,
        }
    }
}
impl Config {
    fn resolve_prefill(&mut self, env: Option<std::ffi::OsString>) -> Result<()> {
        if moeon_hip::FP32 {
            ensure!(
                self.prefill.is_none() && env.is_none(),
                "the fp32 verification build has fixed arithmetic, omit --prefill and unset MOEON_PREFILL"
            );
        } else {
            self.prefill = Some(Prefill::resolve(self.prefill, env)?);
        }
        Ok(())
    }

    fn check(&self) -> Result<()> {
        ensure!((1..=16384).contains(&self.batch), "batch must be 1..16384");
        ensure!(
            (1..=MAX_CONTEXT).contains(&self.context),
            "invalid context length"
        );
        ensure!(self.hot <= 192, "too many resident experts");
        ensure!(
            !cfg!(windows) || self.kv_spill == 0,
            "KV spill is unavailable on Windows. Omit --kv-spill"
        );
        ensure!(self.kv_spill <= usize::MAX >> 30, "KV spill size overflow");
        ensure!(
            (1..=MAX_CONTEXT / SPILL_BLOCK).contains(&self.kv_window),
            "kv-window must be 1..256"
        );
        Ok(())
    }
}

/// Run a short independent batch between layers or between stripes of a
/// long index search. Calls run serially on the inference thread.
pub trait BetweenLayers {
    fn ready(&mut self) -> bool;
    fn run(&mut self, engine: &mut Engine) -> Result<()>;
}

#[derive(Default)]
struct Spare {
    streams: Option<Buffer>,
    undo: Option<Buffer>,
}

pub struct Engine {
    /// Checkpoint selected at startup. The OpenAI client model ID stays stable.
    pub checkpoint: &'static str,
    instance: std::rc::Rc<()>,
    pub(crate) dev: Device,
    model: Model,
    buf: Work,
    config: Config,
    spill: Option<Spill>,
    projector: Option<vision::Projector>,
    pub tokenizer: Arc<Tokenizer>,
    pub traffic: Traffic,
    pub monitor: crate::thermal::Monitor,
    use_tiles: bool,
}
/// Maximum extra target rows in one verification pass over all lanes.
pub const MAX_PROPOSALS: usize = 8;

/// Target logits. Prompt scores stay dense for reuse with other sampling settings.
#[derive(Clone)]
pub enum Scores {
    All(Vec<f32>),
    Greedy(Box<[f32; 66]>),
    Filtered(Box<Shortlist>),
}
impl Scores {
    pub fn all(&self) -> Option<&[f32]> {
        match self {
            Self::All(v) => Some(v),
            _ => None,
        }
    }
    pub fn bytes(&self) -> usize {
        match self {
            Self::All(v) => v.len() * 4,
            Self::Greedy(_) => 66 * 4,
            Self::Filtered(s) => size_of::<Shortlist>() + s.text.capacity() * 8,
        }
    }
    /// Ties prefer the first allowed control token and then the smallest
    /// text token, matching the ordinary sampler's scan order.
    pub fn greedy(&self, text: bool, allowed: &[u32]) -> Result<u32> {
        let Self::Greedy(table) = self else {
            anyhow::bail!("expected reduced logits")
        };
        let mut best = (0, f32::NEG_INFINITY);
        for &id in allowed {
            ensure!(id < 64, "unexpected control mask");
            if table[id as usize] > best.1 {
                best = (id, table[id as usize]);
            }
        }
        if text && table[65] > best.1 {
            return Ok(table[64] as u32);
        }
        ensure!(!allowed.is_empty(), "empty greedy mask");
        Ok(best.0)
    }
}

/// Scores for a pending token and zero or more proposed continuations.
/// Holding this value borrows the engine, protecting its undo buffers from
/// the next forward pass. Leaving a trial alone keeps all its inputs.
#[must_use]
pub struct Trial<'e> {
    pub logits: Vec<Scores>,
    /// Cumulative engine cooling time when this verification batch
    /// finished. All trials in the same batch observe the same value.
    pub thermal_pause: std::time::Duration,
    dev: &'e Device,
    undo: Option<&'e Buffer>,
    dense: &'e Buffer,
    first: usize,
    start: usize,
    identity: std::rc::Rc<()>,
    end: usize,
    count: usize,
}
impl Trial<'_> {
    /// Recover a row when a bounded shortlist cannot prove an exact draw.
    pub fn dense(&self, row: usize) -> Result<Vec<f32>> {
        ensure!(row < self.count, "invalid trial row");
        shortlist::download(self.dense, self.first + row)
    }
    /// Keep a nonempty prefix of the inputs including the pending token.
    /// On a mismatch at proposal i (zero based), keep i+1 inputs.
    pub fn commit(self, state: &mut State, keep: usize) -> Result<()> {
        ensure!(
            std::rc::Rc::ptr_eq(&self.identity, &state.identity) && state.len() == self.end,
            "verification belongs to another state"
        );
        ensure!((1..=self.count).contains(&keep), "invalid accepted prefix");
        if keep != self.count {
            let undo = self.undo.context("missing rollback records")?;
            let offset = (self.start + keep - 1) * STATE_BYTES;
            ensure!(
                offset + STATE_BYTES <= undo.size(),
                "invalid rollback record"
            );
            // SAFETY: this trial uniquely identifies the destination. The source
            // was written by the preceding target pass on this same stream.
            unsafe {
                self.dev.stream.copy(
                    state.memory.addr(),
                    undo.addr() + offset as u64,
                    STATE_BYTES,
                )?;
            }
            state.shorten(self.end - self.count + keep);
        }
        Ok(())
    }
}

struct Work {
    draft_vocab: usize,
    panels: Option<Buffer>,
    undo: Option<Buffer>,
    census: Option<Buffer>,
    trace: Option<std::cell::RefCell<trace::Trace>>,
    tables: Buffer,
    tables_host: Host,
    predictions: Host,
    streams: Buffer,
    arena: Buffer,
    y: Buffer,
    alpha: Buffer,
    beta: Buffer,
    partials: Buffer,
    logits: Buffer,
    latent: Buffer,
    route_flag: Buffer,
    routes: Host,
    descriptors: Host,
    tasks: Buffer,
    routed: Fence,
    wave_ready: [Fence; 2],
    wave_done: [Fence; 2],
    overlap: bool,
    columns: bool,
    quiet_wait: bool,
    host: Option<host::Transport>,
    host_allowed: bool,
    transfer: Stream,
    cold: Staging,
    released_slabs: Vec<(usize, usize)>,
    workspace: Workspace,
    decode_cache: bool,
    lending: Lending,
}
impl Work {
    fn new(d: &Device, c: &Config) -> Result<Self> {
        let columns = std::env::var("MOEON_SPARSE_EXPERTS").as_deref() == Ok("1")
            && std::env::var_os("MOEON_REFERENCE").is_none();
        ensure!(
            !columns || moeon_router::quant::fast_cpu(),
            "sparse expert layout needs AVX2, FMA and F16C"
        );
        let rows = |width| d.allocate(c.batch * width * 4);
        let streams = rows(3 * D)?;
        let draft_vocab = std::env::var("MOEON_MTP_VOCAB").map_or(Ok(VOCAB), |s| {
            s.parse::<usize>().context("invalid MOEON_MTP_VOCAB")
        })?;
        draft::validate_vocab(draft_vocab)?;
        let mut work = Self {
            draft_vocab,
            undo: None,
            panels: if !moeon_hip::FP32
                && c.batch >= 320
                && std::env::var_os("MOEON_DIRECT_TILES").is_none()
            {
                let cap = c.batch.min(2048).next_multiple_of(96);
                Some(d.allocate(2 * 12288 * (D + cap))?)
            } else {
                None
            },
            trace: std::env::var_os("MOEON_TRACE").map(|_| Default::default()),
            census: if std::env::var_os("MOEON_ACTIVATIONS").is_some() {
                Some(d.upload(&[0u32; 33])?)
            } else {
                None
            },
            tables: d.allocate(Tables::capacity(c))?,
            tables_host: d.mapped(Tables::capacity(c))?,
            // The serial target and draft share a mapping sized for the
            // largest set of bounded sampling rows.
            predictions: d.mapped(shortlist::BYTES)?,
            workspace: Workspace::new(streams.addr(), c),
            streams,
            arena: d.allocate(Scratch::bytes(c.batch, c.context))?,
            y: rows(D)?,
            alpha: rows(24)?,
            beta: rows(72)?,
            partials: d.allocate(16 * 16 * 260 * 4 * c.batch.min(16))?,
            logits: d.allocate((MAX_SEQUENCES + MAX_PROPOSALS) * VOCAB * 4)?,
            latent: rows(768)?,
            route_flag: d.upload(&[0u32; 1024])?,
            routes: d.mapped(c.batch * 80)?,
            descriptors: d.mapped(c.batch * 360)?,
            tasks: rows(90)?,
            routed: d.fence()?,
            wave_ready: [d.fence()?, d.fence()?],
            wave_done: [d.fence()?, d.fence()?],
            quiet_wait: std::env::var("MOEON_QUIET").as_deref() == Ok("1"),
            host: host::Transport::open(d, columns, c.batch)?,
            host_allowed: true,
            columns,
            overlap: std::env::var_os("MOEON_SERIAL_EXPERTS").is_none(),
            transfer: d.extra_stream()?,
            cold: Staging::new(d, crate::residency::STAGING_PAIRS)?,
            released_slabs: Vec::new(),
            lending: Lending::None,
            decode_cache: c.hot > 0 && std::env::var("MOEON_DECODE_CACHE").as_deref() == Ok("1"),
        };
        work.collect_spare_pairs();
        Ok(work)
    }
}

// Short target calls have at most 8 inputs. An independent draft call
// handles at most MAX_SEQUENCES rows, also 8. The caller must revoke
// overlapping slots before dispatching a larger batch, including resumes.
pub(crate) const SHORT_ROWS: usize = 8;
// Short tool replies can keep most of the arena on loan. A prompt
// with at least 96 new rows can use projection panels.
const APPEND_ROWS: usize = 256;
const _: () = assert!(SHORT_ROWS < APPEND_ROWS && APPEND_ROWS < 320);
const SHORT_PICKS: usize = SHORT_ROWS * moeon_router::SELECT;
// Reserve space for the largest Q8 matrix and up to APPEND_ROWS inputs.
// Only a short prompt that lent its usual panel buffer needs this space.
const PANEL_SLOTS: usize = 32;
const _: () = assert!(PANEL_SLOTS * PAIR >= 2 * 12288 * (D + APPEND_ROWS));
const _: () = assert!(crate::residency::STAGING_PAIRS >= PANEL_SLOTS + SHORT_PICKS);
const GDP_WIDTH: usize = 3072 + 9216 + 4608;
const _: () = assert!(MAX_SEQUENCES <= SHORT_ROWS);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lending {
    None,
    Shared,
    Append,
    Decode,
}

// Only borrow whole pairs from the ends of buffers. Shared slots
// survive a regular prompt chunk, append slots a short tool reply.
// Decode can also borrow the staging tail and the remaining space.
struct Workspace {
    streams: u64,
    rows: usize,
    context: usize,
    shared: Vec<u64>,
    append: Vec<u64>,
    short: Vec<u64>,
    draft_start: Option<usize>,
}

impl Workspace {
    fn new(streams: u64, c: &Config) -> Self {
        Self {
            streams,
            // Leave room for a 4K chunk on larger configurations, or a
            // short tool response on the standard 4K configuration.
            rows: if c.batch > 4096 { 4096 } else { APPEND_ROWS },
            context: c.context,
            shared: Vec::new(),
            append: Vec::new(),
            short: Vec::new(),
            draft_start: None,
        }
    }

    // A suspended pass owns the residuals in the original allocation.
    // A nested call sees a different buffer and must not lend either one.
    fn lending(&self, streams: u64, count: usize, keep_append: bool) -> Lending {
        if streams != self.streams {
            Lending::None
        } else if count <= SHORT_ROWS {
            Lending::Decode
        } else if keep_append && self.rows > APPEND_ROWS && count <= APPEND_ROWS {
            Lending::Append
        } else if count <= self.rows {
            Lending::Shared
        } else {
            Lending::None
        }
    }

    // Short phases lend the panel allocation to cached experts.
    // Shared keeps it only when the reserved prompt chunk is large.
    fn lends_panels(&self, lending: Lending) -> bool {
        match lending {
            Lending::Decode | Lending::Append => true,
            Lending::Shared => self.rows < 320,
            Lending::None => false,
        }
    }

    // A decode borrows the staging tail for experts. Larger batches
    // have returned it by the time the first layer runs.
    fn stages_panels(&self, lending: Lending, n: usize) -> bool {
        (96..=APPEND_ROWS).contains(&n) && lending != Lending::Decode && self.lends_panels(lending)
    }

    fn slots(&self, lending: Lending) -> [&[u64]; 3] {
        match lending {
            Lending::Decode => [&self.shared, &self.append, &self.short],
            Lending::Append => [&self.shared, &self.append, &[]],
            Lending::Shared => [&self.shared, &[], &[]],
            Lending::None => [&[], &[], &[]],
        }
    }

    fn add(
        &mut self,
        base: u64,
        bytes: usize,
        short_bytes: usize,
        append_bytes: usize,
        shared_bytes: usize,
    ) {
        debug_assert!(short_bytes <= append_bytes && append_bytes <= shared_bytes);
        let count = bytes.saturating_sub(short_bytes) / PAIR;
        for i in 1..=count {
            let at = bytes - i * PAIR;
            let slots = if at >= shared_bytes {
                &mut self.shared
            } else if at >= append_bytes {
                &mut self.append
            } else {
                &mut self.short
            };
            slots.push(base + at as u64);
        }
    }

    fn arena_bytes(&self, lending: Lending, capacity: usize) -> usize {
        match lending {
            Lending::None => capacity,
            Lending::Shared => capacity.min(Scratch::bytes(self.rows, self.context)),
            Lending::Append => capacity.min(Scratch::bytes(APPEND_ROWS, self.context)),
            Lending::Decode => capacity.min(Scratch::bytes(SHORT_ROWS, self.context)),
        }
    }
}

impl Work {
    fn scratch(&self, n: usize) -> Scratch {
        let bytes = self.workspace.arena_bytes(self.lending, self.arena.size());
        Scratch::new(self.arena.addr(), bytes, n)
    }

    fn staging_slots(&self, n: usize) -> usize {
        let total = self.cold.capacity();
        if self.panels.is_some() && self.workspace.stages_panels(self.lending, n) {
            total - PANEL_SLOTS
        } else {
            total
        }
    }

    fn panel_space(&self, n: usize) -> Option<(u64, usize)> {
        let q = self.panels.as_ref()?;
        if !self.workspace.lends_panels(self.lending) {
            return Some((q.addr(), q.size()));
        }
        let slots = self.staging_slots(n);
        (slots < self.cold.capacity()).then(|| self.cold.tail(slots))
    }

    fn safe_y_rows(&self) -> usize {
        let total = self.y.size() / (D * 4);
        match self.lending {
            Lending::None => total,
            Lending::Shared => self.workspace.rows.min(total),
            Lending::Append => APPEND_ROWS.min(total),
            Lending::Decode => SHORT_ROWS.min(total),
        }
    }

    fn collect_spare_pairs(&mut self) {
        use moeon_router::LATENT;
        let slots = &mut self.workspace;
        slots.short.extend(self.cold.spare(SHORT_PICKS));
        if let Some(q) = &self.panels {
            let shared = if slots.lends_panels(Lending::Shared) {
                0
            } else {
                usize::MAX
            };
            slots.add(q.addr(), q.size(), 0, 0, shared);
        }
        slots.add(
            self.arena.addr(),
            self.arena.size(),
            slots.arena_bytes(Lending::Decode, self.arena.size()),
            slots.arena_bytes(Lending::Append, self.arena.size()),
            slots.arena_bytes(Lending::Shared, self.arena.size()),
        );
        for (buf, width) in [(&self.y, D), (&self.latent, LATENT), (&self.streams, 3 * D)] {
            slots.add(
                buf.addr(),
                buf.size(),
                SHORT_ROWS * width * 4,
                APPEND_ROWS * width * 4,
                slots.rows * width * 4,
            );
        }
    }
}

impl Engine {
    /// Report the arithmetic used for this engine's prompt state.
    pub fn precision_profile(&self) -> &'static str {
        match self.config.prefill {
            Some(Prefill::Fast) => "fast",
            Some(Prefill::Accurate) => "accurate",
            None => "fp32",
        }
    }

    pub fn open(dir: &Path, mut config: Config) -> Result<Self> {
        config.check()?;
        config.resolve_prefill(std::env::var_os("MOEON_PREFILL"))?;
        let mut w = Weights::open(dir)?;
        let checkpoint = if w.is_original() {
            "nemochonk-original"
        } else {
            "nemochonk"
        };
        let tokenizer = Arc::new(Tokenizer::from_gguf(&w.meta.tokens)?);
        if let Some(available) = crate::memory::available_ram() {
            ensure!(
                available >= 50 << 30,
                "need at least 50 GiB available system RAM for the expert banks, {:.1} GiB available",
                available as f64 / 1073741824.
            );
        }
        let dev = Device::open()?;
        dev.check()?;
        let monitor = crate::thermal::Monitor::new(&dev.info.pci)?;
        let projector = config
            .mmproj
            .as_deref()
            .map(|path| vision::Projector::open(&dev, path))
            .transpose()
            .context("loading NemoChonk image projector")?;
        if projector.is_some() {
            eprintln!("Loaded BF16 Pixtral projector for image input");
        }
        let buf = Work::new(&dev, &config)?;
        if moeon_hip::FP32 {
            eprintln!("FP32 activations and KV cache, original GGUF weight formats");
        }
        let profile_hist = if let Some(path) = std::env::var_os("MOEON_EXPERT_PROFILE") {
            Some(crate::residency::profile(Path::new(&path)).context("loading expert profile")?)
        } else {
            None
        };
        let per_layer = if let Some(hist) = &profile_hist {
            crate::residency::global_allocation(hist, config.hot * 28)
        } else {
            [config.hot; 28]
        };
        let total_hot: usize = per_layer.iter().sum();
        ensure!(
            dev.free()? > 4_850_000_000 + PAIR * total_hot,
            "insufficient VRAM, reduce the resident expert count"
        );
        let draft = if let Some(path) = std::env::var_os("MOEON_MTP") {
            let weights =
                Weights::draft(Path::new(&path), &w).context("validating MTP checkpoint")?;
            let result = Draft::load(&dev, weights)?;
            eprintln!("MTP prediction layer loaded, embedding and output matrices shared");
            Some(result)
        } else {
            None
        };
        ensure!(
            dev.free()? > 4_850_000_000 + PAIR * total_hot,
            "insufficient VRAM for this model configuration, reduce --hot"
        );
        // Keep one CPU thread for the HIP allocations. The loader's
        // helpers finish before the inference workers start using a bank.
        let workers = if buf.columns && !buf.quiet_wait {
            buf.host.as_ref().map_or(1, |h| h.thread_counts().0)
        } else {
            1
        };
        // Leave extra free pages for the live KV budget and the image
        // encoder. Otherwise the OS may swap out applications while the
        // loader has both mapped and packed copies of the weights.
        let headroom = (config.kv_spill.min(256) + 4 * usize::from(projector.is_some())) << 30;
        let mut model = Model::load(&dev, &mut w, &per_layer, buf.columns, workers, headroom)?;
        if buf.columns {
            eprintln!("sparse MXFP4 down projections enabled for CPU and GPU");
        }
        model.draft = draft;
        if let Some(hist) = &profile_hist {
            let tables = hist.as_chunks::<512>().0;
            for (bank, counts) in model.banks_mut().zip(tables) {
                bank.prime(&dev, counts)?;
            }
            let min_l = per_layer.iter().copied().min().unwrap_or(0);
            let max_l = per_layer.iter().copied().max().unwrap_or(0);
            eprintln!(
                "seeded expert cache from local histogram ({total_hot} slots, per-layer {min_l}..={max_l})"
            );
        }
        if buf.host.is_some() && std::env::var("MOEON_CPU_STABLE").as_deref() == Ok("1") {
            for bank in model.banks_mut() {
                bank.track_session();
            }
        }
        dev.sync()?;
        eprintln!(
            "{} experts per routed layer fit in cache, {:.2} GiB VRAM free",
            config.hot,
            dev.free()? as f64 / 1073741824.
        );
        Ok(Self {
            checkpoint,
            instance: std::rc::Rc::new(()),
            projector,
            spill: (config.kv_spill > 0)
                .then(|| Spill::new(config.kv_spill << 30, config.kv_window * SPILL_BLOCK)),
            dev,
            model,
            buf,
            config,
            tokenizer,
            traffic: Traffic::default(),
            monitor,
            use_tiles: std::env::var_os("MOEON_REFERENCE").is_none(),
        })
    }

    /// Start a fresh per-layer histogram. Count executed target rows,
    /// including proposals that get rolled back after verification.
    pub fn record_routes(&mut self) {
        for b in &mut self.model.blocks {
            if let Some(r) = b.ffn.as_mut().and_then(|f| f.routed.as_mut()) {
                r.bank.observed = Some(Default::default());
            }
        }
    }
    /// Write one complete NCEPROF1 profile. A new path is required.
    pub fn save_routes(&self, path: &Path) -> Result<u64> {
        use std::io::Write;
        let rows: Vec<_> = self
            .model
            .blocks
            .iter()
            .filter_map(|b| b.ffn.as_ref()?.routed.as_ref()?.bank.observed.as_ref())
            .collect();
        let (samples, data) = crate::residency::encode(&rows)?;
        let mut options = std::fs::OpenOptions::new();
        options.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options
            .open(path)
            .context("creating a new expert profile")?;
        file.write_all(&data)?;
        file.sync_all()?;
        Ok(samples)
    }
    /// Switch subsequent passes between optimized and reference kernels.
    /// This changes dispatch, never the underlying weight representation.
    pub fn set_reference(&mut self, reference: bool) {
        self.use_tiles = !reference;
    }
    fn detach_workspace(&mut self) -> Result<()> {
        self.buf.transfer.sync()?;
        self.dev.sync()?;
        for bank in self.model.banks_mut() {
            bank.clear_workspace();
        }
        self.buf.lending = Lending::None;
        Ok(())
    }
    /// Let decoding and small prompt batches use the ends of prefill
    /// buffers. Returns the number of decode slots in those buffers.
    /// Calling this between batches also clears any previous assignment.
    pub fn set_decode_cache(&mut self, enable: bool) -> Result<usize> {
        self.reclaim_draft_experts()?;
        self.detach_workspace()?;
        self.buf.decode_cache = enable && self.config.hot > 0;
        let slots = &self.buf.workspace;
        Ok(if self.buf.decode_cache {
            slots.short.len() + slots.shared.len() + slots.append.len()
        } else {
            0
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    /// Current pinned live KV bytes and cumulative bytes moved to RAM.
    pub fn kv_spill_bytes(&self) -> (usize, usize) {
        self.spill
            .as_ref()
            .map_or((0, 0), |pool| (pool.used(), pool.written))
    }
    /// VRAM held by compact index keys for live pages in host RAM.
    pub fn kv_index_bytes(&self) -> usize {
        self.spill.as_ref().map_or(0, Spill::index_bytes)
    }
    /// Bytes of old KV staged into VRAM for wide batches. Direct reads
    /// on the GPU do not require a separate transfer into scratch.
    pub fn kv_staged_bytes(&self) -> usize {
        self.spill.as_ref().map_or(0, |pool| pool.staged)
    }
    pub fn device_info(&self) -> &moeon_hip::Info {
        &self.dev.info
    }
    pub fn has_cpu_workers(&self) -> bool {
        self.buf.host.is_some() && self.use_tiles
    }
    /// Whether batches of six or more lanes can age expert scores faster.
    pub fn busy_cache_enabled(&self) -> bool {
        self.use_tiles && self.buf.host.as_ref().is_some_and(|h| h.busy_cache)
    }
    /// Worker limits including the caller, or zeroes for GPU-only execution.
    pub fn cpu_workers(&self) -> (usize, usize) {
        self.buf
            .host
            .as_ref()
            .filter(|_| self.use_tiles)
            .map_or((0, 0), host::Transport::thread_counts)
    }
    /// Configured per-layer CPU row budgets for prefill batches through
    /// 4,096 tokens and larger batches. Zero disables the row planner.
    pub fn cpu_prefill_limits(&self) -> (usize, usize) {
        self.buf
            .host
            .as_ref()
            .filter(|_| self.use_tiles)
            .map_or((0, 0), host::Transport::prefill_limits)
    }
    /// Run a batch using the GPU's reduction order on every expert.
    /// A nested scheduling window cannot re-enable CPU execution for a
    /// suspended request when the window returns.
    pub fn with_gpu_experts<T>(&mut self, pass: impl FnOnce(&mut Self) -> T) -> T {
        let saved = std::mem::replace(&mut self.buf.host_allowed, false);
        let result = pass(self);
        self.buf.host_allowed = saved;
        result
    }
    pub fn state(&self) -> Result<State> {
        State::new(&self.dev, self.model.draft.is_some())
    }
    pub fn snapshot(&self, s: &State) -> Result<State> {
        s.snapshot(&self.dev)
    }
    /// Save a prefix outside VRAM. Pages already backed by a live
    /// checkpoint are shared, even for an interior prefix.
    pub fn archive(&self, s: &State) -> Result<crate::state::Archived> {
        crate::state::Archived::save(&self.dev, &self.instance, s)
    }
    /// Recreate the state for a continuation on this same engine.
    pub fn restore(&self, s: &crate::state::Archived) -> Result<State> {
        s.load(&self.dev, &self.instance)
    }
    /// Permanent and currently borrowed expert slots across all routed
    /// layers. Both numbers include slots that have yet to fill.
    pub fn expert_slots(&self) -> (usize, usize) {
        self.model
            .blocks
            .iter()
            .filter_map(|b| b.ffn.as_ref()?.routed.as_ref())
            .fold((0, 0), |(permanent, borrowed), r| {
                (permanent + r.bank.permanent(), borrowed + r.bank.borrowed())
            })
    }
    /// Average permanent slots per routed layer, rounded down.
    pub fn resident_limit(&self) -> usize {
        self.expert_slots().0 / 28
    }
    /// Lend the context allocator only the slabs it needs. Keep cycling
    /// through the banks across requests so a series of small loans does
    /// not empty one layer first. A full host copy always remains available.
    pub fn reserve(&mut self, bytes: usize) -> Result<bool> {
        if self.free()? >= bytes {
            return Ok(true);
        }
        self.dev.sync()?;
        let mut banks: Vec<_> = self.model.banks_mut().collect();
        let loans = &mut self.buf.released_slabs;
        let mut next = loans.last().map_or(0, |&(idx, _)| idx + 1);
        loop {
            let mut shortfall = bytes.saturating_sub(self.dev.free()?);
            if shortfall == 0 {
                return Ok(true);
            }
            let before = loans.len();
            for _ in 0..banks.len() {
                let idx = next % banks.len();
                next = idx + 1;
                if let Some(slab) = banks[idx].release() {
                    let size = slab.size();
                    loans.push((idx, size));
                    shortfall = shortfall.saturating_sub(size);
                    if shortfall == 0 {
                        break;
                    }
                }
            }
            if loans.len() == before {
                return Ok(false);
            }
            // Recheck actual availability after a partial or full round.
            // Driver accounting can differ from the requested slab sizes.
        }
    }

    /// Restore at most one round in reverse release order, including
    /// partial slabs. New slots fill from future route requests.
    pub fn replenish(&mut self, reserve: usize) -> Result<()> {
        let loans = &mut self.buf.released_slabs;
        let Some(&(_, size)) = loans.last() else {
            return Ok(());
        };
        // The driver can round a slab up to a 2 MiB boundary. Avoid
        // allocating and immediately returning it on every decode step.
        let fits = |free: usize, size: usize| {
            free.saturating_sub(reserve) >= size.next_multiple_of(2 << 20)
        };
        let mut free = self.dev.free()?;
        if !fits(free, size) {
            return Ok(());
        }
        let mut banks: Vec<_> = self.model.banks_mut().collect();
        for _ in 0..banks.len() {
            let Some(&(idx, size)) = loans.last() else {
                break;
            };
            if !fits(free, size) {
                break;
            }
            let Ok(slab) = self.dev.allocate(size) else {
                break;
            };
            free = self.dev.free()?;
            if free < reserve {
                break;
            }
            banks[idx].restore(slab);
            loans.pop();
        }
        Ok(())
    }

    pub fn free(&self) -> Result<usize> {
        self.dev.free()
    }
}

/// A contiguous continuation belonging to one conversation.
pub struct Input<'a> {
    pub state: &'a mut State,
    pub ids: &'a [u32],
    pub predict: bool,
}

enum Output<'a> {
    Last,
    Sample(f32),
    Verify(Option<f32>),
    Prompt {
        from: usize,
        emit: &'a mut dyn FnMut(&[f32]) -> Result<()>,
    },
}

impl Engine {
    /// Run one packed forward pass. Returns logits only for the inputs
    /// requesting a prediction, in the same order as the batch.
    pub fn forward(&mut self, batch: &mut [Input<'_>]) -> Result<Vec<Vec<f32>>> {
        self.execute(batch, Output::Last, false, &[], None, &[])?
            .into_iter()
            .map(|row| match row {
                Scores::All(v) => Ok(v),
                _ => anyhow::bail!("missing dense logits"),
            })
            .collect()
    }
    pub fn forward_scores(&mut self, batch: &mut [Input<'_>], greedy: bool) -> Result<Vec<Scores>> {
        self.execute(batch, Output::Last, greedy, &[], None, &[])
    }

    /// Evaluate a single prompt with the usual prefill kernels. For each
    /// position i in from..ids.len(), emit the full next-token scores after
    /// consuming ids[..=i]. The input must fit in a single batch.
    pub fn score_prompt(
        &mut self,
        ids: &[u32],
        from: usize,
        mut emit: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        ensure!(from < ids.len(), "empty scoring range");
        let mut state = self.state()?;
        let input = Input {
            state: &mut state,
            ids,
            predict: false,
        };
        let output = Output::Prompt {
            from,
            emit: &mut emit,
        };
        self.execute(&mut [input], output, false, &[], None, &[])?;
        Ok(())
    }

    /// Keep a prefix snapshot inside each prefill without a second
    /// target pass. Each cut is relative to that lane's fresh inputs.
    /// Use zero to skip an intermediate snapshot on a lane. A single
    /// lane can supply two increasing, nonzero cuts when the second is
    /// greater than MAX_PROPOSALS. Snapshots follow the order of the cuts.
    pub fn forward_marked(
        &mut self,
        batch: &mut [Input<'_>],
        cuts: &[usize],
    ) -> Result<(Vec<Scores>, Vec<Option<State>>)> {
        self.forward_interleaved(batch, cuts, None)
    }

    /// Like forward_marked, with optional cooperative scheduling.
    pub fn forward_interleaved(
        &mut self,
        batch: &mut [Input<'_>],
        cuts: &[usize],
        hook: Option<&mut dyn BetweenLayers>,
    ) -> Result<(Vec<Scores>, Vec<Option<State>>)> {
        self.forward_with_embeddings(batch, cuts, hook, &[])
    }

    /// Like forward_interleaved, with sorted image spans in packed row order.
    /// The caller retains ordinary placeholder IDs for draft conditioning.
    pub fn forward_with_embeddings(
        &mut self,
        batch: &mut [Input<'_>],
        cuts: &[usize],
        hook: Option<&mut dyn BetweenLayers>,
        embeddings: &[Embedding<'_>],
    ) -> Result<(Vec<Scores>, Vec<Option<State>>)> {
        // record_at in streams.h distinguishes a second cut from a
        // one-based rollback slot by its value. Never share paired slots.
        const _: () = assert!(MAX_PROPOSALS == 8);
        if batch.len() == 1 && cuts.len() == 2 {
            ensure!(
                cuts[0] > 0 && cuts[0] < cuts[1] && cuts[1] > MAX_PROPOSALS,
                "invalid checkpoint pair"
            );
        } else {
            ensure!(
                cuts.len() == batch.len() && batch.len() <= MAX_PROPOSALS,
                "one checkpoint position required per lane"
            );
        }
        for (input, &cut) in batch.iter().cycle().zip(cuts) {
            ensure!(
                cut < input.ids.len() && cut < 1 << 16,
                "invalid intermediate checkpoint"
            );
        }
        let save = cuts.iter().any(|&v| v > 0);
        if save {
            self.ensure_undo()?;
        }
        let output = self.execute(batch, Output::Last, false, cuts, hook, embeddings)?;
        let mut saved = Vec::with_capacity(cuts.len());
        for (i, (input, &cut)) in batch.iter().cycle().zip(cuts).enumerate() {
            let snapshot = if cut == 0 {
                None
            } else {
                let len = input.state.len() - input.ids.len() + cut;
                let history = self
                    .buf
                    .undo
                    .as_ref()
                    .context("missing checkpoint buffer")?;
                Some(input.state.restore_checkpoint(&self.dev, history, i, len)?)
            };
            saved.push(snapshot);
        }
        Ok((output, saved))
    }

    /// The timing and diagnostics buffers describe an uninterrupted pass.
    /// Keep a full workspace and speculative record bank in reserve.
    pub fn can_interleave(&self) -> Result<bool> {
        Ok(self.buf.trace.is_none()
            && self.buf.census.is_none()
            && std::env::var_os("MOEON_PROFILE_MIN").is_none()
            && self.free()? + self.resident_limit() * PAIR * 27
                > self.buf.streams.size() + MAX_PROPOSALS * STATE_BYTES + (640 << 20))
    }

    fn between_layers(
        &mut self,
        spare: &mut Spare,
        has_marks: bool,
        hook: &mut dyn BetweenLayers,
    ) -> Result<bool> {
        // Only the residual streams and optional in-flight checkpoints
        // are live across layers. Everything else is immutable, owned by
        // the conversations, or scratch. The caller rewrites all tables.
        self.dev.stream.rest()?;
        let needed = if spare.streams.is_none() {
            self.buf.streams.size()
        } else {
            0
        } + if has_marks && spare.undo.is_none() {
            MAX_PROPOSALS * STATE_BYTES
        } else {
            0
        };
        if !self.reserve((512 << 20) + needed)? {
            return Ok(false);
        }
        if spare.streams.is_none() {
            spare.streams = Some(self.dev.allocate(self.buf.streams.size())?);
        }
        let other = spare.streams.as_mut().unwrap();
        std::mem::swap(&mut self.buf.streams, other);
        if has_marks {
            std::mem::swap(&mut self.buf.undo, &mut spare.undo);
        }
        let instance = self.instance.clone();
        let result = hook.run(self);
        ensure!(
            std::rc::Rc::ptr_eq(&instance, &self.instance),
            "cannot replace a suspended engine"
        );
        std::mem::swap(&mut self.buf.streams, other);
        if has_marks {
            std::mem::swap(&mut self.buf.undo, &mut spare.undo);
        }
        result?;
        Ok(true)
    }

    /// Additional VRAM needed for the next speculative or marked pass.
    /// The record bank stays allocated across steps. A suspended pass
    /// with live marks lends the nested scheduler a different bank.
    pub fn verification_growth(&self) -> usize {
        if self.buf.undo.is_some() {
            0
        } else {
            STATE_BYTES * MAX_PROPOSALS
        }
    }

    fn ensure_undo(&mut self) -> Result<()> {
        if self.buf.undo.is_none() {
            let records = self.dev.allocate(self.verification_growth())?;
            // SAFETY: private new buffer. Unused portions such as the
            // optional draft tail also get defined initial contents.
            unsafe {
                self.dev.stream.zero(records.addr(), records.size())?;
            }
            self.buf.undo = Some(records);
        }
        Ok(())
    }

    /// Score each untrusted proposal with the full target. The caller
    /// applies its ordinary token sampler and commits through the first
    /// disagreement independently for every sequence.
    pub fn verify(&mut self, batch: &mut [Input<'_>]) -> Result<Vec<Trial<'_>>> {
        self.verify_scores(batch, false)
    }
    pub fn verify_scores(
        &mut self,
        batch: &mut [Input<'_>],
        greedy: bool,
    ) -> Result<Vec<Trial<'_>>> {
        self.verify_rows(batch, greedy, None)
    }

    /// Retain the controls and a bounded set of text scores within the
    /// requested logit window. Call Trial::dense for any incomplete draw.
    pub fn verify_filtered(
        &mut self,
        batch: &mut [Input<'_>],
        offset: f32,
    ) -> Result<Vec<Trial<'_>>> {
        ensure!(
            offset.is_finite() && offset <= 0.,
            "invalid shortlist window"
        );
        self.verify_rows(batch, false, Some(offset))
    }

    fn verify_rows(
        &mut self,
        batch: &mut [Input<'_>],
        greedy: bool,
        offset: Option<f32>,
    ) -> Result<Vec<Trial<'_>>> {
        ensure!(
            !batch.is_empty() && batch.len() <= MAX_SEQUENCES,
            "invalid lanes"
        );
        let mut extra = 0;
        for input in batch.iter() {
            ensure!(
                input.predict && (1..=MAX_PROPOSALS + 1).contains(&input.ids.len()),
                "invalid verification input"
            );
            extra += input.ids.len() - 1;
        }
        ensure!(extra <= MAX_PROPOSALS, "too many verification rows");
        let output = if let (0, Some(window)) = (extra, offset) {
            // Plain decode. There are no speculative rows to roll back.
            Output::Sample(window)
        } else {
            self.ensure_undo()?;
            Output::Verify(offset)
        };
        let mut logits = self
            .execute(batch, output, greedy, &[], None, &[])?
            .into_iter();
        let mut start = 0;
        let mut trials = Vec::with_capacity(batch.len());
        for (lane, item) in batch.iter().enumerate() {
            let count = item.ids.len();
            trials.push(Trial {
                logits: logits.by_ref().take(count).collect(),
                thermal_pause: self.monitor.paused,
                dev: &self.dev,
                undo: self.buf.undo.as_ref(),
                dense: &self.buf.logits,
                // Undo records omit one pending token per lane. Logits
                // include every input, including that pending token.
                first: start + lane,
                start,
                identity: item.state.identity.clone(),
                end: item.state.seen,
                count,
            });
            start += count - 1;
        }
        debug_assert_eq!(start, extra);
        Ok(trials)
    }

    fn execute(
        &mut self,
        batch: &mut [Input<'_>],
        mut output: Output<'_>,
        greedy: bool,
        cuts: &[usize],
        mut hook: Option<&mut dyn BetweenLayers>,
        embeddings: &[Embedding<'_>],
    ) -> Result<Vec<Scores>> {
        let verify = matches!(output, Output::Verify(_));
        let offset = match output {
            Output::Verify(v) => v,
            Output::Sample(v) => Some(v),
            _ => None,
        };
        ensure!(
            !batch.is_empty() && batch.len() <= MAX_SEQUENCES,
            "invalid number of sequences"
        );
        let d = &self.dev;
        let b = &self.buf;
        let c = &self.config;
        // The verification build has no FP16 tiles. Keep its original dispatch.
        let prefill = c.prefill.unwrap_or(Prefill::Accurate);
        if b.host.is_some() && batch.iter().all(|i| i.state.seen == 0) {
            for bank in self.model.banks_mut() {
                bank.begin_session();
            }
        }
        let trace_start = b
            .trace
            .as_ref()
            .map(|_| (std::time::Instant::now(), self.monitor.paused, self.traffic));
        let mut time = 0;
        let mut inputs = vec![];
        let paired = batch.len() == 1 && cuts.len() == 2;
        let mut seq = vec![];
        let mut pages = vec![];
        let mut index_pages = vec![];
        let mut pinned = vec![];
        let mut rows = vec![];
        let mut last = vec![];
        for (i, item) in batch.iter_mut().enumerate() {
            let n = item.ids.len();
            ensure!(n > 0 && n <= c.batch - inputs.len(), "invalid batch size");
            ensure!(
                item.ids.iter().all(|&x| (x as usize) < VOCAB),
                "token outside vocabulary"
            );
            let s = &mut item.state;
            if let Some(pool) = &mut self.spill {
                s.spill(d, pool)?;
            }
            s.prepare(d, n, c.context, self.model.draft.is_some())?;
            let table = b.tables.addr() + (pages.len() * 8) as u64;
            if self.spill.is_some() {
                pinned.extend(s.pinned_pages().map(|j| pages.len() + j));
                index_pages.extend(s.index_pages());
            }
            pages.extend(s.page_ids());
            seq.push([
                s.memory.addr(),
                table,
                ((n as u64) << 32) | inputs.len() as u64,
                s.seen as u64
                    | (if verify && n > 1 {
                        ((inputs.len() - i + 1) as u64) << 32
                    } else if paired {
                        ((cuts[1] as u64) << 48) | ((cuts[0] as u64) << 32)
                    } else if let Some(&cut) = cuts.get(i)
                        && cut > 0
                    {
                        (((i + 1) as u64) << 48) | ((cut as u64) << 32)
                    } else {
                        0
                    }),
            ]);
            rows.extend((0..n).map(|pos| [i as u32, pos as u32]));
            inputs.extend_from_slice(item.ids);
            time = time.max(s.seen + n);
            if verify {
                last.extend((inputs.len() - n..inputs.len()).map(|r| r as u32));
            } else if item.predict {
                last.push((inputs.len() - 1) as u32);
            }
        }
        let count = inputs.len();
        let mut end = 0;
        for span in embeddings {
            ensure!(
                !span.data.is_empty()
                    && span.data.len().is_multiple_of(D)
                    && (end..=count).contains(&span.offset)
                    && span.data.len() / D <= count - span.offset,
                "invalid image span"
            );
            end = span.offset + span.data.len() / D;
            ensure!(
                inputs[span.offset..end]
                    .iter()
                    .all(|&id| id == crate::token::IMAGE),
                "missing image placeholders"
            );
        }
        let needs_head = !last.is_empty()
            || self.model.draft.is_some()
            || matches!(output, Output::Prompt { .. });
        let (tables, data) = Tables::pack(
            b.tables.addr(),
            &pages,
            &index_pages,
            &seq,
            &rows,
            &inputs,
            &last,
        );
        if hook.is_some() && !self.can_interleave()? {
            hook = None;
        }
        let mut next = 0;
        let mut selections: Option<Buffer> = None;
        let mut progress = 0;
        let mut spare = Spare::default();
        let has_marks = cuts.iter().any(|&v| v > 0);
        // Reserve and copy only distinct host slices. Reuse the same
        // mapping if another request interrupts this prefill.
        let aliases = if count >= 32 && batch.len() > 1 && !pinned.is_empty() {
            spill::deduplicate(&pages, &mut pinned)
        } else {
            Vec::new()
        };
        loop {
            // Only wide prefills reuse a spilled layer enough to stage it.
            // At high occupancy, fall back to direct mapped reads.
            let first = if !pinned.is_empty() && count >= 32 {
                self.model.blocks[next..]
                    .iter()
                    .find_map(|block| match &block.attention {
                        Attention::Sparse(m) => Some(m.index),
                        _ => None,
                    })
            } else {
                None
            };
            let stage = first.is_some()
                && self.reserve(spill::Streamed::bytes(pages.len(), pinned.len()) + (160 << 20))?;
            // Recheck on resume, before touching any workspace bytes.
            if self.buf.decode_cache {
                let ws = &self.buf.workspace;
                // On a hybrid server even a seeded GPU-only prompt can
                // change which experts run on the CPU in the next chat.
                // Keep the original allocation for fresh prompts. Only
                // retain the extra slots when continuing an existing KV.
                let keep_append = self.buf.host.is_none()
                    || (!self.buf.host_allowed && batch.iter().all(|i| i.state.seen != 0));
                let next_lending = ws.lending(self.buf.streams.addr(), count, keep_append);
                if self.buf.lending != next_lending {
                    let banks = self.model.banks_mut();
                    crate::residency::share_workspace(banks, ws.slots(next_lending));
                    self.buf.lending = next_lending;
                }
            }
            let d = &self.dev;
            let b = &self.buf;
            let scratch = b.scratch(count);
            let gather_tiled = tables.index_offset != 0
                && self.use_tiles
                && time > 2048
                && !moeon_hip::FP32
                && count > 16
                && index::prefer_gather(
                    count,
                    scratch.mqa.prefill_space(count).score_words,
                    pinned.len(),
                )
                && pinned.iter().all(|&p| index_pages[p] != 0);
            let mut staging = if let Some(layer) =
                first.filter(|_| stage && !gather_tiled && selections.is_none())
            {
                Some(spill::Streamed::new(d, &pages, &pinned, &aliases, layer)?)
            } else {
                None
            };
            // A nested pass uses the same allocation. Restore our own
            // page pointers and row descriptors after each interruption.
            // SAFETY: previous pass or between_layers synced d.stream before
            // reusing tables_host, and data.len() <= Tables::capacity(c).
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), b.tables_host.cpu(), data.len());
                d.stream
                    .copy(b.tables.addr(), b.tables_host.addr(), data.len())?;
            }
            let mut pass = Pass {
                panel_math: PanelMath::Rounded,
                gather_tiled,
                selected: None,
                tables,
                d,
                b,
                scratch,
                count,
                seq: batch.len(),
                time,
                use_tiles: self.use_tiles,
                monitor: Some(std::cell::RefCell::new(&mut self.monitor)),
                profile: std::env::var("MOEON_PROFILE_MIN")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&v| count >= v)
                    .map(|_| std::cell::RefCell::new(std::collections::BTreeMap::new())),
            };
            if next == 0 {
                pass.tick("begin")?;
                pass.run(
                    "embed",
                    12,
                    count,
                    &[self.model.embed.addr(), pass.tables.ids, b.streams.addr()],
                    &[],
                )?;
                for span in embeddings {
                    // The newly active part of y is free until the first block.
                    // Copy only the slice of this image covered by the batch.
                    ensure!(
                        count <= b.safe_y_rows(),
                        "image data overlaps borrowed workspace"
                    );
                    let offset = span.offset * D * 4;
                    b.y.write(offset, span.data)?;
                    pass.run(
                        "vision_insert",
                        D / 256,
                        span.data.len() / D,
                        &[
                            b.y.addr() + offset as u64,
                            b.streams.addr() + (3 * offset) as u64,
                        ],
                        &[],
                    )?;
                }
                pass.tick("embed")?;
            }
            let last_layer = self.model.blocks.len();
            let can_fuse_decode = hook.is_none() && self.use_tiles && count <= 8;
            let can_fuse_prefill = self.use_tiles && count >= 320 && count <= b.safe_y_rows();
            let can_fuse_next = can_fuse_decode || can_fuse_prefill;
            // Fused reads are valid only until we yield. On resume a nested
            // pass may have reused x and y, so reread from the saved streams.
            let mut read_done = ReadState::None;
            let start = next;
            for i in start..last_layer {
                pass.panel_math = prefill.panel_math(i, self.model.blocks.len());
                if count >= 512 || pass.quiet_pacing() {
                    pass.pace(count >= 512)?;
                    pass.tick("pace")?;
                }
                let next_read = if can_fuse_next {
                    if i + 1 < last_layer {
                        let nb = &self.model.blocks[i + 1];
                        if can_fuse_prefill
                            && let Some(routed) = nb.ffn.as_ref().and_then(|f| f.routed.as_ref())
                        {
                            Some(NextRead::Pair(
                                ReadAddrs::of(&routed.read),
                                ReadAddrs::of(&nb.read),
                            ))
                        } else if let Some(r) = nb.ffn.as_ref().and_then(|f| f.routed.as_ref()) {
                            let next = ReadAddrs::of(&r.read);
                            if count <= 4 && r.gate.bf16 {
                                Some(NextRead::Shortcut(next))
                            } else {
                                Some(NextRead::Single(next))
                            }
                        } else {
                            Some(NextRead::Single(ReadAddrs::of(&nb.read)))
                        }
                    } else {
                        needs_head.then(|| NextRead::Single(ReadAddrs::of(&self.model.head)))
                    }
                } else {
                    None
                };
                pass.selected = None;
                if let Some(selected) = selections.as_ref()
                    && let Some(scheduler) = hook.as_mut()
                    && let Attention::Sparse(m) = &self.model.blocks[i].attention
                {
                    // Run selection before starting host work. A nested
                    // pass may replace every ordinary scratch buffer.
                    if progress == 0 && staging.is_some() {
                        // SAFETY: the previous layer could have rebound
                        // the table to its staged keys. The original pages
                        // remain owned by this batch until it completes.
                        unsafe {
                            d.stream.copy(
                                b.tables.addr(),
                                b.tables_host.addr(),
                                pages.len() * 8,
                            )?;
                        }
                    }
                    progress = pass.search_before_layer(
                        &self.model.blocks[i].read,
                        m,
                        index::Search {
                            top: selected.addr(),
                            first: progress,
                            interrupt: Some(&mut **scheduler),
                        },
                    )?;
                    if progress < count {
                        // Resume at the same model layer.
                        break;
                    }
                    if stage && !gather_tiled && staging.is_none() {
                        staging =
                            Some(spill::Streamed::new(d, &pages, &pinned, &aliases, m.index)?);
                    }
                    pass.selected = Some(selected.addr());
                    read_done = ReadState::None;
                    progress = 0;
                }
                let staged = if let (Some(kv), Attention::Sparse(m)) =
                    (&mut staging, &self.model.blocks[i].attention)
                {
                    kv.begin(m.index, b.tables.addr())?;
                    Some((kv, m.index))
                } else {
                    None
                };
                read_done = pass
                    .layer(
                        &mut self.model.blocks[i],
                        &mut self.traffic,
                        read_done,
                        next_read,
                    )
                    .with_context(|| format!("running block {i}"))?;
                if let Some((kv, layer)) = staged {
                    kv.end(layer)?;
                    self.spill.as_mut().unwrap().staged += kv.layer_bytes();
                }
                next = i + 1;
                if next < last_layer && hook.as_mut().is_some_and(|h| h.ready()) {
                    break;
                }
            }
            if staging.is_some() {
                // SAFETY: restore the original page pointers for the draft
                // layer before the two temporary slices leave scope.
                unsafe {
                    d.stream
                        .copy(b.tables.addr(), b.tables_host.addr(), pages.len() * 8)?;
                }
            }
            drop(staging);
            if next < last_layer {
                drop(pass);
                if !self.between_layers(&mut spare, has_marks, *hook.as_mut().unwrap())? {
                    hook = None;
                    // Finish any partially selected layer through the
                    // ordinary path, including its normal staging policy.
                    selections = None;
                    progress = 0;
                } else if selections.is_none()
                    && batch.len() == 1
                    && self.use_tiles
                    && !moeon_hip::FP32
                    && index::long_search(count, time)
                    && self.reserve((160 << 20) + index::search_bytes(count, time))?
                {
                    // Keep the search buffers only when another
                    // request has actually interrupted a very long read.
                    selections = Some(self.dev.allocate(index::search_bytes(count, time))?);
                }
                continue;
            }
            if needs_head && read_done == ReadState::None {
                pass.read(&self.model.head)?;
            }
            if let Output::Prompt { from, emit } = &mut output {
                // Only the vocabulary projection is split. Each hidden row
                // comes from the same prefill pass. Reuse the normal output
                // buffer even for prompts with thousands of scored tokens.
                const ROWS: usize = MAX_SEQUENCES + MAX_PROPOSALS;
                let mut row = vec![0f32; VOCAB];
                for start in (*from..count).step_by(ROWS) {
                    pass.pace(true)?;
                    let n = (count - start).min(ROWS);
                    let x = pass.scratch.x + (4 * D * start) as u64;
                    pass.project_head(&self.model, x, n, VOCAB)?;
                    d.sync()?;
                    for i in 0..n {
                        b.logits.read(4 * VOCAB * i, &mut row)?;
                        ensure!(all_finite(&row), "non-finite output logits");
                        emit(&row)?;
                    }
                }
            } else if !last.is_empty() {
                let contiguous = last.windows(2).all(|w| w[1] == w[0] + 1);
                let head_x = if contiguous {
                    pass.scratch.x + (4 * D * last[0] as usize) as u64
                } else {
                    pass.run(
                        "gather_hidden",
                        12,
                        last.len(),
                        &[pass.scratch.x, pass.tables.logit_rows, b.y.addr()],
                        &[],
                    )?;
                    b.y.addr()
                };
                pass.project_head(&self.model, head_x, last.len(), VOCAB)?;
            }
            let compact = greedy && !last.is_empty();
            if let Some(window) = offset {
                pass.shortlist(last.len(), window, &b.logits, &b.predictions)?;
            } else if compact {
                if pass.use_tiles && last.len() <= 1024 {
                    pass.run(
                        "text_max_compact",
                        256,
                        last.len(),
                        &[
                            b.logits.addr(),
                            pass.scratch.temp,
                            b.predictions.addr(),
                            b.route_flag.addr(),
                        ],
                        &[crate::token::TEXT as usize],
                    )?;
                } else {
                    pass.run(
                        "text_max",
                        256,
                        last.len(),
                        &[b.logits.addr(), pass.scratch.temp],
                        &[crate::token::TEXT as usize],
                    )?;
                    pass.run(
                        "compact_scores",
                        last.len(),
                        1,
                        &[b.logits.addr(), pass.scratch.temp, b.predictions.addr()],
                        &[],
                    )?;
                }
            }
            pass.tick("output")?;
            if let Some(head) = &self.model.draft {
                pass.draft_keys(&self.model, head, true, false)?;
            }
            pass.tick("draftKV")?;
            let end = pass.host_start();
            // Overlap normal short-batch sensor reads with the in-flight
            // lm_head and draft KV work instead of idling the GPU mid-pass.
            if count < 512 && !pass.quiet_pacing() {
                pass.pace(false)?;
            }
            d.sync()?;
            pass.host_mark("output_wait", end);
            let mut predictions = vec![];
            if offset.is_some() {
                for i in 0..last.len() {
                    // SAFETY: sample_export wrote this row and the stream
                    // has completed. Draft KV uses a separate workspace.
                    predictions.push(unsafe { shortlist::read(&b.predictions, i)? });
                }
            } else if compact {
                // SAFETY: compact_scores wrote all 66 words per requested
                // row and the stream has completed. The mapping holds up to
                // MAX_SEQUENCES + MAX_PROPOSALS rows. No draft can overlap.
                let rows = unsafe {
                    std::slice::from_raw_parts(b.predictions.cpu().cast::<[f32; 66]>(), last.len())
                };
                for row in rows {
                    ensure!(
                        row.iter().all(|v| v.is_finite())
                            && row[64] >= crate::token::TEXT as f32
                            && row[64] < VOCAB as f32,
                        "invalid reduced scores"
                    );
                    predictions.push(Scores::Greedy(Box::new(*row)));
                }
            } else {
                for i in 0..last.len() {
                    predictions.push(Scores::All(shortlist::download(&b.logits, i)?));
                }
            }
            if let Some((start, idle, traffic)) = trace_start {
                pass.tick("download")?;
                d.sync()?;
                let elapsed_pause = pass
                    .monitor
                    .as_ref()
                    .map_or_else(Default::default, |m| m.borrow().paused - idle);
                pass.report_host(start, elapsed_pause, traffic, self.traffic, verify);
                pass.report("target")?;
            }
            for item in batch {
                item.state.seen += item.ids.len();
            }
            if let Some(h) = &b.census {
                let mut hist = [0u32; 33];
                h.read(0, &mut hist)?;
                h.write(0, &[0u32; 33])?;
                let n: u64 = hist.iter().map(|&x| x as u64).sum();
                let nnz: u64 = hist
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| i as u64 * x as u64)
                    .sum();
                if n > 0 {
                    eprintln!(
                        "activation rows={} fraction={:.5} groups={:.5} {:?}",
                        count,
                        nnz as f64 / (n * 32) as f64,
                        1. - hist[0] as f64 / n as f64,
                        hist
                    );
                }
            }
            if let Some(times) = pass.profile {
                eprintln!("profile {count} rows us {:?}", times.into_inner());
            }
            return Ok(predictions);
        }
    }
}

// Both FFN projections consume half fragments. The attention update
// produces the up input, and the up pass produces the down input.
const FFN_TILE_ROWS: usize = 32;

// One wave produces two rows and four columns of 16 by 16 tiles.
// Only complete waves can omit the bounds checks on individual stores.
fn panel24(height: usize, count: usize) -> &'static str {
    if height.is_multiple_of(64) && count.is_multiple_of(32) {
        "panel24_full"
    } else {
        "panel24"
    }
}

// FP32 prefill reuses the vector kernels from decode. Limit the work
// queued between temperature checks, keeping whole eight-row groups
// and the same projection kernel even on the final partial stripe.
const FP32_STRIPE: usize = 512;

fn vector_stripes(n: usize, mut run: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
    if !moeon_hip::FP32 || n <= FP32_STRIPE {
        return run(0, n);
    }
    for start in (0..n).step_by(FP32_STRIPE) {
        run(start, (n - start).min(FP32_STRIPE))?;
    }
    Ok(())
}

// The two half fragments occupy four bytes per entry. Use whole
// 64-row groups so the last wave can read padded input rows.
fn split_stripes(bytes: usize, width: usize, height: usize, tokens: usize) -> (usize, usize) {
    let capacity = bytes / (4 * width) / 64 * 64;
    assert!(capacity >= 128 && width.is_multiple_of(32) && height.is_multiple_of(32));
    let need = tokens.next_multiple_of(64);
    // Fit the whole matrix or batch when possible. Otherwise split
    // the available space roughly in half between inputs and weights.
    let cols = if height + need <= capacity || height <= capacity / 2 {
        height
    } else if need < capacity / 2 {
        capacity - need
    } else {
        capacity / 128 * 64
    };
    (cols, (capacity - cols) / 64 * 64)
}

// A refill reuses the buffer from two waves earlier.
fn resident_after(rows: usize, waves: usize) -> usize {
    if rows < 2048 {
        0
    } else {
        waves.saturating_sub(2)
    }
}

// Each pair owns two adjacent jobs at the start of the dispatch.
// The final stripe can also include unpaired jobs.
fn pairs_in_stripe(pairs: usize, offset: usize, count: usize) -> usize {
    debug_assert!(offset.is_multiple_of(2));
    pairs.saturating_sub(offset / 2).min(count / 2)
}

#[derive(Clone, Copy)]
enum PanelOp {
    Projection { activate: bool },
    FfnUp,
    FfnDown,
}

#[derive(Clone, Copy)]
struct ReadAddrs {
    coeff: u64,
    norm: u64,
}
impl ReadAddrs {
    fn of(r: &Read) -> Self {
        Self {
            coeff: r.coeff.addr(),
            norm: r.norm.addr(),
        }
    }
}

#[derive(Clone, Copy)]
enum NextRead {
    Single(ReadAddrs),
    Shortcut(ReadAddrs),
    Pair(ReadAddrs, ReadAddrs),
    DraftNorm(u64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReadState {
    None,
    Single,
    // The shortcut occupies y. Routing will produce the attention input in x.
    Shortcut,
    Pair,
}

enum ShortRoute<'a> {
    Target(Option<&'a Read>),
    Draft,
}

struct Pass<'a> {
    // Only Split preserves residuals throughout the block, including
    // packed GDP inputs, shared FFN intermediates and grouped experts.
    panel_math: PanelMath,
    gather_tiled: bool,
    selected: Option<u64>,
    tables: Tables<'a>,
    d: &'a Device,
    b: &'a Work,
    scratch: Scratch,
    count: usize,
    seq: usize,
    time: usize,
    use_tiles: bool,
    monitor: Option<std::cell::RefCell<&'a mut crate::thermal::Monitor>>,
    profile: Option<std::cell::RefCell<std::collections::BTreeMap<&'static str, u64>>>,
}
impl Pass<'_> {
    fn quiet_pacing(&self) -> bool {
        self.monitor.as_ref().is_some_and(|m| m.borrow().is_quiet())
    }
    fn pace(&self, large: bool) -> Result<()> {
        if let Some(m) = &self.monitor {
            m.borrow_mut().pace(self.d, large)?;
        }
        Ok(())
    }
    fn mark(&self, key: &'static str, before: Option<std::time::Instant>) -> Result<()> {
        if let (Some(p), Some(t)) = (&self.profile, before) {
            self.d.sync()?;
            *p.borrow_mut().entry(key).or_default() += t.elapsed().as_micros() as u64;
        }
        Ok(())
    }
    fn run(&self, key: &'static str, x: usize, y: usize, p: &[u64], n: &[usize]) -> Result<()> {
        let before = self.profile.as_ref().map(|_| std::time::Instant::now());
        let mut values = [0; 12];
        for (out, &v) in values.iter_mut().zip(n) {
            *out = v.try_into()?;
        }
        // SAFETY: this module supplies addresses from typed tensors and the
        // engine workspace. Grids use the bounded batch and sequence sizes.
        unsafe {
            let threads = match key {
                "mqa_sum4"
                | "mqa_sum4_gathered"
                | "index_decode"
                | "index_verify"
                | "index_bounds"
                | "index_rescore"
                | "index_rescore_quads"
                | "index_probe"
                | "index_packed"
                | "index_packed_compact"
                | "filter_norm"
                | "filter_heads"
                | "column_prefill"
                | "column_split"
                | "compact_staged_pairs"
                | "staged_pairs" => 128,
                "index_reset" | "routes_wave" => 32,
                "index_sample" | "index_certify" | "index_prefix" => 1024,
                k if k.starts_with("index_cached") || k.starts_with("index_shard") => 1024,
                _ => 256,
            };
            self.d.run(
                key,
                [x as u32, y as u32, 1],
                threads,
                Launch::args(p, &values),
            )?;
        }
        self.mark(key, before)?;
        // Large prompts spend tens of milliseconds inside a layer. Bound
        // outstanding work and sample again after the heaviest dispatches.
        if (self.count > 2048 || (moeon_hip::FP32 && self.count >= FP32_STRIPE))
            && (matches!(
                key,
                "delta_state"
                    | "delta_short"
                    | "delta_heads"
                    | "mqa_sum"
                    | "mqa_sum4"
                    | "thin_down"
                    | "staged_down"
                    | "compact_split_up"
                    | "staged_split_up"
                    | "staged_split_down"
                    | "column_split"
                    | "index_scores"
                    | "index_pair_keys"
                    | "index_scores_live"
                    | "index_pair_live"
                    | "index_packed"
                    | "index_packed_compact"
            ) || (matches!(
                key,
                "staged_pairs"
                    | "compact_staged_pairs"
                    | "compact_thin_up"
                    | "column_prefill"
                    | "staged_up"
                    | "thin_up"
                    | "mqa_sum4_gathered"
                    | "mqa_packed"
                    | "mqa_packed_gathered"
            ) && self
                .monitor
                .as_ref()
                .is_some_and(|m| m.borrow().extra_prefill_checks()))
                || (moeon_hip::FP32
                    && matches!(
                        key,
                        "attend"
                            | "duo8"
                            | "quad8"
                            | "pack8"
                            | "column_down"
                            | "column_paired_down"
                            | "fast_down"
                            | "paired_down"
                            | "mx_down"
                    ))
                || ((key.starts_with("tile")
                    || key.starts_with("panel")
                    || key == "levels_product")
                    && n.len() == 5
                    && {
                        let products = match key {
                            "panel_split" | "panel_split_up" => 3,
                            "levels_product" => 2,
                            _ => 1,
                        };
                        products * n[0] * n[1] * n[4] >= 48_000_000_000
                    }))
        {
            // Charge the kernel to compute time before waiting for a
            // thermal reading. This only records an event in trace mode.
            self.tick(key)?;
            self.pace(true)?;
            self.tick("pace")?;
        }
        Ok(())
    }
    fn panels(
        &self,
        w: &Buffer,
        x: u64,
        y: u64,
        shape: [usize; 3],
        op: PanelOp,
        n: usize,
    ) -> Result<()> {
        if self.panel_math == PanelMath::Split {
            debug_assert!(matches!(op, PanelOp::FfnUp | PanelOp::FfnDown));
            return self.packed_split(w, x, y, shape, matches!(op, PanelOp::FfnUp), n);
        }
        let [width, height, stride] = shape;
        let (addr, bytes) = self.b.panel_space(self.count).unwrap();
        let wide = n >= 1024 && height >= 512 && height.is_multiple_of(64);
        let (rows, align) = match op {
            PanelOp::FfnUp | PanelOp::FfnDown => (128, FFN_TILE_ROWS),
            PanelOp::Projection { .. } if wide => (128, 32),
            PanelOp::Projection { .. } => (64, 32),
        };
        // Stripe at a multiple of the input tile. The two projections
        // may have different capacities but share all tile boundaries.
        let act = matches!(op, PanelOp::Projection { activate: true });
        let output_bytes = if matches!(op, PanelOp::FfnUp) { 2 } else { 4 };
        assert!(width.is_multiple_of(32) && height.is_multiple_of(32));
        let weights = 2 * width * height;
        assert!(bytes > weights);
        let cap = ((bytes - weights) / (2 * width)) / align * align;
        assert!(cap > 0);
        let xp = addr + weights as u64;
        let xgrid = width.div_ceil(64);
        self.run(
            "panel_w",
            xgrid,
            height / 16,
            &[w.addr(), addr],
            &[width, height],
        )?;
        for start in (0..n).step_by(cap) {
            let count = cap.min(n - start);
            let input = if matches!(op, PanelOp::FfnUp | PanelOp::FfnDown) {
                x + (2 * start * width) as u64
            } else {
                self.run(
                    "panel_x",
                    xgrid,
                    count.next_multiple_of(align) / 16,
                    &[x + (4 * start * width) as u64, xp],
                    &[width, count],
                )?;
                xp
            };
            let key = match op {
                PanelOp::FfnUp => "panel_up24",
                PanelOp::Projection { .. } if !wide => "panel22",
                _ => panel24(height, count),
            };
            self.run(
                key,
                height.div_ceil(128),
                count.div_ceil(rows),
                &[addr, input, y + (output_bytes * start * stride) as u64],
                &[width, height, stride, act as usize, count],
            )?;
        }
        Ok(())
    }
    // The target scores the entire vocabulary, while MTP can use a
    // prefix. Both matrices share the exact same packed bytes.
    fn project_head(&self, model: &Model, x: u64, n: usize, vocabulary: usize) -> Result<()> {
        let y = self.b.logits.addr();
        ensure!(
            (1..=16).contains(&n)
                && (1024..=VOCAB).contains(&vocabulary)
                && vocabulary.is_multiple_of(1024),
            "unexpected vocabulary projection"
        );
        if !model.interleaved {
            return self.q8(&model.output, x, y, [D, vocabulary, vocabulary], false, n);
        }
        let batch = if !self.use_tiles {
            1
        } else if n > 8 {
            n.div_ceil(2)
        } else {
            n
        };
        const HEADS: [&str; 8] = [
            "head1", "head2", "head3", "head4", "head5", "head6", "head7", "head8",
        ];
        self.run(
            HEADS[batch - 1],
            vocabulary
                / match batch {
                    1..=3 => 8,
                    4 => 16,
                    _ => 32,
                },
            n.div_ceil(batch),
            &[model.output.addr(), x, y],
            &[D, vocabulary, vocabulary, 0, n],
        )
    }
    fn mat(&self, w: &Buffer, x: u64, y: u64, width: usize, height: usize) -> Result<()> {
        if self.use_tiles
            && self.panel_math.scaled_projection(self.count, width, height)
            && let Some(buf) = &self.b.panels
        {
            return self.scaled_panels(buf, w, x, y, width, height);
        }
        self.proj(w, x, y, [width, height, height], false)
    }

    fn scaled_panels(
        &self,
        buf: &Buffer,
        w: &Buffer,
        x: u64,
        y: u64,
        width: usize,
        height: usize,
    ) -> Result<()> {
        debug_assert!(height.is_multiple_of(128) && width.is_multiple_of(64));
        // Pack each signed Q8 level exactly as a half. One half scale
        // per 32 weights follows, then two half fragments per activation.
        // The last wave always reads a full 32 rows, including padding.
        let weights = width * height;
        let bytes = 2 * weights + weights / 16;
        let capacity = buf.size().saturating_sub(bytes) / (4 * width) / 32 * 32;
        ensure!(capacity > 0, "Q8 panel has no room for an activation tile");
        let levels = buf.addr();
        let scales = levels + (2 * weights) as u64;
        let activations = levels + bytes as u64;
        self.run(
            "levels_w",
            width / 64,
            height / 16,
            &[w.addr(), levels, scales],
            &[width, height],
        )?;
        for start in (0..self.count).step_by(capacity) {
            let rows = capacity.min(self.count - start);
            self.run(
                "levels_x",
                width / 64,
                rows.next_multiple_of(32) / 16,
                &[x + (4 * start * width) as u64, activations],
                &[width, rows],
            )?;
            self.run(
                "levels_product",
                height / 128,
                rows.div_ceil(128),
                &[levels, activations, y + (4 * start * height) as u64, scales],
                &[width, height, height, 0, rows],
            )?;
        }
        Ok(())
    }

    fn proj(&self, w: &Buffer, x: u64, y: u64, shape: [usize; 3], act: bool) -> Result<()> {
        self.q8(w, x, y, shape, act, self.count)
    }
    // Both the GDP input and the FFN intermediates already have two
    // half fragments per element. Use the entire panel buffer for weights.
    fn packed_split(
        &self,
        w: &Buffer,
        x: u64,
        y: u64,
        [width, height, stride]: [usize; 3],
        pack_up: bool,
        n: usize,
    ) -> Result<()> {
        let workspace = self.b.panels.as_ref().unwrap();
        let cols = (workspace.size() / (4 * width) / 64 * 64).min(height);
        assert!(cols > 0 && height.is_multiple_of(32) && stride >= height);
        for base in (0..height).step_by(cols) {
            let rows = cols.min(height - base);
            self.run(
                "panel_split_w",
                width.div_ceil(64),
                rows / 16,
                &[
                    w.addr() + (34 * (width / 32) * base) as u64,
                    workspace.addr(),
                ],
                &[width, rows],
            )?;
            // A packed column spans 16 tokens in the destination tile.
            // Keep each long dispatch bounded for temperature sampling.
            let col = if pack_up { 16 * base } else { base };
            for start in (0..n).step_by(4096) {
                let count = (n - start).min(4096);
                self.run(
                    if pack_up {
                        "panel_split_up"
                    } else {
                        "panel_split"
                    },
                    rows.div_ceil(128),
                    count.div_ceil(64),
                    &[
                        workspace.addr(),
                        x + (4 * start * width) as u64,
                        y + (4 * (start * stride + col)) as u64,
                    ],
                    &[width, rows, stride, 0, count],
                )?;
            }
        }
        Ok(())
    }

    // Each entry is an FP16 pair. Keep packed weights across input
    // stripes when all output channels fit in the regular workspace.
    fn split_panels(
        &self,
        w: &Buffer,
        x: u64,
        y: u64,
        [width, height, stride]: [usize; 3],
        activate: bool,
        n: usize,
    ) -> Result<()> {
        let temp = self.b.panels.as_ref().unwrap();
        assert!(stride >= height);
        let (cols, tokens) = split_stripes(temp.size(), width, height, n);
        let weights = temp.addr();
        let inputs = weights + (4 * width * cols) as u64;
        let grid = width.div_ceil(64);
        for first in (0..n).step_by(tokens) {
            let count = tokens.min(n - first);
            self.run(
                "panel_split_x",
                grid,
                count.next_multiple_of(64) / 16,
                &[x + (4 * first * width) as u64, inputs],
                &[width, count],
            )?;
            for base in (0..height).step_by(cols) {
                let rows = cols.min(height - base);
                if first == 0 || cols != height {
                    self.run(
                        "panel_split_w",
                        grid,
                        rows / 16,
                        &[w.addr() + (34 * (width / 32) * base) as u64, weights],
                        &[width, rows],
                    )?;
                }
                self.run(
                    "panel_split",
                    rows.div_ceil(128),
                    count.div_ceil(64),
                    &[weights, inputs, y + (4 * (first * stride + base)) as u64],
                    &[width, rows, stride, activate as usize, count],
                )?;
            }
        }
        Ok(())
    }

    fn q8(&self, w: &Buffer, x: u64, y: u64, shape: [usize; 3], act: bool, n: usize) -> Result<()> {
        let [width, height, stride] = shape;
        // Direct tiles and rounded panels use the same FP16 operands.
        // Keep the existing minimum for compensated projections.
        if self.use_tiles
            && n >= 96
            && (n >= 320 || self.panel_math != PanelMath::Split)
            && self.b.panel_space(self.count).is_some()
            && height >= 512
            && height.is_multiple_of(32)
            && width <= 12288
            && width * height <= 12288 * D
        {
            if self.panel_math == PanelMath::Split {
                return self.split_panels(w, x, y, shape, act, n);
            }
            return self.panels(w, x, y, shape, PanelOp::Projection { activate: act }, n);
        }
        // The large tiles use FP16 operands. In an FP32 build the
        // eight-row vector kernels below keep both operands in FP32.
        if self.use_tiles && !moeon_hip::FP32 && n >= 96 && height >= 512 {
            let (key, cols, rows) = if n < 160 || (height < 2048 && n < 512) {
                ("tile12", 128, 32)
            } else if n >= 512 && (2048..=4096).contains(&height) {
                ("tile42", 128, 128)
            } else {
                ("tile22", 128, 64)
            };
            return self.run(
                key,
                height.div_ceil(cols),
                n.div_ceil(rows),
                &[w.addr(), x, y],
                &[width, height, stride, act as usize, n],
            );
        }
        // For short prompts, reduce four rows by eight tokens into
        // one output per lane. Keep one to eight tokens on the decode path.
        if self.use_tiles
            && (SHORT_ROWS + 1..96).contains(&n)
            && height >= 512
            && height.is_multiple_of(32)
            && width.is_multiple_of(256)
        {
            return self.run(
                "quad8",
                height / 32,
                n.div_ceil(8),
                &[w.addr(), x, y],
                &[width, height, stride, act as usize, n],
            );
        }
        // A wave shares activation loads across four adjacent MQA rows.
        if self.use_tiles && n >= 1024 && width == D && !act && matches!(height, 128 | 256) {
            return self.run(
                "prefill_keys",
                height / 32,
                n.div_ceil(12),
                &[w.addr(), x, y],
                &[width, height, stride, 0, n],
            );
        }
        // Single-row-per-wave decode for tall matrices (shared_up, dense_up).
        if self.use_tiles
            && (1..=4).contains(&n)
            && height >= 4096
            && height.is_multiple_of(8)
            && width.is_multiple_of(1024)
        {
            const R1_KEYS: [&str; 4] = ["q8_r1_1", "q8_r1_2", "q8_r1_3", "q8_r1_4"];
            return self.run(
                R1_KEYS[n - 1],
                height / 8,
                1,
                &[w.addr(), x, y],
                &[width, height, stride, act as usize, n],
            );
        }
        // Two output rows share each activation read. Four packets in
        // flight help small batches. Larger batches use two to save VGPRs.
        let project = |key, grid, tile| {
            vector_stripes(n, |start, rows| {
                self.run(
                    key,
                    grid,
                    rows.div_ceil(tile),
                    &[
                        w.addr(),
                        x + (4 * start * width) as u64,
                        y + (4 * start * stride) as u64,
                    ],
                    &[width, height, stride, act as usize, rows],
                )
            })
        };
        if self.use_tiles
            && width.is_multiple_of(256)
            && height.is_multiple_of(16)
            && (width == 768
                || (n == 2 && height == D && matches!(width, 1536 | 4096))
                || n >= 4
                || (n == 3 && height >= 2048)
                || (n == 1 && (2048..16384).contains(&height)))
        {
            const KEYS: [&str; 8] = [
                "duo1", "duo2", "duo3", "duo4", "duo5", "duo6", "duo7", "duo8",
            ];
            return project(KEYS[n.min(8) - 1], height / 16, 8);
        }
        let (key, tile) = match n {
            1 if self.use_tiles => ("pack1", 1),
            1 => ("mat8", 1),
            2 => ("pack2", 2),
            3 if self.use_tiles => ("pack3", 3),
            3 | 4 => ("pack4", 4),
            5 if self.use_tiles => ("pack5", 5),
            6 if self.use_tiles => ("pack6", 6),
            _ => ("pack8", 8),
        };
        debug_assert!(w.size() >= width * height / 32 * 34);
        project(key, height.div_ceil(8), tile)
    }
    fn read(&self, r: &Read) -> Result<()> {
        self.run(
            "read_streams",
            self.count,
            1,
            &[
                self.b.streams.addr(),
                r.coeff.addr(),
                r.norm.addr(),
                self.scratch.x,
            ],
            &[],
        )
    }
    fn write(&self, w: &Write, extra: u64) -> Result<()> {
        self.run(
            "write_streams",
            12,
            self.count,
            &[
                self.b.streams.addr(),
                w.mix.addr(),
                w.coeff.addr(),
                self.b.y.addr(),
                extra,
            ],
            &[],
        )
    }
    // The final workgroup normalizes a completed read after all waves
    // have consumed y. A shortcut may stay there while other groups in
    // the next launch read the same residual streams into x.
    fn decode_read(&self, next: Option<NextRead>) -> Option<(ReadAddrs, u64, ReadState)> {
        match next {
            Some(NextRead::Single(r)) => Some((r, self.scratch.x, ReadState::Single)),
            Some(NextRead::Shortcut(r)) => Some((r, self.b.y.addr(), ReadState::Shortcut)),
            _ => None,
        }
    }

    fn write_next(&self, w: &Write, extra: u64, next_read: Option<NextRead>) -> Result<ReadState> {
        if self.use_tiles && self.count >= 320 {
            match next_read {
                Some(NextRead::Single(nr)) => {
                    self.run(
                        "write_read",
                        self.count,
                        1,
                        &[
                            self.b.streams.addr(),
                            w.mix.addr(),
                            w.coeff.addr(),
                            self.b.y.addr(),
                            extra,
                            nr.coeff,
                            nr.norm,
                            self.scratch.x,
                        ],
                        &[],
                    )?;
                    return Ok(ReadState::Single);
                }
                Some(NextRead::Pair(r0, r1)) if self.count <= self.b.safe_y_rows() => {
                    self.run(
                        "write_read_pair",
                        self.count,
                        1,
                        &[
                            self.b.streams.addr(),
                            w.mix.addr(),
                            w.coeff.addr(),
                            self.b.y.addr(),
                            extra,
                            r0.coeff,
                            r0.norm,
                            self.b.y.addr(),
                            r1.coeff,
                            r1.norm,
                            self.scratch.x,
                        ],
                        &[],
                    )?;
                    return Ok(ReadState::Pair);
                }
                _ => {}
            }
        }
        self.write(w, extra)?;
        Ok(ReadState::None)
    }
    fn mat_write(
        &self,
        w: &Buffer,
        x: u64,
        width: usize,
        write: &Write,
        add: u64,
        next_read: Option<NextRead>,
    ) -> Result<ReadState> {
        if self.use_tiles && self.count <= 8 && width.is_multiple_of(256) {
            if let Some((nr, output, ready)) = self.decode_read(next_read) {
                const KEYS: [&str; 8] = [
                    "duo_wr1", "duo_wr2", "duo_wr3", "duo_wr4", "duo_wr5", "duo_wr6", "duo_wr7",
                    "duo_wr8",
                ];
                // Normalized output may alias the projection input. Store
                // the intermediate read in y until every wave has finished.
                // For the routed expansion each lane consumes its own addend
                // from y before overwriting that element.
                debug_assert!(self.count <= self.b.safe_y_rows());
                debug_assert_ne!(x, self.b.y.addr());
                self.run(
                    KEYS[self.count - 1],
                    D / 16,
                    1,
                    &[
                        w.addr(),
                        x,
                        self.b.streams.addr(),
                        write.mix.addr(),
                        write.coeff.addr(),
                        add,
                        nr.coeff,
                        nr.norm,
                        output,
                        self.b.route_flag.addr(),
                        self.b.y.addr(),
                    ],
                    &[width, D, D, 0, self.count],
                )?;
                return Ok(ready);
            }
            const KEYS: [&str; 8] = [
                "duo_write1",
                "duo_write2",
                "duo_write3",
                "duo_write4",
                "duo_write5",
                "duo_write6",
                "duo_write7",
                "duo_write8",
            ];
            self.run(
                KEYS[self.count - 1],
                D / 16,
                1,
                &[
                    w.addr(),
                    x,
                    self.b.streams.addr(),
                    write.mix.addr(),
                    write.coeff.addr(),
                    add,
                ],
                &[width, D, D, 0, self.count],
            )?;
            return Ok(ReadState::None);
        }
        let dest = if add != 0 {
            self.scratch.x
        } else {
            self.b.y.addr()
        };
        self.mat(w, x, dest, width, D)?;
        self.write_next(write, if add != 0 { dest } else { 0 }, next_read)
    }
    fn delta(
        &self,
        layer: &Block,
        g: &Gdp,
        write: Option<&Write>,
        next_read: Option<NextRead>,
    ) -> Result<ReadState> {
        let b = self.b;
        let x = self.scratch.x;
        let scratch = &self.scratch.gdp;
        let mut normed = false;
        if self.use_tiles && self.count <= 16 {
            // Eight waves per group, each producing 1, 2 or 4 outputs.
            let (key, outputs) = match self.count {
                1 => ("gdp1", 8),
                2 => ("gdp2", 8),
                3 => ("gdp3", 8),
                4 => ("gdp4", 16),
                5 => ("gdp5", 16),
                6 => ("gdp6", 16),
                _ => ("gdp8", 32),
            };
            self.run(
                key,
                18528 / outputs,
                self.count.div_ceil(8),
                &[
                    layer.q.addr(),
                    layer.k.addr(),
                    layer.v.addr(),
                    g.alpha.addr(),
                    g.beta.addr(),
                    g.gate.addr(),
                    x,
                    scratch.raw,
                    b.alpha.addr(),
                    b.beta.addr(),
                    scratch.gate,
                ],
                &[0, 0, 0, 0, self.count],
            )?;
            if self.count < 512 * self.seq && self.seq <= 42 {
                self.tick("gdp_prepare")?;
                self.run(
                    "delta_filter_norm",
                    96,
                    self.seq,
                    &[
                        self.tables.seq,
                        scratch.raw,
                        g.conv.addr(),
                        b.alpha.addr(),
                        b.beta.addr(),
                        g.dt.addr(),
                        g.rate.addr(),
                        scratch.gate,
                        self.scratch.x,
                        b.undo.as_ref().map_or(0, Buffer::addr),
                        g.norm.addr(),
                        b.route_flag.addr(),
                    ],
                    &[g.index],
                )?;
                self.tick("gdp_state")?;
                normed = true;
            } else {
                self.run(
                    "advance_filter",
                    17,
                    self.seq,
                    &[
                        self.tables.seq,
                        scratch.raw,
                        g.conv.addr(),
                        scratch.filtered,
                        b.alpha.addr(),
                        b.beta.addr(),
                        g.dt.addr(),
                        g.rate.addr(),
                        b.undo.as_ref().map_or(0, Buffer::addr),
                    ],
                    &[g.index],
                )?;
                normed = self.advance_delta(g, 0, self.count, true)?;
            }
        } else {
            // These two small projections need the original x. Each
            // stripe then replaces D input channels with 1,536 results.
            if self.use_tiles && self.count >= 1024 {
                self.run(
                    "prefill_params",
                    4,
                    self.count.div_ceil(9),
                    &[
                        g.alpha.addr(),
                        x,
                        b.alpha.addr(),
                        g.beta.addr(),
                        b.beta.addr(),
                        g.dt.addr(),
                        g.rate.addr(),
                    ],
                    &[0, 0, 0, 0, self.count],
                )?;
            } else {
                self.mat(&g.alpha, x, b.alpha.addr(), D, 24)?;
                self.mat(&g.beta, x, b.beta.addr(), D, 72)?;
                self.run(
                    "delta_params",
                    self.count,
                    1,
                    &[b.alpha.addr(), b.beta.addr(), g.dt.addr(), g.rate.addr()],
                    &[],
                )?;
            }
            let packed = self.use_tiles
                && self.count >= 96
                && b.panel_space(self.count).is_some()
                && self.panel_math != PanelMath::Split;
            if packed {
                let padded = self.count.next_multiple_of(96);
                assert!(2 * padded * D <= 4 * self.count * D);
                self.run(
                    "panel_x",
                    D / 64,
                    padded / 16,
                    &[x, b.y.addr()],
                    &[D, self.count],
                )?;
            }
            for start in (0..self.count).step_by(scratch.rows) {
                let n = scratch.rows.min(self.count - start);
                self.delta_projections(layer, g, start, n, packed)?;
                let (filter, groups) = if self.head_order() {
                    ("filter_heads", GDP_WIDTH / (128 * 4))
                } else if self.use_tiles {
                    ("filter_norm", GDP_WIDTH / (128 * 4))
                } else {
                    ("causal_filter", GDP_WIDTH / 256)
                };
                self.run(
                    filter,
                    groups,
                    n,
                    &[
                        self.tables.seq,
                        self.tables.rows + (8 * start) as u64,
                        scratch.raw,
                        g.conv.addr(),
                        scratch.filtered,
                        b.alpha.addr() + (4 * 24 * start) as u64,
                        b.beta.addr() + (4 * 72 * start) as u64,
                        self.gdp_rates(start, n),
                    ],
                    &[g.index, start, n],
                )?;
                self.run(
                    "filter_tail",
                    66,
                    self.seq,
                    &[
                        self.tables.seq,
                        scratch.raw,
                        b.undo.as_ref().map_or(0, Buffer::addr),
                    ],
                    &[g.index, start, n],
                )?;
                if !self.use_tiles {
                    self.run("norm_keys", 12, n, &[scratch.filtered], &[])?;
                }
                normed = self.advance_delta(g, start, n, false)?;
            }
        }
        if !normed {
            self.run(
                "norm_values",
                3,
                self.count,
                &[self.scratch.x, g.norm.addr()],
                &[],
            )?;
        }
        if let Some(write) = write {
            self.mat_write(&layer.out, self.scratch.x, 1536, write, 0, next_read)
        } else {
            self.mat(&layer.out, self.scratch.x, b.y.addr(), 1536, D)?;
            Ok(ReadState::None)
        }
    }

    fn delta_projections(
        &self,
        layer: &Block,
        g: &Gdp,
        start: usize,
        n: usize,
        packed: bool,
    ) -> Result<()> {
        let scratch = &self.scratch.gdp;
        let split_packed = self.use_tiles
            && self.panel_math == PanelMath::Split
            && n >= 320
            && self.b.panels.is_some()
            && n.next_multiple_of(64) <= self.b.safe_y_rows();
        if split_packed {
            // Pack this stripe's FP32 inputs with residuals once into b.y,
            // freeing the entire panel workspace for compensated weights.
            self.run(
                "panel_split_x",
                D / 64,
                n.next_multiple_of(64) / 16,
                &[self.scratch.x + (4 * start * D) as u64, self.b.y.addr()],
                &[D, n],
            )?;
        }
        let mut offset = 0;
        for (w, out, height, pitch) in [
            (&layer.q, scratch.raw, 3072, GDP_WIDTH),
            (&layer.k, scratch.raw + 4 * 3072, 9216, GDP_WIDTH),
            (&layer.v, scratch.raw + 4 * 12288, 4608, GDP_WIDTH),
            (&g.gate, scratch.gate, 1536, 1536),
        ] {
            if split_packed {
                self.packed_split(w, self.b.y.addr(), out, [D, height, pitch], false, n)?;
                continue;
            }
            if !packed {
                let x = self.scratch.x + (4 * start * D) as u64;
                self.q8(w, x, out, [D, height, pitch], false, n)?;
                continue;
            }
            // At large batch sizes all four weight panels fit together.
            // Retain them across stripes. Small passes reuse one panel.
            let (addr, capacity) = self.b.panel_space(self.count).unwrap();
            let weights = addr + offset as u64;
            let bytes = 2 * D * height;
            assert!(offset + bytes <= capacity);
            if start == 0 {
                self.run(
                    "panel_w",
                    D / 64,
                    height / 16,
                    &[w.addr(), weights],
                    &[D, height],
                )?;
            }
            if self.count > scratch.rows {
                offset += bytes;
            }
            let (key, cols, rows) = if n >= 1024 {
                (panel24(height, n), 128, 128)
            } else {
                ("panel22", 128, 64)
            };
            self.run(
                key,
                height.div_ceil(cols),
                n.div_ceil(rows),
                &[weights, self.b.y.addr() + (2 * start * D) as u64, out],
                &[D, height, pitch, 0, n],
            )?;
        }
        Ok(())
    }

    fn head_order(&self) -> bool {
        self.use_tiles && self.count >= 512 * self.seq
    }

    fn gdp_rates(&self, start: usize, n: usize) -> u64 {
        // This stripe has consumed D=3072 inputs per row. The recurrence
        // outputs use the first 1536. The next 96 words per row hold the
        // rates without touching the next stripe's inputs.
        debug_assert!(1536 * (start + n) + 96 * n <= D * (start + n));
        self.scratch.x + (4 * 1536 * (start + n)) as u64
    }

    fn advance_delta(&self, g: &Gdp, start: usize, n: usize, fuse_norm: bool) -> Result<bool> {
        let b = self.b;
        let scratch = &self.scratch.gdp;
        self.tick("gdp_prepare")?;
        if fuse_norm && self.use_tiles && self.count < 512 * self.seq {
            self.run(
                "delta_short_norm",
                96,
                self.seq,
                &[
                    self.tables.seq,
                    scratch.filtered,
                    b.alpha.addr() + (4 * 24 * start) as u64,
                    b.beta.addr() + (4 * 72 * start) as u64,
                    scratch.gate,
                    self.scratch.x + (4 * 1536 * start) as u64,
                    b.undo.as_ref().map_or(0, Buffer::addr),
                    g.norm.addr(),
                    b.route_flag.addr(),
                ],
                &[g.index, start, n],
            )?;
            self.tick("gdp_state")?;
            return Ok(true);
        }
        let defer_gate = self.head_order();
        let (key, groups) = if defer_gate {
            ("delta_heads", 96)
        } else if self.use_tiles {
            ("delta_short", 96)
        } else {
            ("delta_state", 192)
        };
        let out = self.scratch.x + (4 * 1536 * start) as u64;
        self.run(
            key,
            groups,
            self.seq,
            &[
                self.tables.seq,
                scratch.filtered,
                b.alpha.addr() + (4 * 24 * start) as u64,
                b.beta.addr() + (4 * 72 * start) as u64,
                scratch.gate,
                out,
                b.undo.as_ref().map_or(0, Buffer::addr),
                self.gdp_rates(start, n),
            ],
            &[g.index, start, n],
        )?;
        self.tick("gdp_state")?;
        if defer_gate {
            // The following stripe reuses the gate buffer, so finish the
            // current rows before advancing the projection window.
            self.run(
                "norm_gated_values",
                3,
                n,
                &[out, g.norm.addr(), scratch.gate],
                &[],
            )?;
        }
        Ok(defer_gate)
    }

    fn sparse(
        &self,
        layer: &Block,
        m: &Mqa,
        write: Option<&Write>,
        next_read: Option<NextRead>,
    ) -> Result<ReadState> {
        let x = self.scratch.x;
        let mq = &self.scratch.mqa;
        if self.use_tiles && self.count <= 8 {
            const MQA: [&str; 8] = [
                "mqa_proj1",
                "mqa_proj2",
                "mqa_proj3",
                "mqa_proj4",
                "mqa_proj5",
                "mqa_proj6",
                "mqa_proj7",
                "mqa_proj8",
            ];
            let with_proj = self.time > 2048 && m.proj.size() != D * 4 * 4;
            let groups = if self.count <= 4 {
                if with_proj { 593 } else { 592 }
            } else if with_proj {
                297
            } else {
                296
            };
            self.run(
                MQA[self.count - 1],
                groups,
                1,
                &[
                    layer.q.addr(),
                    x,
                    layer.k.addr(),
                    layer.v.addr(),
                    m.key.addr(),
                    m.proj.addr(),
                    mq.q,
                    mq.k,
                    mq.v,
                    mq.idx,
                    mq.proj,
                ],
                &[if with_proj { 4 } else { 0 }, 0, 0, 0, self.count],
            )?;
            self.run(
                "append_kv_norm",
                self.count,
                1,
                &[
                    self.tables.seq,
                    self.tables.rows,
                    mq.k,
                    mq.v,
                    mq.idx,
                    m.kn.addr(),
                    m.kb.addr(),
                ],
                &[m.index],
            )?;
            return self.attend(&layer.out, m, with_proj, write, next_read);
        }
        self.mat(&layer.q, x, mq.q, D, 4096)?;
        self.keys(&layer.k, &layer.v, m)?;
        self.attend(&layer.out, m, false, write, next_read)
    }

    // Both the KV writer and the attention reader must agree on which
    // rows have residuals and where the score stripe ends.
    fn attention_tiles(&self) -> Option<scratch::TiledMqa> {
        (self.use_tiles && !moeon_hip::FP32 && self.count > 16 && self.time > 48)
            .then(|| self.scratch.mqa.prefill_space(self.count))
    }

    fn keys(&self, k: &Buffer, v: &Buffer, m: &Mqa) -> Result<()> {
        let x = self.scratch.x;
        let mq = &self.scratch.mqa;
        if self.use_tiles && self.count <= 8 {
            const KV: [&str; 8] = [
                "mqa_kv1", "mqa_kv2", "mqa_kv3", "mqa_kv4", "mqa_kv5", "mqa_kv6", "mqa_kv7",
                "mqa_kv8",
            ];
            self.run(
                KV[self.count - 1],
                if self.count <= 4 { 80 } else { 40 },
                1,
                &[k.addr(), x, v.addr(), m.key.addr(), mq.k, mq.v, mq.idx],
                &[0, 0, 0, 0, self.count],
            )?;
        } else {
            self.mat(k, x, mq.k, D, 256)?;
            self.mat(v, x, mq.v, D, 256)?;
            self.mat(&m.key, x, mq.idx, D, 128)?;
        }
        let (key, residuals) = match self.attention_tiles() {
            Some(space) => ("append_kv_split", space.residuals),
            None => ("append_kv_norm", 0),
        };
        self.run(
            key,
            self.count,
            1,
            &[
                self.tables.seq,
                self.tables.rows,
                mq.k,
                mq.v,
                mq.idx,
                m.kn.addr(),
                m.kb.addr(),
                residuals,
            ],
            &[m.index],
        )
    }

    fn search_index(&self, m: &Mqa, proj_done: bool, search: index::Search<'_>) -> Result<usize> {
        let b = self.b;
        let x = self.scratch.x;
        let mq = &self.scratch.mqa;
        let tiles = self.attention_tiles();
        if self.use_tiles && self.count <= 4 {
            const KEYS: [&str; 4] = [
                "center_mquery1",
                "center_mquery2",
                "center_mquery3",
                "center_mquery4",
            ];
            self.run(
                KEYS[self.count - 1],
                64,
                1,
                &[m.query.addr(), x, mq.query, m.qn.addr(), m.qb.addr()],
                &[],
            )?;
        } else {
            self.run(
                "center_query",
                self.count,
                1,
                &[x, m.qn.addr(), m.qb.addr(), b.y.addr()],
                &[],
            )?;
            self.mat(&m.query, b.y.addr(), mq.query, D, 512)?;
        }
        if !proj_done {
            if m.proj.size() == D * 4 * 4 {
                self.run(
                    "mat32",
                    1,
                    self.count,
                    &[m.proj.addr(), x, mq.proj],
                    &[D, 4, 4, 0],
                )?;
            } else {
                self.mat(&m.proj, x, mq.proj, D, 4)?;
            }
        }
        // The normalized index keys of the current rows still live
        // immediately after the 512-wide index queries.
        let (scores, score_words, fresh) = match tiles {
            Some(space) => (space.scores, space.score_words, mq.idx),
            None => (mq.scores, mq.score_words, 0),
        };
        self.select_keys(m, scores, score_words, fresh, search)
    }

    fn attend(
        &self,
        out: &Buffer,
        m: &Mqa,
        proj_done: bool,
        write: Option<&Write>,
        next_read: Option<NextRead>,
    ) -> Result<ReadState> {
        let b = self.b;
        let x = self.scratch.x;
        let mq = &self.scratch.mqa;
        let tiles = self.attention_tiles();
        if self.time > 2048 && self.selected.is_none() {
            self.search_index(
                m,
                proj_done,
                index::Search {
                    top: b.y.addr(),
                    first: 0,
                    interrupt: None,
                },
            )?;
        }
        if let Some(space) = tiles {
            let z = space.scores;
            let residuals = space.residuals;
            let mut stripe = space.score_words / (16 * 2048);
            if b.quiet_wait {
                stripe = stripe.min(2112);
            }
            for start in (0..self.count).step_by(stripe) {
                let n = stripe.min(self.count - start);
                let offset = |width: usize| (4 * start * width) as u64;
                let rows = self.tables.rows + offset(2);
                let q = mq.q + offset(4096);
                let top = self.selected.unwrap_or(b.y.addr()) + offset(2048);
                let dest = x + offset(4096);
                let window = self.time.min(2048);
                let gathered = if self.gather_tiled {
                    debug_assert_eq!((n, window), (self.count, 2048));
                    let dst = z + (4 * n * 16 * 2048) as u64;
                    self.run(
                        "attend_gather",
                        2048 / 8,
                        n,
                        &[self.tables.seq, rows, top, dst],
                        &[m.index],
                    )?;
                    dst
                } else {
                    0
                };
                // Each query and its residual temporarily occupy exactly
                // one FP32 output row. The index has finished using x.
                let (kernel, query, keys, gy) = if n * window >= 32 * 1024 {
                    self.run("pack_queries", n, 1, &[q, dest], &[])?;
                    let name = if self.gather_tiled {
                        "mqa_packed_gathered"
                    } else {
                        "mqa_packed"
                    };
                    (name, dest, 128, n.div_ceil(8))
                } else {
                    ("mqa_logits", q, 128, n)
                };
                self.run(
                    kernel,
                    window.div_ceil(keys),
                    gy,
                    &[self.tables.seq, rows, query, z, top, residuals, gathered],
                    &[m.index, n],
                )?;
                self.run("mqa_prob", 16, n, &[self.tables.seq, rows, z], &[])?;
                self.run(
                    if self.gather_tiled {
                        "mqa_sum4_gathered"
                    } else {
                        "mqa_sum4"
                    },
                    n,
                    1,
                    &[self.tables.seq, rows, z, dest, top, residuals, gathered],
                    &[m.index],
                )?;
            }
        } else if self.tables.index_offset != 0
            && self.use_tiles
            && self.count <= 16
            && mq.score_words >= index::GATHER_WORDS
        {
            self.gather_spilled(m)?;
        } else if self.count <= 16 && self.time > 128 {
            // A longer context or more queries supplies enough parallelism
            // to reuse each cache read over several adjacent heads.
            let parts = self.time.min(2048).div_ceil(128);
            let fuse_reduce = self.use_tiles && self.count >= 2;
            let (key, groups) = if !self.use_tiles {
                ("attend_part", 16)
            } else if parts * self.count <= 3 {
                (
                    if fuse_reduce {
                        "attend_one_reduce"
                    } else {
                        "attend_one"
                    },
                    16,
                )
            // Two adjacent heads keep their queries in registers. Use
            // this path through eight fully populated verification rows.
            } else if parts * self.count <= 128 {
                (
                    if fuse_reduce {
                        "attend_two_reduce"
                    } else {
                        "attend_two"
                    },
                    8,
                )
            } else {
                (
                    if fuse_reduce {
                        "attend_four_reduce"
                    } else {
                        "attend_four"
                    },
                    4,
                )
            };
            if fuse_reduce {
                self.run(
                    key,
                    groups * parts,
                    self.count,
                    &[
                        self.tables.seq,
                        self.tables.rows,
                        mq.q,
                        b.partials.addr(),
                        b.y.addr(),
                        self.scratch.x,
                        b.route_flag.addr(),
                    ],
                    &[m.index],
                )?;
            } else {
                self.run(
                    key,
                    groups * parts,
                    self.count,
                    &[
                        self.tables.seq,
                        self.tables.rows,
                        mq.q,
                        b.partials.addr(),
                        b.y.addr(),
                    ],
                    &[m.index],
                )?;
                self.run(
                    "attend_reduce",
                    16,
                    self.count,
                    &[
                        self.tables.seq,
                        self.tables.rows,
                        b.partials.addr(),
                        self.scratch.x,
                    ],
                    &[],
                )?;
            }
        } else {
            // Direct attention also serves long prompts in FP32 builds.
            // Limit each launch so the thermal monitor can poll between
            // stripes. Row offsets still refer to the full conversation.
            vector_stripes(self.count, |start, n| {
                let offset = |width: usize| (4 * start * width) as u64;
                self.run(
                    "attend",
                    16,
                    n,
                    &[
                        self.tables.seq,
                        self.tables.rows + offset(2),
                        mq.q + offset(4096),
                        self.scratch.x + offset(4096),
                        b.y.addr() + offset(2048),
                    ],
                    &[m.index],
                )
            })?;
        }
        if let Some(write) = write {
            self.mat_write(out, self.scratch.x, 4096, write, 0, next_read)
        } else if let Some(NextRead::DraftNorm(nw)) = next_read
            && self.use_tiles
            && self.count <= 4
        {
            const KEYS: [&str; 4] = ["duo_dnorm1", "duo_dnorm2", "duo_dnorm3", "duo_dnorm4"];
            self.run(
                KEYS[self.count - 1],
                D / 16,
                1,
                &[
                    out.addr(),
                    self.scratch.x,
                    b.y.addr(),
                    nw,
                    self.scratch.x,
                    b.streams.addr(),
                    b.route_flag.addr(),
                ],
                &[4096, D, D, 0, self.count],
            )?;
            Ok(ReadState::Single)
        } else {
            self.mat(out, self.scratch.x, b.y.addr(), 4096, D)?;
            Ok(ReadState::None)
        }
    }
    // With long queues the HIP helper can spin on cross-stream waits
    // even with blocking events. In CPU-paced prefill let the engine
    // thread sleep on each dependency while the two queues make progress.
    fn sleep_on_fences(&self) -> bool {
        self.count >= 1024
            && self
                .monitor
                .as_ref()
                .is_some_and(|m| m.borrow().cpu.is_some())
    }
    fn wait_routed(&self) -> Result<()> {
        if self.sleep_on_fences() {
            self.b.routed.rest()
        } else {
            self.b.routed.sync()
        }
    }

    fn start_transfers(&self, plan: &Plan) -> Result<()> {
        let b = self.b;
        for (w, wave) in plan.waves.iter().take(2).enumerate() {
            for run in &wave.copies {
                // SAFETY: every run is made up of consecutive in-bounds
                // expert weights. Both allocations live through this pass.
                unsafe {
                    b.transfer.copy(run.dst, run.src, run.bytes)?;
                }
            }
            b.wave_ready[w].record(&b.transfer)?;
        }
        Ok(())
    }

    fn stage(
        &self,
        r: &mut Routed,
        traffic: &mut Traffic,
        shared_down: Option<&Buffer>,
    ) -> Result<Plan> {
        let b = self.b;
        let before = self.profile.as_ref().map(|_| std::time::Instant::now());
        // Only the shortcut must have completed. The following attention
        // and shared FFN dispatches can run concurrently with the DMA.
        // In normal short batches, check thermal sensors here while the
        // GPU is busy running attention and routing toward b.routed.
        if self.count < 512 && !self.quiet_pacing() {
            self.pace(false)?;
        }
        let t = self.host_start();
        self.wait_routed()?;
        self.host_mark("route_wait", t);
        let t = self.host_start();
        // SAFETY: the routes kernel completed on this generation of the
        // fence. Its mapped buffer has room for ten id/weight pairs per row.
        let picks = unsafe {
            std::slice::from_raw_parts(b.routes.cpu().cast::<[u32; 2]>(), self.count * 10)
        };
        let mut plan = r.bank.plan(
            picks,
            &b.cold,
            b.staging_slots(self.count),
            traffic,
            self.use_tiles && !moeon_hip::FP32 && self.count >= 64,
            crate::residency::HostBudget {
                share: self.host_share(),
                decode_share: self.decode_share(),
                prefill_rows: self.prefill_rows(),
                busy_cache: self.busy_cache(),
            },
        )?;
        let gathering = self.gather_inputs(&plan.host)?;
        self.host_mark("plan", t);
        let t = self.host_start();
        // When the shared projection is still queued for submission,
        // start copying weights while we pack its companion descriptors.
        if shared_down.is_some() {
            self.start_transfers(&plan)?;
        }
        // Short batches have no tile groups. Use their descriptor space
        // to tell combine where to read each CPU or GPU result. Only the
        // addresses travel now, before the CPU workers start writing.
        let mut sources = [0u64; SHORT_PICKS];
        let addresses = if self.direct_results(&plan.host) {
            debug_assert!(plan.groups.is_empty());
            let dst = &mut sources[..plan.weights.len()];
            self.result_addresses(dst, &plan.host)?;
            bytemuck::cast_slice(dst)
        } else {
            &[][..]
        };
        let parts: [&[u8]; 6] = [
            bytemuck::cast_slice(&plan.jobs),
            bytemuck::cast_slice(&plan.groups),
            bytemuck::cast_slice(&plan.weights),
            addresses,
            bytemuck::cast_slice(&plan.tile_weights),
            bytemuck::cast_slice(&plan.ranks),
        ];
        let tasks = b.tasks.addr();
        let mut size = 0;
        // SAFETY: a later shortcut cannot run until the preceding layer
        // consumed both the descriptors and the staging area. Each
        // single uses 24 bytes and at most one 8-byte result address.
        // Each tile uses 24 bytes plus four per row (at least six rows).
        // All ranks also have one f32 weight.
        unsafe {
            for chunk in parts {
                assert!(size + chunk.len() <= b.descriptors.size());
                std::ptr::copy_nonoverlapping(
                    chunk.as_ptr(),
                    b.descriptors.cpu().add(size),
                    chunk.len(),
                );
                size += chunk.len();
            }
        }
        // The previous layer has consumed its descriptors before the route
        // fence. Read this small table on the compute stream so resident
        // jobs need no event from the independent weight transfer stream.
        if let Some(down) = shared_down {
            const KEYS: [&str; SHORT_ROWS] = [
                "shared_down1",
                "shared_down2",
                "shared_down3",
                "shared_down4",
                "shared_down5",
                "shared_down6",
                "shared_down7",
                "shared_down8",
            ];
            self.run(
                KEYS[self.count - 1],
                D / 16 + size.div_ceil(1024),
                1,
                &[
                    down.addr(),
                    self.scratch.temp,
                    b.y.addr(),
                    b.descriptors.addr(),
                    tasks,
                ],
                &[4096, D, D, 0, self.count, size / 4],
            )?;
        } else if !plan.groups.is_empty() {
            debug_assert!(addresses.is_empty());
            let singles = plan.jobs.len();
            let tiles = plan.groups.len();
            let words = singles * 6 + tiles * 2 + plan.weights.len();
            self.run(
                "transfer_tiles",
                words.div_ceil(256) + tiles.div_ceil(4),
                1,
                &[b.descriptors.addr(), tasks],
                &[singles, tiles, plan.ranks.len(), words],
            )?;
        } else {
            self.run(
                "transfer_tasks",
                size.div_ceil(1024),
                1,
                &[b.descriptors.addr(), tasks],
                &[size / 4],
            )?;
        }
        // When there is a single wave and no overlap benefit, merge ready into wave 0.
        if plan.waves.len() == 1
            && (!b.overlap || !self.use_tiles || (self.count < 2 && plan.host.is_empty()))
        {
            if plan.ready_singles > 0 && plan.waves[0].singles_end == plan.ready_singles {
                plan.waves[0].pairs = plan.ready_pairs;
            } else if plan.ready_singles > 0 {
                plan.waves[0].pairs = 0;
            }
            plan.ready_singles = 0;
            plan.ready_pairs = 0;
            plan.ready_groups = 0;
        }
        if shared_down.is_none() {
            self.start_transfers(&plan)?;
        }
        self.host_mark("submit", t);
        if gathering {
            // The input copy runs during descriptor packing and transfer
            // submission. The host can read its selected rows after this.
            let t = self.host_start();
            self.wait_routed()?;
            self.host_mark("input_wait", t);
        }
        self.mark("schedule", before)?;
        Ok(plan)
    }
    // When a worker is already running alongside the shared path, the
    // caller will merge its rows after all GPU work has been submitted.
    fn dispatch_experts(&self, plan: &Plan, inline: Option<&Routed>) -> Result<()> {
        let b = self.b;
        let before = self.profile.as_ref().map(|_| std::time::Instant::now());
        // Long prompts overlap the first two transfers
        // with attention and the shared FFN. Retire cold waves first so
        // their staging slots can be refilled. Run the independent hot
        // rows while those final two transfers are in flight.
        let after = resident_after(self.count, plan.waves.len());
        let resident = || -> Result<()> {
            if plan.ready_singles + plan.ready_groups != 0 {
                self.tick("descriptors")?;
                self.expert_rows(
                    plan,
                    0..plan.ready_singles,
                    0..plan.ready_groups,
                    plan.ready_pairs,
                )?;
            }
            Ok(())
        };
        if after == 0 {
            resident()?;
        }
        // CPU jobs read complete expert pairs from RAM and write distinct
        // output ranks. Allow them to run while DMA feeds the cold GPU list.
        // For short batches, submit the wait on the device and queue
        // both sets of GPU rows before starting the host calculation.
        // Each route has a unique output. Only combine needs every row.
        let cpu = || {
            let Some(r) = inline else {
                return Ok(());
            };
            let t = self.host_start();
            self.calculate_host(&r.bank, &plan.host, None::<fn() -> Result<()>>)?;
            self.merge_host(&plan.host)?;
            self.host_mark("cpu_experts", t);
            Ok::<_, anyhow::Error>(())
        };
        let queue_first =
            (self.decode_share().enabled() || self.stage_short_prompt()) && !b.quiet_wait;
        if !queue_first {
            cpu()?;
        }
        let sleep = self.sleep_on_fences();
        let mut prev_s = plan.ready_singles;
        let mut prev_g = plan.ready_groups;
        for (w, wave) in plan.waves.iter().enumerate() {
            let slot = w & 1;
            if sleep {
                b.wave_ready[slot].rest()?;
            } else if b.quiet_wait {
                b.wave_ready[slot].sync()?;
            } else {
                b.wave_ready[slot].wait_on(&self.d.stream)?;
            }
            if w == 0 {
                self.tick("wait_experts")?;
                self.mark("place", before)?;
            }
            self.expert_rows(
                plan,
                prev_s..wave.singles_end,
                prev_g..wave.groups_end,
                wave.pairs,
            )?;
            if w + 2 < plan.waves.len() {
                if sleep {
                    b.wave_done[slot].record(&self.d.stream)?;
                    b.wave_done[slot].rest()?;
                } else if b.quiet_wait {
                    self.d.stream.park()?;
                } else {
                    b.wave_done[slot].record(&self.d.stream)?;
                    b.wave_done[slot].wait_on(&b.transfer)?;
                }
                for run in &plan.waves[w + 2].copies {
                    // SAFETY: wave_done[slot] ensures GPU finished wave w before overwriting half `slot`.
                    unsafe {
                        b.transfer.copy(run.dst, run.src, run.bytes)?;
                    }
                }
                b.wave_ready[slot].record(&b.transfer)?;
            }
            if w + 1 == after {
                resident()?;
            }
            prev_s = wave.singles_end;
            prev_g = wave.groups_end;
        }
        if plan.waves.is_empty() {
            self.tick("wait_experts")?;
            self.mark("place", before)?;
        }
        if queue_first {
            cpu()?;
        }
        Ok(())
    }
    fn combine_experts(
        &self,
        r: &Routed,
        plan: &Plan,
        write: &Write,
        next_read: Option<NextRead>,
    ) -> Result<ReadState> {
        let b = self.b;
        let tasks = b.tasks.addr();
        let groups = tasks + (plan.gpu_rows() * 24) as u64;
        let weights = groups + (plan.groups.len() * 8) as u64;
        // CPU jobs have finished. The next routing fence protects the
        // mapping until combine has read it. Ten f32 weights per input
        // keep the address table that follows them aligned to eight bytes.
        let mapped = self.direct_results(&plan.host);
        let src = if mapped {
            weights + (4 * plan.weights.len()) as u64
        } else {
            self.scratch.x
        };
        // Only fuse combine into expand when all 10 ranks live in L2-cached VRAM;
        // mapped host results are MTYPE_UC over PCIe, so 192 WGs would amplify PCIe reads.
        if !mapped
            && self.use_tiles
            && self.count <= 4
            && let Some((nr, output, ready)) = self.decode_read(next_read)
        {
            const DIRECT_KEYS: [&str; 4] = [
                "combine_expand_direct1",
                "combine_expand_direct2",
                "combine_expand_direct3",
                "combine_expand_direct4",
            ];
            self.run(
                DIRECT_KEYS[self.count - 1],
                D / 16,
                1,
                &[
                    r.expand.addr(),
                    src,
                    b.streams.addr(),
                    write.mix.addr(),
                    write.coeff.addr(),
                    b.y.addr(),
                    nr.coeff,
                    nr.norm,
                    output,
                    b.route_flag.addr(),
                    r.norm.addr(),
                    weights,
                ],
                &[768, D, D, 0, self.count],
            )?;
            return Ok(ready);
        }
        self.run(
            if mapped { "combine_mapped" } else { "combine" },
            self.count,
            1,
            &[src, weights, r.norm.addr(), b.latent.addr()],
            &[],
        )?;
        self.mat_write(
            &r.expand,
            b.latent.addr(),
            768,
            write,
            b.y.addr(),
            next_read,
        )
    }
    fn expert_rows(
        &self,
        plan: &Plan,
        singles: std::ops::Range<usize>,
        tiles: std::ops::Range<usize>,
        wave_pairs: usize,
    ) -> Result<()> {
        let b = self.b;
        let tasks = b.tasks.addr();
        let groups = tasks + (plan.gpu_rows() * 24) as u64;
        // Keep only one activation stripe. Task.output preserves the
        // original routing order regardless of grouping or stripe cuts.
        let scratch = &self.scratch.experts;
        // The paired jobs occupy the prefix of this range. Cut only
        // between pairs, and keep the original decision to use them.
        let cap = if moeon_hip::FP32 && self.count >= FP32_STRIPE {
            scratch.capacity.min(2 * FP32_STRIPE)
        } else {
            scratch.capacity
        };
        for start in singles.clone().step_by(cap) {
            let count = cap.min(singles.end - start);
            let records = tasks + (start * 24) as u64;
            let pairs = if self.use_tiles && count == singles.len() {
                wave_pairs
            } else if moeon_hip::FP32 && self.use_tiles && singles.len() <= scratch.capacity {
                pairs_in_stripe(wave_pairs, start - singles.start, count)
            } else {
                0
            };
            let (up, down, grid, used) = match (self.use_tiles, pairs) {
                (true, 1..) if plan.compact_up => ("compact_paired_up", "paired_down", 128, pairs),
                (true, _) if plan.compact_up => ("compact_single_up", "fast_down", 128, 0),
                (false, _) if plan.compact_up => ("compact_mx_up", "mx_down", 512, 0),
                (true, 1..) => ("paired_up", "paired_down", 64, pairs),
                (true, _) => ("single_up", "fast_down", 64, 0),
                (false, _) => ("mx_up", "mx_down", 512, 0),
            };
            self.run(
                up,
                grid,
                count - used,
                &[records, b.latent.addr(), scratch.raw],
                &[used],
            )?;
            if let Some(h) = &b.census {
                self.run("nonzero_groups", 16, count, &[scratch.raw, h.addr()], &[])?;
            }
            if b.columns {
                // Select a reduction order from the original batch size.
                // The number of rows in this stripe varies as experts
                // move into the cache. Both partitions must use the same
                // summation tree even when one has very few rows.
                if self.count <= 16 {
                    if self.use_tiles && count <= 170 {
                        self.run(
                            "column_parts_sum",
                            48,
                            count,
                            &[
                                records,
                                scratch.raw,
                                scratch.auxiliary,
                                self.scratch.x,
                                b.route_flag.addr(),
                            ],
                            &[],
                        )?;
                    } else {
                        self.run(
                            "column_parts",
                            48,
                            count,
                            &[records, scratch.raw, scratch.auxiliary],
                            &[],
                        )?;
                        self.run(
                            "column_sum",
                            3,
                            count,
                            &[scratch.auxiliary, self.scratch.x, records],
                            &[],
                        )?;
                    }
                } else {
                    // A wave's paired prefix shares one down projection.
                    // Keep the wider single-row grid for resident weights.
                    let share = used > 0
                        && start >= plan.ready_singles
                        && crate::residency::share_cold_columns(self.count, self.host_share());
                    let (key, shared) = if share {
                        ("column_paired_down", used)
                    } else {
                        ("column_down", 0)
                    };
                    self.run(
                        key,
                        6,
                        count - shared,
                        &[records, scratch.raw, self.scratch.x],
                        &[shared],
                    )?;
                }
            } else {
                self.run(
                    down,
                    96,
                    count - 2 * used + used.div_ceil(2),
                    &[records, scratch.raw, self.scratch.x],
                    &[used],
                )?;
            }
        }
        if !singles.is_empty() {
            self.tick("vector_experts")?;
        }
        let mut first = tiles.start;
        // Each split input and intermediate needs two FP16 fragments.
        // Ordinary panels can hold twice as many rows in the same space.
        let split = self.panel_math == PanelMath::Split;
        let panel_cap = if split { cap } else { cap * 2 };
        for stripe in plan.groups[tiles.clone()].chunks((panel_cap / 64).max(1)) {
            let table = groups + (first * 8) as u64;
            let base = stripe[0][0] as usize;
            let last = stripe.last().unwrap();
            debug_assert!(last[0] as usize + last[1] as usize - base <= panel_cap);
            // Keep the direct gather when the pack would see little reuse.
            let narrow = !split
                && last[0] as usize + last[1] as usize - base <= 16 * stripe.len()
                && stripe.iter().all(|g| g[1] <= 32);
            let (up, grid, src) = if narrow {
                (
                    if plan.compact_up {
                        "compact_thin_up"
                    } else {
                        "thin_up"
                    },
                    32,
                    b.latent.addr(),
                )
            } else {
                self.run(
                    if split {
                        "pack_expert_split"
                    } else {
                        "pack_expert"
                    },
                    8,
                    stripe.len(),
                    &[tasks, b.latent.addr(), scratch.auxiliary, table],
                    &[base],
                )?;
                if split {
                    (
                        if plan.compact_up {
                            "compact_split_up"
                        } else {
                            "staged_split_up"
                        },
                        16,
                        scratch.auxiliary,
                    )
                } else if plan.compact_up {
                    ("compact_staged_pairs", 32, scratch.auxiliary)
                } else if b.columns {
                    ("staged_pairs", 32, scratch.auxiliary)
                } else {
                    ("staged_up", 16, scratch.auxiliary)
                }
            };
            self.run(
                up,
                grid,
                stripe.len(),
                &[tasks, src, scratch.raw, table],
                &[base, stripe.len()],
            )?;
            let (down, grid) = match (b.columns, split) {
                (true, true) => ("column_split", 6),
                (true, false) => ("column_prefill", 6),
                (false, true) => ("staged_split_down", 3),
                (false, false) if narrow => ("thin_down", 6),
                (false, false) => ("staged_down", 3),
            };
            self.run(
                down,
                grid,
                stripe.len(),
                &[tasks, scratch.raw, self.scratch.x, table],
                &[base, stripe.len()],
            )?;
            first += stripe.len();
        }
        if !tiles.is_empty() {
            self.tick("tile_experts")?;
        }
        Ok(())
    }
    // The F32 router and Q8 latent projection share their 3072-wide input.
    // The first 64 or 128 groups compute the gates. The remaining 96 workgroups
    // cover the 768 rows used by the selected experts.
    fn short_route(
        &self,
        input: u64,
        gate: &crate::model::Gate,
        bias: &Buffer,
        shrink: &Buffer,
        destination: ShortRoute<'_>,
    ) -> Result<()> {
        let n = self.count;
        debug_assert!((1..=8).contains(&n));
        let b = self.b;
        let (routes, host, attention) = match destination {
            ShortRoute::Target(read) => (b.routes.addr(), self.host_latent(), read),
            ShortRoute::Draft => (self.scratch.experts.raw, None, None),
        };
        debug_assert!(attention.is_none() || gate.bf16 && n <= 4);
        if gate.bf16 && n <= 4 {
            const FUSED_KEYS: [&str; 4] = [
                "twin_bf16_route_1",
                "twin_bf16_route_2",
                "twin_bf16_route_3",
                "twin_bf16_route_4",
            ];
            let mut args = [
                gate.addr(),
                input,
                self.scratch.temp,
                shrink.addr(),
                b.latent.addr(),
                bias.addr(),
                routes,
                host.unwrap_or(0),
                b.route_flag.addr(),
                0,
                0,
                0,
            ];
            let work = 96 + 64 * n;
            if let Some(view) = attention {
                const WITH_READ: [&str; 4] =
                    ["route_read1", "route_read2", "route_read3", "route_read4"];
                args[9..].copy_from_slice(&[b.streams.addr(), view.coeff.addr(), view.norm.addr()]);
                // The gate logits directly follow the attention input in scratch.
                debug_assert_eq!(self.scratch.x + (4 * D * n) as u64, self.scratch.temp);
                args[2] = self.scratch.x;
                return self.run(WITH_READ[n - 1], work + n, 1, &args, &[]);
            }
            return self.run(FUSED_KEYS[n - 1], work, 1, &args, &[]);
        }
        const F32_KEYS: [&str; 8] = [
            "twin1", "twin2", "twin3", "twin4", "twin5", "twin6", "twin7", "twin8",
        ];
        const BF16_KEYS: [&str; 8] = [
            "twin_bf16_1",
            "twin_bf16_2",
            "twin_bf16_3",
            "twin_bf16_4",
            "twin_bf16_5",
            "twin_bf16_6",
            "twin_bf16_7",
            "twin_bf16_8",
        ];
        let keys = if gate.bf16 { &BF16_KEYS } else { &F32_KEYS };
        self.run(
            keys[n - 1],
            if n == 2 || n >= 7 { 224 } else { 160 },
            1,
            &[
                gate.addr(),
                input,
                self.scratch.temp,
                shrink.addr(),
                b.latent.addr(),
            ],
            &[],
        )?;
        if let Some(dest) = host {
            self.run(
                "route_input_wave",
                2 * n,
                1,
                &[
                    self.scratch.temp,
                    bias.addr(),
                    routes,
                    b.latent.addr(),
                    dest,
                ],
                &[n],
            )
        } else {
            self.run(
                "routes_wave",
                n,
                1,
                &[self.scratch.temp, bias.addr(), routes],
                &[],
            )
        }
    }
    fn ffn_panels(&self) -> bool {
        self.use_tiles && self.count >= 2048 && self.b.panels.is_some()
    }

    fn attention_and_shared(
        &self,
        layer: &Block,
        join_down: bool,
        input_ready: bool,
        next_read: Option<NextRead>,
    ) -> Result<ReadState> {
        let b = self.b;
        if !input_ready {
            self.read(&layer.read)?;
        }
        let packed = layer.ffn.as_ref().filter(|_| self.ffn_panels());
        let attn_write = packed.is_none().then_some(&layer.write);
        let attn_next = if packed.is_some() {
            None
        } else if let Some(ffn) = &layer.ffn {
            Some(NextRead::Single(ReadAddrs::of(&ffn.read)))
        } else {
            next_read
        };
        let attn_read_done = match &layer.attention {
            Attention::Delta(g) => self.delta(layer, g, attn_write, attn_next)?,
            Attention::Sparse(m) => self.sparse(layer, m, attn_write, attn_next)?,
        };
        if let Some(ffn) = packed {
            // The split path reserves the padding before the FFN intermediate.
            let rows = self.count.next_multiple_of(FFN_TILE_ROWS);
            self.run(
                if self.panel_math == PanelMath::Split {
                    "write_ffn_split_panel"
                } else {
                    "write_ffn_panel"
                },
                rows,
                1,
                &[
                    b.streams.addr(),
                    layer.write.mix.addr(),
                    layer.write.coeff.addr(),
                    b.y.addr(),
                    ffn.read.coeff.addr(),
                    ffn.read.norm.addr(),
                    self.scratch.x,
                ],
                &[self.count],
            )?;
        }
        self.tick(match &layer.attention {
            Attention::Delta(_) => "GDP",
            Attention::Sparse(_) => "MQA",
        })?;
        if let Some(ffn) = &layer.ffn {
            let height = if ffn.routed.is_some() { 4096 } else { 12288 };
            if packed.is_some() {
                let (mid, stripe, bytes) = if self.panel_math == PanelMath::Split {
                    let rows = if ffn.routed.is_none() {
                        self.scratch.dense_rows
                    } else {
                        self.count
                    };
                    (self.scratch.split_ffn_mid(self.count), rows, 4)
                } else {
                    (self.scratch.temp, self.count, 2)
                };
                for start in (0..self.count).step_by(stripe) {
                    let rows = stripe.min(self.count - start);
                    self.panels(
                        &ffn.up,
                        self.scratch.x + (bytes * start * D) as u64,
                        mid,
                        [D, height, height],
                        PanelOp::FfnUp,
                        rows,
                    )?;
                    self.panels(
                        &ffn.down,
                        mid,
                        b.y.addr() + (4 * start * D) as u64,
                        [height, D, D],
                        PanelOp::FfnDown,
                        rows,
                    )?;
                }
                return Ok(ReadState::None);
            }
            if attn_read_done == ReadState::None {
                self.read(&ffn.read)?;
            }
            let stripe = if ffn.routed.is_some() {
                self.count
            } else {
                self.scratch.dense_rows
            };
            let fuse_dense = ffn.routed.is_none() && self.use_tiles && self.count <= 8;
            let mut dense_read_done = ReadState::None;
            for start in (0..self.count).step_by(stripe) {
                let rows = stripe.min(self.count - start);
                let offset = (4 * D * start) as u64;
                self.q8(
                    &ffn.up,
                    self.scratch.x + offset,
                    self.scratch.temp,
                    [D, height, height],
                    true,
                    rows,
                )?;
                if fuse_dense {
                    debug_assert!(start == 0 && rows == self.count);
                    dense_read_done = self.mat_write(
                        &ffn.down,
                        self.scratch.temp,
                        height,
                        &ffn.write,
                        0,
                        next_read,
                    )?;
                } else if !join_down {
                    self.q8(
                        &ffn.down,
                        self.scratch.temp,
                        b.y.addr() + offset,
                        [height, D, D],
                        false,
                        rows,
                    )?;
                }
            }
            return Ok(dense_read_done);
        }
        Ok(attn_read_done)
    }

    // Tool replies often add just a few dozen tokens. Start any cold
    // transfers before attention, then enqueue both GPU lists before
    // handing the thread to the CPU pool.
    fn stage_short_prompt(&self) -> bool {
        self.count < 128 && self.prefill_rows() > 0
    }

    fn layer(
        &self,
        layer: &mut Block,
        traffic: &mut Traffic,
        read_done: ReadState,
        next_read: Option<NextRead>,
    ) -> Result<ReadState> {
        let b = self.b;
        let mut staged = None;
        let mut input_ready = false;
        if let Some(r) = layer.ffn.as_mut().and_then(|f| f.routed.as_mut()) {
            // Both inputs use the pre-attention residuals. The shortcut
            // can borrow y until the shrink projection consumes it.
            let shortcut = if matches!(read_done, ReadState::Pair | ReadState::Shortcut) {
                input_ready = true;
                b.y.addr()
            } else if self.use_tiles && self.count >= 320 && self.count <= b.safe_y_rows() {
                self.run(
                    "read_pair",
                    self.count,
                    1,
                    &[
                        b.streams.addr(),
                        r.read.coeff.addr(),
                        r.read.norm.addr(),
                        b.y.addr(),
                        layer.read.coeff.addr(),
                        layer.read.norm.addr(),
                        self.scratch.x,
                    ],
                    &[],
                )?;
                input_ready = true;
                b.y.addr()
            } else {
                if read_done == ReadState::None {
                    self.read(&r.read)?;
                }
                self.scratch.x
            };
            if self.count <= 8 && self.use_tiles {
                self.short_route(
                    shortcut,
                    &r.gate,
                    &r.bias,
                    &r.shrink,
                    ShortRoute::Target((read_done == ReadState::Shortcut).then_some(&layer.read)),
                )?;
                b.routed.record(&self.d.stream)?;
                self.tick("routing")?;
            } else {
                let gate = [r.gate.addr(), shortcut, self.scratch.temp];
                if self.count >= 256 && self.use_tiles && r.gate.bf16 {
                    // This path stages the original activations and lossless
                    // BF16 weights in LDS. No global transpose is needed.
                    self.run(
                        "gate_bf16_lds",
                        16,
                        self.count.div_ceil(32),
                        &gate,
                        &[self.count],
                    )?;
                } else if self.count >= 256 && self.use_tiles {
                    // Store the transposed weights and inputs just after
                    // the logits. The shrink projection still needs x.
                    let weights = self.scratch.temp + (4 * 512 * self.count) as u64;
                    let x = weights + (4 * 512 * D) as u64;
                    self.run(
                        "pack_gate",
                        D / 256,
                        128 + self.count.div_ceil(4),
                        &[gate[0], gate[1], weights, x],
                        &[self.count],
                    )?;
                    self.run(
                        "gate8x12",
                        8,
                        self.count.div_ceil(12),
                        &[weights, x, self.scratch.temp],
                        &[self.count],
                    )?;
                } else if self.count >= 8 && self.use_tiles {
                    self.run(
                        if r.gate.bf16 {
                            "gate4x4_bf16"
                        } else {
                            "gate4x4"
                        },
                        16,
                        self.count.div_ceil(4),
                        &gate,
                        &[self.count],
                    )?;
                } else if self.count >= 8 {
                    self.run(
                        if r.gate.bf16 { "gate8_bf16" } else { "gate8" },
                        64,
                        self.count.div_ceil(8),
                        &gate,
                        &[self.count],
                    )?;
                } else {
                    self.run(
                        if r.gate.bf16 { "mat_bf16" } else { "mat32" },
                        64,
                        self.count,
                        &gate,
                        &[D, 512, 512, 0],
                    )?;
                }
                self.run(
                    if self.use_tiles {
                        "routes_wave"
                    } else {
                        "routes"
                    },
                    self.count,
                    1,
                    &[self.scratch.temp, r.bias.addr(), b.routes.addr()],
                    &[],
                )?;
                let copy_all = self.host_share() > 0 && !self.selective_inputs();
                if !copy_all {
                    b.routed.record(&self.d.stream)?;
                }
                self.tick("routing")?;
                self.mat(&r.shrink, shortcut, b.latent.addr(), D, 768)?;
                if copy_all {
                    self.save_inputs()?;
                    b.routed.record(&self.d.stream)?;
                }
            }
            if self.count >= 128 || self.stage_short_prompt() {
                staged = Some(self.stage(r, traffic, None)?);
            }
        }
        // A staged plan has already waited for the shortcut fence. The
        // host reads a private copy of the input and writes a separate
        // mapping. Submit the GPU ranks while the CPU works, then join
        // before merge_host reads the mapping and combine uses all ranks.
        let mut next_ready = ReadState::None;
        let join_down = staged.is_none()
            && self.use_tiles
            && !b.quiet_wait
            && self.count <= SHORT_ROWS
            && layer.ffn.as_ref().is_some_and(|f| f.routed.is_some());
        let overlap = if self.selective_inputs()
            && let Some(plan) = &staged
            && !plan.host.is_empty()
            && let Some(r) = layer.ffn.as_ref().and_then(|f| f.routed.as_ref())
        {
            self.calculate_host(
                &r.bank,
                &plan.host,
                Some(|| {
                    let _ = self.attention_and_shared(layer, false, input_ready, None)?;
                    self.tick("shared_ffn")?;
                    self.dispatch_experts(plan, None)
                }),
            )?;
            self.merge_host(&plan.host)?;
            true
        } else {
            let attn_in_ready = input_ready
                || (layer.ffn.as_ref().and_then(|f| f.routed.as_ref()).is_none()
                    && read_done != ReadState::None);
            next_ready = self.attention_and_shared(layer, join_down, attn_in_ready, next_read)?;
            false
        };
        if let Some(ffn) = &mut layer.ffn {
            if let Some(r) = &mut ffn.routed {
                if !overlap {
                    self.tick("shared_ffn")?;
                }
                let plan = match staged {
                    Some(ready) => ready,
                    None => self.stage(r, traffic, join_down.then_some(&ffn.down))?,
                };
                if !overlap {
                    self.dispatch_experts(&plan, Some(r))?;
                }
                next_ready = self.combine_experts(r, &plan, &ffn.write, next_read)?;
                self.tick("routed_ffn")?;
            } else {
                if !(self.use_tiles && self.count <= 8 && !self.ffn_panels()) {
                    next_ready = self.write_next(&ffn.write, 0, next_read)?;
                }
                self.tick("dense")?;
            }
        }
        Ok(next_ready)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.buf.transfer.sync();
        let _ = self.dev.sync();
    }
}

// The absolute bits of every non-finite f32 are at least the bits of
// positive infinity. A full integer reduction vectorizes on AVX2 and
// avoids one conditional branch per vocabulary entry.
fn all_finite(row: &[f32]) -> bool {
    row.iter()
        .map(|v| v.to_bits() & 0x7fff_ffff)
        .max()
        .unwrap_or(0)
        < f32::INFINITY.to_bits()
}

// A cached workgroup holds 1,024 scores per item. Limit unused registers
// on short histories. For many short queries a smaller workgroup can run
// more rows at once without storing the scores in registers.
fn index_selector(queries: usize, visible: usize) -> &'static str {
    match visible {
        ..=8192 if queries > 64 => "index_bank8",
        0..=4096 => "index_cached4",
        4097..=5120 => "index_cached5",
        5121..=8192 => "index_cached8",
        8193..=12288 => "index_cached12",
        12289..=16384 => "index_cached16",
        16385..=18432 => "index_cached18",
        18433..=24576 => "index_cached24",
        24577..=32768 => "index_cached32",
        32769..=65536 => "index_cached64",
        65537..=98304 => "index_cached96",
        98305..=131072 => "index_cached128",
        _ if queries <= 64 => "index_bank32",
        _ => "index_bank8",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_keeps_live_kv_on_the_gpu() {
        let mut config = Config::default();
        config.check().unwrap();
        config.kv_spill = 1;
        assert_eq!(config.check().is_err(), cfg!(windows));
    }

    #[test]
    fn prefill_defaults_to_fast_and_explicit_choice_takes_precedence() -> Result<()> {
        use Prefill::*;
        assert_eq!(Prefill::resolve(None, None)?, Fast);
        assert_eq!(Prefill::resolve(None, Some("accurate".into()))?, Accurate);
        assert_eq!(
            Prefill::resolve(Some(Accurate), Some("fast".into()))?,
            Accurate
        );
        assert_eq!(Prefill::resolve(Some(Fast), Some("invalid".into()))?, Fast);
        for value in ["", "auto", "fp32", "accurte"] {
            assert!(Prefill::resolve(None, Some(value.into())).is_err());
        }
        Ok(())
    }

    #[test]
    fn full_panel_stores_need_whole_waves() {
        for height in [32, 64, 96, 128, 768, 3072, 4608] {
            for n in [31, 32, 33, 96, 127, 128, 129, 4096, 16360, 16384] {
                let full = panel24(height, n) == "panel24_full";
                assert_eq!(
                    full,
                    n.next_multiple_of(32) == n && height.next_multiple_of(64) == height
                );
            }
        }
    }

    #[test]
    fn scaled_q8_only_applies_to_the_validated_prefill_projections() {
        use Prefill::*;
        assert_eq!(Fast.panel_math(0, 40), PanelMath::Scaled);
        assert_eq!(Fast.panel_math(15, 40), PanelMath::Scaled);
        assert_eq!(Fast.panel_math(16, 40), PanelMath::Rounded);
        assert_eq!(Accurate.panel_math(19, 40), PanelMath::Split);
        assert_eq!(Accurate.panel_math(20, 40), PanelMath::Rounded);
        let early = Fast.panel_math(0, 40);
        for (w, h) in [(D, 768), (768, D), (1536, D), (4096, D)] {
            assert!(!early.scaled_projection(319, w, h));
            assert!(early.scaled_projection(320, w, h));
            assert!(!PanelMath::Split.scaled_projection(4096, w, h));
            assert!(!PanelMath::Rounded.scaled_projection(4096, w, h));
        }
        for (w, h) in [(D, 4096), (D, 512), (D, D), (12288, D)] {
            assert!(!early.scaled_projection(4096, w, h));
        }
    }

    #[test]
    fn only_the_production_build_selects_prompt_arithmetic() -> Result<()> {
        let mut config = Config::default();
        config.resolve_prefill(None)?;
        assert_eq!(config.prefill, (!moeon_hip::FP32).then_some(Prefill::Fast));
        let mut config = Config::default();
        let result = config.resolve_prefill(Some("accurate".into()));
        if moeon_hip::FP32 {
            assert!(result.is_err());
            config.prefill = Some(Prefill::Fast);
            assert!(config.resolve_prefill(None).is_err());
        } else {
            result?;
            assert_eq!(config.prefill, Some(Prefill::Accurate));
        }
        Ok(())
    }

    #[test]
    fn split_panel_stripes_fit_the_shared_workspace() {
        for batch in [320_usize, 512, 2047, 2048, 4096, 16384] {
            let bytes = 2 * 12288 * (D + batch.min(2048).next_multiple_of(96));
            for (width, height) in [
                (D, 3072),
                (D, 9216),
                (D, 4608),
                (D, 1536),
                (1536, D),
                (D, 12288),
                (12288, D),
                (D, 4096),
                (4096, D),
                (D, 768),
                (768, D),
            ] {
                for n in [1, 64, 65, 319, 320, batch - 1, batch] {
                    let (columns, rows) = split_stripes(bytes, width, height, n);
                    assert!(columns > 0 && columns <= height && rows > 0);
                    assert!(columns.is_multiple_of(32) && rows.is_multiple_of(64));
                    assert!(4 * width * (columns + rows) <= bytes);
                    if 4 * width * (height + n.next_multiple_of(64)) <= bytes {
                        assert_eq!(columns, height);
                        assert!(rows >= n);
                    }
                }
            }
        }
    }

    #[test]
    fn vector_stripes_cover_each_row_once() -> Result<()> {
        for n in [1, 7, 8, 511, 512, 513, 1025, 4095, 8192, 16383, 16384] {
            let mut next = 0;
            vector_stripes(n, |start, rows| {
                assert_eq!(next, start);
                assert!(start.is_multiple_of(8) && rows > 0);
                if moeon_hip::FP32 {
                    assert!(rows <= FP32_STRIPE);
                } else {
                    assert_eq!(rows, n);
                }
                next += rows;
                Ok(())
            })?;
            assert_eq!(next, n);
        }
        Ok(())
    }

    #[test]
    fn only_long_prefills_can_delay_resident_work() {
        for waves in 0..=8 {
            assert_eq!(resident_after(8, waves), 0);
            assert_eq!(resident_after(2047, waves), 0);
            assert_eq!(resident_after(4096, waves.min(2)), 0);
            if waves > 2 {
                assert_eq!(resident_after(16360, waves) + 2, waves);
            }
        }
    }

    #[test]
    fn expert_stripes_keep_pairs_together() {
        let limit = 2 * FP32_STRIPE;
        for n in [limit, limit + 1, limit + 3, 5 * limit - 1] {
            for pairs in 0..=n / 2 {
                let mut seen = 0;
                for start in (0..n).step_by(limit) {
                    let rows = limit.min(n - start);
                    let local = pairs_in_stripe(pairs, start, rows);
                    assert!(2 * local <= rows);
                    assert_eq!(seen, pairs.min(start / 2));
                    seen += local;
                }
                assert_eq!(seen, pairs);
            }
        }
    }

    #[test]
    fn cached_index_covers_the_last_visible_key() {
        for queries in [1, 16, 64, 65, 4096] {
            let mut first = 2049;
            for items in [4, 5, 8, 12, 16, 18, 24, 32, 64, 96, 128] {
                let last = 1024 * items;
                let cached = format!("index_cached{items}");
                let name = if queries > 64 && last <= 8192 {
                    "index_bank8"
                } else {
                    &cached
                };
                for visible in [first, last - 1, last] {
                    assert_eq!(index_selector(queries, visible), name);
                }
                first = last + 1;
            }
        }
        assert_eq!(index_selector(64, 131073), "index_bank32");
        assert_eq!(index_selector(65, 131073), "index_bank8");
    }

    #[test]
    fn workspace_slots_never_cross_a_live_buffer_boundary() {
        let mut ws = Workspace::new(4096, &Config::default());
        let base = 1u64 << 32;
        // A partial pair at the beginning stays unused. The second
        // boundary falls inside one pair, so that pair is decode-only.
        let bytes = 5 * PAIR + 128;
        let short = PAIR + 128;
        let shared = 2 * PAIR + 256;
        ws.add(base, bytes, short, shared, shared);
        assert_eq!((ws.shared.len(), ws.short.len()), (2, 2));
        for (n, keep, limit) in [
            (1, 4, short),
            (8, 4, short),
            (9, 2, shared),
            (256, 2, shared),
            (257, 0, bytes),
        ] {
            let mut offsets = ws
                .slots(ws.lending(ws.streams, n, false))
                .into_iter()
                .flatten()
                .map(|p| (p - base) as usize)
                .collect::<Vec<_>>();
            offsets.sort_unstable();
            assert_eq!(offsets.len(), keep);
            assert!(offsets.iter().all(|&p| p >= limit && p + PAIR <= bytes));
            assert!(offsets.windows(2).all(|p| p[0] + PAIR <= p[1]));
            assert_eq!(ws.lending(ws.streams + 1, n, true), Lending::None);
        }
        ws.add(0, short - 1, short, shared, shared);
        assert_eq!((ws.shared.len(), ws.short.len()), (2, 2));
    }

    #[test]
    fn append_slots_cover_only_inactive_tails() {
        let mut ws = Workspace::new(
            1,
            &Config {
                batch: 16384,
                ..Config::default()
            },
        );
        ws.add(0, 6 * PAIR, PAIR, 2 * PAIR, 4 * PAIR);
        for (n, mode, min) in [
            (8, Lending::Decode, 1),
            (9, Lending::Append, 2),
            (256, Lending::Append, 2),
            (257, Lending::Shared, 4),
            (4096, Lending::Shared, 4),
            (4097, Lending::None, 6),
        ] {
            assert_eq!(ws.lending(1, n, true), mode);
            let mut slots = ws
                .slots(mode)
                .into_iter()
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            slots.sort_unstable();
            assert_eq!(
                slots,
                (min..6).map(|p| (p * PAIR) as u64).collect::<Vec<_>>()
            );
            assert_ne!(ws.lending(1, n, false), Lending::Append);
            assert_eq!(ws.lending(2, n, true), Lending::None);
        }
    }

    #[test]
    fn projection_panels_stay_off_loan_when_in_use() {
        for batch in [320, 4096, 4097, 16384] {
            let ws = Workspace::new(
                1,
                &Config {
                    batch,
                    ..Config::default()
                },
            );
            for n in [8, 9, 95, 96, 255, 256, 257, 319, 320, batch] {
                assert!(!ws.lends_panels(ws.lending(2, n, true)));
                for keep_append in [false, true] {
                    let mode = ws.lending(1, n, keep_append);
                    let lent =
                        n <= SHORT_ROWS || (n <= APPEND_ROWS && (batch <= 4096 || keep_append));
                    assert_eq!(ws.lends_panels(mode), lent);
                    assert_eq!(ws.stages_panels(mode, n), lent && n >= 96);
                    assert!(!ws.stages_panels(Lending::None, n));
                    assert!(!ws.stages_panels(Lending::Decode, n));
                }
            }
        }
    }

    #[test]
    fn borrowed_arena_covers_every_phase_at_each_boundary() {
        for (batch, rows) in [(4096, 256), (4097, 4096), (16384, 4096)] {
            let ws = Workspace::new(
                1,
                &Config {
                    batch,
                    context: MAX_CONTEXT,
                    ..Config::default()
                },
            );
            let capacity = Scratch::bytes(batch, MAX_CONTEXT);
            for n in [1, 8, 9, 255, 256, 257, rows, rows + 1, batch] {
                let mode = ws.lending(1, n, true);
                let bytes = ws.arena_bytes(mode, capacity);
                assert!(bytes >= Scratch::bytes(n, MAX_CONTEXT));
                assert!(bytes <= capacity);
                let arena = Scratch::new(1 << 32, bytes, n);
                assert!(arena.mqa.score_words >= MAX_CONTEXT * n.min(SHORT_ROWS));
                assert_eq!(ws.arena_bytes(mode, 8192), 8192);
            }
            assert_eq!(ws.lending(1, rows, true), Lending::Shared);
            assert_eq!(ws.lending(1, rows + 1, true), Lending::None);
        }
    }

    #[test]
    fn score_validation_catches_all_nonfinite_encodings() {
        let mut row = vec![0.; 513];
        row[1] = -f32::MAX;
        row[2] = f32::MAX;
        row[3] = f32::from_bits(1);
        assert!(all_finite(&row));
        for v in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0xff800001),
        ] {
            for i in [0, 7, 91, row.len() - 1] {
                row[i] = v;
                assert!(!all_finite(&row));
                row[i] = 0.;
            }
        }
        assert!(all_finite(&row));
    }
    #[test]
    fn greedy_ties_follow_per_request_mask() {
        let mut row = Box::new([0f32; 66]);
        row[64] = 1021.;
        row[65] = 4.;
        row[2] = 4.;
        row[9] = 4.;
        let scores = Scores::Greedy(row);
        assert_eq!(scores.greedy(true, &[]).unwrap(), 1021);
        assert_eq!(scores.greedy(true, &[2, 9]).unwrap(), 2);
        assert_eq!(scores.greedy(false, &[9, 2]).unwrap(), 9);
        assert_eq!(scores.greedy(true, &[35]).unwrap(), 1021);
        assert!(scores.greedy(false, &[]).is_err());
        assert!(scores.greedy(true, &[64]).is_err());
    }
}
