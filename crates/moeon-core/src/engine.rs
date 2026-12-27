//! One HIP stream per engine. Device resources never cross worker threads.
use crate::{
    gguf::Weights,
    model::*,
    residency::{PAIR, Traffic},
    state::{MAX_CONTEXT, MAX_SEQUENCES, PAGE, State},
    token::Tokenizer,
};
use anyhow::{Context, Result, ensure};
use moeon_hip::{Buffer, Device, Launch};
use std::{path::Path, sync::Arc};

#[derive(Debug, Clone)]
pub struct Config {
    pub batch: usize,
    pub context: usize,
    pub hot: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            batch: 128,
            context: 32768,
            hot: 144,
        }
    }
}
impl Config {
    fn check(&self) -> Result<()> {
        ensure!((1..=512).contains(&self.batch), "batch must be 1..512");
        ensure!(
            (1..=MAX_CONTEXT).contains(&self.context),
            "invalid context length"
        );
        ensure!(self.hot <= 192, "too many resident experts");
        Ok(())
    }
}

pub struct Engine {
    pub(crate) dev: Device,
    model: Model,
    buf: Work,
    config: Config,
    pub tokenizer: Arc<Tokenizer>,
    pub traffic: Traffic,
    pub monitor: crate::thermal::Monitor,
}
struct Work {
    ids: Buffer,
    seq: Buffer,
    pages: Buffer,
    rows: Buffer,
    logit_rows: Buffer,
    streams: Buffer,
    x: Buffer,
    y: Buffer,
    raw: Buffer,
    z: Buffer,
    gate: Buffer,
    alpha: Buffer,
    beta: Buffer,
    heads: Buffer,
    idx: Buffer,
    inq: Buffer,
    query: Buffer,
    proj: Buffer,
    scores: Buffer,
    top: Buffer,
    logits: Buffer,
    router: Buffer,
    latent: Buffer,
    jobs: Buffer,
    weights: Buffer,
    inter: Buffer,
    mixture: Buffer,
    expanded: Buffer,
    cold: Buffer,
}
impl Work {
    fn new(d: &Device, c: &Config) -> Result<Self> {
        let rows = |width| d.allocate(c.batch * width * 4);
        Ok(Self {
            ids: rows(1)?,
            seq: d.allocate(32 * MAX_SEQUENCES)?,
            pages: d.allocate(8 * MAX_SEQUENCES * c.context.div_ceil(PAGE))?,
            rows: rows(2)?,
            logit_rows: d.allocate(4 * MAX_SEQUENCES)?,
            streams: rows(3 * D)?,
            x: rows(D)?,
            y: rows(D)?,
            raw: rows(16896)?,
            z: rows(16896)?,
            gate: rows(1536)?,
            alpha: rows(24)?,
            beta: rows(72)?,
            heads: rows(4096)?,
            idx: rows(128)?,
            inq: rows(D)?,
            query: rows(512)?,
            proj: rows(4)?,
            scores: rows(c.context)?,
            top: rows(2048)?,
            logits: d.allocate(MAX_SEQUENCES * VOCAB * 4)?,
            router: rows(512)?,
            latent: rows(768)?,
            jobs: rows(10 * 6)?,
            weights: rows(10)?,
            inter: rows(10 * 4096)?,
            mixture: rows(10 * 768)?,
            expanded: rows(D)?,
            cold: d.allocate(PAIR * 512)?,
        })
    }
}
impl Engine {
    pub fn open(dir: &Path, config: Config) -> Result<Self> {
        config.check()?;
        let w = Weights::open(dir)?;
        let tokenizer = Arc::new(Tokenizer::from_gguf(&w.meta.tokens)?);
        if let Ok(info) = std::fs::read_to_string("/proc/meminfo")
            && let Some(n) = info
                .lines()
                .find(|s| s.starts_with("MemAvailable:"))
                .and_then(|s| s.split_ascii_whitespace().nth(1))
                .and_then(|n| n.parse::<u64>().ok())
        {
            ensure!(
                n >= 50 * 1024 * 1024,
                "need at least 50 GiB available system RAM for the expert banks"
            );
        }
        let dev = Device::open()?;
        dev.check()?;
        let monitor = crate::thermal::Monitor::new(&dev.info.pci)?;
        let buf = Work::new(&dev, &config)?;
        ensure!(
            dev.free()? > 5 * 1024 * 1024 * 1024 + PAIR * config.hot * 28,
            "insufficient VRAM, reduce the resident expert count"
        );
        let model = Model::load(&dev, &w, config.hot)?;
        dev.sync()?;
        eprintln!(
            "{} experts per routed layer fit in cache, {:.2} GiB VRAM free",
            config.hot,
            dev.free()? as f64 / 1073741824.
        );
        Ok(Self {
            dev,
            model,
            buf,
            config,
            tokenizer,
            traffic: Traffic::default(),
            monitor,
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn state(&self) -> Result<State> {
        State::new(&self.dev)
    }
    pub fn snapshot(&self, s: &State) -> Result<State> {
        s.snapshot(&self.dev)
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
impl Engine {
    /// Run one packed forward pass. Returns logits only for the inputs
    /// requesting a prediction, in the same order as the batch.
    pub fn forward(&mut self, batch: &mut [Input<'_>]) -> Result<Vec<Vec<f32>>> {
        ensure!(
            !batch.is_empty() && batch.len() <= MAX_SEQUENCES,
            "invalid number of sequences"
        );
        let d = &self.dev;
        let b = &self.buf;
        let c = &self.config;
        let mut time = 0;
        let mut inputs = vec![];
        let mut seq = vec![];
        let mut pages = vec![];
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
            s.prepare(d, n, c.context)?;
            let table = b.pages.addr() + (pages.len() * 8) as u64;
            pages.extend(s.page_ids());
            seq.push([
                s.memory.addr(),
                table,
                ((n as u64) << 32) | inputs.len() as u64,
                s.seen as u64,
            ]);
            rows.extend((0..n).map(|pos| [i as u32, pos as u32]));
            inputs.extend_from_slice(item.ids);
            time = time.max(s.seen + n);
            if item.predict {
                last.push((inputs.len() - 1) as u32);
            }
        }
        let count = inputs.len();
        b.ids.write(0, &inputs)?;
        b.rows.write(0, &rows)?;
        b.seq.write(0, &seq)?;
        b.pages.write(0, &pages)?;
        if !last.is_empty() {
            b.logit_rows.write(0, &last)?;
        }
        let pass = Pass {
            d,
            b,
            count,
            seq: batch.len(),
            time,
            capacity: c.context,
        };
        pass.run(
            "embed",
            12,
            count,
            &[self.model.embed.addr(), b.ids.addr(), b.streams.addr()],
            &[],
        )?;
        for (i, block) in self.model.blocks.iter_mut().enumerate() {
            self.monitor.poll(d)?;
            pass.layer(block, &mut self.traffic)
                .with_context(|| format!("running block {i}"))?;
        }
        if !last.is_empty() {
            pass.read(&self.model.head)?;
            pass.run(
                "gather_hidden",
                12,
                last.len(),
                &[b.x.addr(), b.logit_rows.addr(), b.y.addr()],
                &[],
            )?;
            pass.q8(
                &self.model.output,
                b.y.addr(),
                b.logits.addr(),
                [D, VOCAB, VOCAB],
                false,
                last.len(),
            )?;
        }
        d.sync()?;
        let mut predictions = vec![];
        for i in 0..last.len() {
            let mut logits = vec![0f32; VOCAB];
            b.logits.read(4 * VOCAB * i, &mut logits)?;
            ensure!(
                logits.iter().all(|x| x.is_finite()),
                "non-finite output logits"
            );
            predictions.push(logits);
        }
        for item in batch {
            item.state.seen += item.ids.len();
        }
        Ok(predictions)
    }
}

struct Pass<'a> {
    d: &'a Device,
    b: &'a Work,
    count: usize,
    seq: usize,
    time: usize,
    capacity: usize,
}
impl Pass<'_> {
    fn run(&self, key: &'static str, x: usize, y: usize, p: &[u64], n: &[usize]) -> Result<()> {
        let mut values = [0; 12];
        for (out, &v) in values.iter_mut().zip(n) {
            *out = v.try_into()?;
        }
        // SAFETY: this module supplies addresses from typed tensors and the
        // engine workspace. Grids use the bounded batch and sequence sizes.
        unsafe {
            self.d
                .run(key, [x as u32, y as u32, 1], 256, Launch::args(p, &values))
        }
    }
    fn mat(&self, w: &Buffer, x: u64, y: u64, width: usize, height: usize) -> Result<()> {
        self.proj(w, x, y, [width, height, height], false)
    }
    fn proj(&self, w: &Buffer, x: u64, y: u64, shape: [usize; 3], act: bool) -> Result<()> {
        self.q8(w, x, y, shape, act, self.count)
    }
    fn q8(&self, w: &Buffer, x: u64, y: u64, shape: [usize; 3], act: bool, n: usize) -> Result<()> {
        let [width, height, stride] = shape;
        let (key, tile) = match n {
            1 => ("mat8", 1),
            2 => ("pack2", 2),
            3 | 4 => ("pack4", 4),
            _ => ("pack8", 8),
        };
        debug_assert_eq!(w.size(), width * height / 32 * 34);
        self.run(
            key,
            height.div_ceil(8),
            n.div_ceil(tile),
            &[w.addr(), x, y],
            &[width, height, stride, act as usize, n],
        )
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
                self.b.x.addr(),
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
    fn delta(&self, layer: &Block, g: &Gdp) -> Result<()> {
        let b = self.b;
        let x = b.x.addr();
        let stride = 16896;
        for (w, offset, height) in [
            (&layer.q, 0, 3072),
            (&layer.k, 3072, 9216),
            (&layer.v, 12288, 4608),
        ] {
            self.proj(w, x, b.raw.addr() + 4 * offset, [D, height, stride], false)?;
        }
        self.run(
            "causal_filter",
            66,
            self.count,
            &[
                b.seq.addr(),
                b.rows.addr(),
                b.raw.addr(),
                g.conv.addr(),
                b.z.addr(),
            ],
            &[g.index],
        )?;
        self.run(
            "filter_tail",
            66,
            self.seq,
            &[b.seq.addr(), b.raw.addr()],
            &[g.index],
        )?;
        self.run("norm_keys", 12, self.count, &[b.z.addr()], &[])?;
        self.mat(&g.alpha, x, b.alpha.addr(), D, 24)?;
        self.mat(&g.beta, x, b.beta.addr(), D, 72)?;
        self.mat(&g.gate, x, b.gate.addr(), D, 1536)?;
        self.run(
            "delta_params",
            self.count,
            1,
            &[b.alpha.addr(), b.beta.addr(), g.dt.addr(), g.rate.addr()],
            &[],
        )?;
        self.run(
            "delta_state",
            192,
            self.seq,
            &[
                b.seq.addr(),
                b.z.addr(),
                b.alpha.addr(),
                b.beta.addr(),
                b.gate.addr(),
                b.heads.addr(),
            ],
            &[g.index],
        )?;
        self.run(
            "norm_values",
            3,
            self.count,
            &[b.heads.addr(), g.norm.addr()],
            &[],
        )?;
        self.mat(&layer.out, b.heads.addr(), b.y.addr(), 1536, D)
    }
    fn sparse(&self, layer: &Block, m: &Mqa) -> Result<()> {
        let b = self.b;
        let x = b.x.addr();
        self.mat(&layer.q, x, b.raw.addr(), D, 4096)?;
        self.mat(&layer.k, x, b.gate.addr(), D, 256)?;
        self.mat(&layer.v, x, b.z.addr(), D, 256)?;
        self.mat(&m.key, x, b.idx.addr(), D, 128)?;
        self.run(
            "center_index",
            self.count,
            1,
            &[b.idx.addr(), m.kn.addr(), m.kb.addr(), b.idx.addr()],
            &[],
        )?;
        self.run(
            "append_kv",
            self.count,
            1,
            &[
                b.seq.addr(),
                b.rows.addr(),
                b.gate.addr(),
                b.z.addr(),
                b.idx.addr(),
            ],
            &[m.index],
        )?;
        if self.time > 2048 {
            self.run(
                "center_query",
                self.count,
                1,
                &[x, m.qn.addr(), m.qb.addr(), b.inq.addr()],
                &[],
            )?;
            self.mat(&m.query, b.inq.addr(), b.query.addr(), D, 512)?;
            self.mat(&m.proj, x, b.proj.addr(), D, 4)?;
            let grid = self.time.div_ceil(8).min(1024);
            self.run(
                "index_scores",
                grid,
                self.count,
                &[
                    b.seq.addr(),
                    b.rows.addr(),
                    b.query.addr(),
                    b.proj.addr(),
                    b.scores.addr(),
                ],
                &[m.index, grid, self.capacity],
            )?;
            self.run(
                "index_choose",
                self.count,
                1,
                &[b.seq.addr(), b.rows.addr(), b.scores.addr(), b.top.addr()],
                &[self.capacity],
            )?;
        }
        self.run(
            "attend",
            16,
            self.count,
            &[
                b.seq.addr(),
                b.rows.addr(),
                b.raw.addr(),
                b.heads.addr(),
                b.top.addr(),
            ],
            &[m.index],
        )?;
        self.mat(&layer.out, b.heads.addr(), b.y.addr(), 4096, D)
    }
    fn experts(&self, r: &mut Routed, traffic: &mut Traffic) -> Result<()> {
        let b = self.b;
        self.d.sync()?;
        let mut logits = vec![0f32; 512 * self.count];
        b.router.read(0, &mut logits)?;
        let plan = r.bank.plan(self.d, &logits, &r.bias, &b.cold, traffic)?;
        b.jobs.write(0, &plan.jobs)?;
        b.weights.write(0, &plan.weights)?;
        self.run(
            "mx_up",
            512,
            plan.jobs.len(),
            &[b.jobs.addr(), b.latent.addr(), b.inter.addr()],
            &[],
        )?;
        self.run(
            "mx_down",
            96,
            plan.jobs.len(),
            &[b.jobs.addr(), b.inter.addr(), b.mixture.addr()],
            &[],
        )?;
        self.run(
            "combine",
            self.count,
            1,
            &[
                b.mixture.addr(),
                b.weights.addr(),
                r.norm.addr(),
                b.latent.addr(),
            ],
            &[],
        )?;
        self.mat(&r.expand, b.latent.addr(), b.expanded.addr(), 768, D)
    }
    fn layer(&self, layer: &mut Block, traffic: &mut Traffic) -> Result<()> {
        let b = self.b;
        if let Some(r) = layer.ffn.as_ref().and_then(|f| f.routed.as_ref()) {
            // The routed shortcut reads pre-attention streams.
            self.read(&r.read)?;
            self.run(
                "mat32",
                64,
                self.count,
                &[r.gate.addr(), b.x.addr(), b.router.addr()],
                &[D, 512, 512, 0],
            )?;
            self.mat(&r.shrink, b.x.addr(), b.latent.addr(), D, 768)?;
        }
        self.read(&layer.read)?;
        match &layer.attention {
            Attention::Delta(g) => self.delta(layer, g)?,
            Attention::Sparse(m) => self.sparse(layer, m)?,
        }
        self.write(&layer.write, 0)?;
        if let Some(ffn) = &mut layer.ffn {
            self.read(&ffn.read)?;
            let height = if ffn.routed.is_some() { 4096 } else { 12288 };
            self.proj(&ffn.up, b.x.addr(), b.z.addr(), [D, height, height], true)?;
            self.mat(&ffn.down, b.z.addr(), b.y.addr(), height, D)?;
            let routed = if let Some(r) = &mut ffn.routed {
                self.experts(r, traffic)?;
                b.expanded.addr()
            } else {
                0
            };
            self.write(&ffn.write, routed)?;
        }
        Ok(())
    }
}
