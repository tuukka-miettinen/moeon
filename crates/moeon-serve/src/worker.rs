mod history;
use crate::{
    decode::Decoder,
    prompt::{Prompt, render_with_images},
};
use anyhow::{Context, Result, ensure};
use history::History;
use moeon_cache::{Boundary, Lookup, boundaries};
use moeon_core::{
    engine::{BetweenLayers, Engine, Input, MAX_PROPOSALS, Scores, Trial},
    state::{MAX_SEQUENCES, PAGE, PAGE_BYTES_WITH_DRAFT, STATE_BYTES, State},
    token::{END_RESULT, END_TOOLS, INST, Tokenizer},
};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{OwnedSemaphorePermit, mpsc};

pub enum Packet {
    Delta(Value),
    Done {
        message: Value,
        finish: &'static str,
        usage: Value,
        timings: Value,
    },
    Error(String),
}

// Each conversation can require a private copy of its last partial
// page and a new partial page. Round up the payload with all nine KV
// layers to 3 MiB for FP16 or 6 MiB for FP32. Only decode adds proposals.
fn page_growth(batch: usize, pending: usize, lanes: usize, decode: bool) -> usize {
    let extra = if decode { MAX_PROPOSALS } else { 0 };
    let rows = batch.min(pending + extra);
    (rows.div_ceil(PAGE) + 2 * lanes) * PAGE_BYTES_WITH_DRAFT.next_multiple_of(1 << 20)
}

// The original 384 MiB reserve included one 242 MiB verification bank.
// Keep the remaining margin even after that bank has been allocated.
fn verification_floor(model: &Engine) -> usize {
    (384 << 20) - MAX_PROPOSALS * STATE_BYTES + model.verification_growth()
}

// A verification batch has one pending input per decoder. With two
// to four agents, split the remaining short rows evenly so the next
// tool call can reuse the experts in the prefill buffers.
fn tool_limit(lanes: usize, ordinary: usize) -> usize {
    match lanes {
        1 => 7,
        2..=4 => ordinary.min((8 - lanes) / lanes),
        _ => ordinary,
    }
}

fn adaptive_enabled() -> bool {
    std::env::var("MOEON_MTP_ADAPTIVE").as_deref() == Ok("1")
}

// Extra verification rows amortize the weight reads of a single decoder.
// Several independent streams already share those reads. MTP proposals
// then increase expert transfers for too few additional accepted tokens.
fn draft_limit(override_depth: Option<usize>, lanes: usize) -> usize {
    override_depth.unwrap_or(match lanes {
        1 => 2,
        2 => 1,
        _ => 0,
    })
}

const SHARED_MIN: usize = 192;
// Different checkpoint schedules usually need a separate tail batch.
const BRANCH_MIN: usize = 2048;

// Keep a short window open for simultaneous appends, including
// requests whose peers have yet to finish parsing the HTTP body.
// An exact hit or a small edit cannot share a stretch of this size.
fn brief_resume(cached: usize, total: usize) -> bool {
    cached > 0 && total - cached <= SHARED_MIN
}

// Time spent restoring the prefix counts towards both deadlines.
fn gather_delay(
    slots: usize,
    ready: usize,
    in_flight: usize,
    elapsed: Duration,
    brief: bool,
) -> Duration {
    if ready >= slots || (brief && in_flight <= ready) {
        return Duration::ZERO;
    }
    let limit_us = if in_flight > ready { 5000 } else { 1500 };
    Duration::from_micros(limit_us)
        .saturating_sub(elapsed)
        .min(Duration::from_micros(300))
}

pub struct Job {
    prompt: Prompt,
    decoder: Decoder,
    limit: usize,
    priority: i32,
    sink: mpsc::Sender<Packet>,
    submitted: Instant,
    stream: bool,
    lookup: bool,
    gpu_only: bool,
    mtp_depth: Option<usize>,
    adaptive: bool,
    permit: OwnedSemaphorePermit,
}
impl Job {
    pub fn parse(
        b: &Value,
        id: u64,
        server: &crate::Shared,
        tx: mpsc::Sender<Packet>,
        permit: OwnedSemaphorePermit,
    ) -> Result<Self> {
        ensure!(
            b["model"].is_null() || b["model"] == "nemochonk",
            "unknown model"
        );
        ensure!(b["n"].is_null() || b["n"] == 1, "only n=1 is supported");
        ensure!(
            b["response_format"].is_null() || b["response_format"]["type"] == "text",
            "only text responses and function calling are supported"
        );
        let sampler = crate::sample::Sampler::parse(b)?;
        let images = crate::image::collect(b, server.album.as_deref())?;
        let codec = &server.tok;
        let limit = server.context;
        let p = render_with_images(
            b,
            codec,
            &mut server.text.lock().unwrap(),
            images,
            server.vibe.as_deref(),
            &sampler,
        )?;
        ensure!(
            p.ids.len() < limit,
            "{} prompt tokens exceed the context window of {limit}",
            p.ids.len()
        );
        let remaining = limit - p.ids.len();
        let wanted = if !b["max_completion_tokens"].is_null() {
            &b["max_completion_tokens"]
        } else {
            &b["max_tokens"]
        };
        let max = if wanted.is_null() {
            remaining.min(8192)
        } else {
            wanted
                .as_u64()
                .context("max_tokens must be a positive integer")? as usize
        };
        ensure!(max > 0, "max_tokens must be positive");
        let priority = b["priority"].as_i64().unwrap_or(0).clamp(-100, 100) as i32;
        let can_adapt = sampler.can_adapt();
        let gpu_only = sampler.gpu_only();
        let decoder = Decoder::new(b, &p, codec, id, sampler)?;
        let speculate = b["moeon_speculation"] != false;
        let mtp_depth = if !speculate {
            Some(0)
        } else if b["moeon_mtp_depth"].is_null() {
            None
        } else {
            Some(
                b["moeon_mtp_depth"]
                    .as_u64()
                    .filter(|n| *n <= 4)
                    .context("moeon_mtp_depth must be 0..4")? as usize,
            )
        };
        // A non-greedy draft can change which experts run on the CPU.
        // Keep the fixed limit for hybrid sampling, where a rounding
        // difference can move a draw across a nucleus threshold.
        let adaptive = mtp_depth.is_none() && can_adapt && adaptive_enabled();
        Ok(Self {
            adaptive,
            prompt: p,
            // Keep explicitly seeded sampling on one expert implementation.
            gpu_only,
            decoder,
            limit: max.min(remaining),
            priority,
            sink: tx,
            submitted: Instant::now(),
            stream: b["stream"] == true,
            mtp_depth,
            lookup: speculate
                && b["moeon_lookup"] != false
                && std::env::var("MOEON_LOOKUP").as_deref() != Ok("0"),
            permit,
        })
    }
    /// A permit is held during tokenization as well as inference.
    /// On an idle server we can see a second prompt being prepared
    /// before the channel has received it. Never wait for a full batch.
    fn gather(&self, rx: &mpsc::Receiver<Job>, slots: usize, admitted: usize, brief: bool) {
        let capacity = rx.max_capacity();
        loop {
            let in_flight = capacity.saturating_sub(self.permit.semaphore().available_permits());
            let ready = admitted + rx.len();
            let wait = gather_delay(slots, ready, in_flight, self.submitted.elapsed(), brief);
            if wait.is_zero() {
                break;
            }
            std::thread::sleep(wait);
        }
    }

    fn error(&self, msg: &str) {
        let _ = self.sink.try_send(Packet::Error(msg.to_owned()));
    }
}
/// Each reply has a single writer on the model thread. The receiver can
/// only free slots. Reserve the last slot for Done or an explicit error
/// so a stalled local client never blocks the other conversations.
pub(crate) fn send_delta(sink: &mpsc::Sender<Packet>, delta: Value) -> Result<()> {
    ensure!(
        sink.capacity() > 1,
        "stream consumer fell behind, response interrupted"
    );
    sink.try_send(Packet::Delta(delta))
        .map_err(|_| anyhow::anyhow!("stream consumer disconnected"))
}

struct Lane {
    job: Job,
    started: Instant,
    // Cooling is engine-wide. Subtract snapshots at admission, first
    // token and finish so overlapping requests each see their own wait.
    paused_at_start: Duration,
    first: Option<(Instant, Duration)>,
    state: State,
    input_len: usize,
    cache_hit: usize,
    shared: usize,
    decode_passes: usize,
    spec: Speculation,
    marks: Vec<(usize, Boundary)>,
    lookup: Option<Lookup>,
    rejections: u8,
    done: bool,
}
impl Lane {
    fn status(&self) -> Value {
        json!({"priority":self.job.priority,"generated":self.job.decoder.count,
            "processed":self.state.len(),"prompt":self.input_len,"cached":self.cache_hit, "shared":self.shared})
    }

    fn emit(&self, delta: Option<Value>) -> Result<()> {
        if self.job.stream
            && let Some(v) = delta
        {
            send_delta(&self.job.sink, v)?;
        }
        Ok(())
    }
    fn advance(
        &mut self,
        tokenizer: &Tokenizer,
        logits: &Scores,
        trial: Option<&Trial<'_>>,
        row: usize,
        paused: Duration,
    ) -> Result<()> {
        // A verified run can yield multiple tokens from a single target
        // pass. An ordinary decode pass supplies just row zero. Exclude
        // the first token, which comes from prefill or a cache hit.
        if row == 0 && self.first.is_some() {
            self.decode_passes += 1;
        }
        let token = self.job.decoder.sample(logits, trial.map(|t| (t, row)))?;
        self.job.prompt.push(token);
        let chunk = self.job.decoder.accept(token, tokenizer)?;
        self.emit(chunk)?;
        self.first.get_or_insert_with(|| (Instant::now(), paused));
        if self.job.decoder.count >= self.job.limit {
            let last = self.job.decoder.cap();
            self.emit(last)?;
        }
        if let Some(finish) = self.job.decoder.finish {
            let end = Instant::now();
            let (first, paused_at_first) = self.first.unwrap();
            let ms = |b: Instant, a: Instant| b.duration_since(a).as_secs_f64() * 1000.;
            let n = self.job.decoder.count;
            debug_assert_eq!(n, 1 + self.decode_passes + self.spec.accepted as usize);
            let mut usage = json!({"prompt_tokens":self.input_len,"completion_tokens":n,
                "total_tokens":self.input_len+n,"prompt_tokens_details":{"cached_tokens":self.cache_hit},
                "completion_tokens_details":{"reasoning_tokens":self.job.decoder.reason_count}});
            if !self.job.prompt.images.is_empty() {
                let rows: usize = self
                    .job
                    .prompt
                    .images
                    .iter()
                    .map(|p| p.picture.tokens + 1)
                    .sum();
                usage["prompt_tokens_details"]["image_tokens"] = rows.into();
            }
            let timings = json!({"prompt_n":self.input_len-self.cache_hit,"cache_n":self.cache_hit,"predicted_n":n,
                "shared_n":self.shared,"decode_passes":self.decode_passes,"speculation":self.spec,
                "prompt_ms":ms(first,self.started),"predicted_ms":ms(end,first),
                "prompt_pause_ms":(paused_at_first-self.paused_at_start).as_secs_f64()*1000.,
                "predicted_pause_ms":(paused-paused_at_first).as_secs_f64()*1000.,
                "queue_ms":ms(self.started,self.job.submitted),"cached_text_n":self.job.prompt.reused_text_tokens});
            let _ = self.job.sink.try_send(Packet::Done {
                message: self.job.decoder.message(),
                finish,
                usage,
                timings,
            });
            self.done = true;
        }
        Ok(())
    }
}
/// Only entirely cached or already shared histories are candidates.
/// Independent passes may have taken different arithmetic paths.
#[derive(Clone, Copy)]
struct Branch<'a> {
    ids: &'a [u32],
    marks: &'a [(usize, Boundary)],
    pos: usize,
    priority: i32,
    gpu_only: bool,
}

impl Lane {
    fn branch(&self) -> Option<Branch<'_>> {
        let pos = self.state.len();
        if self.first.is_some() || pos != self.cache_hit + self.shared {
            return None;
        }
        // The text stream uses the same placeholder for every picture.
        // Match against the cache key so sharing stops before the first
        // embedding of a different image or a different resolution.
        Some(Branch {
            ids: self.job.prompt.cache_key(),
            marks: &self.marks,
            pos,
            priority: self.job.priority,
            gpu_only: self.job.gpu_only,
        })
    }
}

/// Keep each request's last row for its own prediction. For short
/// matches, copying a 30 MiB recurrent state can cost more than batching.
fn shared_rows<'a>(
    mut branches: impl ExactSizeIterator<Item = Option<Branch<'a>>>,
    limit: usize,
) -> usize {
    if branches.len() < 2 {
        return 0;
    }
    let Some(Some(head)) = branches.next() else {
        return 0;
    };
    let pos = head.pos;
    let mut end = (pos + limit).min(head.ids.len().saturating_sub(1));
    for peer in branches {
        let Some(peer) = peer else {
            return 0;
        };
        if peer.pos != pos
            || peer.priority != head.priority
            || peer.gpu_only != head.gpu_only
            || head.ids[..pos] != peer.ids[..pos]
        {
            return 0;
        }
        end = end.min(peer.ids.len().saturating_sub(1));
        if end < pos + SHARED_MIN {
            return 0;
        }
        if let Some(i) = head.ids[pos..end]
            .iter()
            .zip(&peer.ids[pos..end])
            .position(|(a, b)| a != b)
        {
            end = pos + i;
        }
        if end < pos + SHARED_MIN {
            return 0;
        }
        // The leader saves its own checkpoints, including those a peer
        // does not request. Stop before any checkpoint the peer alone
        // needs. Splitting a short prefix to do so costs more than it saves.
        if !head
            .marks
            .iter()
            .take_while(|m| m.0 <= end)
            .eq(peer.marks.iter().take_while(|m| m.0 <= end))
        {
            for mark in peer.marks {
                if mark.0 > end {
                    break;
                }
                if !head.marks.contains(mark) {
                    end = mark.0.saturating_sub(1);
                    break;
                }
            }
            if end < pos + BRANCH_MIN {
                return 0;
            }
        }
    }
    end - pos
}

// Group only branches that can share a full stretch. A decoder, an
// image or a different conversation still gets its own batch row.
// leaders[i] is i for standalone requests and for the first copy of
// each stretch. All dependent lanes keep their original queue slots.
struct Branches {
    leaders: [usize; MAX_SEQUENCES],
    limits: [usize; MAX_SEQUENCES],
}
impl Branches {
    fn new(budget: usize) -> Self {
        Self {
            leaders: std::array::from_fn(|i| i),
            limits: [budget; MAX_SEQUENCES],
        }
    }

    fn group(&mut self, requests: &[Option<Branch<'_>>]) {
        for (i, &head) in requests.iter().enumerate() {
            if head.is_none() || self.leaders[i] != i {
                continue;
            }
            for (j, &peer) in requests.iter().enumerate().skip(i + 1) {
                if self.leaders[j] == j && peer.is_some() {
                    let rows = shared_rows([head, peer].into_iter(), self.limits[i]);
                    if rows > 0 {
                        self.leaders[j] = i;
                        self.limits[i] = rows;
                    }
                }
            }
        }
    }
}

struct Saved {
    gpu_only: bool,
    state: State,
    logits: Option<Scores>,
}
impl Saved {
    fn shared_bytes(&self, seen: &mut std::collections::HashSet<u64>) -> usize {
        self.state
            .allocations()
            .filter_map(|(base, bytes)| (!seen.insert(base)).then_some(bytes))
            .sum()
    }

    fn size(&self) -> usize {
        self.state.retained_bytes() + self.logits.as_ref().map_or(0, Scores::bytes)
    }

    fn archive_size(&self) -> usize {
        self.state.bytes() + self.logits.as_ref().map_or(0, Scores::bytes)
    }
}
pub type Status = Arc<Mutex<Value>>;
#[derive(Default, serde::Serialize)]
struct Speculation {
    passes: u64,
    proposed: u64,
    accepted: u64,
    mtp_proposed: u64,
    mtp_accepted: u64,
}
impl Speculation {
    fn offer(&mut self, count: usize, neural: bool) {
        self.proposed += count as u64;
        if neural {
            self.mtp_proposed += count as u64;
        }
    }

    fn accept(&mut self, neural: bool) {
        self.accepted += 1;
        if neural {
            self.mtp_accepted += 1;
        }
    }
}
pub struct Worker {
    model: Engine,
    queue: Queue,
}
struct Queue {
    spec: Speculation,
    held: Vec<Value>,
    turns: usize,
    cooperative: bool,
    active: Vec<Lane>,
    pending: Vec<Job>,
    cache: History,
    status: Status,
    slots: usize,
    steps: u64,
    max_packed: usize,
    hits: usize,
    captures: usize,
    admissions: usize,
    image_projections: usize,
}
impl Worker {
    pub fn new(
        model: Engine,
        slots: usize,
        cache_bytes: usize,
        host_bytes: usize,
        status: Status,
    ) -> Self {
        Self {
            model,
            queue: Queue {
                spec: Speculation::default(),
                held: vec![],
                turns: 0,
                cooperative: std::env::var("MOEON_INTERLEAVE").as_deref() != Ok("0"),
                active: vec![],
                pending: vec![],
                cache: History::new(cache_bytes, host_bytes),
                status,
                slots,
                steps: 0,
                max_packed: 0,
                hits: 0,
                captures: 0,
                admissions: 0,
                image_projections: 0,
            },
        }
    }
    pub fn run(mut self, rx: mpsc::Receiver<Job>, profile: Option<&std::path::Path>) -> Result<()> {
        self.queue.run(&mut self.model, rx, profile)
    }
}
impl Queue {
    fn publish(&self, model: &Engine) {
        let n = self.active.len() + self.held.len();
        let (host_entries, host_bytes) = self.cache.ram_usage();
        let (permanent, borrowed) = model.expert_slots();
        let (pinned, written) = model.kv_spill_bytes();
        let (small, bulk) = model.cpu_workers();
        let (rows, long_rows) = model.cpu_prefill_limits();
        let mut s = json!({"active":n,"queued":self.pending.len(),"running":n,
            "precision_profile":model.precision_profile(),
            "cpu_workers":small,"bulk_cpu_workers":bulk,
            "cpu_pacing":model.monitor.cpu_pacing(),"gpu_pacing":model.monitor.gpu_pacing(),
            "prefill_cpu_rows":rows,"long_prefill_cpu_rows":long_rows,
            "busy_cache":model.busy_cache_enabled(),
            "expert_bytes":model.traffic.expert_bytes(),
            "resident_limit":permanent / 28,"vram_experts":permanent,"workspace_experts":borrowed,
            "interleaved_steps":self.turns,"suspended":self.held.len(),
            "decoding":self.active.iter().filter(|l|l.first.is_some()).count(),
            "max_packed":self.max_packed,"slots":self.slots,"passes":self.steps,
            "prefix_cache_bytes":self.cache.gpu.bytes(),"prefix_entries":self.cache.gpu.len(),
            "host_prefix_bytes":host_bytes,"host_prefix_entries":host_entries,"host_prefix_hits":self.cache.restored,"host_prefix_stores":self.cache.stored,
            "prefix_hits":self.hits,"prefix_captures":self.captures,"requests":self.admissions,"speculation":self.spec,"mtp":model.has_draft(),"mtp_vocab":model.draft_vocabulary(),"mtp_adaptive":adaptive_enabled(),"traffic":model.traffic,
            "fan_rpm":model.monitor.rpm,"peak_fan_rpm":model.monitor.peak_rpm,"sensors":model.monitor.sensors(),"cpu_sensor":model.monitor.cpu,"thermal_pause_s":model.monitor.paused.as_secs_f64(),
            "sessions":self.active.iter().map(Lane::status).chain(self.held.iter().cloned()).collect::<Vec<_>>()});
        s["thermal_pause_by_trigger_s"] = json!(model.monitor.pause_seconds);
        s["vision"] = model.image_format().is_some().into();
        s["image_projections"] = self.image_projections.into();
        s["kv_spill_gib"] = model.config().kv_spill.into();
        s["kv_window"] = model.config().kv_window.into();
        s["kv_spill_bytes"] = pinned.into();
        s["kv_spill_written_bytes"] = written.into();
        s["kv_index_bytes"] = model.kv_index_bytes().into();
        s["kv_staged_bytes"] = model.kv_staged_bytes().into();
        *self.status.lock().unwrap() = s;
    }
    fn admit(&mut self, model: &mut Engine, mut job: Job) -> Result<()> {
        // Make room for a private recurrent state and at least one
        // attention page, even when every other slot is already full.
        let admission = STATE_BYTES + (160 << 20);
        if !model.reserve(admission)? {
            self.cache.gpu.clear();
            ensure!(
                model.free()? >= admission,
                "no memory for another conversation"
            );
        }
        let started = Instant::now();
        let paused_at_start = model.monitor.paused;
        job.gpu_only |= !model.has_cpu_workers();
        let p = &job.prompt;
        let input_len = p.ids.len();
        let mut marks = if self.cache.enabled() {
            boundaries(&p.ids, END_TOOLS, END_RESULT, INST)
        } else {
            Vec::new()
        };
        let (state, cache_hit, logits) = self.cache.start(model, p.cache_key(), job.gpu_only)?;
        self.hits += usize::from(cache_hit > 0);
        marks.retain(|(n, _)| *n > cache_hit);
        self.admissions += 1;
        let lookup = job.lookup.then(|| {
            let mut cache = Lookup::new(input_len);
            for s in &p.sources {
                cache.source(s)
            }
            cache
        });
        let mut lane = Lane {
            lookup,
            rejections: 0,
            state,
            job,
            cache_hit,
            shared: 0,
            decode_passes: 0,
            spec: Speculation::default(),
            marks,
            input_len,
            started,
            paused_at_start,
            first: None,
            done: false,
        };
        if let Some(logits) = logits {
            lane.advance(&model.tokenizer, &logits, None, 0, model.monitor.paused)?;
        }
        self.active.push(lane);
        Ok(())
    }
    fn reap(&mut self, model: &Engine) {
        let mut i = 0;
        while i < self.active.len() {
            let lane = &self.active[i];
            if !lane.done && !lane.job.sink.is_closed() {
                i += 1;
                continue;
            }
            let lane = self.active.swap_remove(i);
            let n = lane.state.len();
            if n > lane.input_len && lane.job.decoder.finish.is_some() {
                let saved = Saved {
                    gpu_only: lane.job.gpu_only,
                    state: lane.state,
                    logits: None,
                };
                self.cache.remember(
                    model,
                    &lane.job.prompt.cache_key()[..n],
                    Boundary::Tail,
                    saved,
                );
            }
        }
        self.pending.retain(|j| !j.sink.is_closed());
    }

    /// Speculation is restricted to decode passes. A fresh prompt gets
    /// the prefill budget so its first token never waits for a draft.
    fn speculate(&mut self, model: &mut Engine) -> Result<bool> {
        let n = self.active.len();
        let spare = (model.config().batch - n).min(MAX_PROPOSALS);
        if spare == 0 || model.free()? < verification_floor(model) {
            return Ok(false);
        }
        let mut order = (0..n).collect::<Vec<_>>();
        let first = self.steps as usize % n;
        order.sort_by_key(|&i| {
            (
                std::cmp::Reverse(self.active[i].job.priority),
                (i + n - first) % n,
            )
        });
        let adaptive = n == 1 && self.active[0].job.adaptive;
        let mut budget = spare;
        let mut inputs = vec![vec![]; n];
        let mut use_draft = vec![0usize; n];
        for i in order {
            let lane = &mut self.active[i];
            let j = &lane.job;
            let ids = &j.prompt.ids;
            debug_assert_eq!(ids.len(), lane.state.len() + 1);
            inputs[i].push(*ids.last().unwrap());
            // Escaped file contents can supply long runs of argument
            // tokens. Seeded sampling fixes the expert path on the GPU.
            // Keep the existing schedule for hybrid sampling.
            let writing_source = n == 1
                && (j.decoder.greedy() || (j.gpu_only && j.mtp_depth.is_none()))
                && j.decoder.in_arguments()
                && !j.prompt.sources.is_empty()
                && j.mtp_depth != Some(0)
                && model.has_draft();
            let ordinary = if writing_source { 7 } else { 6 };
            let with_args = n <= 4
                && (n == 1 || j.decoder.greedy())
                && j.mtp_depth.is_none()
                && lane.lookup.is_some()
                && j.decoder.tool_draft();
            let limit = if with_args {
                tool_limit(n, ordinary)
            } else {
                ordinary
            };
            let cap = budget
                .min(spare.div_ceil(n))
                // One pending row plus seven proposals fits the eight-row
                // decode kernels.
                .min(limit)
                .min((j.limit - j.decoder.count).saturating_sub(1));
            if cap == 0 {
                continue;
            }
            let mut candidates = vec![];
            if let Some(index) = &mut lane.lookup {
                candidates = j.decoder.tool_suffix(cap, with_args);
                if candidates.is_empty() && n == 1 && with_args {
                    candidates = j.decoder.next_key(&model.tokenizer, cap);
                }
                if candidates.is_empty() {
                    if writing_source {
                        // Quotes and punctuation repeat often in JSON. Give
                        // short matches to the neural draft, then lengthen
                        // copies as the matching file span grows.
                        let (matched, span) = index.file_continuation(ids, cap, 5);
                        let take = if matched >= 8 {
                            span.len()
                        } else {
                            span.len().min(4)
                        };
                        candidates.extend_from_slice(&span[..take]);
                    } else {
                        let min = if lane.rejections >= 2 { 7 } else { 4 };
                        candidates = index.suggest(ids, cap, min);
                    }
                }
            }
            let limit = if adaptive {
                4
            } else {
                draft_limit(j.mtp_depth, n)
            };
            if candidates.is_empty() && limit > 0 && model.has_draft() {
                use_draft[i] = cap.min(limit);
                budget -= use_draft[i];
            } else {
                budget -= candidates.len();
                inputs[i].extend(candidates);
            }
        }
        // Use the neural prediction layer for lanes without a copy.
        // Draft steps share vocabulary weights across all selected lanes.
        let depth = use_draft.iter().copied().max().unwrap_or(0);
        if depth > 0 {
            let mut active = self
                .active
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| use_draft[*i] > 0)
                .map(|(i, lane)| Input {
                    state: &mut lane.state,
                    ids: &inputs[i][..1],
                    predict: false,
                })
                .collect::<Vec<_>>();
            // Avoid writing speculative keys beyond a shorter lane's
            // remaining window even when a peer allows a deeper guess.
            let common = active
                .iter()
                .fold(depth, |d, l| d.min(model.config().context - l.state.len()));
            let proposed = if adaptive {
                model.propose_adaptive(&mut active, common)?
            } else {
                model.propose(&mut active, common)?
            };
            for ((i, &count), row) in use_draft
                .iter()
                .enumerate()
                .filter(|(_, count)| **count > 0)
                .zip(proposed)
            {
                let keep = count.min(row.len());
                budget += count - keep;
                inputs[i].extend_from_slice(&row[..keep]);
            }
        }
        // A trial retains its dense logits until commit. Tool-name masks
        // can recover a single row on demand, even after a proposed CALL.
        let greedy = self.active.iter().all(|l| l.job.decoder.greedy());
        let window = self.active.iter().try_fold(0_f32, |offset, l| {
            Some(offset.min(l.job.decoder.sample_window()?))
        });
        // Sampled decoders can use bounded logits even when no draft
        // was requested or no lookup matched. Such a pass has exactly
        // one pending token per lane and no verification statistics.
        let proposed = budget < spare;
        if !proposed && window.is_none() {
            return Ok(false);
        }
        let tok = model.tokenizer.clone();
        let mut batch = self
            .active
            .iter_mut()
            .zip(&inputs)
            .map(|(l, ids)| Input {
                state: &mut l.state,
                ids,
                predict: true,
            })
            .collect::<Vec<_>>();
        let trials = if let Some(offset) = window {
            model.verify_filtered(&mut batch, offset)?
        } else {
            model.verify_scores(&mut batch, greedy)?
        };
        // The global counter counts each verification batch once. A
        // request only counts batches that verified its own proposals.
        self.spec.passes += u64::from(proposed);
        self.steps += 1;
        self.max_packed = self.max_packed.max(n);
        for (((lane, trial), ids), neural) in self
            .active
            .iter_mut()
            .zip(trials)
            .zip(inputs)
            .zip(use_draft)
        {
            let mtp = neural > 0;
            if ids.len() > 1 {
                lane.spec.passes += 1;
                lane.spec.offer(ids.len() - 1, mtp);
                self.spec.offer(ids.len() - 1, mtp);
            }
            let mut keep = 0;
            for (row, logits) in trial.logits.iter().enumerate() {
                keep = row + 1;
                // Draw only from the ordinary target distribution. On a
                // disagreement the freshly sampled token becomes pending.
                if let Err(e) = lane.advance(&tok, logits, Some(&trial), row, trial.thermal_pause) {
                    lane.job.error(&e.to_string());
                    lane.done = true;
                    break;
                }
                if lane.done || lane.job.sink.is_closed() {
                    break;
                }
                let Some(&guess) = ids.get(row + 1) else {
                    break;
                };
                if lane.job.prompt.ids.last() != Some(&guess) {
                    if row == 0 && neural == 0 {
                        lane.rejections = lane.rejections.saturating_add(1);
                    }
                    break;
                }
                self.spec.accept(mtp);
                lane.spec.accept(mtp);
                if !mtp {
                    lane.rejections = 0;
                }
            }
            trial.commit(&mut lane.state, keep)?;
        }
        Ok(true)
    }

    fn poll(&mut self, rx: &mut mpsc::Receiver<Job>) {
        while let Ok(j) = rx.try_recv() {
            self.pending.push(j);
        }
        // Completed lanes were already reaped after their last step.
        // During a prefill window we can only see cancellations here.
        self.active.retain(|l| !l.job.sink.is_closed());
        self.pending.retain(|j| !j.sink.is_closed());
        self.pending
            .sort_by_key(|j| (std::cmp::Reverse(j.priority), j.submitted));
    }
    fn room(&self) -> bool {
        self.active.len() + self.held.len() < self.slots
    }
    fn next_short(&self) -> Option<usize> {
        self.pending.iter().position(|j| {
            // The outer scheduler handles cold pictures. A nested window
            // may revisit a projected picture but cannot borrow an in-flight
            // projection of the same image.
            if !j.prompt.images.iter().all(|p| p.ready(0)) {
                return false;
            }
            let ids = j.prompt.cache_key();
            ids.len() < LONG_INPUT || ids.len() - self.cache.matched(ids, j.gpu_only) < LONG_INPUT
        })
    }
    fn admit_jobs(&mut self, model: &mut Engine, short: bool) {
        while self.room() && !self.pending.is_empty() {
            let i = if short {
                let Some(i) = self.next_short() else {
                    break;
                };
                i
            } else {
                0
            };
            let job = self.pending.remove(i);
            let tx = job.sink.clone();
            if let Err(e) = self.admit(model, job) {
                let _ = tx.try_send(Packet::Error(e.to_string()));
            }
        }
        self.reap(model);
    }
    fn project_images(&mut self, model: &mut Engine, rx: &mut mpsc::Receiver<Job>) -> Result<()> {
        if !self.active.iter().any(|lane| {
            lane.first.is_none()
                && lane
                    .job
                    .prompt
                    .images
                    .iter()
                    .any(|p| !p.ready(lane.cache_hit))
        }) {
            return Ok(());
        }
        // Park image and long text prompts together. Existing decoders
        // and short text requests can use the gaps between image layers.
        let mut prompts = self
            .active
            .extract_if(.., |l| {
                l.first.is_none()
                    && (!l.job.prompt.images.is_empty()
                        || l.input_len - l.state.len() >= LONG_INPUT)
            })
            .collect::<Vec<_>>();
        let cooperate = self.cooperative && self.slots > 1;
        self.held = prompts.iter().map(Lane::status).collect();
        self.publish(model);
        let mut window = Window::new(self, rx);
        let mut result = Ok(());
        'prompts: for lane in &mut prompts {
            for group in crate::image::pending(&lane.job.prompt.images, lane.cache_hit) {
                if lane.job.sink.is_closed() {
                    lane.done = true;
                    break;
                }
                let hook = cooperate.then_some(&mut window as &mut dyn BetweenLayers);
                match crate::image::prepare(model, &group, hook) {
                    Ok(()) => window.queue.image_projections += group.len(),
                    Err(e) if window.failed => {
                        result = Err(e);
                        break 'prompts;
                    }
                    Err(e) => {
                        lane.job.error(&e.to_string());
                        lane.done = true;
                        break;
                    }
                }
            }
        }
        self.held.clear();
        self.active.extend(
            prompts
                .into_iter()
                .filter(|l| !l.done && !l.job.sink.is_closed()),
        );
        result
    }
    fn advance_jobs(&mut self, model: &mut Engine, rx: &mut mpsc::Receiver<Job>) -> Result<()> {
        self.project_images(model, rx)?;
        self.publish(model);
        if !self.active.is_empty() {
            self.step(model, Some(rx))?;
            self.reap(model);
            if self.active.is_empty() {
                self.publish(model);
            }
        }
        Ok(())
    }
    fn step(&mut self, model: &mut Engine, rx: Option<&mut mpsc::Receiver<Job>>) -> Result<()> {
        if self.active.iter().any(|lane| lane.job.gpu_only) {
            model.with_gpu_experts(|model| self.run_step(model, rx))
        } else {
            self.run_step(model, rx)
        }
    }
    fn run_step(&mut self, model: &mut Engine, rx: Option<&mut mpsc::Receiver<Job>>) -> Result<()> {
        let decode = self.active.iter().all(|l| l.first.is_some());
        // Prompt IDs include the pending token on each decoding lane.
        // Clipping their sum to the batch budget is conservative even
        // when a long prompt is split off for interleaved execution.
        let pending = self
            .active
            .iter()
            .map(|lane| lane.job.prompt.ids.len() - lane.state.len())
            .sum();
        let growth = page_growth(model.config().batch, pending, self.active.len(), decode);
        let floor = growth + verification_floor(model);
        if !model.reserve(floor)? {
            self.cache.gpu.clear();
            ensure!(
                model.free()? > growth + (64 << 20),
                "insufficient free VRAM for attention pages"
            );
        } else if self.held.is_empty() && model.resident_limit() < model.config().hot {
            model.replenish(floor + (192 << 20))?;
        }
        // Only lend across a busy batch with no neural draft requests.
        // Keep the matrices resident near the two-lane drafting boundary.
        let n = self.active.len();
        if n >= 6
            && self.held.is_empty()
            && self
                .active
                .iter()
                .all(|l| draft_limit(l.job.mtp_depth, n) == 0)
        {
            model.lend_draft_experts()?;
        }
        if decode && self.speculate(model)? {
            return Ok(());
        }
        let long = |l: &Lane| l.first.is_none() && l.input_len - l.state.len() >= LONG_INPUT;
        let mut lanes = if self.cooperative
            && self.slots > 1
            && rx.is_some()
            && model.config().batch >= LONG_INPUT
            && self.active.iter().any(long)
            && model.can_interleave()?
        {
            // After a common prefill, keep its short tails together.
            // Cooperative scheduling still admits new work between layers.
            let together = self.active.len() > 1
                && pending <= model.config().batch
                && self.active.iter().all(|l| {
                    l.first.is_none()
                        && l.shared >= BRANCH_MIN
                        && l.input_len - l.state.len() <= 3072
                });
            self.active
                .extract_if(.., |l| together || long(l))
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        if !lanes.is_empty() {
            self.held = lanes.iter().map(Lane::status).collect();
            let result = self.batch(model, &mut lanes, rx);
            self.held.clear();
            self.active.append(&mut lanes);
            result
        } else {
            let mut active = std::mem::take(&mut self.active);
            let result = self.batch(model, &mut active, None);
            self.active = active;
            result
        }
    }
    fn batch(
        &mut self,
        model: &mut Engine,
        lanes: &mut [Lane],
        rx: Option<&mut mpsc::Receiver<Job>>,
    ) -> Result<()> {
        let budget = model.config().batch;
        let n = lanes.len();
        let mut batch = vec![];
        // First give every live decoder its next token. Divide the rest
        // among prefill jobs. One intermediate checkpoint per sequence
        // fits into the verification scratch space even for a full batch.
        // A solo prefill can use two slots to keep an earlier branch point.
        let decodes = lanes.iter().filter(|l| l.first.is_some()).count();
        // Keep full prompt logits for future requests with other masks.
        let greedy = n == decodes && lanes.iter().all(|l| l.job.decoder.compact());
        // When an expert has a matrix tile and a short vector tail, the
        // physical row order determines which tokens use each arithmetic
        // path. Give the same set of prompts the same layout regardless of
        // socket arrival order. Only sort references, preserving the queue.
        let mut lanes = lanes.iter_mut().collect::<Vec<_>>();
        if n > 1 && decodes < n {
            lanes.sort_unstable_by(|a, b| {
                b.job
                    .priority
                    .cmp(&a.job.priority)
                    .then_with(|| a.input_len.cmp(&b.input_len))
                    .then_with(|| a.job.prompt.cache_key().cmp(b.job.prompt.cache_key()))
            });
        }
        // Choose leaders in the same order as the physical rows so
        // socket arrival order cannot affect grouping.
        let mut plan = Branches::new(budget);
        if n - decodes >= 2 && self.cache.enabled() {
            let mut candidates = [None; MAX_SEQUENCES];
            for (slot, lane) in candidates.iter_mut().zip(lanes.iter()) {
                *slot = lane.branch();
            }
            plan.group(&candidates[..n]);
        }
        let leader = |i: usize| plan.leaders[i] == i;
        let packed_lanes = (0..n).filter(|&i| leader(i)).count();
        let per = if n == decodes {
            1
        } else {
            (budget - decodes) / (packed_lanes - decodes)
        };
        // A tight expert cache must not silently disable the prefix
        // before an edit. Reserve the checkpoint bank only when the
        // next batch actually crosses an interior boundary.
        let interior = lanes
            .iter()
            .enumerate()
            .filter(|(i, l)| {
                leader(*i)
                    && l.first.is_none()
                    && l.marks.first().is_some_and(|&(cut, _)| {
                        cut < l.input_len.min(l.state.len() + per.min(plan.limits[*i]))
                    })
            })
            .count();
        let reserve = (384 << 20) + model.verification_growth() + interior * STATE_BYTES;
        let capture = interior > 0 && model.reserve(reserve)?;
        let mut embeddings = Vec::new();
        let mut packed = 0;
        let mut cuts = Vec::with_capacity(n);
        for (i, l) in lanes.iter_mut().enumerate() {
            if !leader(i) {
                continue;
            }
            let ids = &l.job.prompt.ids;
            let pos = l.state.len();
            let limit = if l.first.is_some() {
                1
            } else {
                per.min(plan.limits[i])
            };
            let mut end = ids.len().min(pos + limit);
            // The second checkpoint can be taken from the final state.
            let mut relative = 0;
            if capture {
                if let Some(&(second, _)) = l.marks.get(1) {
                    end = end.min(second);
                }
                if let Some(&(first, _)) = l.marks.first()
                    && first < end
                {
                    // An extra cut uses an idle rollback slot. Retain the
                    // original end and every existing checkpoint, including
                    // the one near the tail. A hint never restores state.
                    relative = first - pos;
                    if n == 1
                        && l.job.prompt.images.is_empty()
                        && let Some(at) = l.marks.iter().take(2).position(|m| m.1 == Boundary::Page)
                        && let Some(fork) =
                            self.cache
                                .fork(ids, if at == 0 { pos } else { first }, l.marks[at].0)
                        && fork < end
                        && fork - pos < 1 << 16
                        && model.reserve(reserve + STATE_BYTES)?
                    {
                        l.marks.insert(at, (fork, Boundary::Page));
                        cuts.push(l.marks[0].0 - pos);
                        relative = l.marks[1].0 - pos;
                    }
                }
            } else {
                l.marks.retain(|&(cut, _)| cut >= end);
            }
            if l.first.is_none() {
                for image in &l.job.prompt.images {
                    if let Some(span) = image.slice(pos, end, packed)? {
                        embeddings.push(span);
                    }
                }
            }
            packed += end - pos;
            cuts.push(relative);
            batch.push(Input {
                state: &mut l.state,
                ids: &ids[pos..end],
                predict: end == ids.len(),
            });
        }
        let (scores, saved) = if let Some(rx) = rx {
            let mut window = Window::new(self, rx);
            model.forward_with_embeddings(&mut batch, &cuts, Some(&mut window), &embeddings)?
        } else if !embeddings.is_empty() || cuts.iter().any(|&v| v > 0) {
            model.forward_with_embeddings(&mut batch, &cuts, None, &embeddings)?
        } else {
            (model.forward_scores(&mut batch, greedy)?, Vec::new())
        };
        let mut saved = saved.into_iter();
        let mut out = scores.into_iter();
        self.steps += 1;
        self.max_packed = self.max_packed.max(packed_lanes);
        for (i, lane) in lanes.iter_mut().enumerate() {
            if !leader(i) {
                continue;
            }
            let pos = lane.state.len();
            let ids = lane.job.prompt.cache_key();
            let slots = if n == 1 { 2 } else { 1 };
            for state in saved.by_ref().take(slots).flatten() {
                let (cut, kind) = lane.marks.remove(0);
                ensure!(
                    state.len() == cut && cut < pos,
                    "incorrect prefix checkpoint"
                );
                let snapshot = Saved {
                    gpu_only: lane.job.gpu_only,
                    state,
                    logits: None,
                };
                if self.cache.remember(model, &ids[..cut], kind, snapshot) {
                    self.captures += 1;
                }
            }
            let prediction = if pos == ids.len() {
                Some(out.next().context("missing prediction")?)
            } else {
                None
            };
            if let Some(&(cut, kind)) = lane.marks.first()
                && cut == pos
            {
                if model.reserve((256 << 20) + STATE_BYTES)? {
                    let snapshot = Saved {
                        gpu_only: lane.job.gpu_only,
                        state: model.snapshot(&lane.state)?,
                        logits: prediction.clone(),
                    };
                    self.cache.remember(model, &ids[..pos], kind, snapshot);
                }
                lane.marks.remove(0);
            }
            if let Some(logits) = prediction
                && let Err(e) =
                    lane.advance(&model.tokenizer, &logits, None, 0, model.monitor.paused)
            {
                lane.job.error(&e.to_string());
                lane.done = true;
            }
        }
        // An interior checkpoint or the per-request budget may have
        // shortened a shared stretch. Copy only actual progress. With
        // insufficient memory a dependent lane can catch up on its own.
        if packed_lanes < n && model.reserve((96 << 20) + STATE_BYTES)? {
            for j in 0..n {
                let i = plan.leaders[j];
                if i != j {
                    let pos = lanes[i].state.len();
                    lanes[j].state = model.snapshot(&lanes[i].state)?;
                    lanes[j].marks.retain(|&(n, _)| n > pos);
                    lanes[i].shared = pos - lanes[i].cache_hit;
                    lanes[j].shared = pos - lanes[j].cache_hit;
                }
            }
        }
        Ok(())
    }
    fn run(
        mut self,
        model: &mut Engine,
        mut rx: mpsc::Receiver<Job>,
        profile: Option<&std::path::Path>,
    ) -> Result<()> {
        if profile.is_some() {
            model.record_routes();
        }
        self.publish(model);
        loop {
            let idle = self.pending.is_empty() && self.active.is_empty();
            if idle {
                match rx.blocking_recv() {
                    Some(j) => self.pending.push(j),
                    None => {
                        if let Some(path) = profile
                            && model.traffic.routed > 0
                        {
                            let samples = model.save_routes(path)?;
                            eprintln!("saved expert frequencies for {samples} target rows");
                        }
                        return Ok(());
                    }
                }
            }
            self.poll(&mut rx);
            self.admit_jobs(model, false);
            // Restore checkpoints while other sockets tokenize. Take a
            // second look before committing to a whole prefill on one lane.
            if idle
                && self.room()
                && let Some(lane) = self.active.first()
                && lane.job.priority == 0
                && lane.first.is_none()
            {
                let brief = brief_resume(lane.cache_hit, lane.input_len);
                lane.job.gather(&rx, self.slots, self.active.len(), brief);
                if !rx.is_empty() {
                    self.poll(&mut rx);
                    self.admit_jobs(model, false);
                }
            }
            if let Err(e) = self.advance_jobs(model, &mut rx) {
                for lane in &self.active {
                    lane.job.error(&e.to_string());
                }
                for job in &self.pending {
                    job.error(&e.to_string());
                }
                return Err(e);
            }
        }
    }
}

// Text and image prefills can yield at layer boundaries. Other sessions
// continue to own their original states and speculative decoders.
struct Window<'a> {
    queue: &'a mut Queue,
    rx: &'a mut mpsc::Receiver<Job>,
    since: Instant,
    // A nested scheduler error affects the worker, while a failed
    // projection can be reported to just the requesting conversation.
    failed: bool,
}
impl<'a> Window<'a> {
    fn new(queue: &'a mut Queue, rx: &'a mut mpsc::Receiver<Job>) -> Self {
        Self {
            queue,
            rx,
            since: Instant::now(),
            failed: false,
        }
    }
}
const LONG_INPUT: usize = 512;
impl BetweenLayers for Window<'_> {
    fn ready(&mut self) -> bool {
        if self.since.elapsed() < std::time::Duration::from_millis(45) {
            return false;
        }
        self.queue.poll(self.rx);
        !self.queue.active.is_empty() || (self.queue.room() && self.queue.next_short().is_some())
    }
    fn run(&mut self, model: &mut Engine) -> Result<()> {
        let start = Instant::now();
        // Keep the main prefill advancing. A short job can spend this
        // whole window processing input. A decoder gets up to two steps.
        for _ in 0..2 {
            self.queue.poll(self.rx);
            self.queue.admit_jobs(model, true);
            if self.queue.active.is_empty() {
                break;
            }
            self.queue.publish(model);
            self.queue
                .step(model, None)
                .inspect_err(|_| self.failed = true)?;
            self.queue.turns += 1;
            self.queue.reap(model);
            if start.elapsed() >= std::time::Duration::from_millis(90) {
                break;
            }
        }
        self.queue.publish(model);
        self.since = Instant::now();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn memory_budget_tracks_pending_rows_and_possible_proposals() {
        let page = match PAGE_BYTES_WITH_DRAFT / (PAGE * 640 * 9) {
            2 => 3 << 20,
            4 => 6 << 20,
            _ => panic!("unexpected KV element width"),
        };
        assert_eq!(page_growth(16384, 16360, 1, false), 66 * page);
        assert_eq!(page_growth(4096, 16360, 1, false), 18 * page);
        assert_eq!(page_growth(16384, 1, 1, true), 3 * page);
        assert_eq!(page_growth(16384, 8, 8, true), 17 * page);
        assert_eq!(page_growth(16384, 256, 3, false), 7 * page);
        assert_eq!(page_growth(16384, 257, 3, false), 8 * page);
        // Pending rows on their own would fit in a single page.
        assert_eq!(page_growth(16384, 256, 1, true), 4 * page);
        assert_eq!(page_growth(256, 256, 1, true), 3 * page);
    }

    #[test]
    fn slow_consumer_has_room_for_a_terminal_event() {
        let (slow, mut pending) = mpsc::channel(3);
        let (fast, mut live) = mpsc::channel(3);
        send_delta(&slow, json!(0)).unwrap();
        send_delta(&slow, json!(1)).unwrap();
        let err = send_delta(&slow, json!(2)).unwrap_err();
        assert_eq!(slow.capacity(), 1);
        assert!(slow.try_send(Packet::Error(err.to_string())).is_ok());
        for step in 0..10 {
            send_delta(&fast, json!(step)).unwrap();
            assert!(matches!(live.try_recv(),Ok(Packet::Delta(v)) if v==step));
        }
        for step in 0..2 {
            assert!(matches!(pending.try_recv(),Ok(Packet::Delta(v)) if v==step));
        }
        assert!(matches!(pending.try_recv(),Ok(Packet::Error(e)) if e.contains("fell behind")));
        drop(live);
        assert!(send_delta(&fast, json!(1)).is_err());
    }

    #[test]
    fn idle_bursts_observe_bounds() {
        assert!(brief_resume(8192, 8192));
        assert!(brief_resume(8192, 8192 + SHARED_MIN));
        assert!(!brief_resume(8192, 8192 + SHARED_MIN + 1));
        assert!(!brief_resume(0, 100));
        let us = Duration::from_micros;
        assert_eq!(gather_delay(1, 1, 1, us(0), false), us(0));
        assert_eq!(gather_delay(8, 8, 9, us(0), false), us(0));
        assert_eq!(gather_delay(8, 1, 1, us(1400), false), us(100));
        assert_eq!(gather_delay(8, 2, 2, us(1800), false), us(0));
        assert_eq!(gather_delay(8, 1, 2, us(1800), false), us(300));
        assert_eq!(gather_delay(8, 1, 2, us(4900), false), us(100));
        assert_eq!(gather_delay(8, 1, 2, us(5000), false), us(0));
        assert_eq!(gather_delay(8, 1, 1, us(0), true), us(0));
        assert_eq!(gather_delay(8, 3, 3, us(0), true), us(0));
        assert_eq!(gather_delay(8, 1, 2, us(0), true), us(300));
        assert_eq!(gather_delay(8, 1, 2, us(5000), true), us(0));
    }

    #[test]
    fn shared_prefix_respects_a_checkpoint_only_a_peer_needs() {
        let ids = (0..4096).collect::<Vec<u32>>();
        let mut tail = ids.clone();
        tail[3700] = 0;
        let head = Branch {
            ids: &ids,
            marks: &[(3072, Boundary::Page)],
            pos: 256,
            priority: 0,
            gpu_only: false,
        };
        let peer = Branch {
            ids: &tail,
            marks: &[(3328, Boundary::Page)],
            ..head
        };
        let rows = |a, b| shared_rows([Some(a), Some(b)].into_iter(), 4096);
        assert_eq!(rows(head, peer), 3328 - 1 - 256);
        assert_eq!(rows(peer, head), 3072 - 1 - 256);
        assert_eq!(rows(head, Branch { marks: &[], ..peer }), 3700 - 256);
        let short = Branch {
            marks: &[(2304, Boundary::Page)],
            ..peer
        };
        assert_eq!(rows(head, short), 0);
        let exact = Branch {
            marks: &[(2305, Boundary::Page)],
            ..peer
        };
        assert_eq!(rows(head, exact), BRANCH_MIN);
        let earlier = Branch {
            marks: &[(3072, Boundary::Page), (3456, Boundary::Page)],
            ..peer
        };
        assert_eq!(rows(head, earlier), 3456 - 1 - 256);
    }

    #[test]
    fn sharing_requires_the_whole_history_and_compatible_snapshots() {
        let ids = (0..1000).collect::<Vec<u32>>();
        let head = Branch {
            ids: &ids,
            marks: &[(260, Boundary::Page)],
            pos: 256,
            priority: 3,
            gpu_only: true,
        };
        let rows = |b| shared_rows([Some(head), b].into_iter(), 1000);
        assert_eq!(rows(Some(head)), 743);
        assert_eq!(shared_rows([Some(head)].into_iter(), 1000), 0);
        assert_eq!(shared_rows([Some(head); 3].into_iter(), 192), 192);
        assert_eq!(shared_rows([Some(head); 3].into_iter(), 191), 0);
        assert_eq!(rows(None), 0);
        assert_eq!(
            rows(Some(Branch {
                priority: 0,
                ..head
            })),
            0
        );
        assert_eq!(
            rows(Some(Branch {
                gpu_only: false,
                ..head
            })),
            0
        );
        assert_eq!(rows(Some(Branch { marks: &[], ..head })), 0);
        assert_eq!(rows(Some(Branch { pos: 255, ..head })), 0);
        assert_eq!(
            rows(Some(Branch {
                ids: &ids[..256],
                ..head
            })),
            0
        );
        assert_eq!(
            rows(Some(Branch {
                ids: &ids[..500],
                ..head
            })),
            243
        );
        let mut other = ids.clone();
        other[4] = 0;
        assert_eq!(
            rows(Some(Branch {
                ids: &other,
                ..head
            })),
            0
        );
        let mut edit = ids.clone();
        edit[512] = 9;
        let peer = Branch { ids: &edit, ..head };
        assert_eq!(rows(Some(peer)), 256);
        assert_eq!(
            shared_rows([Some(head), Some(peer), None].into_iter(), 512),
            0
        );
    }

    #[test]
    fn unrelated_branches_and_a_decoder_can_share_a_batch() {
        let ids = (0..1000).collect::<Vec<_>>();
        let mut other = ids.clone();
        other[88] += 1;
        let mut tail = ids.clone();
        tail[555] += 1;
        let branch = |ids| {
            Some(Branch {
                ids,
                marks: &[],
                pos: 256,
                priority: 0,
                gpu_only: false,
            })
        };
        let mut plan = Branches::new(720);
        plan.group(&[
            branch(&ids),
            branch(&other),
            None,
            branch(&ids),
            branch(&tail),
            branch(&other),
        ]);
        assert_eq!(&plan.leaders[..6], &[0, 1, 2, 0, 0, 1]);
        assert_eq!(plan.limits[0], 299);
        assert_eq!(plan.limits[1], 720);
        assert_eq!(plan.limits[2], 720);
    }

    #[test]
    fn tool_trials_share_the_short_batch() {
        assert_eq!(tool_limit(1, 6), 7);
        for n in 2..=4 {
            let k = tool_limit(n, 6);
            assert!(k >= 1);
            assert!(n * (1 + k) <= 8);
        }
        assert_eq!(tool_limit(8, 6), 6);
    }

    #[test]
    fn lookup_and_neural_guesses_are_counted_separately() {
        let mut stats = Speculation::default();
        stats.offer(3, true);
        stats.accept(true);
        stats.offer(4, false);
        stats.accept(false);
        stats.accept(false);
        assert_eq!((stats.proposed, stats.accepted), (7, 3));
        assert_eq!((stats.mtp_proposed, stats.mtp_accepted), (3, 1));
    }

    #[test]
    fn drafts_follow_active_decode_lanes() {
        let lanes = [1, 2, 4, 8, 2, 1];
        assert_eq!(lanes.map(|n| draft_limit(None, n)), [2, 1, 0, 0, 1, 2]);
        for depth in 0..=4 {
            assert_eq!(lanes.map(|n| draft_limit(Some(depth), n)), [depth; 6]);
        }
    }
}
