use crate::{
    decode::Decoder,
    prompt::{Prompt, render},
};
use anyhow::{Context, Result, ensure};
use moeon_cache::{Boundary, Lookup, PrefixCache, ToolCache, boundaries};
use moeon_core::{
    engine::Scores,
    engine::{Engine, Input, MAX_PROPOSALS},
    state::{STATE_BYTES, State},
    token::CALL,
    token::{END_RESULT, END_TOOLS, INST, Tokenizer},
};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Instant;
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

pub struct Job {
    prompt: Prompt,
    decoder: Decoder,
    limit: usize,
    priority: i32,
    sink: mpsc::Sender<Packet>,
    submitted: Instant,
    stream: bool,
    lookup: bool,
    mtp_depth: Option<usize>,
    _permit: OwnedSemaphorePermit,
}
impl Job {
    pub fn parse(
        b: &Value,
        id: u64,
        codec: &Tokenizer,
        cache: &mut ToolCache,
        limit: usize,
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
        let p = render(b, codec, cache)?;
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
        let decoder = Decoder::new(b, &p, codec, id)?;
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
        Ok(Self {
            prompt: p,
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
            _permit: permit,
        })
    }
    fn error(&self, msg: &str) {
        let _ = self.sink.try_send(Packet::Error(msg.to_owned()));
    }
}
struct Lane {
    job: Job,
    started: Instant,
    first: Option<Instant>,
    state: State,
    input_len: usize,
    cache_hit: usize,
    marks: Vec<(usize, Boundary)>,
    lookup: Option<Lookup>,
    rejections: u8,
    done: bool,
}
impl Lane {
    fn emit(&mut self, delta: Option<Value>) {
        if let Some(v) = delta
            && self.job.stream
            && self.job.sink.try_send(Packet::Delta(v)).is_err()
        {
            self.done = true;
        }
    }
    fn advance(&mut self, tokenizer: &Tokenizer, logits: &Scores) -> Result<()> {
        let token = self.job.decoder.sample(logits)?;
        self.job.prompt.ids.push(token);
        let chunk = self.job.decoder.accept(token, tokenizer)?;
        self.emit(chunk);
        self.first.get_or_insert_with(Instant::now);
        if self.job.decoder.count >= self.job.limit {
            let last = self.job.decoder.cap();
            self.emit(last);
        }
        if let Some(finish) = self.job.decoder.finish {
            let end = Instant::now();
            let first = self.first.unwrap();
            let ms = |b: Instant, a: Instant| b.duration_since(a).as_secs_f64() * 1000.;
            let n = self.job.decoder.count;
            let usage = json!({"prompt_tokens":self.input_len,"completion_tokens":n,
                "total_tokens":self.input_len+n,"prompt_tokens_details":{"cached_tokens":self.cache_hit},
                "completion_tokens_details":{"reasoning_tokens":self.job.decoder.reason_count}});
            let timings = json!({"prompt_n":self.input_len-self.cache_hit,"cache_n":self.cache_hit,"predicted_n":n,
                "prompt_ms":ms(first,self.started),"predicted_ms":ms(end,first),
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
struct Saved {
    state: State,
    logits: Option<Scores>,
}
impl Saved {
    fn shared_bytes(&self, seen: &mut std::collections::HashSet<u64>) -> usize {
        self.state.page_ids().filter(|&p| !seen.insert(p)).count() * self.state.page_bytes()
    }

    fn size(&self) -> usize {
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
pub struct Worker {
    spec: Speculation,
    model: Engine,
    active: Vec<Lane>,
    pending: Vec<Job>,
    cache: PrefixCache<Saved>,
    status: Status,
    slots: usize,
    steps: u64,
    max_packed: usize,
    hits: usize,
    captures: usize,
    admissions: usize,
}
impl Worker {
    pub fn new(model: Engine, slots: usize, cache_bytes: usize, status: Status) -> Self {
        Self {
            model,
            spec: Speculation::default(),
            active: vec![],
            pending: vec![],
            cache: PrefixCache::new(24, cache_bytes).with_shared(Saved::shared_bytes),
            status,
            slots,
            steps: 0,
            max_packed: 0,
            hits: 0,
            captures: 0,
            admissions: 0,
        }
    }
    fn publish(&self) {
        let s = json!({"active":self.active.len(),"queued":self.pending.len(),"running":self.active.len(),
            "decoding":self.active.iter().filter(|l|l.first.is_some()).count(),
            "max_packed":self.max_packed,"slots":self.slots,"passes":self.steps,
            "prefix_cache_bytes":self.cache.bytes(),"prefix_entries":self.cache.len(),
            "prefix_hits":self.hits,"prefix_captures":self.captures,"requests":self.admissions,"speculation":self.spec,"mtp":self.model.has_draft(),"mtp_vocab":self.model.draft_vocabulary(),"traffic":self.model.traffic,
            "fan_rpm":self.model.monitor.rpm,"peak_fan_rpm":self.model.monitor.peak_rpm,"sensors":self.model.monitor.sensors(),"cpu_sensor":self.model.monitor.cpu,"thermal_pause_s":self.model.monitor.paused.as_secs_f64(),
            "sessions":self.active.iter().map(|l|json!({"priority":l.job.priority,"generated":l.job.decoder.count,
                "processed":l.state.len(),"prompt":l.input_len,"cached":l.cache_hit})).collect::<Vec<_>>()});
        *self.status.lock().unwrap() = s;
    }
    fn admit(&mut self, job: Job) -> Result<()> {
        let started = Instant::now();
        let p = &job.prompt;
        let input_len = p.ids.len();
        let mut marks = if self.cache.enabled() {
            boundaries(&p.ids, END_TOOLS, END_RESULT, INST)
        } else {
            Vec::new()
        };
        let found = self
            .cache
            .longest_where(&p.ids, |len, s| len < input_len || s.logits.is_some());
        let (state, cache_hit, logits) = match found {
            Some((len, s)) => {
                self.hits += 1;
                (
                    self.model.snapshot(&s.state)?,
                    len,
                    if len == input_len {
                        s.logits.clone()
                    } else {
                        None
                    },
                )
            }
            _ => (self.model.state()?, 0, None),
        };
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
            marks,
            input_len,
            started,
            first: None,
            done: false,
        };
        if let Some(logits) = logits {
            lane.advance(&self.model.tokenizer, &logits)?;
        }
        self.active.push(lane);
        Ok(())
    }
    fn reap(&mut self) {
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
                    state: lane.state,
                    logits: None,
                };
                self.cache.insert(
                    &lane.job.prompt.ids[..n],
                    Boundary::Tail,
                    saved.size(),
                    saved,
                );
            }
        }
        self.pending.retain(|j| !j.sink.is_closed());
    }

    /// Speculation is restricted to decode passes. A fresh prompt gets
    /// the prefill budget so its first token never waits for a draft.
    fn speculate(&mut self) -> Result<bool> {
        let n = self.active.len();
        let spare = (self.model.config().batch - n).min(MAX_PROPOSALS);
        if spare == 0 || self.model.free()? < (384 << 20) {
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
        let mut budget = spare;
        let mut inputs = vec![vec![]; n];
        let mut use_draft = vec![0usize; n];
        for i in order {
            let lane = &mut self.active[i];
            let j = &lane.job;
            let ids = &j.prompt.ids;
            debug_assert_eq!(ids.len(), lane.state.len() + 1);
            inputs[i].push(*ids.last().unwrap());
            let cap = budget
                .min(spare.div_ceil(n))
                .min(6)
                .min((j.limit - j.decoder.count).saturating_sub(1));
            if cap == 0 {
                continue;
            }
            let mut candidates = vec![];
            if let Some(index) = &mut lane.lookup {
                candidates = j.decoder.forced_suffix(cap);
                if candidates.is_empty() {
                    let min = if lane.rejections >= 2 { 7 } else { 4 };
                    candidates = index.suggest(ids, cap, min);
                }
            }
            let limit = draft_limit(j.mtp_depth, n);
            if candidates.is_empty() && limit > 0 && self.model.has_draft() {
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
            let common = active.iter().fold(depth, |d, l| {
                d.min(self.model.config().context - l.state.len())
            });
            let proposed = self.model.propose(&mut active, common)?;
            for ((i, &count), row) in use_draft
                .iter()
                .enumerate()
                .filter(|(_, count)| **count > 0)
                .zip(proposed)
            {
                let keep = count.min(common);
                self.spec.mtp_proposed += keep as u64;
                budget += count - keep;
                inputs[i].extend_from_slice(&row[..keep]);
            }
        }
        if budget == spare {
            return Ok(false);
        }
        self.spec.passes += 1;
        self.spec.proposed += (spare - budget) as u64;
        // A matched CALL can move a lane into a tool-name mask halfway
        // through a trial. A mismatched CALL already ends that trial.
        let greedy = self
            .active
            .iter()
            .zip(&inputs)
            .all(|(lane, ids)| lane.job.decoder.compact() && !ids[1..].contains(&CALL));
        let tok = self.model.tokenizer.clone();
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
        let trials = self.model.verify_scores(&mut batch, greedy)?;
        self.steps += 1;
        self.max_packed = self.max_packed.max(n);
        for (((lane, trial), ids), neural) in self
            .active
            .iter_mut()
            .zip(trials)
            .zip(inputs)
            .zip(use_draft)
        {
            let mut keep = 0;
            for (row, logits) in trial.logits.iter().enumerate() {
                keep = row + 1;
                // Draw only from the ordinary target distribution. On a
                // disagreement the freshly sampled token becomes pending.
                if let Err(e) = lane.advance(&tok, logits) {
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
                self.spec.accepted += 1;
                if neural > 0 {
                    self.spec.mtp_accepted += 1;
                } else {
                    lane.rejections = 0;
                }
            }
            trial.commit(&mut lane.state, keep)?;
        }
        Ok(true)
    }

    fn step(&mut self) -> Result<()> {
        if self.model.free()? < 256 << 20 {
            self.cache.clear();
        }
        let n = self.active.len();
        let mut batch = vec![];
        let budget = self.model.config().batch;
        // First give every live decoder its next token. Divide the rest
        // among prefill jobs. One intermediate checkpoint per sequence
        // fits into the verification scratch space even for a full batch.
        let decodes = self.active.iter().filter(|l| l.first.is_some()).count();
        if n == decodes && self.speculate()? {
            return Ok(());
        }
        // Keep full prompt logits for future requests with other masks.
        let greedy = n == decodes && self.active.iter().all(|l| l.job.decoder.compact());
        let per = if n == decodes {
            1
        } else {
            (budget - decodes) / (n - decodes)
        };
        let capture = decodes < n
            && self.cache.enabled()
            && self.model.free()? > (384 << 20) + (MAX_PROPOSALS + n) * STATE_BYTES;
        let mut cuts = Vec::with_capacity(n);
        for l in &mut self.active {
            let ids = &l.job.prompt.ids;
            let pos = l.state.len();
            let limit = if l.first.is_some() { 1 } else { per };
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
                    relative = first - pos;
                }
            } else {
                l.marks.retain(|&(cut, _)| cut >= end);
            }
            cuts.push(relative);
            batch.push(Input {
                state: &mut l.state,
                ids: &ids[pos..end],
                predict: end == ids.len(),
            });
        }
        let (scores, saved) = if cuts.iter().any(|&v| v > 0) {
            self.model.forward_marked(&mut batch, &cuts)?
        } else {
            (self.model.forward_scores(&mut batch, greedy)?, Vec::new())
        };
        let mut saved = saved.into_iter();
        let mut out = scores.into_iter();
        self.steps += 1;
        self.max_packed = self.max_packed.max(n);
        for lane in &mut self.active {
            let pos = lane.state.len();
            let ids = &lane.job.prompt.ids;
            if let Some(Some(state)) = saved.next() {
                let (cut, kind) = lane.marks.remove(0);
                ensure!(
                    state.len() == cut && cut < pos,
                    "incorrect prefix checkpoint"
                );
                let snapshot = Saved {
                    state,
                    logits: None,
                };
                if self
                    .cache
                    .insert(&ids[..cut], kind, snapshot.size(), snapshot)
                {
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
                if self.model.free()? > 384 << 20 {
                    let snapshot = Saved {
                        state: self.model.snapshot(&lane.state)?,
                        logits: prediction.clone(),
                    };
                    self.cache.insert_if(
                        &ids[..pos],
                        kind,
                        snapshot.size(),
                        snapshot,
                        |old, new| old.logits.is_none() && new.logits.is_some(),
                    );
                }
                lane.marks.remove(0);
            }
            if let Some(logits) = prediction
                && let Err(e) = lane.advance(&self.model.tokenizer, &logits)
            {
                lane.job.error(&e.to_string());
                lane.done = true;
            }
        }
        Ok(())
    }
    pub fn run(
        mut self,
        mut rx: mpsc::Receiver<Job>,
        profile: Option<&std::path::Path>,
    ) -> Result<()> {
        if profile.is_some() {
            self.model.record_routes();
        }
        self.publish();
        loop {
            if self.pending.is_empty() && self.active.is_empty() {
                match rx.blocking_recv() {
                    Some(j) => self.pending.push(j),
                    None => {
                        if let Some(path) = profile
                            && self.model.traffic.routed > 0
                        {
                            let samples = self.model.save_routes(path)?;
                            eprintln!("saved expert frequencies for {samples} target rows");
                        }
                        return Ok(());
                    }
                }
            }
            while let Ok(j) = rx.try_recv() {
                self.pending.push(j)
            }
            self.reap();
            self.pending
                .sort_by_key(|j| (std::cmp::Reverse(j.priority), j.submitted));
            while self.active.len() < self.slots && !self.pending.is_empty() {
                let job = self.pending.remove(0);
                let tx = job.sink.clone();
                if let Err(e) = self.admit(job) {
                    let _ = tx.try_send(Packet::Error(e.to_string()));
                }
            }
            self.reap();
            self.publish();
            if !self.active.is_empty() {
                if let Err(e) = self.step() {
                    for l in &self.active {
                        l.job.error(&e.to_string());
                    }
                    for j in &self.pending {
                        j.error(&e.to_string());
                    }
                    return Err(e);
                }
                self.reap();
                if self.active.is_empty() {
                    self.publish();
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drafts_follow_active_decode_lanes() {
        let lanes = [1, 2, 4, 8, 2, 1];
        assert_eq!(lanes.map(|n| draft_limit(None, n)), [2, 1, 0, 0, 1, 2]);
        for depth in 0..=4 {
            assert_eq!(lanes.map(|n| draft_limit(Some(depth), n)), [depth; 6]);
        }
    }
}
