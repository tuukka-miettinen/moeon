//! Stateful, causal text inference. One session owns all sequence history.
mod attention;
mod prompt;
use super::{
    Checkpoint, Dimensions, EOS, EPS, Hashes, STREAMS, VOCAB,
    gpu::Projections,
    layout::{Attention, Experts, Layer, Mix, Network, Ple},
    matrix::dot,
};
use anyhow::{Result, ensure};
use attention::{Cache, Rotary};
use prompt::Prompt;
use rayon::prelude::*;

pub struct Session<'a> {
    dims: Dimensions,
    network: Network<'a>,
    ops: Projections,
    guard: crate::thermal::CpuGuard,
    hashes: &'a Hashes,
    rotary: Rotary,
    history: History,
    fixed: Vec<u32>,
    fixed_snapshot: Option<History>,
    prompt: Option<Prompt>,
}

// Everything needed to resume a causal sequence at a batch boundary.
#[derive(Clone)]
struct History {
    cache: Vec<Cache>,
    ple: Convolution,
    previous: [u32; 2],
    position: usize,
}

impl Checkpoint {
    pub fn session(&self, gpu: bool, hot: usize) -> Result<Session<'_>> {
        self.session_with_pinned(gpu, hot, 0)
    }

    /// Keep a fixed prefix in VRAM and optionally make the next experts
    /// available to GPU kernels through page-locked host memory.
    pub fn session_with_pinned(&self, gpu: bool, hot: usize, pin: usize) -> Result<Session<'_>> {
        let d = self.dims;
        ensure!(
            pin == 0 || (gpu && hot > 0),
            "--pin requires --gpu and a positive --hot"
        );
        ensure!(
            hot <= d.experts && pin <= d.experts - hot,
            "--hot plus --pin exceeds {} experts per layer",
            d.experts
        );
        let network = Network::read(&self.weights, d)?;
        let guard = crate::thermal::CpuGuard::new()?;
        let ops = Projections::new(&network, &self.weights, gpu, hot, pin, d.active)?;
        let cache = network
            .layers
            .iter()
            .map(|l| Cache::new(&l.attention))
            .collect();
        Ok(Session {
            dims: d,
            network,
            ops,
            guard,
            hashes: &self.hashes,
            rotary: Rotary::new(d.family),
            history: History {
                cache,
                ple: Convolution::new(d.width * STREAMS, 3),
                previous: [EOS; 2],
                position: 0,
            },
            fixed: self.tokenizer.fixed_prefix(),
            fixed_snapshot: None,
            prompt: None,
        })
    }
}

impl Session<'_> {
    pub fn position(&self) -> usize {
        self.history.position
    }
    pub fn reset(&mut self) {
        if let Some(prompt) = &mut self.prompt {
            prompt.clear();
        }
        self.history.position = 0;
        self.history.previous = [EOS; 2];
        self.history.ple.data.fill(0.);
        for cache in &mut self.history.cache {
            cache.reset();
        }
    }

    /// Return next-token scores and the number of verified prompt tokens reused,
    /// or None on cancellation. Agnes only reuses its model-supplied prefix.
    pub fn prefill_chat(
        &mut self,
        ids: &[u32],
        cancelled: impl Fn() -> bool,
    ) -> Result<Option<(Vec<f32>, usize)>> {
        ensure!(
            !ids.is_empty() && ids.len() <= self.dims.context,
            "invalid chat length"
        );
        let n = self.fixed.len();
        let matched = n > 0 && ids.len() > n && ids.starts_with(&self.fixed);
        if let Some(prompt) = &mut self.prompt {
            if cancelled() {
                return Ok(None);
            }
            if !prompt.resume(&mut self.history, ids) {
                self.reset();
            } else if self.history.position == ids.len() {
                return Ok(Some((prompt.logits(), ids.len())));
            }
        } else if matched && let Some(prefix) = &self.fixed_snapshot {
            self.history.clone_from(prefix);
        } else {
            self.reset();
        }
        let cached = self.position();
        if matched && self.fixed_snapshot.is_none() {
            for chunk in ids[..n].chunks(super::BATCH) {
                if cancelled() {
                    return Ok(None);
                }
                self.forward(chunk, false)?;
            }
            self.fixed_snapshot = Some(self.history.clone());
        }
        let mut chunks = ids[self.position()..].chunks(super::BATCH);
        let mut logits = Vec::new();
        while let Some(chunk) = chunks.next() {
            if cancelled() {
                if let Some(prompt) = &mut self.prompt {
                    prompt.discard_live();
                }
                return Ok(None);
            }
            logits = self.forward(chunk, chunks.len() == 0)?;
        }
        if let Some(prompt) = &mut self.prompt {
            prompt.save(&mut self.history, ids, &logits);
        }
        Ok(Some((logits, cached)))
    }

    /// Consume one token. Skip the large vocabulary projection for all
    /// but the final prompt token. Reset the session after any failed step.
    pub fn step(&mut self, id: u32, logits: bool) -> Result<Vec<f32>> {
        self.forward(&[id], logits)
    }

    /// Apply up to BATCH consecutive tokens. Logits refer to the last
    /// token. Recurrent updates and KV insertion stay in causal order.
    pub fn forward(&mut self, ids: &[u32], logits: bool) -> Result<Vec<f32>> {
        let result = self.evaluate(ids, logits);
        if result.is_err() {
            // A failed layer may already have mutated recurrent or sparse state.
            self.reset();
        } else if let Some(prompt) = &mut self.prompt {
            prompt.extend(ids, self.history.position);
        }
        result
    }

    fn evaluate(&mut self, ids: &[u32], logits: bool) -> Result<Vec<f32>> {
        ensure!(
            (1..=super::BATCH).contains(&ids.len()),
            "invalid batch size"
        );
        ensure!(
            ids.iter().all(|&id| (id as usize) < VOCAB),
            "invalid token ID"
        );
        ensure!(
            self.history.position + ids.len() <= self.dims.context,
            "context limit reached"
        );
        let net = &self.network;
        let wide = self.dims.width * STREAMS;
        let mut residual = vec![0.; ids.len() * wide];
        let mut rows = Vec::with_capacity(ids.len());
        for (&id, dst) in ids.iter().zip(residual.chunks_exact_mut(wide)) {
            net.embedding.row(id as usize, &mut dst[..self.dims.width]);
            for i in 1..STREAMS {
                dst.copy_within(..self.dims.width, i * self.dims.width);
            }
            rows.push(self.hashes.rows(id, self.history.previous));
            self.history.previous = if id == EOS {
                [EOS; 2]
            } else {
                [id, self.history.previous[0]]
            };
        }
        for (i, (layer, cache)) in net.layers.iter().zip(&mut self.history.cache).enumerate() {
            self.guard.poll()?;
            self.ops.poll()?;
            let ops = &mut self.ops;
            if i == 1 {
                net.ple.apply(
                    ops,
                    &mut residual,
                    &rows,
                    &mut self.history.ple,
                    self.history.position,
                )?;
            }
            let (x, gates) = layer.attn_mix.apply(ops, &residual)?;
            let output = match (&layer.attention, cache) {
                (Attention::Delta(delta), Cache::Delta(state)) => {
                    delta.apply(ops, &x, state, self.history.position)?
                }
                (Attention::Sparse(attn), Cache::Sparse(state)) => {
                    attn.apply(ops, &x, state, &self.rotary, self.history.position)?
                }
                _ => unreachable!(),
            };
            inject(&mut residual, &output, &gates);
            let (x, gates) = layer.ffn_mix.apply(ops, &residual)?;
            let output = layer.moe(ops, &x, self.dims.active)?;
            inject(&mut residual, &output, &gates);
            ensure!(
                residual.iter().all(|v| v.is_finite()),
                "non-finite residual in layer {i}"
            );
        }
        self.history.position += ids.len();
        if !logits {
            return Ok(Vec::new());
        }
        let (x, _) = net
            .head
            .apply(&self.ops, &residual[residual.len() - wide..])?;
        let scores = self.ops.mul(net.output, &x)?;
        ensure!(
            scores.iter().all(|v| v.is_finite()),
            "non-finite output logits"
        );
        Ok(scores)
    }
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn rms(x: &mut [f32], weights: &[f32]) {
    let inv = (dot(x, x) / x.len() as f32 + EPS).sqrt().recip();
    for (v, w) in x.iter_mut().zip(weights) {
        *v *= inv * w;
    }
}
fn grouped(x: &[f32], weights: &[f32]) -> Vec<f32> {
    let mut norm = x.to_vec();
    let w = weights.len() / STREAMS;
    for (stream, scale) in norm
        .chunks_exact_mut(w)
        .zip(weights.chunks_exact(w).cycle())
    {
        rms(stream, scale);
    }
    norm
}
fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for a in &mut *x {
        *a = (*a - max).exp();
        sum += *a;
    }
    for a in x {
        *a /= sum;
    }
}

impl Mix<'_> {
    fn apply(&self, ops: &Projections, residual: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let norm = grouped(residual, &self.norm);
        let mut low = ops.mul(self.down, &norm)?;
        for v in &mut low {
            *v = silu(*v / STREAMS as f32);
        }
        let mix = ops.mul(self.up, &low)?;
        let width = self.norm.len() / STREAMS;
        let mut x = vec![0.; norm.len() / STREAMS];
        for (i, (a, b)) in norm
            .chunks_exact(width)
            .zip(mix.chunks_exact(width))
            .enumerate()
        {
            let dst = &mut x[i / STREAMS * width..];
            for j in 0..width {
                dst[j] += a[j] * sigmoid(b[j]) / STREAMS as f32;
            }
        }
        let mut gates = self.inject.map(|m| m.mul(&norm)).unwrap_or_default();
        for g in &mut gates {
            *g = 2. * sigmoid(*g / STREAMS as f32);
        }
        Ok((x, gates))
    }
}

fn inject(residual: &mut [f32], out: &[f32], gates: &[f32]) {
    let width = residual.len() / gates.len();
    for (i, (dst, gate)) in residual.chunks_exact_mut(width).zip(gates).enumerate() {
        for (v, a) in dst.iter_mut().zip(&out[i / STREAMS * width..]) {
            *v += a * gate;
        }
    }
}

impl Experts<'_> {
    fn apply(&self, x: &[f32], plane: usize) -> Vec<f32> {
        let mut gate = self.gate.plane(plane).mul(x);
        let up = self.up.plane(plane).mul(x);
        for (g, u) in gate.iter_mut().zip(up) {
            *g = silu(*g) * u;
        }
        self.down.plane(plane).mul(&gate)
    }
}

fn top(scores: &[f32], n: usize) -> Vec<usize> {
    let mut idx: Vec<_> = (0..scores.len()).collect();
    let cmp = |&a: &usize, &b: &usize| scores[b].total_cmp(&scores[a]).then(a.cmp(&b));
    if n < idx.len() {
        idx.select_nth_unstable_by(n, cmp);
        idx.truncate(n);
    }
    idx.sort_unstable_by(cmp);
    idx
}

impl Layer<'_> {
    fn moe(&self, ops: &mut Projections, x: &[f32], active: usize) -> Result<Vec<f32>> {
        let router = ops.mul(self.router, x)?;
        let width = self.router.cols;
        let batch = x.len() / width;
        // A busy expert sees a small batch. Retain the router's order
        // separately so parallel evaluation never changes the reduction.
        let mut group_of = vec![usize::MAX; self.router.rows];
        let mut groups = Vec::<(usize, Vec<usize>)>::new();
        let mut picks = Vec::with_capacity(batch * active);
        for (t, scores) in router.chunks_exact(self.router.rows).enumerate() {
            let selected = top(scores, active);
            let mut weights: Vec<_> = selected.iter().map(|&i| scores[i]).collect();
            softmax(&mut weights);
            for (id, weight) in selected.into_iter().zip(weights) {
                if group_of[id] == usize::MAX {
                    group_of[id] = groups.len();
                    groups.push((id, Vec::new()));
                }
                let group = group_of[id];
                let tokens = &mut groups[group].1;
                picks.push((group, tokens.len(), weight));
                tokens.push(t);
            }
        }
        let gates = self.shared_gate.mul(x);
        let pending = ops.enqueue(&self.experts, x, &groups)?;
        let hot = pending.as_ref().map_or(0, |p| p.count());
        let (mut output, mut experts) = rayon::join(
            || self.shared.apply(x, 0),
            || {
                groups
                    .par_iter()
                    .map(|(id, tokens)| {
                        if *id < hot {
                            return Vec::new();
                        }
                        let input = |i: usize| &x[i * width..(i + 1) * width];
                        if tokens.len() == 1 {
                            return self.experts.apply(input(tokens[0]), *id);
                        }
                        let mut selected = Vec::with_capacity(width * tokens.len());
                        for &t in tokens {
                            selected.extend_from_slice(input(t));
                        }
                        self.experts.apply(&selected, *id)
                    })
                    .collect::<Vec<_>>()
            },
        );
        if let Some(work) = pending {
            work.collect(&groups, &mut experts)?;
        }
        for ((dst, route), g) in output
            .chunks_exact_mut(width)
            .zip(picks.chunks_exact(active))
            .zip(gates)
        {
            let gate = sigmoid(g);
            for y in &mut *dst {
                *y *= gate;
            }
            for &(group, i, weight) in route {
                let values = &experts[group][i * width..(i + 1) * width];
                for (v, t) in dst.iter_mut().zip(values) {
                    *v += weight * t;
                }
            }
        }
        Ok(output)
    }
}

// Four taps, with dilation one for DeltaNet and three for the PLE.
// The oldest sample shares its ring entry with the next write.
#[derive(Clone)]
struct Convolution {
    data: Vec<f32>,
    dilation: usize,
}
impl Convolution {
    fn new(width: usize, dilation: usize) -> Self {
        Self {
            data: vec![0.; 3 * width * dilation],
            dilation,
        }
    }
    fn apply(&mut self, values: &mut [f32], weights: &[f32], pos: usize) {
        let n = values.len();
        let base = |i: usize| ((pos + i * self.dilation) % (3 * self.dilation)) * n;
        let (a, b, c) = (base(0), base(1), base(2));
        for (i, (v, w)) in values
            .iter_mut()
            .zip(weights.as_chunks::<4>().0)
            .enumerate()
        {
            let sum = w[0] * self.data[a + i]
                + w[1] * self.data[b + i]
                + w[2] * self.data[c + i]
                + w[3] * *v;
            self.data[a + i] = *v;
            *v = silu(sum);
        }
    }
}

impl Hashes {
    fn rows(&self, id: u32, previous: [u32; 2]) -> [usize; 16] {
        let mix = (id as u64 * self.multipliers[0]) ^ (previous[0] as u64 * self.multipliers[1]);
        let tri = mix ^ (previous[1] as u64 * self.multipliers[2]);
        std::array::from_fn(|i| {
            let hash = if i < 8 { mix } else { tri };
            (self.offsets[i] + hash % self.sizes[i]) as usize
        })
    }
}
impl Ple<'_> {
    fn apply(
        &self,
        ops: &Projections,
        r: &mut [f32],
        rows: &[[usize; 16]],
        conv: &mut Convolution,
        pos: usize,
    ) -> Result<()> {
        let w = self.value.rows;
        let mut lookup = vec![0.; w * rows.len()];
        for (dst, &id) in lookup.chunks_exact_mut(w / 16).zip(rows.iter().flatten()) {
            self.table.row(id, dst);
        }
        let k = grouped(&ops.mul(self.key, &lookup)?, &self.key_norm);
        let q = grouped(r, &self.query_norm);
        let value = ops.mul(self.value, &lookup)?;
        let mut gated = vec![0.; r.len()];
        for (i, ((key, query), dst)) in k
            .chunks_exact(w)
            .zip(q.chunks_exact(w))
            .zip(gated.chunks_exact_mut(w))
            .enumerate()
        {
            let s = dot(key, query) / (w as f32).sqrt();
            let gate = sigmoid(if s == 0. {
                0.
            } else {
                s.abs().max(EPS).sqrt().copysign(s)
            });
            for (v, a) in dst.iter_mut().zip(&value[i / STREAMS * w..]) {
                *v = gate * a;
            }
        }
        let mut norm = grouped(&gated, &self.conv_norm);
        for (i, n) in norm.chunks_exact_mut(STREAMS * w).enumerate() {
            conv.apply(n, &self.conv, pos + i);
        }
        for ((dst, v), c) in r.iter_mut().zip(gated).zip(norm) {
            *dst += v + c;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_convolution_uses_oldest_tap_first() {
        for dilation in [1, 3] {
            let mut state = Convolution::new(1, dilation);
            for t in 0..19 {
                let mut x = [(t + 1) as f32];
                state.apply(&mut x, &[1., 2., 3., 4.], t);
                let sum = (0..4)
                    .map(|i| (4 - i) as f32 * (t + 1).saturating_sub(i * dilation) as f32)
                    .sum();
                assert_eq!(x, [silu(sum)]);
            }
        }
    }

    #[test]
    fn routing_is_stable_and_normalized() {
        let scores = [-2., 1., 0.5, 1., -10.];
        assert_eq!(top(&scores, 3), [1, 3, 2]);
        let mut selected = [1., 1., 0.5];
        softmax(&mut selected);
        assert!((selected[0] - 0.38365173).abs() < 1e-6);
        assert!((selected.iter().sum::<f32>() - 1.).abs() < 1e-6);
    }

    #[test]
    fn ngram_heads_use_both_orders_and_their_own_offsets() {
        let mut hashes = Hashes {
            multipliers: [23703573157769, 20109073645365, 8052911324071],
            offsets: [
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
                300001275,
            ],
            sizes: [
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
        };
        hashes.validate(320001536).unwrap();
        let rows = hashes.rows(314, [6511, 760]);
        assert_eq!(
            (rows[0], rows[7], rows[8], rows[15]),
            (7226134, 158087381, 179495640, 310036090)
        );
        let start = hashes.rows(760, [EOS, EOS]);
        assert_eq!((start[0], start[15]), (19535898, 315261947));
        hashes.sizes[3] = 0;
        assert!(hashes.validate(320001536).is_err());
    }
}
