use super::{Convolution, Projections, dot, rms, sigmoid, softmax, top};
use crate::flash::{
    BUDGET, EPS, Family, GROUP, HEAD, KEY_HEADS, KV_HEADS, LINEAR,
    layout::{Attention, Delta, Sparse},
};
use anyhow::Result;
use rayon::prelude::*;

#[derive(Clone)]
pub(super) enum Cache {
    Delta(DeltaCache),
    Sparse(SparseCache),
}
#[derive(Clone)]
pub(super) struct DeltaCache {
    conv: Convolution,
    state: Vec<f32>,
}
#[derive(Clone, Default)]
pub(super) struct SparseCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    pooled: Vec<f32>,
    pending: Vec<f32>,
}

impl Cache {
    // DeltaNet overwrites its entire state. Sparse attention only overwrites
    // the partial group, so the per-token keys, values and index can be shared.
    pub(super) fn recurrent(&mut self) -> [&mut [f32]; 2] {
        match self {
            Self::Delta(s) => [&mut s.conv.data, &mut s.state],
            Self::Sparse(s) => [&mut s.pending, &mut []],
        }
    }

    pub(super) fn truncate(&mut self, tokens: usize) {
        if let Self::Sparse(s) = self {
            s.keys.truncate(tokens * KV_HEADS * HEAD);
            s.values.truncate(tokens * KV_HEADS * HEAD);
            s.pooled.truncate(tokens / GROUP * LINEAR);
        }
    }

    pub fn new(layer: &Attention<'_>) -> Self {
        match layer {
            Attention::Delta(d) => Self::Delta(DeltaCache {
                conv: Convolution::new(d.qkv.rows, 1),
                state: vec![0.; d.a.len() * LINEAR * LINEAR],
            }),
            Attention::Sparse(_) => Self::Sparse(SparseCache {
                pending: vec![0.; LINEAR],
                ..Default::default()
            }),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Delta(s) => {
                s.conv.data.fill(0.);
                s.state.fill(0.);
            }
            Self::Sparse(s) => {
                s.keys.clear();
                s.values.clear();
                s.pooled.clear();
                s.pending.fill(0.);
            }
        }
    }
}

fn l2(x: &mut [f32], scale: f32) {
    let mul = scale / (dot(x, x) + EPS).sqrt();
    for a in x {
        *a *= mul;
    }
}
fn softplus(v: f32) -> f32 {
    v.max(0.) + (-v.abs()).exp().ln_1p()
}

impl Delta<'_> {
    pub(super) fn apply(
        &self,
        ops: &Projections,
        x: &[f32],
        state: &mut DeltaCache,
        pos: usize,
    ) -> Result<Vec<f32>> {
        let [mut qkv, z] = ops.together([self.qkv, self.z], x)?;
        let alpha = self.alpha.mul(x);
        let beta = self.beta.mul(x);
        let mut all = Vec::with_capacity(z.len());
        for (t, row) in qkv.chunks_exact_mut(self.qkv.rows).enumerate() {
            state.conv.apply(row, &self.conv, pos + t);
            let z = &z[t * self.z.rows..];
            let alpha = &alpha[t * self.alpha.rows..];
            let beta = &beta[t * self.beta.rows..];
            let (q, kv) = row.split_at_mut(KEY_HEADS * LINEAR);
            let (k, v) = kv.split_at_mut(KEY_HEADS * LINEAR);
            for head in q.as_chunks_mut::<LINEAR>().0 {
                l2(head, (LINEAR as f32).sqrt().recip());
            }
            for head in k.as_chunks_mut::<LINEAR>().0 {
                l2(head, 1.);
            }
            state
                .state
                .par_chunks_exact_mut(LINEAR * LINEAR)
                .zip(v.par_chunks_exact_mut(LINEAR))
                .enumerate()
                .for_each(|(h, (matrix, out))| {
                    // GGUF transposes grouped V heads into tiled order.
                    let at = (h % KEY_HEADS) * LINEAR;
                    let query = &q[at..at + LINEAR];
                    let key = &k[at..at + LINEAR];
                    // The converter has already stored -exp(A_log).
                    let decay = (self.a[h] * softplus(alpha[h] + self.bias[h])).exp();
                    let rate = sigmoid(beta[h]);
                    update(matrix, query, key, out, decay, rate);
                    rms(out, &self.norm);
                    for (o, &g) in out.iter_mut().zip(&z[h * LINEAR..]) {
                        *o *= sigmoid(g);
                    }
                });
            all.extend_from_slice(v);
        }
        ops.mul(self.out, &all)
    }
}

// Rows correspond to value channels. After decay the key first reads
// back the old value, then writes its correction before the query reads.
fn update(state: &mut [f32], q: &[f32], k: &[f32], v: &mut [f32], decay: f32, rate: f32) {
    for (row, value) in state.chunks_exact_mut(k.len()).zip(v) {
        for a in &mut *row {
            *a *= decay;
        }
        let delta = (*value - dot(row, k)) * rate;
        for (a, key) in row.iter_mut().zip(k) {
            *a += delta * key;
        }
        *value = dot(row, q);
    }
}

/// Text uses the same position in all three mRoPE sections. Only the
/// first 64 coordinates rotate, both in full attention and the indexer.
pub(super) struct Rotary {
    frequencies: [f32; 32],
    scale: f32,
}
impl Rotary {
    pub fn new(family: Family) -> Self {
        const THETA: f64 = 10_000_000.;
        let yarn = family == Family::AgnesPro;
        let boundary = |rotations: f64| {
            32. * (262144. / (rotations * std::f64::consts::TAU)).ln() / THETA.ln()
        };
        let lo = boundary(32.).floor();
        let hi = boundary(1.).ceil();
        let frequencies = std::array::from_fn(|i| {
            let base = THETA.powf(-(i as f64) / 32.);
            let ramp = ((i as f64 - lo) / (hi - lo)).clamp(0., 1.);
            (if yarn {
                base * (1. - 0.75 * ramp)
            } else {
                base
            }) as f32
        });
        Self {
            frequencies,
            scale: if yarn { 1. + 0.1 * 4.0f32.ln() } else { 1. },
        }
    }

    fn apply(&self, x: &mut [f32], norm: &[f32], pos: usize) {
        let angles: [_; 32] = std::array::from_fn(|i| (self.frequencies[i] * pos as f32).sin_cos());
        for head in x.chunks_exact_mut(norm.len()) {
            rms(head, norm);
            for (i, &(s, c)) in angles.iter().enumerate() {
                let (a, b) = (head[i], head[i + 32]);
                head[i] = (a * c - b * s) * self.scale;
                head[i + 32] = (b * c + a * s) * self.scale;
            }
        }
    }
}

impl SparseCache {
    fn push_index(&mut self, raw: &[f32], norm: &[f32], rotary: &Rotary, pos: usize) {
        for (sum, &v) in self.pending.iter_mut().zip(raw) {
            *sum += v / GROUP as f32;
        }
        if (pos + 1).is_multiple_of(GROUP) {
            rotary.apply(&mut self.pending, norm, pos + 1 - GROUP);
            self.pooled.extend_from_slice(&self.pending);
            self.pending.fill(0.);
        }
    }

    fn select(&self, query: &[f32], count: usize) -> Vec<usize> {
        let groups = count / GROUP;
        if groups <= BUDGET / GROUP {
            return (0..count).collect();
        }
        // ReLU before summing over the four query heads. A common
        // positive attention scale has no effect on the ordering.
        let scores: Vec<f32> = self
            .pooled
            .par_chunks_exact(LINEAR)
            .map(|key| {
                query
                    .as_chunks::<LINEAR>()
                    .0
                    .iter()
                    .map(|q| dot(q, key).max(0.))
                    .sum()
            })
            .collect();
        let mut blocks = top(&scores, BUDGET / GROUP);
        blocks.sort_unstable();
        blocks
            .into_iter()
            .flat_map(|i| i * GROUP..(i + 1) * GROUP)
            .chain(groups * GROUP..count)
            .collect()
    }
}

impl Sparse<'_> {
    pub(super) fn apply(
        &self,
        ops: &Projections,
        x: &[f32],
        cache: &mut SparseCache,
        rotary: &Rotary,
        pos: usize,
    ) -> Result<Vec<f32>> {
        let batch = x.len() / self.q.cols;
        let [raw, mut keys, vals, qg] = ops.together([self.index_k, self.k, self.v, self.q], x)?;
        let mut queries = if (pos + batch) / GROUP > BUDGET / GROUP {
            ops.mul(self.index_q, x)?
        } else {
            Vec::new()
        };
        let mut all = Vec::with_capacity(qg.len() / 2);
        for (t, qg) in qg.chunks_exact(self.q.rows).enumerate() {
            let pos = pos + t;
            cache.push_index(
                &raw[t * LINEAR..(t + 1) * LINEAR],
                &self.index_k_norm,
                rotary,
                pos,
            );
            let query = if queries.is_empty() {
                &mut [][..]
            } else {
                let n = self.index_q.rows;
                let query = &mut queries[t * n..(t + 1) * n];
                rotary.apply(query, &self.index_q_norm, pos);
                query
            };
            let selected = cache.select(query, pos + 1);
            let n = self.k.rows;
            let keys = &mut keys[t * n..(t + 1) * n];
            rotary.apply(keys, &self.k_norm, pos);
            cache.keys.extend_from_slice(keys);
            cache.values.extend_from_slice(&vals[t * n..(t + 1) * n]);
            let mut q = Vec::with_capacity(qg.len() / 2);
            for head in qg.as_chunks::<{ HEAD * 2 }>().0 {
                q.extend_from_slice(&head[..HEAD]);
            }
            rotary.apply(&mut q, &self.q_norm, pos);
            let heads_per_kv = q.len() / HEAD / KV_HEADS;
            let mut result = vec![0.; q.len()];
            result
                .par_chunks_exact_mut(HEAD)
                .enumerate()
                .for_each(|(h, out)| {
                    let at = |i: usize| (KV_HEADS * i + h / heads_per_kv) * HEAD;
                    let query = &q[h * HEAD..(h + 1) * HEAD];
                    let mut weights: Vec<_> = selected
                        .iter()
                        .map(|&i| {
                            let k = at(i);
                            dot(query, &cache.keys[k..k + HEAD]) / (HEAD as f32).sqrt()
                        })
                        .collect();
                    softmax(&mut weights);
                    for (&i, w) in selected.iter().zip(weights) {
                        let v = at(i);
                        for (o, &value) in out.iter_mut().zip(&cache.values[v..v + HEAD]) {
                            *o += w * value;
                        }
                    }
                    let gate = (2 * h + 1) * HEAD;
                    for (o, &g) in out.iter_mut().zip(&qg[gate..]) {
                        *o *= sigmoid(g);
                    }
                });
            all.extend_from_slice(&result);
        }
        ops.mul(self.out, &all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_restores_recurrent_state_and_truncates_sparse_history_in_place() {
        use super::super::{History, prompt::Prompt};
        let tokens = [1, 2, 3, 4, 5];
        let rows = tokens.len() * KV_HEADS * HEAD;
        let mut history = History {
            position: tokens.len(),
            previous: [5, 4],
            ple: Convolution::new(1, 3),
            cache: vec![
                Cache::Delta(DeltaCache {
                    conv: Convolution::new(2, 1),
                    state: vec![0.; 8],
                }),
                Cache::Sparse(SparseCache {
                    keys: vec![1.; rows],
                    values: vec![2.; rows],
                    pooled: vec![3.; LINEAR],
                    pending: vec![0.; LINEAR],
                }),
            ],
        };
        assert!(Prompt::new(&mut history, 16, 0).is_none());
        let mut prompt = Prompt::new(&mut history, 16, 1).unwrap();
        assert!(!prompt.resume(&mut history, &tokens));
        for (i, data) in history.recurrent().enumerate() {
            data.fill((i + 1) as f32);
        }
        prompt.save(&mut history, &tokens, &[3., 1.]);
        for data in history.recurrent() {
            data.fill(-1.);
        }
        history.previous = [8, 7];
        history.position = 8;
        let Cache::Sparse(s) = &mut history.cache[1] else {
            unreachable!()
        };
        s.keys.resize(8 * KV_HEADS * HEAD, -1.);
        s.values.resize(8 * KV_HEADS * HEAD, -1.);
        s.pooled.resize(2 * LINEAR, -1.);
        let ptr = s.keys.as_ptr();
        prompt.extend(&[6, 7, 8], history.position);
        assert!(!prompt.resume(&mut history, &[1, 2, 3, 4]));
        assert!(!prompt.resume(&mut history, &[1, 2, 3, 4, 9]));
        assert!(prompt.resume(&mut history, &[1, 2, 3, 4, 5, 6, 7, 8, 9]));
        assert_eq!(history.position, 8);
        assert!(prompt.resume(&mut history, &[1, 2, 3, 4, 5, 6, 9]));
        assert_eq!(history.position, 5);
        assert_eq!(history.previous, [5, 4]);
        for (i, data) in history.recurrent().enumerate() {
            assert!(data.iter().all(|&x| x == (i + 1) as f32));
        }
        let Cache::Sparse(s) = &history.cache[1] else {
            unreachable!()
        };
        assert_eq!(s.keys.as_ptr(), ptr);
        assert_eq!(s.keys, vec![1.; rows]);
        assert_eq!(s.values, vec![2.; rows]);
        assert_eq!(s.pooled, vec![3.; LINEAR]);
        assert_eq!(prompt.logits(), [3., 1.]);
        prompt.clear();
        assert!(!prompt.resume(&mut history, &tokens));
    }

    #[test]
    fn delta_reads_decayed_state_before_writing() {
        let mut state = [2., 4., 6., 8.];
        let mut value = [5., -1.];
        update(&mut state, &[1., 2.], &[1., 0.], &mut value, 0.5, 0.25);
        assert_eq!(state, [2., 2., 2., 4.]);
        assert_eq!(value, [6., 10.]);
    }

    #[test]
    fn agnes_yarn_preserves_high_frequencies_and_scales_the_tail() {
        let agnes = Rotary::new(Family::AgnesPro);
        let qwen = Rotary::new(Family::FlashNext);
        assert_eq!(qwen.scale, 1.);
        assert!((agnes.scale - 1.1386294).abs() < 1e-6);
        for (i, want) in [
            (0, 1.),
            (14, 8.659643e-4),
            (18, 7.217387e-5),
            (22, 3.8498163e-6),
            (31, 4.137043e-8),
        ] {
            assert!((agnes.frequencies[i] / want - 1.).abs() < 1e-6);
        }
        let mut head = [1.; HEAD];
        agnes.apply(&mut head, &[1.; HEAD], 0);
        assert!((head[0] - agnes.scale).abs() < 1e-6);
        assert!((head[64] - 1.).abs() < 1e-6);
    }

    #[test]
    fn qsa_pools_at_group_start_and_keeps_incomplete_tail() {
        let rot = Rotary::new(Family::FlashNext);
        let mut c = SparseCache {
            pending: vec![0.; LINEAR],
            ..Default::default()
        };
        for i in 0..4 {
            c.push_index(&[i as f32; LINEAR], &[1.; LINEAR], &rot, i);
        }
        assert!(c.pending.iter().all(|&x| x == 0.));
        assert!(c.pooled.iter().all(|&x| (x - 1.).abs() < 1e-6));
        assert_eq!(c.select(&[], 7), (0..7).collect::<Vec<_>>());
        let n = BUDGET + GROUP + 3;
        c.pooled = vec![0.; (n / GROUP) * LINEAR];
        // First block has a large negative score. The others have a
        // small positive score, so only the first four tokens go away.
        for (i, k) in c.pooled.as_chunks_mut::<LINEAR>().0.iter_mut().enumerate() {
            k[0] = if i == 0 { -100. } else { 1. };
        }
        assert_eq!(
            c.select(&[1.; 4 * LINEAR], n),
            (GROUP..n).collect::<Vec<_>>()
        );
    }
}
