//! Causal attention over past and current keys. The indexer selects a
//! subset shared by all 16 heads once a history exceeds 2,048 positions.
use super::{D, IndexTies, Layer, Rows};
use anyhow::Result;
use rayon::prelude::*;

const WINDOW: usize = 2048;
const HEADS: usize = 16;
const HEAD: usize = 256;

fn normalize(x: &mut [f64], weight: &[f64], bias: &[f64]) {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / x.len() as f64;
    let inv = 1. / (var + 1e-6).sqrt();
    for ((v, w), b) in x.iter_mut().zip(weight).zip(bias) {
        *v = (*v - mean) * inv * w + b;
    }
}

fn top_keys(mut scores: Vec<(f64, usize)>, ties: IndexTies) -> (Vec<usize>, bool) {
    let (kept, first_out, _) = scores.select_nth_unstable_by(WINDOW, |a, b| {
        // All four rectified dot products can be zero. Treat both signs
        // of zero as equal, regardless of the signs of the gate weights.
        if a.0 != b.0 {
            return b.0.total_cmp(&a.0);
        }
        match ties {
            IndexTies::Position => a.1.cmp(&b.1),
            IndexTies::Lane => (a.1 % 256, a.1).cmp(&(b.1 % 256, b.1)),
        }
    });
    let tied = kept.iter().any(|entry| entry.0 == first_out.0);
    let mut keys = kept.iter().map(|v| v.1).collect::<Vec<_>>();
    keys.sort_unstable();
    (keys, tied)
}

fn softmax(x: &mut [f64]) {
    let high = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut mass = 0.;
    for a in &mut *x {
        *a = (*a - high).exp();
        mass += *a;
    }
    for a in x {
        *a /= mass;
    }
}

impl Layer<'_> {
    fn index(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<usize>>> {
        let n = x.len();
        let mut selected = vec![vec![]; n];
        if n <= WINDOW {
            return Ok(selected);
        }
        let mut queries = x.to_vec();
        let qn = self.vector("indexer.q_norm", D)?;
        let qb = self.vector("indexer.q_norm.bias", D)?;
        for q in &mut queries {
            normalize(q, &qn, &qb);
        }
        let q = self.q8("indexer.attn_q_b", &queries, 512)?.concat();
        let mut keys = self.q8("indexer.attn_k", x, 128)?;
        let kn = self.vector("indexer.k_norm", 128)?;
        let kb = self.vector("indexer.k_norm.bias", 128)?;
        for key in &mut keys {
            normalize(key, &kn, &kb);
        }
        let keys = keys.concat();
        let gates = self.q8("indexer.proj", x, 4)?;
        let ties = selected[WINDOW..]
            .par_chunks_mut(64)
            .enumerate()
            .map(|(i, group)| {
                let mut ties = 0;
                let lo = WINDOW + 64 * i;
                let hi = lo + group.len();
                let mut s = vec![0.; group.len() * 4 * hi];
                self.blas
                    .gemm(&q[lo * 512..hi * 512], &keys[..hi * 128], &mut s, 128, true);
                for (j, dst) in group.iter_mut().enumerate() {
                    let t = lo + j;
                    let scores = (0..=t)
                        .map(|pos| {
                            let z = (0..4)
                                .map(|h| s[(j * 4 + h) * hi + pos].max(0.) * gates[t][h])
                                .sum::<f64>();
                            (z, pos)
                        })
                        .collect();
                    let (keys, tied) = top_keys(scores, self.index_ties);
                    *dst = keys;
                    ties += usize::from(tied);
                }
                ties
            })
            .sum::<usize>();
        eprintln!(
            "{}index cutoff tied on {ties}/{} queries ({:?})",
            self.prefix,
            n - WINDOW,
            self.index_ties
        );
        Ok(selected)
    }
    pub(super) fn attention(&self, x: &[Vec<f64>]) -> Result<Rows> {
        let selected = self.index(x)?;
        let width = HEADS * HEAD;
        let queries = self.q8("attn_q", x, width)?.concat();
        let keys = self.q8("attn_k", x, HEAD)?.concat();
        let values = self.q8("attn_v", x, HEAD)?.concat();
        let mut output = vec![vec![0.; width]; x.len()];
        // Limit temporary storage to a few query rows per worker.
        output
            .par_chunks_mut(24)
            .enumerate()
            .for_each(|(i, group)| {
                let lo = i * 24;
                let hi = lo + group.len();
                let mut scores = vec![0.; group.len() * HEADS * hi];
                self.blas.gemm(
                    &queries[lo * width..hi * width],
                    &keys[..hi * HEAD],
                    &mut scores,
                    HEAD,
                    true,
                );
                for (j, heads) in scores.chunks_exact_mut(HEADS * hi).enumerate() {
                    let t = lo + j;
                    let mut keep = vec![false; hi];
                    if t < WINDOW {
                        keep[..=t].fill(true);
                    } else {
                        for &pos in &selected[t] {
                            keep[pos] = true;
                        }
                    }
                    for row in heads.chunks_exact_mut(hi) {
                        for (s, &visible) in row.iter_mut().zip(&keep) {
                            *s = if visible { *s / 16. } else { f64::NEG_INFINITY };
                        }
                        softmax(row);
                    }
                }
                let mut out = vec![0.; width * group.len()];
                self.blas
                    .gemm(&scores, &values[..hi * HEAD], &mut out, hi, false);
                for (dst, src) in group.iter_mut().zip(out.chunks_exact(width)) {
                    dst.copy_from_slice(src);
                }
            });
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn index_prefers_lower_positions_at_ties() {
        let mut equal = (0..WINDOW + 2).rev().map(|i| (0., i)).collect::<Vec<_>>();
        equal[0].0 = 1.;
        let (top, tied) = top_keys(equal, IndexTies::Position);
        assert!(tied);
        assert!(top[..WINDOW - 1].iter().copied().eq(0..WINDOW - 1));
        assert_eq!(top[WINDOW - 1], WINDOW + 1);
    }
    #[test]
    fn index_tie_policy_only_changes_keys_at_the_cutoff() {
        let mut scores = (0..=WINDOW).map(|i| (1., i)).collect::<Vec<_>>();
        scores[WINDOW - 1].0 = -0.;
        scores[WINDOW].0 = 0.;
        let (early, tied) = top_keys(scores.clone(), IndexTies::Position);
        let (lane, lane_tied) = top_keys(scores.clone(), IndexTies::Lane);
        assert!(tied && lane_tied);
        assert_eq!(&early[..WINDOW - 1], &lane[..WINDOW - 1]);
        assert_eq!(early[WINDOW - 1], WINDOW - 1);
        assert_eq!(lane[WINDOW - 1], WINDOW);

        scores[WINDOW - 1].0 = f64::EPSILON;
        for policy in [IndexTies::Position, IndexTies::Lane] {
            let (keys, tied) = top_keys(scores.clone(), policy);
            assert!(!tied);
            assert_eq!(keys, early);
        }
    }
    #[test]
    fn mask_is_exact_and_stable() {
        let mut x = [-1000., f64::NEG_INFINITY, -1000.];
        softmax(&mut x);
        assert_eq!(x, [0.5, 0., 0.5]);
    }
}
