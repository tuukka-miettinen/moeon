//! Deterministic greedy selection, or seeded top-k / nucleus sampling.
//! Sampling state belongs to one request, independent of lane order.
use anyhow::{Context, Result, ensure};
use moeon_core::token::TEXT;
use serde_json::Value;

pub struct Sampler {
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    rng: u64,
}
impl Sampler {
    pub fn parse(b: &Value) -> Result<Self> {
        let number = |k: &str, d: f32| -> Result<f32> {
            if b[k].is_null() {
                return Ok(d);
            }
            Ok(b[k].as_f64().with_context(|| format!("invalid {k}"))? as f32)
        };
        let temperature = number("temperature", 0.)?;
        let top_p = number("top_p", 1.)?;
        let min_p = number("min_p", 0.)?;
        let top_k = b["top_k"].as_u64().unwrap_or(0) as usize;
        let seed = b["seed"].as_i64().unwrap_or(1) as u64;
        ensure!(
            (0.0..=2.0).contains(&temperature)
                && top_p > 0.
                && top_p <= 1.
                && (0.0..=1.0).contains(&min_p),
            "invalid sampling settings"
        );
        Ok(Self {
            temperature,
            top_p,
            min_p,
            top_k,
            rng: seed,
        })
    }
    fn random(&mut self) -> f32 {
        self.rng = self.rng.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.rng;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) >> 40) as f32 / 16777216.
    }
    pub fn greedy(&self) -> bool {
        self.temperature == 0. || self.top_k == 1
    }
    // The engine has checked every score for finiteness. Tool names
    // can restrict the choice to specific text IDs even when text is off.
    pub fn pick(&mut self, logits: &[f32], text: bool, allowed: &[u32]) -> u32 {
        let start = if text { TEXT as usize } else { logits.len() };
        let scores = &logits[start..];
        let controls = || allowed.iter().map(|&id| (id, logits[id as usize]));
        let mut special = (0, f32::NEG_INFINITY);
        for (id, v) in controls() {
            if v > special.1 {
                special = (id, v);
            }
        }
        let best = special.1.max(peak(scores));
        let winner = || {
            if special.1 >= best {
                special.0
            } else {
                (start + scores.iter().position(|&s| s == best).unwrap()) as u32
            }
        };
        if self.greedy() {
            return winner();
        }

        let t = self.temperature;
        let filter = best + t * self.min_p.max(1e-12).ln();
        // The largest normalized weight is 1. In descending order every
        // later addition starts at a mass >= 1. A contribution strictly
        // below half the spacing at 1 cannot change that f32 sum. Check
        // the next representable score below the candidate boundary too.
        let mut cutoff = filter;
        if scores.len() >= 1024 {
            let gate = best - 17. * t;
            if gate > filter && ((gate.next_down() - best) / t).exp() < f32::EPSILON * 0.5 {
                cutoff = gate;
            }
        }

        let sample = self.random();
        let mut sorted = Vec::with_capacity(256);
        let mut threshold = if (2..=256).contains(&self.top_k) && scores.len() >= 1024 {
            // A narrow first scan often contains the whole top-k set.
            cutoff.max(best - 8. * t)
        } else {
            cutoff
        };
        loop {
            sorted.clear();
            sorted.extend(
                controls()
                    .filter(|&(_, v)| v >= threshold)
                    .map(|(id, v)| Candidate::new(id, v)),
            );
            gather(&mut sorted, scores, start as u32, threshold);
            if threshold > cutoff && sorted.len() < self.top_k {
                threshold = cutoff;
                continue;
            }
            let complete = threshold == filter || (self.top_k != 0 && sorted.len() >= self.top_k);
            if self.top_k > 0 && self.top_k < sorted.len() {
                sorted.select_nth_unstable(self.top_k);
                sorted.truncate(self.top_k);
            }
            sorted.sort_unstable();
            if let Some(id) = self.draw(&mut sorted, best, sample) {
                return id;
            }
            if complete {
                return winner();
            }
            // Subtracting many small probabilities can leave a residual.
            // Retry with the entire filtered tail and the same random draw.
            threshold = filter;
        }
    }

    fn draw(&self, sorted: &mut [Candidate], best: f32, sample: f32) -> Option<u32> {
        let mut mass = 0.;
        for v in sorted.iter_mut() {
            let w = ((v.value() - best) / self.temperature).exp();
            mass += w;
            *v = Candidate::new(v.id(), w);
        }
        let mut keep = mass;
        if self.top_p < 1. {
            keep = 0.;
            for v in sorted.iter() {
                keep += v.value();
                if keep >= mass * self.top_p {
                    break;
                }
            }
        }
        let mut point = keep * sample;
        for v in sorted {
            if point < v.value() {
                return Some(v.id());
            }
            point -= v.value();
        }
        None
    }
}

// One integer comparison gives descending f32 total order (including
// signed zero) followed by ascending token ID. No score bits are lost.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate(u64);

impl Candidate {
    fn new(id: u32, value: f32) -> Self {
        Self((u64::from(key(value.to_bits())) << 32) | u64::from(id))
    }
    fn value(self) -> f32 {
        f32::from_bits(key((self.0 >> 32) as u32))
    }
    fn id(self) -> u32 {
        self.0 as u32
    }
}
// Invert positive magnitudes. Negative magnitudes already sort by
// increasing distance from zero. Applying the transform twice restores
// the original float's bits.
fn key(bits: u32) -> u32 {
    if bits >> 31 == 0 {
        bits ^ 0x7fff_ffff
    } else {
        bits
    }
}

fn peak(scores: &[f32]) -> f32 {
    let v = scores
        .iter()
        .map(|x| key(x.to_bits()))
        .min()
        .unwrap_or(key(f32::NEG_INFINITY.to_bits()));
    f32::from_bits(key(v))
}
fn gather(out: &mut Vec<Candidate>, scores: &[f32], base: u32, at: f32) {
    let (groups, tail) = scores.as_chunks::<32>();
    for (i, row) in groups.iter().enumerate() {
        let mut active = 0u32;
        for (j, &v) in row.iter().enumerate() {
            active |= u32::from(v >= at) << j;
        }
        while active != 0 {
            let b = active.trailing_zeros();
            active &= active - 1;
            out.push(Candidate::new(base + i as u32 * 32 + b, row[b as usize]));
        }
    }
    let base = base + (scores.len() - tail.len()) as u32;
    for (i, &v) in tail.iter().enumerate() {
        if v >= at {
            out.push(Candidate::new(base + i as u32, v));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn integer_order_matches_the_logit_comparator() {
        let input = [
            (93, 1.0f32),
            (3, -0.),
            (4, 0.),
            (10, -5.),
            (8, -5.),
            (32, f32::MIN),
            (50, f32::MAX),
            (80, f32::from_bits(1)),
            (52, 1.),
        ];
        let mut reference = input;
        reference.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut keys = input.map(|(i, x)| Candidate::new(i, x));
        keys.sort_unstable();
        for ((id, value), key) in reference.into_iter().zip(keys) {
            assert_eq!(key.id(), id);
            assert_eq!(key.value().to_bits(), value.to_bits());
        }
    }

    // A literal full sort guards cutoff arithmetic, ordering and RNG use.
    fn full(s: &mut Sampler, scores: &[f32], text: bool, controls: &[u32]) -> u32 {
        let start = if text { TEXT as usize } else { scores.len() };
        let mut ids = controls.to_vec();
        ids.extend(start as u32..scores.len() as u32);
        let mut best = ids[0];
        let value = |id: u32| scores[id as usize];
        for &id in &ids {
            if value(id) > value(best) {
                best = id;
            }
        }
        if s.greedy() {
            return best;
        }
        let threshold = value(best) + s.temperature * s.min_p.max(1e-12).ln();
        ids.retain(|&id| value(id) >= threshold);
        ids.sort_unstable_by(|&a, &b| value(b).total_cmp(&value(a)).then(a.cmp(&b)));
        if s.top_k > 0 {
            ids.truncate(s.top_k);
        }
        let t = s.temperature;
        let prob = |id: u32| ((value(id) - value(best)) / t).exp();
        let sum = ids.iter().fold(0., |acc, &id| acc + prob(id));
        let mut keep = 0.;
        for &id in &ids {
            keep += prob(id);
            if keep >= sum * s.top_p {
                break;
            }
        }
        let mut p = keep * s.random();
        for &id in &ids {
            let w = prob(id);
            if p < w {
                return id;
            }
            p -= w;
        }
        best
    }

    #[test]
    fn filtered_ranking_matches_full_sort_and_draw_count() {
        let mut seed = 92u32;
        for (t, k, p, m) in [
            (0., 0, 1., 0.),
            (0.8, 1, 1., 0.),
            (0.15, 8, 0.5, 0.),
            (0.7, 40, 0.95, 0.),
            (0.6, 10000, 1., 0.),
            (1., 0, 1., 0.),
            (1., 0, 0.1, 0.03),
            (1.3, 0, 0.9, 0.),
            (2., 0, 0.85, 0.),
            (1., 20, 1., 1.),
        ] {
            let b = json!({"temperature":t,"top_k":k,"top_p":p,"min_p":m,"seed":-3});
            let mut reference = Sampler::parse(&b).unwrap();
            let mut fast = Sampler::parse(&b).unwrap();
            for i in 0..28 {
                let mut scores = vec![-50f32; TEXT as usize + 4096 + i];
                for v in &mut scores {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *v = match i % 7 {
                        0 => -((seed % 40) as f32) * 0.5,
                        1 => -((seed % 4) as f32) * 10.,
                        2 => f32::from_bits((-17f32).to_bits() + (seed % 17) - 8),
                        3 => -((seed % 32) as f32) / 100.,
                        _ => -((seed >> 8) as f32) * 3e-6,
                    };
                }
                let last = scores.len() - 1;
                scores[last] = 0.;
                scores[32] = if i % 3 == 0 { 0. } else { -18. };
                scores[5] = 20.;
                let controls = &[32, 2, 1];
                let text = i % 6 != 0;
                let want = full(&mut reference, &scores, text, controls);
                assert_eq!(fast.pick(&scores, text, controls), want, "{b} shape {i}");
                assert_eq!(fast.rng, reference.rng);
            }
        }
    }

    #[test]
    fn masked_special_tokens_never_win() {
        let mut s = Sampler::parse(&json!({})).unwrap();
        let mut logits = vec![0.; 1004];
        logits[9] = 9.;
        logits[1001] = 8.;
        assert_eq!(s.pick(&logits, true, &[2]), 1001);
        assert_eq!(s.pick(&logits, true, &[2, 9]), 9);
        assert_eq!(s.pick(&logits, false, &[2]), 2);
    }
    #[test]
    fn per_session_sampling_is_repeatable() {
        let body = json!({"temperature":0.8,"top_k":4,"seed":5});
        let mut x = Sampler::parse(&body).unwrap();
        let mut y = Sampler::parse(&body).unwrap();
        let logits = vec![1.; 1010];
        for _ in 0..10 {
            assert_eq!(x.pick(&logits, true, &[]), y.pick(&logits, true, &[]));
        }
    }
}
