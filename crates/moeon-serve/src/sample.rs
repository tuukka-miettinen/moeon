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
    pub fn pick(&mut self, logits: &[f32], text: bool, allowed: &[u32]) -> u32 {
        let start = if text { TEXT as usize } else { logits.len() };
        let choices = || {
            allowed.iter().map(|&i| (i, logits[i as usize])).chain(
                logits[start..]
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| ((i + start) as u32, x)),
            )
        };
        let mut best = (0, f32::NEG_INFINITY);
        for (i, s) in choices() {
            if s > best.1 {
                best = (i, s);
            }
        }
        if self.greedy() {
            return best.0;
        }
        let filter = best.1 + self.temperature * self.min_p.max(1e-12).ln();
        let mut sorted: Vec<_> = choices().filter(|&(_, v)| v >= filter).collect();
        let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if self.top_k > 0 && self.top_k < sorted.len() {
            sorted.select_nth_unstable_by(self.top_k, cmp);
            sorted.truncate(self.top_k);
        }
        sorted.sort_unstable_by(cmp);
        let mut mass = 0.;
        for (_, v) in &mut sorted {
            *v = ((*v - best.1) / self.temperature).exp();
            mass += *v;
        }
        let mut keep = 0.;
        for &(_, v) in &sorted {
            keep += v;
            if keep >= mass * self.top_p {
                break;
            }
        }
        let mut point = keep * self.random();
        for (id, v) in sorted {
            if point < v {
                return id;
            }
            point -= v;
        }
        best.0
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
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
