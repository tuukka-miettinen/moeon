//! Deterministic greedy selection, or seeded top-k / nucleus sampling.
//! Sampling state belongs to one request, independent of lane order.
use anyhow::{Context, Result, ensure};
use moeon_core::{engine::Shortlist, token::TEXT};
use serde_json::Value;

pub struct Sampler {
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: usize,
    rng: u64,
    seeded: bool,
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
        let seed = b["seed"].as_i64();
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
            rng: seed.unwrap_or(1) as u64,
            seeded: seed.is_some(),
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
    pub(crate) fn gpu_only(&self) -> bool {
        self.seeded && !self.greedy()
    }
    // Explicit seeds select GPU-only sampling. Unseeded hybrid draws
    // retain the original proposal schedule and the associated CPU split.
    pub(crate) fn can_adapt(&self) -> bool {
        self.greedy() || self.seeded
    }
    // A one-token distribution still consumes a draw when sampling.
    // Keep every subsequent draw aligned with dense masked selection.
    pub(crate) fn only(&mut self, id: u32) -> u32 {
        if !self.greedy() {
            self.random();
        }
        id
    }

    // The engine has checked every score for finiteness. Tool names
    // can restrict the choice to specific text IDs even when text is off.
    pub fn pick(&mut self, logits: &[f32], text: bool, allowed: &[u32]) -> u32 {
        let start = if text { TEXT as usize } else { logits.len() };
        self.pick_in(logits, start..logits.len(), allowed)
    }

    pub(crate) fn pick_in(
        &mut self,
        logits: &[f32],
        range: std::ops::Range<usize>,
        allowed: &[u32],
    ) -> u32 {
        let start = range.start;
        let scores = &logits[range];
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
        let filter = best + self.filter_offset();
        let cutoff = if scores.len() >= 1024 {
            self.cutoff(best, filter)
        } else {
            filter
        };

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
            if let Some(id) = self.rank_and_draw(&mut sorted, best, sample) {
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

    fn filter_offset(&self) -> f32 {
        self.temperature * self.min_p.max(1e-12).ln()
    }

    pub fn window(&self) -> f32 {
        self.filter_offset().max(-17. * self.temperature)
    }

    fn cutoff(&self, best: f32, filter: f32) -> f32 {
        // In descending order every addition after the first starts at
        // mass >= 1. Check that the next lower score contributes strictly
        // less than half the spacing at 1, even after f32 rounding.
        let t = self.temperature;
        let gate = best - 17. * t;
        if gate > filter && ((gate.next_down() - best) / t).exp() < f32::EPSILON * 0.5 {
            gate
        } else {
            filter
        }
    }

    /// The device sees only the best text token. An allowed control can
    /// raise the actual cutoff. Reapply the same CPU mask and arithmetic
    /// as pick(), and never consume a random draw on a retry.
    pub fn pick_filtered(&mut self, row: &Shortlist, text: bool, allowed: &[u32]) -> Option<u32> {
        if self.greedy() || allowed.iter().any(|&id| id >= 64) {
            return None;
        }
        if !text {
            return Some(self.pick(&row.controls, false, allowed));
        }
        self.pick_filtered_in(row, 0, allowed)
    }

    /// Keep the real vocabulary IDs in the sort and draw. NemoChonk's
    /// control window starts at zero, Qwen4's follows the text tokens.
    pub(crate) fn pick_filtered_in(
        &mut self,
        row: &Shortlist,
        base: u32,
        allowed: &[u32],
    ) -> Option<u32> {
        if self.greedy()
            || row.text.is_empty()
            || allowed.iter().any(|&id| id.wrapping_sub(base) >= 64)
        {
            return None;
        }
        let controls = allowed
            .iter()
            .map(|&id| (id, row.controls[(id - base) as usize]));
        let best = controls.clone().fold(row.best, |m, (_, v)| m.max(v));
        let cutoff = self.cutoff(best, best + self.filter_offset());
        if cutoff < row.floor {
            return None;
        }
        let mut sorted = Vec::with_capacity(row.text.len() + allowed.len());
        sorted.extend(
            controls
                .chain(row.text.iter().copied())
                .filter(|&(_, v)| v >= cutoff)
                .map(|(id, v)| Candidate::new(id, v)),
        );
        let old = self.rng;
        let sample = self.random();
        let choice = self.rank_and_draw(&mut sorted, best, sample);
        if choice.is_none() {
            self.rng = old;
        }
        choice
    }

    fn rank_and_draw(&self, sorted: &mut Vec<Candidate>, best: f32, sample: f32) -> Option<u32> {
        if self.top_k > 0 && self.top_k < sorted.len() {
            sorted.select_nth_unstable(self.top_k);
            sorted.truncate(self.top_k);
        }
        sorted.sort_unstable();
        self.draw(sorted, best, sample)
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
    fn leading_text_range_excludes_unused_qwen_controls() {
        let mut logits = vec![0.; 248320];
        logits[0] = 10.;
        logits[248044] = 9.;
        logits[248046] = 8.;
        logits[248069] = 11.;
        logits[248319] = 100.;
        let mut s = Sampler::parse(&json!({"temperature":0})).unwrap();
        assert_eq!(s.pick_in(&logits, 0..248044, &[248044, 248046]), 0);
        assert_eq!(
            s.pick_in(&logits, 0..248044, &[248044, 248046, 248069]),
            248069
        );
        logits[0] = 0.;
        assert_eq!(s.pick_in(&logits, 0..248044, &[248044, 248046]), 248044);
        let mut s = Sampler::parse(&json!({"temperature":1,"top_k":2,"seed":1})).unwrap();
        for _ in 0..8 {
            assert!(matches!(
                s.pick_in(&logits, 0..248044, &[248044, 248046]),
                248044 | 248046
            ));
        }
    }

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

    fn shortlist(scores: &[f32], sampler: &Sampler) -> Shortlist {
        let best = peak(&scores[TEXT as usize..]);
        let floor = best + sampler.window();
        let text = scores
            .iter()
            .enumerate()
            .skip(TEXT as usize)
            .rev()
            .filter(|&(_, &s)| s >= floor)
            .map(|(i, &s)| (i as u32, s))
            .collect();
        Shortlist {
            controls: scores[..64].try_into().unwrap(),
            best,
            floor,
            text,
        }
    }

    #[test]
    fn qwen4_controls_after_text_match_dense_sampling() {
        let base = moeon_core::flash::EOS;
        let mut scores = vec![-40_f32; base as usize + 64];
        for id in [0, 3, 92, base - 1, base, base + 2, base + 25] {
            scores[id as usize] = 2.0;
        }
        let body = json!({"temperature":0.65,"min_p":0.02,"seed":92});
        let mut dense = Sampler::parse(&body).unwrap();
        let mut fast = Sampler::parse(&body).unwrap();
        let row = Shortlist {
            text: vec![(base - 1, 2.), (92, 2.), (3, 2.), (0, 2.)],
            controls: scores[base as usize..].try_into().unwrap(),
            best: 2.,
            floor: 2. + fast.window(),
        };
        assert!(fast.pick_filtered_in(&row, base, &[base - 1]).is_none());
        assert!(fast.pick_filtered_in(&row, base, &[base + 64]).is_none());
        for allowed in [&[base + 25, base + 2, base][..], &[base], &[]] {
            for _ in 0..32 {
                let expected = dense.pick_in(&scores, 0..base as usize, allowed);
                assert_eq!(fast.pick_filtered_in(&row, base, allowed), Some(expected));
                assert_eq!(fast.rng, dense.rng);
            }
        }
    }

    #[test]
    fn bounded_sampling_matches_dense_scores_and_rng() {
        for b in [
            json!({"temperature":0.01}),
            json!({"temperature":0.7,"min_p":0.05,"top_p":0.85}),
            json!({"temperature":1.0,"top_k":5,"top_p":0.9}),
            json!({"temperature":1.0,"top_k":40}),
            json!({"temperature":1.0,"min_p":1.0}),
            json!({"temperature":2.0,"top_p":0.99}),
        ] {
            let mut dense = Sampler::parse(&b).unwrap();
            let mut compact = Sampler::parse(&b).unwrap();
            let mut seen = 0;
            let controls = [17, 0, 3];
            for i in 0..50 {
                let mut v = (0..8192u32)
                    .map(|k| {
                        -((k.wrapping_mul(123456789u32.wrapping_add(i * 10945)) >> 17) as f32)
                            * 0.001
                    })
                    .collect::<Vec<_>>();
                v[123] = 1000.;
                v[17] = if i % 3 == 0 { 3. } else { -18. };
                v[1000] = -0.;
                v[1269] = 0.;
                v[0] = -0.;
                v[2011] = compact.window().next_down();
                v[2012] = compact.window().next_up();
                let text = i % 5 != 0;
                let expected = dense.pick(&v, text, &controls);
                let list = shortlist(&v, &compact);
                let old = compact.rng;
                let got = if let Some(token) = compact.pick_filtered(&list, text, &controls) {
                    seen += 1;
                    token
                } else {
                    assert_eq!(compact.rng, old);
                    compact.pick(&v, text, &controls)
                };
                assert_eq!(expected, got, "{b} shape {i}");
                assert_eq!(compact.rng, dense.rng);
            }
            assert!(seen >= 48);
        }
    }

    #[test]
    fn a_seed_only_selects_gpu_experts_when_sampling() {
        for (request, gpu_only, adaptive) in [
            (json!({}), false, true),
            (json!({"seed": 42, "temperature": 0.0}), false, true),
            (
                json!({"seed": 42, "temperature": 0.7, "top_k": 1}),
                false,
                true,
            ),
            (json!({"seed": 0, "temperature": 0.7}), true, true),
            (json!({"temperature": 0.7}), false, false),
        ] {
            let sampler = Sampler::parse(&request).unwrap();
            assert_eq!(sampler.gpu_only(), gpu_only, "{request}");
            assert_eq!(sampler.can_adapt(), adaptive, "{request}");
        }
    }

    #[test]
    fn one_allowed_name_token_keeps_the_same_random_stream() {
        for options in [
            json!({"temperature":0.0, "seed":91}),
            json!({"temperature":0.9, "top_k":1, "seed":91}),
            json!({"temperature":0.9, "top_p":0.98, "seed":91}),
        ] {
            let mut dense = Sampler::parse(&options).unwrap();
            let mut single = Sampler::parse(&options).unwrap();
            let mut logits = vec![-50.; 8192];
            logits[3191] = 4.;
            for id in [17, 3191, 1207, 8191] {
                assert_eq!(dense.pick(&logits, false, &[id]), single.only(id));
                assert_eq!(dense.rng, single.rng);
            }
        }
    }

    #[test]
    fn incomplete_shortlists_fall_back_without_advancing_rng() {
        let mut sampler = Sampler::parse(&json!({"temperature":1.0,"seed":340})).unwrap();
        let mut v = vec![-10.; 4123];
        v[1001] = 1.;
        let mut row = shortlist(&v, &sampler);
        let seed = sampler.rng;
        row.floor = row.floor.next_up();
        assert!(sampler.pick_filtered(&row, true, &[2]).is_none());
        row.text.clear();
        row.floor = -20.;
        assert!(sampler.pick_filtered(&row, true, &[2]).is_none());
        assert!(sampler.pick_filtered(&row, false, &[1551]).is_none());
        assert_eq!(seed, sampler.rng);
    }

    #[test]
    fn rounded_residual_can_select_an_omitted_token() {
        // Each of the 128 small additions rounds up to one ulp. A draw
        // close to one can therefore run past all the retained weights,
        // even though the remaining terms cannot increase the sum.
        let settings = json!({"temperature":1.0, "seed":91199});
        let mut sampler = Sampler::parse(&settings).unwrap();
        let mut reference = Sampler::parse(&settings).unwrap();
        let start = TEXT as usize;
        let mut v = vec![-17.5; start + 2048];
        v[start] = 0.;
        v[start + 1..start + 129].fill(-16.6);
        let row = shortlist(&v, &sampler);
        assert_eq!(row.text.len(), 129);
        assert!(sampler.pick_filtered(&row, true, &[]).is_none());
        assert_eq!(sampler.rng, reference.rng);
        let expected = full(&mut reference, &v, true, &[]);
        assert!(expected >= TEXT + 129);
        assert_eq!(sampler.pick(&v, true, &[]), expected);
        assert_eq!(sampler.rng, reference.rng);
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
