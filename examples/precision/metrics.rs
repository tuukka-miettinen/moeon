use anyhow::{Result, ensure};

/// Online sample moments. Adjacent tokens share context, so the standard
/// error here describes position-wise variation within this replay.
#[derive(Default)]
pub struct Mean {
    pub n: usize,
    pub value: f64,
    m2: f64,
}

impl Mean {
    fn add(&mut self, x: f64) {
        self.n += 1;
        let delta = x - self.value;
        self.value += delta / self.n as f64;
        self.m2 += delta * (x - self.value);
    }

    pub fn se(&self) -> Option<f64> {
        (self.n >= 2).then(|| (self.m2 / (self.n - 1) as f64 / self.n as f64).sqrt())
    }
}

#[derive(Default)]
pub struct Summary {
    pub kl: Mean,
    pub tv: Mean,
    pub nll_change: Mean,
    pub matches: usize,
    pub different_scores: u64,
}

pub struct Position {
    pub reference: usize,
    pub candidate: usize,
    pub kl: f64,
    pub tv: f64,
    pub nll_change: Option<f64>,
}

/// Keep the maximum separate to avoid losing the log normalizer when
/// a large constant has been added to every score.
struct Distribution {
    winner: usize,
    peak: f64,
    log_sum: f64,
}

impl Distribution {
    fn new(scores: &[f32]) -> Result<Self> {
        let mut winner = 0;
        for (i, &v) in scores.iter().enumerate() {
            ensure!(v.is_finite(), "non-finite logit at token {i}");
            if v > scores[winner] {
                winner = i;
            }
        }
        let peak = f64::from(scores[winner]);
        // A long tail can matter even if adding each entry to the
        // largest one individually would round the contribution to zero.
        let mut sum = 0.;
        let mut correction = 0.;
        for &v in scores {
            let term = (f64::from(v) - peak).exp() - correction;
            let total = sum + term;
            correction = (total - sum) - term;
            sum = total;
        }
        Ok(Self {
            winner,
            peak,
            log_sum: sum.ln(),
        })
    }

    fn log_p(&self, x: f32) -> f64 {
        f64::from(x) - self.peak - self.log_sum
    }
}

impl Summary {
    pub fn observe(
        &mut self,
        reference: &[f32],
        candidate: &[f32],
        next: Option<u32>,
    ) -> Result<Position> {
        ensure!(
            !reference.is_empty() && reference.len() == candidate.len(),
            "invalid vocabulary"
        );
        let next = next.map(|t| t as usize);
        ensure!(
            next.is_none_or(|t| t < reference.len()),
            "unknown next token"
        );
        let p = Distribution::new(reference)?;
        let q = Distribution::new(candidate)?;
        let mut kl = 0.;
        let mut tv = 0.;
        for (&a, &b) in reference.iter().zip(candidate) {
            let lp = p.log_p(a);
            let lq = q.log_p(b);
            let prob = lp.exp();
            // Add q-p to each KL term. These adjustments sum to zero
            // and leave nonnegative terms even for nearly equal scores.
            // With d = ln(q/p), the result is p * (expm1(d) - d).
            // For widely separated logits, computing q directly avoids
            // overflow in q/p, even if p underflows to zero.
            let d = lq - lp;
            if d.abs() < 0.5 {
                let change = d.exp_m1();
                kl += prob * (change - d);
                tv += prob * change.abs();
            } else {
                let change = lq.exp() - prob;
                kl += change - prob * d;
                tv += change.abs();
            }
            self.different_scores += u64::from(a.to_bits() != b.to_bits());
        }
        let tv = tv * 0.5;
        let nll_change = next.map(|t| p.log_p(reference[t]) - q.log_p(candidate[t]));
        if let Some(delta) = nll_change {
            self.nll_change.add(delta);
        }
        self.matches += usize::from(p.winner == q.winner);
        self.kl.add(kl);
        self.tv.add(tv);
        Ok(Position {
            reference: p.winner,
            candidate: q.winner,
            kl,
            tv,
            nll_change,
        })
    }

    pub fn within_one_percent(&self) -> bool {
        self.kl.n > 0 && self.kl.n - self.matches <= self.kl.n / 100
    }
}

/// Compare two engines on the same input positions against one reference.
/// For a token where their choices differ, either one or neither can agree
/// with the reference. These counts distinguish a correction from a change.
#[derive(Default)]
pub struct Paired {
    pub candidate_only: usize,
    pub baseline_only: usize,
    pub neither: usize,
    pub kl: Mean,
    pub tv: Mean,
    pub nll_change: Mean,
    /// One paired mean per document, independent of the number of labels.
    pub documents: Mean,
    document: Mean,
}

impl Paired {
    pub fn add(&mut self, candidate: &Position, baseline: &Position) {
        debug_assert_eq!(candidate.reference, baseline.reference);
        if candidate.candidate != baseline.candidate {
            if candidate.candidate == candidate.reference {
                self.candidate_only += 1;
            } else if baseline.candidate == baseline.reference {
                self.baseline_only += 1;
            } else {
                self.neither += 1;
            }
        }
        self.kl.add(candidate.kl - baseline.kl);
        self.tv.add(candidate.tv - baseline.tv);
        if let (Some(a), Some(b)) = (candidate.nll_change, baseline.nll_change) {
            self.nll_change.add(a - b);
            self.document.add(a - b);
        }
    }

    pub fn finish_document(&mut self) -> Result<()> {
        let loss = std::mem::take(&mut self.document);
        ensure!(loss.n > 0, "missing paired next-token labels");
        self.documents.add(loss.value);
        Ok(())
    }

    /// An engineering margin for an independent set. Adjacent labels share
    /// context, so use variation across whole documents for this check.
    pub fn validation_bound(&self) -> Option<f64> {
        Some(self.documents.value + 2. * self.documents.se()?)
    }

    pub fn disagreements(&self) -> usize {
        self.candidate_only + self.baseline_only + self.neither
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_do_not_imply_equal_scores() -> Result<()> {
        let mut s = Summary::default();
        let row = s.observe(&[2., 2., -1.], &[1002., 1002., 999.], None)?;
        assert_eq!((row.reference, row.candidate), (0, 0));
        assert_eq!((row.kl, row.tv), (0., 0.));
        assert_eq!(s.matches, 1);
        assert_eq!(s.different_scores, 3);
        assert_eq!(s.nll_change.n, 0);
        assert!(s.kl.se().is_none());
        Ok(())
    }

    #[test]
    fn close_distributions_retain_small_positive_kl() -> Result<()> {
        let mut s = Summary::default();
        let x = 1e-7_f32;
        let row = s.observe(&[0., 0.], &[x, -x], None)?;
        // KL is log(cosh(x)), which agrees with x²/2 to this accuracy.
        let expected = 0.5 * f64::from(x).powi(2);
        assert!((row.kl / expected - 1.).abs() < 1e-8);
        Ok(())
    }

    #[test]
    fn many_small_probabilities_contribute_to_the_normalizer() -> Result<()> {
        let mut s = Summary::default();
        let mut p = vec![-40.; 4096];
        let mut q = vec![-41.; 4096];
        p[0] = 0.;
        q[0] = 0.;
        let row = s.observe(&p, &q, Some(0))?;
        let a = 4095. * (-40_f64).exp();
        let b = 4095. * (-41_f64).exp();
        let loss = b.ln_1p() - a.ln_1p();
        assert!((row.nll_change.unwrap() - loss).abs() < 3e-16);
        assert!((row.kl - (loss + a / (1. + a))).abs() < 1e-26);
        Ok(())
    }

    #[test]
    fn large_logit_gaps_do_not_require_a_finite_probability_ratio() -> Result<()> {
        let mut s = Summary::default();
        let row = s.observe(&[1000., -1000.], &[-1000., 1000.], Some(0))?;
        assert_eq!((row.kl, row.tv, row.nll_change), (2000., 1., Some(2000.)));
        Ok(())
    }

    #[test]
    fn reference_first_and_loss_positive_when_candidate_is_worse() -> Result<()> {
        let mut s = Summary::default();
        // Uniform reference versus probabilities 1/4 and 3/4.
        let q = [0., 3_f32.ln()];
        let a = s.observe(&[0., 0.], &q, Some(0))?;
        let b = s.observe(&[0., 0.], &q, Some(1))?;
        assert!((a.kl - 0.5 * (4_f64 / 3.).ln()).abs() < 1e-7);
        assert!((a.tv - 0.25).abs() < 1e-7);
        assert!((a.nll_change.unwrap() - 2_f64.ln()).abs() < 1e-7);
        assert!(b.nll_change.unwrap() < 0.);
        assert!((s.nll_change.se().unwrap() - 0.5 * 3_f64.ln()).abs() < 1e-7);
        assert_eq!(s.matches, 0);
        Ok(())
    }

    #[test]
    fn reject_invalid_inputs_and_preserve_signed_zero() -> Result<()> {
        let mut s = Summary::default();
        assert!(s.observe(&[], &[], None).is_err());
        assert!(s.observe(&[0.], &[1., 1.], None).is_err());
        assert!(s.observe(&[0.], &[f32::NAN], None).is_err());
        assert!(s.observe(&[f32::INFINITY], &[0.], None).is_err());
        assert!(s.observe(&[0.], &[0.], Some(1)).is_err());
        assert_eq!(s.kl.n, 0);
        s.observe(&[-0.], &[0.], Some(0))?;
        assert_eq!(s.different_scores, 1);
        Ok(())
    }

    #[test]
    fn one_percent_uses_integer_counts() -> Result<()> {
        let mut s = Summary::default();
        assert!(!s.within_one_percent());
        for i in 0..404 {
            let other = if i < 4 { [0., 1.] } else { [1., 0.] };
            s.observe(&[1., 0.], &other, None)?;
        }
        assert!(s.within_one_percent());
        s.matches -= 1;
        assert!(!s.within_one_percent());
        Ok(())
    }

    #[test]
    fn paired_differences_use_the_same_positions() -> Result<()> {
        let r = [1., 0., 0.];
        let a = [0., 1., 0.];
        let b = [0., 0., 1.];
        let mut candidate = Summary::default();
        let mut baseline = Summary::default();
        let mut changes = Paired::default();
        for (c, d, next) in [
            (r, a, Some(0)),
            (a, r, Some(0)),
            (a, b, Some(2)),
            (a, a, None),
        ] {
            let first = candidate.observe(&r, &c, next)?;
            let second = baseline.observe(&r, &d, next)?;
            changes.add(&first, &second);
        }
        assert_eq!(changes.disagreements(), 3);
        assert_eq!(changes.candidate_only, 1);
        assert_eq!(changes.baseline_only, 1);
        assert_eq!(changes.neither, 1);
        assert_eq!(changes.kl.n, 4);
        assert!(changes.kl.value.abs() < 1e-14);
        assert!(changes.tv.value.abs() < 1e-14);
        assert_eq!(changes.nll_change.n, 3);
        assert!((changes.nll_change.value - 1. / 3.).abs() < 1e-14);
        assert!((changes.nll_change.se().unwrap() - 2. / 3.).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn paired_gain_has_negative_sign() -> Result<()> {
        let r = [1., 0.];
        let mut s = Summary::default();
        let perfect = s.observe(&r, &r, Some(0))?;
        let worse = s.observe(&r, &[0., 1.], Some(0))?;
        let mut changes = Paired::default();
        changes.add(&perfect, &worse);
        assert!(changes.kl.value < 0.);
        assert!(changes.tv.value < 0.);
        assert!((changes.nll_change.value + 1.).abs() < 1e-14);
        Ok(())
    }
}
