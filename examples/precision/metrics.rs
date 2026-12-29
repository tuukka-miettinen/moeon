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
        let sum: f64 = scores.iter().map(|&v| (f64::from(v) - peak).exp()).sum();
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
            kl += prob * (lp - lq);
            tv += (prob - lq.exp()).abs();
            self.different_scores += u64::from(a.to_bits() != b.to_bits());
        }
        let kl = kl.max(0.0);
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
}
