//! Routing and the CPU side of NemoChonk's latent expert pairs.
//! Router bias changes who wins. Only the unbiased scores enter the sum.
use anyhow::{Result, ensure};
use rayon::prelude::*;

pub mod host;
pub mod quant;

pub const EXPERTS: usize = 512;
pub const SELECT: usize = 10;
pub const LATENT: usize = 768;
pub const EXPANDED: usize = 4096;
pub const PLANE: usize = EXPANDED * LATENT / 32 * 17;

#[derive(Debug, Clone, Copy, Default)]
pub struct Pick {
    pub id: u16,
    pub weight: f32,
}

pub fn route(logits: &[f32], bias: &[f32], scale: f32) -> Result<[Pick; SELECT]> {
    ensure!(
        logits.len() == EXPERTS && bias.len() == EXPERTS,
        "wrong router width"
    );
    ensure!(scale.is_finite() && scale > 0.0, "invalid router scale");
    let mut best = [f32::NEG_INFINITY; SELECT];
    let mut winners = [Pick::default(); SELECT];
    for (i, (&value, &adjust)) in logits.iter().zip(bias).enumerate() {
        let w = 1.0 / (1.0 + (-value).exp());
        let rank = w + adjust;
        ensure!(
            rank.is_finite() && value.is_finite(),
            "non-finite score at {i}"
        );
        if rank <= best[SELECT - 1] {
            continue;
        }
        let mut j = SELECT - 1;
        while j != 0 && rank > best[j - 1] {
            best[j] = best[j - 1];
            winners[j] = winners[j - 1];
            j -= 1;
        }
        best[j] = rank;
        winners[j] = Pick {
            id: i as u16,
            weight: w,
        };
    }
    let mass = winners.iter().map(|x| x.weight).sum::<f32>();
    ensure!(mass > 0., "zero router mass");
    for w in &mut winners {
        w.weight *= scale / mass;
    }
    Ok(winners)
}

#[inline]
pub fn activate(x: f32) -> f32 {
    let y = 16.0 * (x.max(0.0) * 0.0625).tanh();
    y * y
}

/// One column-major GGUF matrix viewed as contiguous output rows.
/// The storage contains a 1-byte exponent followed by 16 pairs per block.
pub struct Expert<'a> {
    pub up: &'a [u8],
    pub down: &'a [u8],
}

impl<'a> Expert<'a> {
    pub fn from_layers(up: &'a [u8], down: &'a [u8], id: usize) -> Result<Self> {
        ensure!(
            id < EXPERTS && up.len() == PLANE * EXPERTS && down.len() == up.len(),
            "invalid expert layer or index"
        );
        let range = id * PLANE..(id + 1) * PLANE;
        Ok(Self {
            up: &up[range.clone()],
            down: &down[range],
        })
    }
    pub fn apply(&self, input: &[f32], output: &mut [f32], simd: bool) {
        assert_eq!(
            (self.up.len(), self.down.len(), input.len(), output.len()),
            (PLANE, PLANE, LATENT, LATENT)
        );
        let dot = quant::mx_kernel(simd);
        let mut mid = [0f32; EXPANDED];
        for (m, row) in mid
            .iter_mut()
            .zip(self.up.as_chunks::<{ PLANE / EXPANDED }>().0.iter())
        {
            *m = activate(dot(row, input));
        }
        for (o, row) in output
            .iter_mut()
            .zip(self.down.as_chunks::<{ PLANE / LATENT }>().0.iter())
        {
            *o = dot(row, &mid);
        }
    }
}

/// Host reference and fallback. Evaluate distinct experts in parallel, then
/// accumulate in routing order so the result does not depend on worker count.
pub fn mixture(xs: &[f32], layers: (&[u8], &[u8]), picks: &[Pick], out: &mut [f32]) -> Result<()> {
    ensure!(
        xs.len() == LATENT && out.len() == LATENT,
        "unexpected latent width"
    );
    let mut temp = vec![[0f32; LATENT]; picks.len()];
    temp.par_iter_mut()
        .zip(picks.par_iter())
        .try_for_each(|(dst, p)| -> Result<()> {
            Expert::from_layers(layers.0, layers.1, p.id as usize)?.apply(xs, dst, true);
            Ok(())
        })?;
    out.fill(0.);
    for (res, p) in temp.iter().zip(picks) {
        for (d, x) in out.iter_mut().zip(res) {
            *d = p.weight.mul_add(*x, *d);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable_ties_and_unbiased_weights() {
        let mut b = [0.; EXPERTS];
        b[460] = 2.;
        let r = route(&[0.; EXPERTS], &b, 3.16).unwrap();
        assert_eq!(r.map(|p| p.id), [460, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(r.iter().all(|p| (p.weight - 0.316).abs() < 1e-6));
    }
    #[test]
    fn reject_corrupt_values() {
        assert!(route(&[f32::NAN; EXPERTS], &[0.; EXPERTS], 1.).is_err());
        assert!(route(&[0.; 8], &[0.; EXPERTS], 1.).is_err());
    }
    #[test]
    fn nonlinear() {
        assert_eq!(activate(-0.15), 0.);
        assert_eq!(activate(0.), 0.);
        assert!(activate(1.) < 1. && activate(1.) > 0.99);
        assert!(activate(500.) <= 256.);
    }
}
