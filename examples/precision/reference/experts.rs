//! Evaluate each selected expert once per group of input tokens, then
//! accumulate its contribution in the original per-token rank order.
use super::{D, Kind, Layer, Rows, activation, rms, sigmoid};
use anyhow::{Result, ensure};
use rayon::prelude::*;

const EXPERTS: usize = 512;
const SELECT: usize = 10;
const LATENT: usize = 768;
const EXPANDED: usize = 4096;
const PLANE: usize = LATENT * EXPANDED / 32 * 17;

struct Pick {
    expert: usize,
    weight: f64,
    row: usize,
}

fn select(logits: &[f64], bias: &[f64]) -> Vec<Pick> {
    let mut scores = logits
        .iter()
        .zip(bias)
        .enumerate()
        .map(|(index, (&z, &b))| {
            let p = sigmoid(z);
            (p + b, index, p)
        })
        .collect::<Vec<_>>();
    scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    // Bias affects membership only. Weights use the unmodified sigmoid.
    let top = &scores[..SELECT];
    let mass = top.iter().map(|x| x.2).sum::<f64>();
    top.iter()
        .map(|&(_, expert, p)| Pick {
            expert,
            weight: p * (3.16 / mass),
            row: 0,
        })
        .collect()
}

fn unpack(w: &[u8], out: &mut [f64]) -> Result<()> {
    const LEVEL: [f64; 16] = [
        0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
    ];
    assert_eq!(w.len() * 32, out.len() * 17);
    for (b, d) in w
        .as_chunks::<17>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<32>().0)
    {
        ensure!(b[0] != 255, "invalid MXFP4 exponent");
        // E8M0 is an unsigned exponent biased by 127. All 255 valid
        // scales, including 2^-127, are normal positive f64 values.
        let scale = f64::from_bits((u64::from(b[0]) + 1023 - 127) << 52);
        for (i, &byte) in b[1..].iter().enumerate() {
            d[i] = scale * LEVEL[usize::from(byte & 15)];
            d[i + 16] = scale * LEVEL[usize::from(byte >> 4)];
        }
    }
    Ok(())
}

impl Layer<'_> {
    fn expert(&self, weights: &[u8], x: &[f64], up: bool) -> Result<Vec<f64>> {
        let (width, height, block) = if up {
            (LATENT, EXPANDED, 256)
        } else {
            (EXPANDED, LATENT, 96)
        };
        let n = x.len() / width;
        let mut output = vec![0.; n * height];
        let mut tile = vec![0.; block * width];
        let mut projected = vec![0.; block * n];
        for (i, packed) in weights.chunks_exact(block * width / 32 * 17).enumerate() {
            unpack(packed, &mut tile)?;
            self.blas.gemm(x, &tile, &mut projected, width, true);
            for (dst, src) in output
                .chunks_exact_mut(height)
                .zip(projected.chunks_exact(block))
            {
                dst[i * block..(i + 1) * block].copy_from_slice(src);
            }
        }
        if up {
            for v in &mut output {
                *v = activation(*v);
            }
        }
        Ok(output)
    }
    pub(super) fn routed(&self, x: &[Vec<f64>]) -> Result<Rows> {
        let logits = self.project("ffn_gate_inp", x, EXPERTS, Kind::F32)?;
        let bias = self.vector("exp_probs_b.bias", EXPERTS)?;
        let latents = self.q8("ffn_latent_down", x, LATENT)?;
        let mut picks = logits
            .par_iter()
            .map(|z| select(z, &bias))
            .collect::<Vec<_>>();
        let mut jobs = vec![Vec::new(); EXPERTS];
        for (t, row) in picks.iter_mut().enumerate() {
            for p in row {
                let list = &mut jobs[p.expert];
                p.row = list.len();
                list.push(t);
            }
        }
        let up = self.tensor("ffn_up_exps", Kind::Mx4, &[LATENT, EXPANDED, EXPERTS])?;
        let down = self.tensor("ffn_down_exps", Kind::Mx4, &[EXPANDED, LATENT, EXPERTS])?;
        let outputs = jobs
            .par_iter()
            .enumerate()
            .map(|(e, rows)| -> Result<Vec<f64>> {
                if rows.is_empty() {
                    return Ok(vec![]);
                }
                let mut input = Vec::with_capacity(rows.len() * LATENT);
                for &t in rows {
                    input.extend_from_slice(&latents[t]);
                }
                let range = e * PLANE..(e + 1) * PLANE;
                let hidden = self.expert(&up[range.clone()], &input, true)?;
                self.expert(&down[range], &hidden, false)
            })
            .collect::<Result<Vec<_>>>()?;
        let norm = self.vector("ffn_routed_norm", LATENT)?;
        let combined: Rows = picks
            .par_iter()
            .map(|choices| {
                let mut dst = vec![0.; LATENT];
                for p in choices {
                    let src = &outputs[p.expert][p.row * LATENT..(p.row + 1) * LATENT];
                    for (u, v) in dst.iter_mut().zip(src) {
                        *u += v * p.weight;
                    }
                }
                rms(&mut dst, &norm);
                dst
            })
            .collect();
        self.q8("ffn_latent_up", &combined, D)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mx4_uses_two_halves_and_one_power_of_two() {
        let mut b = [0; 17];
        b[0] = 126;
        b[1] = 0xf1;
        b[16] = 0xba;
        let mut out = [0.; 32];
        unpack(&b, &mut out).unwrap();
        assert_eq!(
            [out[0], out[16], out[15], out[31]],
            [0.25, -3., -0.5, -0.75]
        );
        b[0] = 0;
        unpack(&b, &mut out).unwrap();
        assert_eq!(out[0], 2.0_f64.powi(-128));
        b[0] = 255;
        assert!(unpack(&b, &mut out).is_err());
    }
    #[test]
    fn router_bias_selects_without_reweighting() {
        let mut bias = [0.; EXPERTS];
        bias[211] = 1.;
        let top = select(&[0.; EXPERTS], &bias);
        assert_eq!(top[0].expert, 211);
        assert_eq!(top[9].expert, 8);
        assert!(top.iter().all(|p| (p.weight - 0.316).abs() < 1e-14));
    }
}
