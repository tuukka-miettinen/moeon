//! Each head carries its own 64 by 128 matrix through the full history.
//! The three updates within a token are ordered and read the updated state.
use super::{D, Kind, Layer, Rows, rms, sigmoid};
use anyhow::Result;
use rayon::prelude::*;

const HEADS: usize = 24;
const VALUES: usize = HEADS * 64;
const CHANNELS: usize = 4 * D + 3 * VALUES;
fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    let mut partial = [0.; 16];
    for (a, b) in x.as_chunks::<16>().0.iter().zip(y.as_chunks::<16>().0) {
        for i in 0..16 {
            partial[i] += a[i] * b[i];
        }
    }
    partial.iter().sum()
}

fn update(state: &mut [f64], key: &[f64], beta: f64, value: f64) {
    let delta = beta * (value - dot(state, key));
    for (s, k) in state.iter_mut().zip(key) {
        *s += delta * k;
    }
}

impl Layer<'_> {
    fn filter(&self, x: &[Vec<f64>]) -> Result<Rows> {
        let w = self
            .tensor("ssm_conv1d", Kind::F32, &[4, CHANNELS])?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&a| f32::from_le_bytes(a) as f64)
            .collect::<Vec<_>>();
        let mut raw = self.q8("attn_q", x, D)?;
        for (row, k) in raw.iter_mut().zip(self.q8("attn_k", x, 3 * D)?) {
            row.extend(k);
        }
        for (row, v) in raw.iter_mut().zip(self.q8("attn_v", x, 3 * VALUES)?) {
            row.extend(v);
        }
        Ok((0..x.len())
            .into_par_iter()
            .map(|t| {
                let mut out = vec![0.; CHANNELS];
                for i in 0..4 {
                    if t + i < 3 {
                        continue;
                    }
                    let src = &raw[t + i - 3];
                    for (j, v) in out.iter_mut().enumerate() {
                        *v += w[j * 4 + i] * src[j];
                    }
                }
                for v in &mut out {
                    *v = silu(*v);
                }
                for vec in out[..4 * D].as_chunks_mut::<128>().0 {
                    let norm = 1. / (vec.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                    for v in vec {
                        *v *= norm;
                    }
                }
                out
            })
            .collect())
    }

    pub(super) fn delta(&self, x: &[Vec<f64>]) -> Result<Rows> {
        let filtered = self.filter(x)?;
        let alphas = self.q8("ssm_alpha", x, HEADS)?;
        let betas = self.q8("ssm_beta", x, HEADS * 3)?;
        let gates = self.q8("attn_gate", x, VALUES)?;
        let dt = self.vector("ssm_dt.bias", HEADS)?;
        let rate = self.vector("ssm_a", HEADS)?;
        let norm = self.vector("ssm_norm", VALUES)?;
        let heads = (0..HEADS)
            .into_par_iter()
            .map(|h| {
                let mut state = vec![0.; 64 * 128];
                let mut out = vec![0.; 64 * x.len()];
                for (t, row) in out.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                    let a = alphas[t][h] + dt[h];
                    let softplus = a.max(0.) + (-a.abs()).exp().ln_1p();
                    let decay = (rate[h] * softplus).exp();
                    let f = &filtered[t];
                    let q = &f[h * 128..(h + 1) * 128];
                    let beta: [f64; 3] = std::array::from_fn(|j| sigmoid(betas[t][j * HEADS + h]));
                    for (r, cell) in state.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                        for z in &mut *cell {
                            *z *= decay;
                        }
                        for (j, &b) in beta.iter().enumerate() {
                            let o = (j + 1) * D + h * 128;
                            let v = f[4 * D + j * VALUES + h * 64 + r];
                            update(cell, &f[o..o + 128], b, v);
                        }
                        row[r] = dot(cell, q) / 128f64.sqrt() * silu(gates[t][h * 64 + r]);
                    }
                    rms(row, &norm[h * 64..(h + 1) * 64]);
                }
                out
            })
            .collect::<Vec<_>>();
        let mut out = vec![vec![0.; VALUES]; x.len()];
        for (h, y) in heads.iter().enumerate() {
            for (row, src) in out.iter_mut().zip(y.as_chunks::<64>().0) {
                row[h * 64..(h + 1) * 64].copy_from_slice(src);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn updates_see_the_previous_value() {
        let mut state = [0.; 128];
        let mut k = [0.; 128];
        k[111] = 1.;
        update(&mut state, &k, 0.5, 4.);
        update(&mut state, &k, 0.25, 10.);
        assert_eq!(dot(&state, &k), 4.);
    }
}
