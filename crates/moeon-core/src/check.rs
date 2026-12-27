//! A small, real-weight workload for the routed part of one block.
//! Inject a known input after loading its actual embedding. This checks
//! numerics independently of attention, sampling and the HTTP server.
use crate::gguf::{Kind, Weights};
use anyhow::{Result, ensure};
use half::f16;
use moeon_hip::{Device, Launch};
use moeon_router::{EXPANDED, EXPERTS, Expert, LATENT, PLANE, SELECT, mixture, quant, route};
use std::time::Instant;

pub fn embedding(weights: &Weights, id: u32) -> Result<Vec<f32>> {
    let t = weights.checked("token_embd.weight", Kind::Q8, &[3072, 262144])?;
    ensure!(id < 262144, "unknown token");
    let start = id as usize * 3264;
    let mut dst = Vec::with_capacity(3072);
    for block in t[start..start + 3264].as_chunks::<34>().0 {
        let s = f16::from_le_bytes([block[0], block[1]]).to_f32();
        dst.extend(block[2..].iter().map(|&x| x as i8 as f32 * s));
    }
    Ok(dst)
}

pub fn rms(v: &mut [f32], g: &[f32]) {
    assert_eq!(v.len(), g.len());
    let inv = (v.iter().map(|x| x * x).sum::<f32>() / (v.len() as f32) + 1e-5_f32)
        .sqrt()
        .recip();
    for (x, w) in v.iter_mut().zip(g) {
        *x *= inv * w;
    }
}

#[derive(Debug, serde::Serialize)]
pub struct LayerSample {
    pub block: usize,
    pub token: u32,
    pub routed: Vec<u16>,
    pub iterations: u32,
    pub cpu_mixture_us: f64,
    pub gpu_resident_pair_us: f64,
    pub pair_nrmse: f64,
    pub projection_nrmse: f64,
    pub gpu: String,
    pub cpu_fast_path: bool,
    pub threads: usize,
}

pub fn nrmse(actual: &[f32], reference: &[f32]) -> Result<f64> {
    ensure!(actual.len() == reference.len(), "mismatched lengths");
    let power = reference.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
    let error = reference
        .iter()
        .zip(actual)
        .map(|(&v, &w)| ((v - w) as f64).powi(2))
        .sum::<f64>();
    ensure!(
        power.is_finite() && power > 0.0 && error.is_finite(),
        "invalid result"
    );
    Ok((error / power).sqrt())
}

pub fn layer(w: &Weights, dev: &Device, block: usize, token: u32, n: u32) -> Result<LayerSample> {
    ensure!((1..=1000).contains(&n), "choose 1–1000 iterations");
    let data = |name: &str, t: Kind, s: &[usize]| w.checked(&format!("blk.{block}.{name}"), t, s);
    let params = |name: &str, s: &[usize]| -> Result<&[f32]> {
        let bytes = data(name, Kind::F32, s)?;
        bytemuck::try_cast_slice(bytes).map_err(|_| anyhow::anyhow!("unaligned {name}"))
    };
    let mut x = embedding(w, token)?;
    rms(&mut x, params("ffn_pre_exp_norm.weight", &[3072])?);
    let gate = params("ffn_gate_inp.weight", &[3072, 512])?;
    let bias = params("exp_probs_b.bias", &[512])?;
    let logits = gate
        .as_chunks::<3072>()
        .0
        .iter()
        .map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>())
        .collect::<Vec<_>>();
    let chosen = route(&logits, bias, 3.16)?;
    let proj = data("ffn_latent_down.weight", Kind::Q8, &[3072, LATENT])?;
    let qdot = quant::q8_kernel(true);
    let latent = proj
        .as_chunks::<3264>()
        .0
        .iter()
        .map(|r| qdot(r, &x))
        .collect::<Vec<_>>();
    let a = data(
        "ffn_up_exps.weight",
        Kind::Mx4,
        &[LATENT, EXPANDED, EXPERTS],
    )?;
    let b = data(
        "ffn_down_exps.weight",
        Kind::Mx4,
        &[EXPANDED, LATENT, EXPERTS],
    )?;
    let mut reference = [0.; LATENT];
    mixture(&latent, (a, b), &chosen, &mut reference)?;
    let start = Instant::now();
    for _ in 0..n.min(30) {
        mixture(&latent, (a, b), &chosen, &mut reference)?;
        std::hint::black_box(&reference);
    }
    let cpu = start.elapsed().as_secs_f64() * 1e6 / n.min(30) as f64;
    let bank = dev.allocate(2 * SELECT * PLANE)?;
    let mut jobs = vec![];
    for (j, p) in chosen.iter().enumerate() {
        let pair = Expert::from_layers(a, b, p.id as usize)?;
        bank.write(2 * j * PLANE, pair.up)?;
        bank.write((2 * j + 1) * PLANE, pair.down)?;
        let base = bank.addr() + (2 * j * PLANE) as u64;
        jobs.push([base, base + PLANE as u64, (j as u64) << 32]);
    }
    let jobs = dev.upload(&jobs)?;
    let signal = dev.upload(&x)?;
    let projection = dev.upload(proj)?;
    let input = dev.allocate(LATENT * 4)?;
    let mid = dev.allocate(EXPANDED * SELECT * 4)?;
    let output = dev.allocate(LATENT * SELECT * 4)?;
    // SAFETY: checked Q8 matrix, one 3072-wide input, 768 outputs.
    unsafe {
        dev.run(
            "mat8",
            [96, 1, 1],
            256,
            Launch::args(
                &[projection.addr(), signal.addr(), input.addr()],
                &[3072, 768, 768, 0],
            ),
        )?;
    }
    dev.sync()?;
    let mut gpu_x = [0.; LATENT];
    input.read(0, &mut gpu_x)?;
    let proj_err = nrmse(&gpu_x, &latent)?;
    ensure!(proj_err < 1e-4, "latent projection error: {proj_err:.6}");
    // Isolate both MXFP4 matrices from differences in projection order.
    input.write(0, &latent)?;
    let pair = || -> Result<()> {
        // SAFETY: 10 distinct tasks, each references a complete checked
        // weight pair and a disjoint 4096/768 float output slice.
        unsafe {
            dev.run(
                "mx_up",
                [512, SELECT as u32, 1],
                256,
                Launch::args(&[jobs.addr(), input.addr(), mid.addr()], &[]),
            )?;
            dev.run(
                "mx_down",
                [96, SELECT as u32, 1],
                256,
                Launch::args(&[jobs.addr(), mid.addr(), output.addr()], &[]),
            )?;
        }
        Ok(())
    };
    for _ in 0..3 {
        pair()?;
    }
    dev.sync()?;
    let start = Instant::now();
    for _ in 0..n {
        pair()?;
    }
    dev.sync()?;
    let gpu = start.elapsed().as_secs_f64() * 1e6 / n as f64;
    let mut dst = vec![0f32; LATENT * SELECT];
    output.read(0, &mut dst)?;
    let mut sum = [0.; LATENT];
    for (p, row) in chosen.iter().zip(dst.as_chunks::<LATENT>().0.iter()) {
        for (y, r) in sum.iter_mut().zip(row) {
            *y = p.weight.mul_add(*r, *y);
        }
    }
    let pair_err = nrmse(&sum, &reference)?;
    ensure!(pair_err < 0.0002, "MXFP4 error: {pair_err:.6}");
    Ok(LayerSample {
        block,
        token,
        routed: chosen.iter().map(|p| p.id).collect(),
        iterations: n,
        cpu_mixture_us: cpu,
        gpu_resident_pair_us: gpu,
        pair_nrmse: pair_err,
        projection_nrmse: proj_err,
        gpu: dev.info.name.clone(),
        cpu_fast_path: quant::fast_cpu(),
        threads: rayon::current_num_threads(),
    })
}
