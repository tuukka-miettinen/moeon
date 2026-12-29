//! Check the projection activation and recurrent softplus against CPU FP64.
//! Works with the standard and fp32 builds. No model files are needed.
use anyhow::{Result, ensure};
use moeon_core::thermal::Monitor;
use moeon_hip::{Device, Launch};

fn main() -> Result<()> {
    let dev = Device::open()?;
    let mut monitor = Monitor::new(&dev.info.pci)?;

    // Sample both sides of each formula change, including the adjacent
    // representable inputs, and the small positive values before squaring.
    let mut inputs: Vec<_> = (-262144..=262144).map(|i| i as f32 / 8192.).collect();
    for x in [-16_f32, 0.125, 9., 16.] {
        inputs.extend([x.next_down(), x.next_up()]);
    }
    inputs.extend((1..=30).map(|i| 2_f32.powi(-i)));
    let src = dev.upload(&inputs)?;
    let out = dev.allocate(inputs.len() * 8)?;
    monitor.poll(&dev)?;
    // SAFETY: the kernel bounds its final group and writes two floats per input.
    unsafe {
        dev.run(
            "activation_test",
            [inputs.len().div_ceil(256) as u32, 1, 1],
            256,
            Launch::args(&[src.addr(), out.addr()], &[inputs.len() as u32]),
        )?;
    }
    dev.sync()?;
    let mut results = vec![[0_f32; 2]; inputs.len()];
    out.read(0, &mut results)?;

    let mut max_ulp = 0;
    let mut max_relative = 0_f64;
    let mut erased = 0;
    for (&x, [value, decay]) in inputs.iter().zip(results) {
        let u = f64::from(x);
        let expected = (16. * (u.max(0.) / 16.).tanh()).powi(2);
        let softplus = u.max(0.) + (-u.abs()).exp().ln_1p();
        let ulp = value.to_bits().abs_diff((expected as f32).to_bits());
        let error = (f64::from(decay) - softplus).abs();
        ensure!(value.is_finite() && value >= 0. && decay.is_finite() && decay >= 0.);
        ensure!(
            ulp <= if moeon_hip::FP32 { 6 } else { 512 },
            "activation at {x} differs by {ulp} ULP"
        );
        // The standard softplus can round 1 + exp(x) to 1. Test its
        // absolute error there. FP32 must preserve the small positive tail.
        let scale = if moeon_hip::FP32 {
            softplus
        } else {
            softplus.max(1.)
        };
        ensure!(
            error <= 4e-6 * scale,
            "softplus at {x} gave {decay}, expected {softplus}"
        );
        max_ulp = max_ulp.max(ulp);
        max_relative = max_relative.max(error / softplus);
        erased += usize::from(decay == 0.);
    }
    println!(
        "{} inputs, activation max {max_ulp} ULP, softplus max relative error {max_relative:.3e}, {erased} rounded to zero",
        inputs.len()
    );
    Ok(())
}
