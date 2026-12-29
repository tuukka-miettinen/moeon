//! Expand the same synthetic binary16 values to the active GPU cache layout.
use anyhow::Result;
use moeon_hip::{Buffer, Device};

pub fn upload(dev: &Device, bits: &[u16]) -> Result<Buffer> {
    if moeon_hip::FP32 {
        let data: Vec<_> = bits
            .iter()
            .map(|&v| half::f16::from_bits(v).to_f32())
            .collect();
        dev.upload(&data)
    } else {
        dev.upload(bits)
    }
}
