//! Measure memory reserved by HIP for a 16K-token attention table.
//! Run this on an idle device, otherwise unrelated allocations can
//! change the free memory count. Does not require a model.
use anyhow::Result;
use moeon_core::state::{PAGE, PAGE_BYTES};
use moeon_hip::Device;

fn main() -> Result<()> {
    let dev = Device::open()?;
    const COUNT: usize = 16384 / PAGE;
    println!("layers pages_per_allocation allocations payload_mib reserved_mib");
    for layers in [8, 9] {
        let bytes = PAGE_BYTES / 8 * layers;
        for group in [1, 2, 4, 7, 8, 12, 16, 32] {
            let before = dev.free()?;
            let mut bufs = Vec::new();
            for offset in (0..COUNT).step_by(group) {
                bufs.push(dev.allocate(group.min(COUNT - offset) * bytes)?);
            }
            dev.sync()?;
            let after = dev.free()?;
            println!(
                "{layers} {group} {} {} {:.2}",
                bufs.len(),
                (COUNT * bytes) >> 20,
                (before as f64 - after as f64) / 1048576.
            );
            drop(bufs);
        }
    }
    Ok(())
}
