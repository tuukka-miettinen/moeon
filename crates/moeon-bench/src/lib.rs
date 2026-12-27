//! Synchronized, repeatable, model-backed benchmarks.
use anyhow::Result;
use moeon_core::{check, gguf::Weights};
use moeon_hip::Device;
use serde_json::json;
use std::path::Path;

/// Report resident GPU execution separately from CPU computation. Neither
/// measures disk access or the cost of transferring weights during inference.
pub fn routed(dir: &Path, block: usize, steps: u32) -> Result<()> {
    let w = Weights::open(dir)?;
    let dev = Device::open()?;
    dev.check()?;
    let mut samples = vec![];
    for token in [4721, 7654, 30001] {
        samples.push(check::layer(&w, &dev, block, token, steps)?);
    }
    let report = json!({
        "version":env!("CARGO_PKG_VERSION"),"model":w.meta.text.get("general.name"),
        "workload":"injected embeddings, top-10 expert pairs, warm weights",
        "scope":"one routed layer; excludes routing, transfer and setup; CPU includes mixture, GPU matrices only",
        "samples":samples
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
pub mod turn;
