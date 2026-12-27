//! Stress changing VRAM capacity while retaining the same live prefix.
use anyhow::{Result, ensure};
use moeon_core::{
    engine::{Config, Engine, Input},
    state::State,
    token::BOS,
};

fn score(engine: &mut Engine, base: &State, ids: &[u32]) -> Result<Vec<f32>> {
    let mut branch = engine.snapshot(base)?;
    Ok(engine
        .forward(&mut [Input {
            state: &mut branch,
            ids,
            predict: true,
        }])?
        .remove(0))
}

fn main() -> Result<()> {
    let mut engine = Engine::open(
        std::env::var("MOEON_MODEL")?.as_ref(),
        Config {
            hot: 146,
            ..Config::default()
        },
    )?;
    let mut ids = vec![BOS];
    engine
        .tokenizer
        .append(&"def square(x):\n    return x * x\n".repeat(180), &mut ids);
    let mut base = engine.state()?;
    engine.forward(&mut [Input {
        state: &mut base,
        ids: &ids[..245],
        predict: false,
    }])?;
    let tail = &ids[245..1269];
    let expected = score(&mut engine, &base, tail)?;
    let free = engine.free()?;
    // Force repeated shrink and restore, including the final partial slab.
    for step in [0, 1] {
        let min = free + (if step == 0 { 512 } else { 1280 } << 20);
        ensure!(engine.reserve(min)? && engine.free()? >= min);
        let reduced = engine.resident_limit();
        ensure!(reduced < 146);
        let before = engine.free()?;
        let actual = score(&mut engine, &base, tail)?;
        ensure!(actual == expected, "score changed after reduction");
        ensure!(base.len() == 245);
        while engine.resident_limit() < 146 {
            let last = engine.resident_limit();
            engine.replenish(256 << 20)?;
            ensure!(engine.resident_limit() > last, "no memory to refill bank");
        }
        let restored = score(&mut engine, &base, tail)?;
        ensure!(restored == expected, "score changed after restoration");
        println!(
            "146 -> {reduced} -> 146 slots, freed {} MiB, identical logits",
            (before - free) >> 20
        );
    }
    Ok(())
}
