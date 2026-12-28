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
    let full = engine.expert_slots().0;
    let free = engine.free()?;
    // Small loans should release a few slabs, even with 28 live banks.
    // Continue into full rounds before returning them in reverse order.
    for extra in [1, 21, 512, 1280] {
        let min = free + (extra << 20);
        ensure!(engine.reserve(min)? && engine.free()? >= min);
        let released = full - engine.expert_slots().0;
        if extra == 1 {
            ensure!(
                (1..=5).contains(&released),
                "oversized loan of {released} slots"
            );
        }
        if extra < 512 {
            continue;
        }
        let reduced = engine.resident_limit();
        ensure!(reduced < 146);
        let before = engine.free()?;
        let actual = score(&mut engine, &base, tail)?;
        ensure!(actual == expected, "score changed after reduction");
        ensure!(base.len() == 245);
        // Leave room for only part of one round. The floor must hold
        // even when the driver charges more than the requested bytes.
        let floor = engine.free()? - (32 << 20);
        let last = engine.expert_slots().0;
        engine.replenish(floor)?;
        ensure!(engine.free()? >= floor);
        ensure!((last + 1..full).contains(&engine.expert_slots().0));
        while engine.resident_limit() < 146 {
            let last = engine.expert_slots().0;
            engine.replenish(256 << 20)?;
            ensure!(engine.expert_slots().0 > last, "no memory to refill bank");
        }
        ensure!(engine.expert_slots().0 == full);
        let restored = score(&mut engine, &base, tail)?;
        ensure!(restored == expected, "score changed after restoration");
        println!(
            "146 -> {reduced} -> 146 slots, freed {} MiB, identical logits",
            (before - free) >> 20
        );
    }
    Ok(())
}
