//! Compare resident and live-spilled KV using identical GPU expert arithmetic.
//! Exercise a packed prompt, a shared snapshot, archive restore and a rejected
//! speculative suffix which crosses an attention page boundary.
use anyhow::{Result, ensure};
use moeon_core::{
    engine::{Config, Engine, Input},
    state::{PAGE, State},
    token::BOS,
};

fn input<'a>(state: &'a mut State, ids: &'a [u32]) -> Input<'a> {
    Input {
        state,
        ids,
        predict: true,
    }
}

fn replay(e: &mut Engine, spill: bool) -> Result<(Vec<u32>, Vec<u32>)> {
    let mut ids = vec![BOS];
    for i in 0..1800 {
        e.tokenizer
            .append(&format!("let item_{i:04} = {i} * 5;\n"), &mut ids);
    }
    let mut s = e.state()?;
    let mut other = e.state()?;
    let mut bits = Vec::new();
    let mut add = |row: &[f32]| -> Result<()> {
        ensure!(row.len() == 262144 && row.iter().all(|v| v.is_finite()));
        bits.extend(row.iter().map(|x| x.to_bits()));
        Ok(())
    };
    add(&e.forward(&mut [input(&mut s, &ids[..8192])])?[0])?;
    let end = 8192 + PAGE - 2;
    for row in e.forward(&mut [
        input(&mut other, &ids[..128]),
        input(&mut s, &ids[8192..end]),
    ])? {
        add(&row)?;
    }
    let (active, moved) = e.kv_spill_bytes();
    let expected = if spill {
        4096 / PAGE * s.page_bytes()
    } else {
        0
    };
    ensure!(active == expected && moved == expected);
    ensure!(e.kv_index_bytes() == expected / 5);
    ensure!(
        e.kv_staged_bytes()
            == if spill {
                4096 / PAGE * moeon_core::state::PAGE_BYTES
            } else {
                0
            }
    );
    let snapshot = e.snapshot(&s)?;
    let archived = e.archive(&s)?;
    // A dense short lane and a sparse spilled lane must use their
    // own tables in both the selector and the gathered reduction.
    let mut branch = e.snapshot(&s)?;
    for row in e.forward(&mut [
        input(&mut other, &ids[128..129]),
        input(&mut branch, &ids[end..end + 2]),
    ])? {
        add(&row)?;
    }
    drop(branch);
    // A small edit from a cached checkpoint uses the tiled attention
    // path while the original page table still points into RAM.
    let mut branch = e.snapshot(&s)?;
    let staged_before = e.kv_staged_bytes();
    add(&e.forward(&mut [input(&mut branch, &ids[end..end + 17])])?[0])?;
    ensure!(e.kv_staged_bytes() == staged_before);
    drop(branch);
    let mut proposals = Vec::new();
    if e.has_draft() {
        proposals = e
            .propose(&mut [input(&mut s, &ids[end..=end])], 3)?
            .remove(0);
        ensure!(proposals.len() == 3 && s.len() == end);
    }
    let trial = e
        .verify(&mut [input(&mut s, &ids[end..end + 4])])?
        .remove(0);
    for row in &trial.logits {
        add(row.all().unwrap())?;
    }
    trial.commit(&mut s, 1)?;
    ensure!(s.len() == end + 1);
    let after_rollback = e
        .forward(&mut [input(&mut s, &ids[end + 1..end + 3])])?
        .remove(0);
    drop(s);
    drop(snapshot);
    let mut restored = e.restore(&archived)?;
    drop(archived);
    e.forward(&mut [input(&mut restored, &ids[end..=end])])?;
    let direct = e
        .forward(&mut [input(&mut restored, &ids[end + 1..end + 3])])?
        .remove(0);
    ensure!(
        direct
            .iter()
            .zip(&after_rollback)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "rollback changed the continuation"
    );
    add(&direct)?;
    drop(restored);
    ensure!(e.kv_spill_bytes() == (0, expected));
    ensure!(e.kv_index_bytes() == 0);
    Ok((bits, proposals))
}

fn main() -> Result<()> {
    let run = |spill| -> Result<_> {
        let config = Config {
            hot: 128,
            batch: 8192,
            kv_spill: usize::from(spill),
            kv_window: 1,
            ..Config::default()
        };
        let mut engine = Engine::open(std::env::var("MOEON_MODEL")?.as_ref(), config)?;
        engine.with_gpu_experts(|e| replay(e, spill))
    };
    let baseline = run(false)?;
    let streamed = run(true)?;
    ensure!(
        baseline == streamed,
        "live KV spill changed scores or draft IDs"
    );
    println!(
        "Matched {} FP32 scores and {} proposals, including rollback and restore",
        baseline.0.len(),
        baseline.1.len()
    );
    Ok(())
}
