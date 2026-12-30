//! Compare resident and live-spilled KV using identical GPU expert arithmetic.
//! Exercise a packed prompt, forks before and after eviction, archive restore
//! and a rejected speculative suffix across an attention page boundary.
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
    let (first, mut saved) = e.forward_marked(&mut [input(&mut s, &ids[..8192])], &[4095])?;
    add(first[0].all().unwrap())?;
    let mut shorter = saved.pop().flatten().unwrap();
    let mut sibling = e.snapshot(&s)?;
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
    let staged = if spill {
        4096 / PAGE * moeon_core::state::PAGE_BYTES
    } else {
        0
    };
    ensure!(e.kv_staged_bytes() == staged);
    // The sibling still names the original device pages. One batch
    // should share both their host copy and each layer's DMA transfer.
    let mut newer = e.snapshot(&s)?;
    for row in e.forward(&mut [
        input(&mut sibling, &ids[8192..8216]),
        input(&mut newer, &ids[end..end + 20]),
    ])? {
        add(&row)?;
    }
    let prefix = |state: &State| state.page_ids().take(4096 / PAGE).collect::<Vec<_>>();
    ensure!(prefix(&sibling) == prefix(&newer));
    ensure!(e.kv_spill_bytes() == (expected, expected));
    ensure!(e.kv_staged_bytes() == 2 * staged);
    drop(sibling);
    drop(newer);
    // The checkpoint can own the last device reference to its partial
    // page. Replacing just the final token must invalidate its old mirror.
    let mut changed = ids[4095..8192].to_vec();
    changed[0] = (changed[0] + 1) % 262144;
    add(&e.forward(&mut [input(&mut shorter, &changed)])?[0])?;
    add(&e.forward(&mut [input(&mut shorter, &ids[8192..8194])])?[0])?;
    ensure!(prefix(&shorter).last() != prefix(&s).last() || !spill);
    ensure!(e.kv_spill_bytes() == (2 * expected, 2 * expected));
    ensure!(e.kv_index_bytes() == 2 * expected / 5);
    drop(shorter);
    ensure!(e.kv_spill_bytes() == (expected, 2 * expected));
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
    // A dense tail shares a tile with a sparse edit. The gather only
    // writes valid positions, so masked lanes must use initialized slots.
    let mut fresh = e.state()?;
    let mut edited = e.snapshot(&s)?;
    for row in e.forward(&mut [
        input(&mut fresh, &ids[..7]),
        input(&mut edited, &ids[end..end + 12]),
    ])? {
        add(&row)?;
    }
    ensure!(e.kv_staged_bytes() == staged_before);
    drop(edited);
    drop(fresh);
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
    ensure!(e.kv_spill_bytes() == (0, 2 * expected));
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
        "Matched {} FP32 scores and {} proposals, including shared pages, rollback and restore",
        baseline.0.len(),
        baseline.1.len()
    );
    Ok(())
}
