//! Exercise the RAM tier across a partial page, a branch and complete
//! loss of the original device pages.
use anyhow::{Result, ensure};
use moeon_core::{
    engine::{Config, Engine, Input},
    state::{STATE_BYTES, State},
    token::BOS,
};
use std::time::Instant;

fn append(m: &mut Engine, s: &mut State, ids: &[u32]) -> Result<Vec<f32>> {
    Ok(m.forward(&mut [Input {
        state: s,
        ids,
        predict: true,
    }])?
    .remove(0))
}

fn main() -> Result<()> {
    let mut m = Engine::open(std::env::var("MOEON_MODEL")?.as_ref(), Config::default())?;
    let mut ids = vec![BOS];
    m.tokenizer.append(
        &"def process(record):\n    return record.name.lower()\n".repeat(220),
        &mut ids,
    );
    let mut state = m.state()?;
    append(&mut m, &mut state, &ids[..1009])?;
    let bytes = state.bytes();
    let page = state.page_bytes();
    // Four 256-token pages fit in one slab, with or without a draft.
    ensure!(state.allocations().count() == 1 && state.retained_bytes() == bytes);
    ensure!(
        state
            .page_ids()
            .zip(state.page_ids().skip(1))
            .all(|(a, b)| b - a == page as u64)
    );
    let t = Instant::now();
    let first = m.archive(&state)?;
    println!("saved {} MiB in {:?}", bytes >> 20, t.elapsed());
    let mirror = m.archive(&state)?;
    ensure!(first.bytes() == bytes && first.restore_bytes() == STATE_BYTES);
    ensure!(first.page_ids().eq(mirror.page_ids()));
    let tail = &ids[1009..1193];
    let expected = append(&mut m, &mut state, tail)?;
    // A sole device owner can append in place, detaching its partial page.
    ensure!(first.restore_bytes() == STATE_BYTES + page);
    drop(state);
    ensure!(first.restore_bytes() == bytes);
    let t = Instant::now();
    let mut fork = m.restore(&first)?;
    println!("restored {} MiB in {:?}", bytes >> 20, t.elapsed());
    ensure!(fork.allocations().count() == 1 && fork.retained_bytes() == bytes);
    let mut other = m.restore(&mirror)?;
    ensure!(fork.page_ids().eq(other.page_ids()));
    let original = other.page_ids().collect::<Vec<_>>();
    let actual = append(&mut m, &mut fork, tail)?;
    ensure!(actual == expected, "restored prefix changed logits");
    ensure!(other.len() == 1009 && other.page_ids().eq(original));
    ensure!(fork.page_ids().nth(3) != other.page_ids().nth(3));
    // The branch still retains all four original pages, plus one
    // private copy of its tail and the new continuation page.
    ensure!(fork.retained_bytes() == bytes + 2 * page);
    ensure!(fork.allocations().count() == 3);
    ensure!(other.allocations().next() == fork.allocations().next());
    let branch = m.archive(&fork)?;
    ensure!(branch.bytes() == bytes + page);
    ensure!(branch.page_ids().take(3).eq(first.page_ids().take(3)));
    ensure!(branch.page_ids().nth(3) != first.page_ids().nth(3));
    let mut different = tail[..tail.len() - 20].to_vec();
    m.tokenizer
        .append("\n# alternate continuation\nprint(617)\n", &mut different);
    ensure!(different != tail);
    let mut reference = m.restore(&first)?;
    let alternate = append(&mut m, &mut reference, &different)?;
    let altered = append(&mut m, &mut other, &different)?;
    ensure!(
        altered == alternate,
        "branch changed the alternate continuation"
    );
    ensure!(altered != expected);
    drop((fork, other, mirror, branch, reference));
    let mut last = m.restore(&first)?;
    ensure!(append(&mut m, &mut last, tail)? == expected);
    println!("host round trip, shared pages and divergent continuations passed");
    Ok(())
}
