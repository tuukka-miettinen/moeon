//! Real-weight checks for chunk boundaries, packed sequences, prefix
//! branching and retrieval past the 2048-position sparse attention cutoff.
use anyhow::{Result, ensure};
use moeon_core::{
    engine::{Engine, Input},
    state::State,
    token::*,
};
fn query(e: &Engine, s: &str) -> Vec<u32> {
    let mut ids = vec![BOS, INST];
    e.tokenizer.append(s, &mut ids);
    ids.extend([END_INST, THINK, END_THINK]);
    ids
}
fn evaluate(e: &mut Engine, s: &mut State, ids: &[u32]) -> Result<Vec<f32>> {
    let mut logits = None;
    let size = e.config().batch;
    for chunk in ids.chunks(size) {
        let predict = chunk.as_ptr_range().end == ids.as_ptr_range().end;
        logits = e
            .forward(&mut [Input {
                state: s,
                ids: chunk,
                predict,
            }])?
            .pop();
    }
    Ok(logits.unwrap())
}
fn best(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}
fn identical(a: &[f32], b: &[f32]) -> bool {
    !a.is_empty()
        && a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
}
fn check_batch(name: &str, target: &[f32], other: &[f32]) -> Result<()> {
    ensure!(
        !target.is_empty()
            && target.len() == other.len()
            && target.iter().chain(other).all(|x| x.is_finite())
    );
    let max = other
        .iter()
        .zip(target)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max);
    eprintln!("single vs {name} max logit difference = {max:.8}");
    ensure!(
        best(other) == best(target) && max < 0.005,
        "{name} sequence drift"
    );
    Ok(())
}
fn answer(e: &mut Engine, s: &mut State, mut logits: Vec<f32>) -> Result<String> {
    let mut buf = vec![];
    for _ in 0..32 {
        let id = best(&logits);
        if id == EOS {
            return Ok(String::from_utf8(buf)?);
        }
        buf.extend(e.tokenizer.bytes(id));
        logits = evaluate(e, s, &[id])?;
    }
    anyhow::bail!("no EOS in 32 tokens")
}
fn main() -> Result<()> {
    let mut e = Engine::open(std::env::var("MOEON_MODEL")?.as_ref(), Default::default())?;
    let ids = query(&e, "What is the capital of Finland? Answer in one word.");
    let mut single = e.state()?;
    let target = evaluate(&mut e, &mut single, &ids)?;
    let mut base = e.state()?;
    evaluate(&mut e, &mut base, &ids[..5])?;
    let mut branch = e.snapshot(&base)?;
    let mut other = e.state()?;
    let math = query(&e, "What is 2 + 2? Only the number.");
    let mut batch = e.forward(&mut [
        Input {
            state: &mut other,
            ids: &math,
            predict: true,
        },
        Input {
            state: &mut branch,
            ids: &ids[5..],
            predict: true,
        },
    ])?;
    let logits = batch.pop().unwrap();
    check_batch("packed", &target, &logits)?;
    ensure!(
        answer(&mut e, &mut branch, logits)?.trim() == "Helsinki",
        "failed capital"
    );
    ensure!(
        answer(&mut e, &mut other, batch.pop().unwrap())?.trim() == "4",
        "failed arithmetic"
    );
    let restored = evaluate(&mut e, &mut base, &ids[5..])?;
    // Keep the chunk boundaries identical to isolate the snapshot.
    let mut fresh = e.state()?;
    evaluate(&mut e, &mut fresh, &ids[..5])?;
    let split = evaluate(&mut e, &mut fresh, &ids[5..])?;
    ensure!(identical(&restored, &split), "checkpoint corruption");
    check_batch("split", &target, &split)?;
    // The sparse down projection sums eight partials for up to 16 rows.
    // Only the unsplit 17-token prompt crosses into the other sum order.
    let columns = std::env::var("MOEON_SPARSE_EXPERTS").as_deref() == Ok("1")
        && std::env::var_os("MOEON_REFERENCE").is_none();
    if !columns {
        ensure!(identical(&restored, &target), "single-pass drift");
    }
    // Keep placement fixed across cuts. Overwrite the parent's next token
    // to check that the snapshot owns its continuation.
    if !e.has_cpu_workers() {
        for cut in 1..ids.len() {
            let mut parent = e.state()?;
            evaluate(&mut e, &mut parent, &ids[..cut])?;
            let mut snapshot = e.snapshot(&parent)?;
            evaluate(&mut e, &mut parent, &math[..3])?;
            let result = evaluate(&mut e, &mut snapshot, &ids[cut..])?;
            ensure!(identical(&result, &split), "snapshot drift at cut {cut}");
        }
        eprintln!("all {} split positions matched bit for bit", ids.len() - 1);
    }
    eprintln!("arithmetic, geography, packed and forked states passed");
    if std::env::args().any(|a| a == "--long") {
        let mut s = String::new();
        for i in 0..160 {
            if i == 68 {
                s.push_str("The test code is PINE-834.\n");
            }
            s.push_str(&format!(
                "row {i:05}  red blue yellow green white orange purple brown black.\n"
            ));
        }
        s.push_str("\nWhat is the test code? Return the code only.");
        let long = query(&e, &s);
        ensure!(long.len() > 2048);
        let mut state = e.state()?;
        let logits = evaluate(&mut e, &mut state, &long)?;
        let reply = answer(&mut e, &mut state, logits)?;
        eprintln!("{} token retrieval: {reply}", long.len());
        ensure!(reply.trim() == "PINE-834", "failed retrieval");
    }
    Ok(())
}
