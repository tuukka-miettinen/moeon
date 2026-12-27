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
    let max = logits
        .iter()
        .zip(&target)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max);
    eprintln!("single vs packed max logit difference = {max:.8}");
    ensure!(
        best(&logits) == best(&target) && max < 0.005,
        "packed sequence drift"
    );
    ensure!(
        answer(&mut e, &mut branch, logits)?.trim() == "Helsinki",
        "failed capital"
    );
    ensure!(
        answer(&mut e, &mut other, batch.pop().unwrap())?.trim() == "4",
        "failed arithmetic"
    );
    let restored = evaluate(&mut e, &mut base, &ids[5..])?;
    ensure!(restored == target, "checkpoint corruption");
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
