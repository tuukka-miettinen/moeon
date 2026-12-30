//! Check that pausing a large append during index selection preserves
//! the final state, an interior checkpoint and a short interactive stream.
//! Pass `--long` to cross the long-context key filtering threshold.
use anyhow::{Result, ensure};
use moeon_core::{
    engine::{BetweenLayers, Config, Engine, Input},
    state::State,
    token::BOS,
};

struct Interrupt {
    turns: usize,
    history: State,
    reply: Vec<u32>,
}

fn bits(out: &mut Vec<u32>, scores: &[f32]) -> Result<()> {
    ensure!(scores.len() == 262144 && scores.iter().all(|v| v.is_finite()));
    out.extend(scores.iter().map(|x| x.to_bits()));
    Ok(())
}

fn append(e: &mut Engine, state: &mut State, ids: &[u32], out: &mut Vec<u32>) -> Result<()> {
    let rows = e.forward(&mut [Input {
        state,
        ids,
        predict: true,
    }])?;
    bits(out, &rows[0])
}

impl BetweenLayers for Interrupt {
    fn ready(&mut self) -> bool {
        true
    }
    fn run(&mut self, e: &mut Engine) -> Result<()> {
        self.turns += 1;
        // Reuse the main engine's page and row tables, as well as the
        // actual projections and attention scratch being tested.
        let token = if self.turns == 1 { BOS } else { 1241 };
        append(e, &mut self.history, &[token], &mut self.reply)?;
        Ok(())
    }
}

fn probe(
    e: &mut Engine,
    base: &State,
    data: &[u32],
    hook: Option<&mut dyn BetweenLayers>,
) -> Result<Vec<u32>> {
    let mut scores = vec![];
    let mut s = e.snapshot(base)?;
    let cut = data.len() / 2 + 5;
    let (outputs, mut snapshots) = e.forward_interleaved(
        &mut [Input {
            state: &mut s,
            ids: data,
            predict: true,
        }],
        &[cut],
        hook,
    )?;
    bits(&mut scores, outputs[0].all().unwrap())?;
    let mut m = snapshots.pop().flatten().unwrap();
    ensure!(m.len() == base.len() + cut && s.len() == base.len() + data.len());
    append(e, &mut m, &data[cut..cut + 5], &mut scores)?;
    append(e, &mut s, &data[7..10], &mut scores)?;
    if e.has_draft() {
        let ids = e
            .propose(
                &mut [Input {
                    state: &mut s,
                    ids: &data[10..11],
                    predict: false,
                }],
                3,
            )?
            .remove(0);
        ensure!(ids.len() == 3);
        scores.extend(ids);
    }
    Ok(scores)
}

fn check(e: &mut Engine, history: usize) -> Result<()> {
    let mut ids = vec![BOS];
    for i in 0.. {
        e.tokenizer.append(
            &format!("fn branch_{i:04}() -> usize {{ {i} * 5 }}\n"),
            &mut ids,
        );
        if ids.len() >= history + 16384 {
            break;
        }
    }
    let mut base = e.state()?;
    for chunk in ids[..history].chunks(16384) {
        e.forward(&mut [Input {
            state: &mut base,
            ids: chunk,
            predict: false,
        }])?;
    }
    let extension = &ids[history..history + 16384];
    let expected = probe(e, &base, extension, None)?;
    let mut hook = Interrupt {
        turns: 0,
        history: e.state()?,
        reply: Vec::new(),
    };
    let result = probe(e, &base, extension, Some(&mut hook))?;
    ensure!(
        hook.turns > 39,
        "expected a turn inside an index search, got {} turns",
        hook.turns
    );
    ensure!(
        result == expected,
        "append changed a score or draft proposal"
    );
    let mut reference = Interrupt {
        turns: 0,
        history: e.state()?,
        reply: Vec::new(),
    };
    for _ in 0..hook.turns {
        reference.run(e)?;
    }
    ensure!(reference.reply == hook.reply, "short reply changed");
    println!(
        "Matched {} FP32 scores and {} proposals across {} interruptions",
        (3 + hook.turns) * 262144,
        expected.len() - 3 * 262144,
        hook.turns
    );
    Ok(())
}

fn main() -> Result<()> {
    let history = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => 65536,
        [arg] if arg == "--long" => 196608,
        _ => anyhow::bail!("usage: interrupt [--long]"),
    };
    let config = Config {
        hot: 128,
        context: history + 32768,
        batch: 16384,
        kv_spill: 1,
        kv_window: 1,
        ..Config::default()
    };
    let mut e = Engine::open(std::env::var("MOEON_MODEL")?.as_ref(), config)?;
    e.with_gpu_experts(|e| check(e, history))
}
