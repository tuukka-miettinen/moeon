//! Real-weight verification. Force a correction after each possible prefix,
//! including a page crossing and the 2048-position sparse attention switch.
use anyhow::{Context, Result, ensure};
use moeon_core::{
    engine::{Engine, Input, MAX_PROPOSALS, Scores},
    state::{MAX_SEQUENCES, State},
    token::{BOS, TEXT},
};

fn run(engine: &mut Engine, state: &mut State, ids: &[u32]) -> Result<Vec<f32>> {
    Ok(engine
        .forward(&mut [Input {
            state,
            ids,
            predict: true,
        }])?
        .pop()
        .unwrap())
}
fn compare(a: &[f32], b: &[f32], step: usize) -> Result<()> {
    let max = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max);
    ensure!(
        max == 0. && a.len() == b.len(),
        "logit error {max} at row {step}"
    );
    Ok(())
}

// Offset the output window to put the same hidden rows on different
// sides of a 16-row projection boundary. Keep the expert backend fixed.
fn prompt_rows(engine: &mut Engine, ids: &[u32]) -> Result<()> {
    let mut state = engine.state()?;
    let last = run(engine, &mut state, ids)?;
    let mut rows = vec![];
    engine.score_prompt(ids, ids.len() - 22, |row| {
        rows.push(row.to_vec());
        Ok(())
    })?;
    ensure!(rows.len() == 22);
    ensure!(
        rows[21]
            .iter()
            .map(|x| x.to_bits())
            .eq(last.iter().map(|x| x.to_bits()))
    );
    let mut expected = rows[3..].iter();
    engine.score_prompt(ids, ids.len() - 19, |row| {
        let target = expected.next().context("unexpected prefill score row")?;
        ensure!(
            row.iter()
                .map(|x| x.to_bits())
                .eq(target.iter().map(|x| x.to_bits()))
        );
        Ok(())
    })?;
    ensure!(expected.next().is_none());
    ensure!(engine.score_prompt(ids, ids.len(), |_| Ok(())).is_err());
    Ok(())
}

// Fill both result layouts in turn. Use a pending token per lane for
// the draft and one extra target row per lane for verification.
fn full_batch(engine: &mut Engine, prefix: &State, ids: &[u32]) -> Result<()> {
    let mut dense = vec![];
    let mut proposals = vec![];
    for compact in [false, true] {
        let mut states = (0..MAX_SEQUENCES)
            .map(|_| engine.snapshot(prefix))
            .collect::<Result<Vec<_>>>()?;
        let mut lanes = states
            .iter_mut()
            .enumerate()
            .map(|(i, state)| Input {
                state,
                ids: &ids[i..=i],
                predict: true,
            })
            .collect::<Vec<_>>();
        if engine.has_draft() {
            let draft = engine.propose(&mut lanes, MAX_PROPOSALS)?;
            ensure!(draft.len() == lanes.len() && draft.iter().all(|v| v.len() == MAX_PROPOSALS));
            if compact {
                ensure!(draft == proposals, "full draft batch changed");
            } else {
                proposals = draft;
            }
        }
        for (i, lane) in lanes.iter_mut().enumerate() {
            lane.ids = &ids[i..i + 2];
        }
        let rows = engine
            .verify_scores(&mut lanes, compact)?
            .into_iter()
            .flat_map(|trial| trial.logits)
            .collect::<Vec<_>>();
        ensure!(rows.len() == MAX_SEQUENCES + MAX_PROPOSALS);
        if !compact {
            dense = rows;
            continue;
        }
        for (score, full) in rows.iter().zip(&dense) {
            let Scores::Greedy(scores) = score else {
                anyhow::bail!("missing reduced row")
            };
            let full = full.all().unwrap();
            let mut best = TEXT as usize;
            for i in best + 1..full.len() {
                if full[i] > full[best] {
                    best = i;
                }
            }
            ensure!(
                scores[..64] == full[..64] && scores[64] == best as f32 && scores[65] == full[best],
                "reduced scores changed in a full batch"
            );
        }
    }
    println!("full verification batch matched dense scores");
    Ok(())
}
// Mix lane lengths so the dense fallback uses output offsets rather than
// undo offsets. Check a narrow window and a deliberately overflowing one.
fn filtered_batch(engine: &mut Engine, prefix: &State, ids: &[u32]) -> Result<()> {
    for window in [-10.0, -1.0e10] {
        let mut states = (0..MAX_SEQUENCES)
            .map(|_| engine.snapshot(prefix))
            .collect::<Result<Vec<_>>>()?;
        let mut lanes = states
            .iter_mut()
            .enumerate()
            .map(|(i, state)| Input {
                state,
                ids: &ids[i..i + 1 + 2 * (i % 2)],
                predict: true,
            })
            .collect::<Vec<_>>();
        let trials = engine.verify_filtered(&mut lanes, window)?;
        ensure!(trials.len() == MAX_SEQUENCES);
        for (i, t) in trials.iter().enumerate() {
            ensure!(t.logits.len() == 1 + 2 * (i % 2));
            ensure!(t.dense(t.logits.len()).is_err());
            for (j, scores) in t.logits.iter().enumerate() {
                let Scores::Filtered(row) = scores else {
                    anyhow::bail!("missing sampling shortlist")
                };
                let full = t.dense(j)?;
                let best = full[TEXT as usize..]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                ensure!(
                    row.controls == full[..64] && row.best == best && row.floor == best + window,
                    "sampling bounds changed"
                );
                if window < -1.0e9 {
                    ensure!(row.text.is_empty(), "shortlist should report overflow");
                } else {
                    let expected = full
                        .iter()
                        .enumerate()
                        .skip(TEXT as usize)
                        .filter(|&(_, &s)| s >= row.floor)
                        .map(|(id, &s)| (id as u32, s.to_bits()))
                        .collect::<Vec<_>>();
                    let mut got = row
                        .text
                        .iter()
                        .map(|&(id, v)| (id, v.to_bits()))
                        .collect::<Vec<_>>();
                    got.sort_unstable();
                    ensure!(got == expected, "shortlist mismatch lane {i}, row {j}");
                }
            }
        }
        for (i, t) in trials.into_iter().enumerate() {
            t.commit(&mut states[i], 1)?;
        }
    }
    println!("full sampling batch matched dense scores, including overflow");
    Ok(())
}

fn main() -> Result<()> {
    let mut engine = Engine::open(std::env::var("MOEON_MODEL")?.as_ref(), Default::default())?;
    let mut ids = vec![BOS];
    engine.tokenizer.append(
        &"pub fn double(x: i32) -> i32 { x + x }\n".repeat(155),
        &mut ids,
    );
    let mut left = engine.state()?;
    let mut right = engine.state()?;
    run(&mut engine, &mut left, &ids[..254])?;
    run(&mut engine, &mut right, &ids[..2046])?;
    full_batch(&mut engine, &left, &ids[51..])?;
    filtered_batch(&mut engine, &left, &ids[51..])?;
    let mut refs = [vec![], vec![]];
    let mut guesses = [vec![], vec![]];
    let mut follow = [vec![], vec![]];
    let inputs = [&ids[51..56], &ids[716..721]];
    let correct = [1552, 1250, 1824, 2535];
    engine.set_reference(true);
    for (i, prefix) in [&left, &right].into_iter().enumerate() {
        let mut state = engine.snapshot(prefix)?;
        for (row, id) in inputs[i].iter().enumerate() {
            refs[i].push(run(&mut engine, &mut state, &[*id])?);
            if engine.has_draft() {
                let draft = engine.propose(
                    &mut [Input {
                        state: &mut state,
                        ids: &correct[..1],
                        predict: false,
                    }],
                    3,
                )?;
                guesses[i].push(draft[0].clone());
            }
            let mut branch = engine.snapshot(&state)?;
            follow[i].push(run(&mut engine, &mut branch, &correct[..=row.min(3)])?);
        }
    }
    engine.set_reference(false);
    {
        let mut a = engine.snapshot(&left)?;
        let mut b = engine.snapshot(&right)?;
        let compact = engine.verify_scores(
            &mut [
                Input {
                    state: &mut a,
                    ids: inputs[0],
                    predict: true,
                },
                Input {
                    state: &mut b,
                    ids: inputs[1],
                    predict: true,
                },
            ],
            true,
        )?;
        for (i, (trial, state)) in compact.into_iter().zip([&mut a, &mut b]).enumerate() {
            for (row, logits) in trial.logits.iter().enumerate() {
                let full = &refs[i][row];
                for (text, allowed) in [
                    (true, &[2u32, 9, 34][..]),
                    (true, &[35][..]),
                    (true, &[][..]),
                    (false, &[2, 9][..]),
                ] {
                    let start = if text { 1000 } else { full.len() };
                    let mut best = (0, f32::NEG_INFINITY);
                    for id in allowed
                        .iter()
                        .copied()
                        .chain(start as u32..full.len() as u32)
                    {
                        if full[id as usize] > best.1 {
                            best = (id, full[id as usize]);
                        }
                    }
                    ensure!(
                        logits.greedy(text, allowed)? == best.0,
                        "greedy score or mask drift"
                    );
                }
            }
            trial.commit(state, i + 1)?;
        }
        println!("ten reduced vocabulary rows match four dense selection masks");
    }
    for keep in 1..=5 {
        let mut a = engine.snapshot(&left)?;
        let mut b = engine.snapshot(&right)?;
        let trials = engine.verify(&mut [
            Input {
                state: &mut a,
                ids: inputs[0],
                predict: true,
            },
            Input {
                state: &mut b,
                ids: inputs[1],
                predict: true,
            },
        ])?;
        for (i, (trial, state)) in trials.into_iter().zip([&mut a, &mut b]).enumerate() {
            ensure!(trial.logits.len() == 5);
            for (row, logits) in trial.logits.iter().enumerate() {
                compare(logits.all().unwrap(), &refs[i][row], row)?;
            }
            let n = if i == 0 { keep } else { 6 - keep };
            trial.commit(state, n)?;
            ensure!(state.len() == [254, 2046][i] + n);
        }
        for (i, state) in [&mut a, &mut b].into_iter().enumerate() {
            let n = if i == 0 { keep } else { 6 - keep };
            if engine.has_draft() {
                let draft = engine.propose(
                    &mut [Input {
                        state,
                        ids: &correct[..1],
                        predict: false,
                    }],
                    3,
                )?;
                ensure!(
                    draft[0] == guesses[i][n - 1],
                    "draft state drift after rollback"
                );
            }
            let actual = run(&mut engine, state, &correct[..n.min(4)])?;
            compare(&actual, &follow[i][n - 1], n)?;
        }
        println!(
            "verified two lanes with {keep} and {} inputs retained",
            6 - keep
        );
    }
    let trial = engine
        .verify(&mut [Input {
            state: &mut left,
            ids: inputs[0],
            predict: true,
        }])?
        .pop()
        .unwrap();
    ensure!(
        trial.commit(&mut right, 1).is_err(),
        "accepted foreign checkpoint"
    );
    engine.with_gpu_experts(|e| prompt_rows(e, &ids[..254]))?;
    println!(
        "all logits matched direct execution including corrected continuations and prefill windows"
    );
    Ok(())
}
