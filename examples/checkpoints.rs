//! Real-weight checks for a prefix captured mid-prefill. Compare a resumed
//! branch with an independent prefill stopped at exactly the same token.
use anyhow::{Result, ensure};
use moeon_core::{
    engine::{Engine, Input},
    state::State,
    token::BOS,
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
        max == 0.
            && a.len() == b.len()
            && !a.is_empty()
            && a.iter().chain(b).all(|x| x.is_finite()),
        "logit error {max} at row {step}"
    );
    Ok(())
}

fn guess(engine: &mut Engine, state: &mut State) -> Result<Vec<u32>> {
    if !engine.has_draft() {
        return Ok(vec![]);
    }
    Ok(engine
        .propose(
            &mut [Input {
                state,
                ids: &[1552],
                predict: false,
            }],
            3,
        )?
        .remove(0))
}

struct Interrupt {
    layer: usize,
    state: State,
}
impl moeon_core::engine::BetweenLayers for Interrupt {
    fn ready(&mut self) -> bool {
        self.layer += 1;
        matches!(self.layer, 1 | 13 | 27 | 39)
    }
    fn run(&mut self, model: &mut Engine) -> Result<()> {
        // Exercise both the private draft pages and the verification
        // buffer while the other lanes have incomplete checkpoints.
        let _ = guess(model, &mut self.state)?;
        let trial = model
            .verify(&mut [Input {
                state: &mut self.state,
                ids: &[1552, 1250, 1824],
                predict: true,
            }])?
            .remove(0);
        trial.commit(&mut self.state, 1)
    }
}

fn packed(
    engine: &mut Engine,
    base: [&State; 2],
    rows: [&[u32]; 2],
    cuts: [usize; 2],
    exact: bool,
) -> Result<()> {
    let mut left = engine.snapshot(base[0])?;
    let mut right = engine.snapshot(base[1])?;
    let pause = rows[0].len() > 8 && engine.can_interleave()?;
    let mut other = Interrupt {
        layer: 0,
        state: engine.snapshot(base[0])?,
    };
    let (outputs, mut snapshots) = engine.forward_interleaved(
        &mut [
            Input {
                state: &mut left,
                ids: rows[0],
                predict: true,
            },
            Input {
                state: &mut right,
                ids: rows[1],
                predict: true,
            },
        ],
        &cuts,
        if pause { Some(&mut other) } else { None },
    )?;
    if pause {
        ensure!(other.state.len() == base[0].len() + 4);
        println!("four suspended-layer verifications completed");
    }
    let mut a = engine.snapshot(base[0])?;
    let mut b = engine.snapshot(base[1])?;
    let expected = engine.forward(&mut [
        Input {
            state: &mut a,
            ids: rows[0],
            predict: true,
        },
        Input {
            state: &mut b,
            ids: rows[1],
            predict: true,
        },
    ])?;
    for (i, current) in [&mut left, &mut right].into_iter().enumerate() {
        let n = cuts[i];
        compare(outputs[i].all().unwrap(), &expected[i], n)?;
        ensure!(current.len() == base[i].len() + rows[i].len());
        let Some(mut restored) = snapshots[i].take() else {
            ensure!(n == 0);
            continue;
        };
        ensure!(n > 0 && restored.len() == base[i].len() + n);
        let prefix: Vec<_> = restored.page_ids().collect();
        ensure!(
            current
                .page_ids()
                .take(prefix.len())
                .eq(prefix.iter().copied())
        );
        let mut branch = engine.snapshot(base[i])?;
        run(engine, &mut branch, &rows[i][..n])?;
        let expected = guess(engine, &mut branch)?;
        let actual = guess(engine, &mut restored)?;
        if exact {
            ensure!(expected == actual, "MTP shift at {n}");
        }
        let correction = [1552, 1250, 1824, 2535];
        let reference = run(engine, &mut branch, &correction)?;
        let result = run(engine, &mut restored, &correction)?;
        if exact {
            compare(&result, &reference, n)?;
        } else {
            ensure!(result.iter().all(|x| x.is_finite()));
        }
        // The divergent tail must not corrupt the original continuation.
        let original = if i == 0 { &mut a } else { &mut b };
        compare(
            &run(engine, current, &correction)?,
            &run(engine, original, &correction)?,
            n,
        )?;
    }
    println!(
        "full logits and private branches checked, cuts {cuts:?}, compare split logits {exact}"
    );
    Ok(())
}

// Compare with two independent, single-cut passes at the same batch
// size. Changing the batch shape would also change matrix tiling.
fn paired(engine: &mut Engine, prefix: &State, fresh: &[u32], cuts: [usize; 2]) -> Result<()> {
    let capture = |engine: &mut Engine, cuts: &[usize]| {
        let mut state = engine.snapshot(prefix)?;
        engine.forward_marked(
            &mut [Input {
                state: &mut state,
                ids: fresh,
                predict: true,
            }],
            cuts,
        )
    };
    let (main, mut pair) = capture(engine, &cuts)?;
    ensure!(pair.len() == 2);
    for (saved, cut) in pair.iter_mut().zip(cuts) {
        let (scores, mut one) = capture(engine, &[cut])?;
        compare(main[0].all().unwrap(), scores[0].all().unwrap(), cut)?;
        let mut a = saved.take().unwrap();
        let mut b = one[0].take().unwrap();
        ensure!(a.len() == prefix.len() + cut && b.len() == a.len());
        ensure!(guess(engine, &mut a)? == guess(engine, &mut b)?);
        for id in [187, 83, 91] {
            compare(
                &run(engine, &mut a, &[id])?,
                &run(engine, &mut b, &[id])?,
                cut,
            )?;
        }
    }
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
    for bad in [&[][..], &[4][..], &[5][..], &[1, 2][..]] {
        ensure!(
            engine
                .forward_marked(
                    &mut [Input {
                        state: &mut left,
                        ids: &ids[5..9],
                        predict: false
                    }],
                    bad
                )
                .is_err()
        );
        ensure!(left.len() == 254);
    }
    paired(&mut engine, &left, &ids[254..822], [2, 513])?;
    paired(&mut engine, &right, &ids[51..64], [1, 9])?;
    let base = [&left, &right];
    for cuts in [[1, 3], [2, 2], [3, 1], [0, 2], [0, 0]] {
        packed(
            &mut engine,
            base,
            [&ids[51..55], &ids[716..720]],
            cuts,
            true,
        )?;
    }
    // Long chunks can select FP16 matrix tiles and different reduction
    // orders. Test split equality using the FP32 reference path.
    engine.set_reference(true);
    packed(
        &mut engine,
        base,
        [&ids[50..76], &ids[712..744]],
        [17, 25],
        true,
    )?;
    engine.set_reference(false);
    packed(
        &mut engine,
        base,
        [&ids[51..307], &ids[716..844]],
        [127, 64],
        false,
    )?;
    println!("all intermediate prefix checks passed");
    Ok(())
}
