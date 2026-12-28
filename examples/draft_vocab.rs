//! Check short and full draft searches at the same fixed code positions.
use anyhow::{Result, ensure};
use moeon_core::{
    engine::{Engine, Input},
    token::BOS,
};
use std::time::Instant;

fn main() -> Result<()> {
    let mut engine = Engine::open(std::env::var("MOEON_MODEL")?.as_ref(), Default::default())?;
    ensure!(
        engine.has_draft(),
        "set MOEON_MTP to the separate draft checkpoint"
    );
    let mut ids = vec![BOS];
    for i in 1..=64 {
        engine.tokenizer.append(
            &format!("fn add_{i}(x: u32) -> u32 {{ x + {i} }}\n"),
            &mut ids,
        );
    }
    for bad in [0, 1023, 5000, 262145] {
        ensure!(engine.set_draft_vocabulary(bad).is_err());
    }
    let mut left = engine.state()?;
    let mut right = engine.state()?;
    let limits = [262144, 131072, 65536, 32768, 16384];
    let mut elapsed = [vec![], vec![], vec![], vec![], vec![]];
    let mut agreed = [0; 5];
    let mut examples = 0;
    for start in (0..ids.len() - 44).step_by(32).take(24) {
        let slices = [&ids[start..start + 32], &ids[start + 7..start + 39]];
        engine.forward(&mut [
            Input {
                state: &mut left,
                ids: slices[0],
                predict: false,
            },
            Input {
                state: &mut right,
                ids: slices[1],
                predict: false,
            },
        ])?;
        let mut results = vec![vec![]; limits.len()];
        for i in 0..limits.len() {
            let slot = (i + examples / 2) % limits.len();
            engine.set_draft_vocabulary(limits[slot])?;
            let now = Instant::now();
            let proposals = engine.propose(
                &mut [
                    Input {
                        state: &mut left,
                        ids: &ids[start + 32..start + 33],
                        predict: false,
                    },
                    Input {
                        state: &mut right,
                        ids: &ids[start + 39..start + 40],
                        predict: false,
                    },
                ],
                2,
            )?;
            elapsed[slot].push(now.elapsed().as_micros());
            ensure!(proposals.len() == 2);
            for row in &proposals {
                ensure!(row.len() == 2 && row.iter().all(|&id| (id as usize) < limits[slot]));
            }
            results[slot] = proposals;
        }
        let full = &results[0];
        for (i, pair) in results.iter().enumerate() {
            for (p, q) in pair.iter().zip(full) {
                if q.iter().all(|&id| (id as usize) < limits[i]) {
                    ensure!(p == q, "restricted search changed an in-range winner");
                }
                agreed[i] += usize::from(p == q);
            }
        }
        examples += 2;
    }
    ensure!(examples > 0);
    for (i, times) in elapsed.iter_mut().enumerate() {
        times.sort_unstable();
        println!(
            "{} candidates, {}/{} proposal pairs agree with full search, {} us median",
            limits[i],
            agreed[i],
            examples,
            times[times.len() / 2]
        );
    }
    Ok(())
}
