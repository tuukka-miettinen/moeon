//! Verify temporary expert storage across prefill, decode, interrupted
//! prompts, cache shrinkage, restoration and eight parallel sessions.
//! Run with the real MXFP4 model, GPU experts only, and an optional MTP head.
use anyhow::{Result, ensure};
use moeon_core::{
    engine::{BetweenLayers, Config, Engine, Input},
    token::BOS,
};
struct Hook {
    called: usize,
    ids: Vec<u32>,
    scores: Vec<Vec<u32>>,
}
fn collect(row: &[f32]) -> Result<Vec<u32>> {
    ensure!(row.iter().all(|v| v.is_finite()));
    Ok(row.iter().map(|x| x.to_bits()).collect())
}
impl BetweenLayers for Hook {
    fn ready(&mut self) -> bool {
        self.called < 2
    }
    fn run(&mut self, e: &mut Engine) -> Result<()> {
        self.called += 1;
        let mut s = e.state()?;
        for _ in 0..3 {
            let rows = e.forward(&mut [Input {
                state: &mut s,
                ids: &self.ids[1..9],
                predict: true,
            }])?;
            self.scores.push(collect(&rows[0])?);
        }
        Ok(())
    }
}
fn run(e: &mut Engine, ids: &[u32]) -> Result<Vec<Vec<u32>>> {
    let mut h = Hook {
        called: 0,
        ids: ids.to_vec(),
        scores: vec![],
    };
    let mut s = e.state()?;
    let cap = e.resident_limit();
    let mut at = 0;
    for (i, &n) in [
        2047, 1, 1, 2, 3, 4, 5, 6, 7, 8, 7, 8, 9, 8, 2, 8, 16, 6, 8, 3, 256, 7, 4, 8, 512, 3, 6, 8,
        1024, 3, 8, 8, 4096, 8, 6, 4, 8,
    ]
    .iter()
    .enumerate()
    {
        if i == 8 {
            ensure!(e.reserve(e.free()? + (121 << 20))? && e.resident_limit() < cap);
        }
        if i == 11 {
            while e.resident_limit() < cap {
                let b = e.resident_limit();
                e.replenish(256 << 20)?;
                ensure!(b < e.resident_limit());
            }
        }
        let piece = &ids[at..at + n];
        if i > 0 && n <= 8 && e.has_draft() {
            let ids = &piece[..1];
            h.scores.push(
                e.propose(
                    &mut [Input {
                        state: &mut s,
                        ids,
                        predict: true,
                    }],
                    4,
                )?
                .pop()
                .unwrap(),
            );
        }
        let mut input = [Input {
            state: &mut s,
            ids: piece,
            predict: true,
        }];
        if n == 1024 {
            let (rows, snaps) = e.forward_interleaved(&mut input, &[512], Some(&mut h))?;
            let next = e.forward(&mut [Input {
                state: &mut snaps.into_iter().next().unwrap().unwrap(),
                ids: &piece[512..515],
                predict: true,
            }])?;
            h.scores.push(collect(rows[0].all().unwrap())?);
            h.scores.push(collect(&next[0])?);
        } else {
            h.scores.push(collect(&e.forward(&mut input)?[0])?);
        }
        at += n;
    }
    ensure!(h.called == 2);
    drop(s);
    ensure!(e.reserve(1500 << 20)?);
    let mut lanes = (0..8).map(|_| e.state()).collect::<Result<Vec<_>>>()?;
    for k in 0..6 {
        let mut input = lanes
            .iter_mut()
            .enumerate()
            .map(|(i, state)| Input {
                state,
                ids: &ids[100 * k + i..100 * k + i + 1],
                predict: true,
            })
            .collect::<Vec<_>>();
        if k > 0 && e.has_draft() {
            h.scores.extend(e.propose(&mut input, 4)?);
        }
        for row in e.forward(&mut input)? {
            h.scores.push(collect(&row)?);
        }
    }
    Ok(h.scores)
}
fn main() -> Result<()> {
    let mut e = Engine::open(
        std::env::var("MOEON_MODEL")?.as_ref(),
        Config {
            hot: 159,
            batch: 4096,
            ..Default::default()
        },
    )?;
    let mut ids = vec![BOS];
    e.tokenizer.append(
        &"fn test(n: usize) -> usize { n.saturating_sub(16) }\n".repeat(900),
        &mut ids,
    );
    ensure!(
        !e.has_cpu_workers(),
        "unset MOEON_CPU_WORKERS for bitwise comparison"
    );
    e.set_decode_cache(false)?;
    let a = run(&mut e, &ids)?;
    println!(
        "baseline {} rows, {} words",
        a.len(),
        a.iter().map(Vec::len).sum::<usize>()
    );
    while e.resident_limit() < 159 {
        let b = e.resident_limit();
        e.replenish(128 << 20)?;
        ensure!(e.resident_limit() > b);
    }
    let slots = e.set_decode_cache(true)?;
    ensure!(slots > 0);
    println!("testing {slots} temporary slots");
    let b = run(&mut e, &ids)?;
    ensure!(a.len() == b.len(), "row count changed");
    let mut errors = 0;
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        if x != y {
            ensure!(x.len() == y.len(), "width changed at row {i}");
            let max = x
                .iter()
                .zip(y)
                .map(|(&l, &r)| (f32::from_bits(l) - f32::from_bits(r)).abs())
                .fold(0., f32::max);
            println!("row {i} error {max}");
            errors += 1;
        }
    }
    ensure!(errors == 0, "{errors} differences");
    println!(
        "all {} evaluations matched, {} logits, {} proposals",
        a.len(),
        a.iter()
            .filter(|v| v.len() > 4)
            .map(Vec::len)
            .sum::<usize>(),
        a.iter()
            .filter(|v| v.len() <= 4)
            .map(Vec::len)
            .sum::<usize>()
    );
    Ok(())
}
