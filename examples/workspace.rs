//! Verify temporary expert storage across prefill, decode, interrupted
//! prompts, cache shrinkage, restoration and eight parallel sessions.
//! Run with the real MXFP4 model, GPU experts only, and an optional MTP head.
//! Set MOEON_BATCH=16384 to test the 4K boundary and a packed 16K pass.
use anyhow::{Result, ensure};
use moeon_core::{
    engine::{BetweenLayers, Config, Engine, Input},
    token::BOS,
};
struct Hook {
    called: usize,
    layer: usize,
    ids: Vec<u32>,
    scores: Vec<Vec<u32>>,
}
fn collect(row: &[f32]) -> Result<Vec<u32>> {
    ensure!(row.len() == 262144 && row.iter().all(|v| v.is_finite()));
    Ok(row.iter().map(|x| x.to_bits()).collect())
}
impl BetweenLayers for Hook {
    fn ready(&mut self) -> bool {
        // Interrupt after routed layers have used the workspace.
        self.layer += 1;
        matches!(self.layer, 6 | 22)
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
            ensure!(
                e.expert_slots().1 == 0,
                "nested pass borrowed live workspace"
            );
            self.scores.push(collect(&rows[0])?);
        }
        Ok(())
    }
}
fn run(e: &mut Engine, ids: &[u32], slots: usize) -> Result<Vec<Vec<u32>>> {
    let (limit, larger) = if e.config().batch > 4096 {
        (4096, 4097)
    } else {
        (256, 1024)
    };
    let mut h = Hook {
        called: 0,
        layer: 0,
        ids: ids.to_vec(),
        scores: vec![],
    };
    let mut s = e.state()?;
    let cap = e.resident_limit();
    let mut at = 0;
    for (i, &n) in [
        2047, 1, 1, 2, 3, 4, 5, 6, 7, 8, 7, 8, 9, 8, 2, 8, 16, 6, 8, 3, 255, 8, 256, 7, 4, 8, 257,
        8, 319, 8, 320, 8, 512, 3, 6, 8, larger, 3, 8, 8, 4096, 8, 6, 4, 8,
    ]
    .iter()
    .enumerate()
    {
        if i == 8 {
            ensure!(e.reserve(e.free()? + (121 << 20))? && e.resident_limit() < cap);
            ensure!(
                e.expert_slots().1 == slots,
                "shrinking dropped borrowed slots"
            );
        }
        if i == 11 {
            while e.resident_limit() < cap {
                let b = e.resident_limit();
                e.replenish(256 << 20)?;
                ensure!(b < e.resident_limit());
                ensure!(
                    e.expert_slots().1 == slots,
                    "restoring dropped borrowed slots"
                );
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
        if n == limit || n == larger {
            // Suspend once with shared workspace and once with the
            // whole allocation in use. Resume from an interior cut too.
            h.layer = 0;
            let cut = n / 2;
            let (rows, snaps) = e.forward_interleaved(&mut input, &[cut], Some(&mut h))?;
            let borrowed = e.expert_slots().1;
            if n == limit && slots > 0 {
                ensure!(
                    (1..slots).contains(&borrowed),
                    "expected partial reuse after resume"
                );
            } else {
                ensure!(borrowed == 0);
            }
            let next = e.forward(&mut [Input {
                state: &mut snaps.into_iter().next().unwrap().unwrap(),
                ids: &piece[cut..cut + 3],
                predict: true,
            }])?;
            h.scores.push(collect(rows[0].all().unwrap())?);
            h.scores.push(collect(&next[0])?);
        } else {
            h.scores.push(collect(&e.forward(&mut input)?[0])?);
            let borrowed = e.expert_slots().1;
            if n <= 8 {
                ensure!(borrowed == slots);
            } else if n > limit || slots == 0 {
                ensure!(borrowed == 0);
            } else {
                ensure!((1..slots).contains(&borrowed));
            }
        }
        at += n;
    }
    ensure!(h.called == 4);
    drop(s);
    ensure!(e.reserve(1500 << 20)?);
    if e.config().batch >= 16360 {
        // One short sequence straddles the first GDP stripe boundary.
        // Two interior cuts end exactly at a boundary. Exercise both
        // tails after a nested pass has reused the scratch allocation.
        let widths = [2783, 2, 13575];
        let cuts = [2782, 1, 2783];
        let mut states = (0..3).map(|_| e.state()).collect::<Result<Vec<_>>>()?;
        let mut inputs = states
            .iter_mut()
            .zip(widths)
            .map(|(state, n)| Input {
                state,
                ids: &ids[..n],
                predict: true,
            })
            .collect::<Vec<_>>();
        h.layer = 0;
        let (rows, saved) = e.forward_interleaved(&mut inputs, &cuts, Some(&mut h))?;
        ensure!(rows.len() == 3 && saved.len() == 3 && h.called == 6);
        ensure!(e.expert_slots().1 == 0);
        for (i, snapshot) in saved.into_iter().enumerate() {
            let mut snapshot = snapshot.unwrap();
            ensure!(states[i].len() == widths[i] && snapshot.len() == cuts[i]);
            h.scores.push(collect(rows[i].all().unwrap())?);
            for state in [&mut states[i], &mut snapshot] {
                let next = e.forward(&mut [Input {
                    state,
                    ids: &ids[37..40],
                    predict: true,
                }])?;
                h.scores.push(collect(&next[0])?);
            }
        }
    }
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
            let start = std::time::Instant::now();
            h.scores.extend(e.propose(&mut input, 4)?);
            if k == 1 && slots > 0 {
                println!("first proposal after lending {:?}", start.elapsed());
                ensure!(e.expert_slots().1 == 0, "draft loan survived a proposal");
            }
        }
        let lend = matches!(k, 0 | 3);
        if lend {
            e.lend_draft_experts()?;
            e.lend_draft_experts()?;
        }
        for row in e.forward(&mut input)? {
            h.scores.push(collect(&row)?);
        }
        let extra = if slots > 0 && lend && e.has_draft() {
            512
        } else {
            0
        };
        ensure!(e.expert_slots().1 == slots + extra, "wrong loan size");
        if k == 3 && slots > 0 {
            ensure!(e.set_decode_cache(false)? == 0 && e.expert_slots().1 == 0);
            ensure!(e.set_decode_cache(true)? == slots);
        }
    }
    Ok(h.scores)
}
fn main() -> Result<()> {
    let batch = std::env::var("MOEON_BATCH").map_or(Ok(4096), |s| s.parse::<usize>())?;
    let hot = match batch {
        4096 => 159,
        16384 => 135,
        _ => anyhow::bail!("set MOEON_BATCH to 4096 or 16384 for this check"),
    };
    let mut e = Engine::open(
        std::env::var("MOEON_MODEL")?.as_ref(),
        Config {
            hot,
            batch,
            ..Default::default()
        },
    )?;
    let mut ids = vec![BOS];
    e.tokenizer.append(
        &"fn test(n: usize) -> usize { n.saturating_sub(16) }\n".repeat(1200),
        &mut ids,
    );
    ensure!(
        !e.has_cpu_workers(),
        "unset MOEON_CPU_WORKERS for bitwise comparison"
    );
    e.set_decode_cache(false)?;
    let a = run(&mut e, &ids, 0)?;
    println!(
        "baseline {} rows, {} words",
        a.len(),
        a.iter().map(Vec::len).sum::<usize>()
    );
    while e.resident_limit() < hot {
        let b = e.resident_limit();
        e.replenish(128 << 20)?;
        ensure!(e.resident_limit() > b);
    }
    let slots = e.set_decode_cache(true)?;
    ensure!(slots > 0);
    println!("testing {slots} temporary slots");
    let b = run(&mut e, &ids, slots)?;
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
