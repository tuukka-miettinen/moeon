//! A single model load and a small, exact regression fixture. Only the
//! trusted build writes the fixture. The checker never updates it.
use super::VOCAB;
use anyhow::{Context, Result, ensure};
use clap::Args;
use moeon_core::{
    engine::{Config, Engine, Input, Scores},
    residency::Traffic,
    token::{BOS, END_THINK, EOS, THINK},
};
use std::{
    fs::File,
    io::{Read, Write},
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(Args)]
pub(super) struct Quick {
    /// Prompt arithmetic for this replay. Overrides MOEON_PREFILL.
    #[arg(long, value_name = "fast|accurate")]
    prefill: Option<moeon_core::engine::Prefill>,
    /// Create a new local baseline with the trusted build.
    #[arg(long, required_unless_present = "check", conflicts_with = "check")]
    save: Option<PathBuf>,
    /// Check every recorded bit against an existing baseline.
    #[arg(long)]
    check: Option<PathBuf>,
    #[arg(long, default_value_t = 166)]
    hot: usize,
    #[arg(long, default_value_t = 16384)]
    batch: usize,
}

// Bump the version if the order or meaning of any field changes.
const MAGIC: &[u8] = b"moeon-quick-v2\n";
const LEGACY: &[u8] = b"moeon-quick-v1\n";

// Keep the CLI name stable while distinguishing the numerical baseline.
// The accurate and FP32 calculations retain their existing fixture IDs.
fn replay_profile(profile: &str) -> &str {
    match profile {
        "fast" => "fast-scaled-q8",
        _ => profile,
    }
}

enum Replay<'a> {
    Save(Vec<u8>),
    Check(&'a [u8]),
}

impl<'a> Replay<'a> {
    fn save(profile: &str) -> Self {
        Self::Save([MAGIC, replay_profile(profile).as_bytes(), b"\n"].concat())
    }

    fn check(bytes: &'a [u8], profile: &str) -> Result<Self> {
        if let Some(data) = bytes.strip_prefix(LEGACY) {
            // Version 1 predates fast prefill. The old production and FP32
            // fixtures are untagged and still require an exact comparison.
            ensure!(
                profile != "fast",
                "legacy replay, use --prefill accurate for the previous production baseline"
            );
            return Ok(Self::Check(data));
        }
        let data = bytes
            .strip_prefix(MAGIC)
            .context("invalid quick replay header")?;
        let end = data
            .iter()
            .position(|&b| b == b'\n')
            .context("missing replay profile")?;
        let expected = replay_profile(profile);
        ensure!(
            data[..end] == *expected.as_bytes(),
            "quick replay profile mismatch, expected {expected}"
        );
        Ok(Self::Check(&data[end + 1..]))
    }

    fn words(&mut self, what: &str, values: impl ExactSizeIterator<Item = u32>) -> Result<()> {
        let count = u32::try_from(values.len())?;
        match self {
            Self::Save(out) => {
                out.extend(count.to_le_bytes());
                out.extend(values.flat_map(u32::to_le_bytes));
            }
            Self::Check(input) => {
                let Some((len, data)) = input.split_first_chunk::<4>() else {
                    anyhow::bail!("truncated baseline at {what}");
                };
                ensure!(u32::from_le_bytes(*len) == count, "{what} length changed");
                let (data, rest) = data
                    .split_at_checked(count as usize * 4)
                    .with_context(|| format!("truncated baseline at {what}"))?;
                for (i, (word, got)) in data.as_chunks::<4>().0.iter().zip(values).enumerate() {
                    let expected = u32::from_le_bytes(*word);
                    ensure!(
                        got == expected,
                        "{what} index {i}: expected {expected:#010x}, got {got:#010x}"
                    );
                }
                *input = rest;
            }
        }
        Ok(())
    }

    fn logits(&mut self, row: &[f32]) -> Result<()> {
        ensure!(row.len() == VOCAB, "incomplete vocabulary");
        ensure!(row.iter().all(|v| v.is_finite()), "non-finite logit");
        self.words("FP32 logit", row.iter().map(|x| x.to_bits()))
    }

    fn finish(&self) -> Result<()> {
        if let Self::Check(rest) = self {
            ensure!(rest.is_empty(), "unexpected trailing baseline data");
        }
        Ok(())
    }
}

// Measure only the existing calls. Fixture comparisons, file I/O and model
// loading are outside these intervals. Timings never enter the fixture.
struct Start {
    time: Instant,
    paused: Duration,
    traffic: Traffic,
}

impl Start {
    fn new(engine: &Engine) -> Self {
        Self {
            time: Instant::now(),
            paused: engine.monitor.paused,
            traffic: engine.traffic,
        }
    }

    fn finish(self, engine: &Engine, phase: &mut Phase, rows: usize) {
        phase.calls += 1;
        phase.rows += rows;
        phase.wall += self.time.elapsed();
        phase.paused += engine.monitor.paused - self.paused;
        phase.jobs += engine.traffic.cpu_jobs - self.traffic.cpu_jobs;
        phase.copies += engine.traffic.pairs_copied - self.traffic.pairs_copied;
    }
}

#[derive(Default)]
struct Phase {
    calls: usize,
    rows: usize,
    wall: Duration,
    paused: Duration,
    jobs: u64,
    copies: u64,
}

impl Phase {
    fn show(&self, label: &str) {
        let ms = |d: Duration| d.as_secs_f64() * 1000.;
        println!(
            "{label:<16} {:>5} {:>6} {:>10.3} {:>10.3} {:>10.3} {:>9} {:>8}",
            self.calls,
            self.rows,
            ms(self.wall),
            ms(self.paused),
            ms(self.wall - self.paused),
            self.jobs,
            self.copies,
        );
    }
}

#[derive(Default)]
struct Counts {
    rows: usize,
    greedy: usize,
    draft: usize,
    prompts: [Phase; 3],
    proposals: Phase,
    verify: [Phase; 4],
    compact: Phase,
    packed_prefill: Phase,
    packed_decode: Phase,
}

impl Counts {
    fn show_timings(&self) {
        println!(
            "Fixed-input phase totals. Rows include all verification work, even rolled-back rows."
        );
        println!(
            "phase            calls   rows    wall_ms   pause_ms  active_ms  cpu_jobs   copies"
        );
        for prompt in &self.prompts {
            prompt.show("prefill");
        }
        if self.draft > 0 {
            self.proposals.show("draft");
        }
        for (i, phase) in self.verify.iter().enumerate() {
            phase.show(&format!("verify width {}", i + 1));
        }
        self.compact.show("greedy decode");
        self.packed_prefill.show("8-lane prefill");
        self.packed_decode.show("8-lane decode");
    }
}

fn exercise(engine: &mut Engine, replay: &mut Replay<'_>) -> Result<Counts> {
    let c = engine.config();
    let (workers, bulk) = engine.cpu_workers();
    let (short, long) = engine.cpu_prefill_limits();
    let wide = c.batch.min(4097);
    let settings = [
        c.batch,
        c.hot,
        engine.expert_slots().0,
        workers,
        bulk,
        short,
        long,
        usize::from(engine.has_draft()),
        engine.draft_vocabulary(),
        usize::from(moeon_hip::FP32),
    ];
    replay.words("engine settings", settings.into_iter().map(|n| n as u32))?;
    let mut ids = vec![BOS];
    for i in 0..256 {
        engine.tokenizer.append(
            &format!(
                "// Row {i}: add {} items.\nfn add_{i}(x: u32) -> u32 {{ x + {} }}\n",
                i * 7,
                i * 13 + 1
            ),
            &mut ids,
        );
    }
    let ids = ids
        .get(..wide + 16)
        .context("quick replay input too short")?;
    replay.words("input token", ids.iter().copied())?;
    let mut counts = Counts::default();
    for (i, n) in [47, 321, wide].into_iter().enumerate() {
        let mut state = engine.state()?;
        let start = Start::new(engine);
        let rows = engine.forward(&mut [Input {
            state: &mut state,
            ids: &ids[..n],
            predict: true,
        }])?;
        start.finish(engine, &mut counts.prompts[i], n);
        ensure!(rows.len() == 1, "missing prefill scores");
        replay
            .logits(&rows[0])
            .with_context(|| format!("prefill {n}"))?;
        counts.rows += 1;
        // Keep the target histories fixed even if the draft changes. Test
        // rollback by retaining only the pending token in each trial.
        for width in 1..=4 {
            let start = state.len();
            let pending = &ids[start..start + 1];
            if engine.has_draft() {
                let clock = Start::new(engine);
                let proposals = engine.propose(
                    &mut [Input {
                        state: &mut state,
                        ids: pending,
                        predict: false,
                    }],
                    width,
                )?;
                clock.finish(engine, &mut counts.proposals, width);
                ensure!(
                    proposals.len() == 1 && proposals[0].len() == width,
                    "missing draft proposals"
                );
                replay
                    .words("draft token", proposals[0].iter().copied())
                    .with_context(|| format!("prefix {n}, depth {width}"))?;
                counts.draft += width;
            }
            let clock = Start::new(engine);
            let trials = engine.verify(&mut [Input {
                state: &mut state,
                ids: &ids[start..start + width],
                predict: true,
            }])?;
            let [mut trial] = trials
                .try_into()
                .map_err(|_| anyhow::anyhow!("expected one trial"))?;
            let logits = std::mem::take(&mut trial.logits);
            ensure!(logits.len() == width, "incomplete verification");
            trial.commit(&mut state, 1)?;
            clock.finish(engine, &mut counts.verify[width - 1], width);
            ensure!(state.len() == start + 1, "wrong committed prefix");
            for (i, scores) in logits.iter().enumerate() {
                replay
                    .logits(scores.all().context("missing dense scores")?)
                    .with_context(|| format!("prefix {n}, verification width {width}, row {i}"))?;
                counts.rows += 1;
            }
        }
        // Exercise the compact greedy head independently of dense output.
        let clock = Start::new(engine);
        let mut scores = engine.forward_scores(
            &mut [Input {
                state: &mut state,
                ids: &ids[n + 4..n + 5],
                predict: true,
            }],
            true,
        )?;
        clock.finish(engine, &mut counts.compact, 1);
        let s = scores.pop().context("missing greedy scores")?;
        let token = s.greedy(true, &[EOS, THINK, END_THINK])?;
        replay
            .words("greedy token", [token].into_iter())
            .with_context(|| format!("prefix {n}"))?;
        if let Scores::Greedy(table) = s {
            replay.words("compact score", table.iter().map(|x| x.to_bits()))?;
        }
        counts.greedy += 1;
    }
    // Cover concurrent short replies too. Give each lane a different
    // prefix and check the next actual one-token pass for every lane.
    let mut states = (0..8).map(|_| engine.state()).collect::<Result<Vec<_>>>()?;
    for prefill in [true, false] {
        let mut batch = states
            .iter_mut()
            .enumerate()
            .map(|(i, state)| {
                let start = 32 * i;
                let end = start + 17 + i;
                Input {
                    state,
                    ids: if prefill {
                        &ids[start..end]
                    } else {
                        &ids[end..end + 1]
                    },
                    predict: true,
                }
            })
            .collect::<Vec<_>>();
        let n = batch.iter().map(|lane| lane.ids.len()).sum();
        let clock = Start::new(engine);
        let rows = engine.forward(&mut batch)?;
        let timing = if prefill {
            &mut counts.packed_prefill
        } else {
            &mut counts.packed_decode
        };
        clock.finish(engine, timing, n);
        ensure!(rows.len() == batch.len(), "missing packed scores");
        let phase = if prefill { "prefill" } else { "decode" };
        for (i, row) in rows.iter().enumerate() {
            replay
                .logits(row)
                .with_context(|| format!("packed {phase}, lane {i}"))?;
            counts.rows += 1;
        }
    }
    Ok(counts)
}

pub(super) fn run(args: Quick) -> Result<()> {
    ensure!(
        args.batch >= 4096,
        "quick replay needs a batch of at least 4096"
    );
    let start = Instant::now();
    let mut baseline = Vec::new();
    if let Some(path) = &args.check {
        let file = File::open(path).context("cannot open quick baseline")?;
        const LIMIT: u64 = 64 << 20;
        file.take(LIMIT + 1).read_to_end(&mut baseline)?;
        ensure!(baseline.len() as u64 <= LIMIT, "oversized quick baseline");
    } else {
        let path = args.save.as_ref().context("missing --save or --check")?;
        ensure!(
            !path.try_exists()?,
            "refusing to overwrite an existing baseline"
        );
    }
    let config = Config {
        batch: args.batch,
        hot: args.hot,
        prefill: args.prefill,
        ..Config::default()
    };
    let model = std::env::var("MOEON_MODEL")?;
    let mut engine = Engine::open(model.as_ref(), config)?;
    eprintln!("Precision profile: {}", engine.precision_profile());
    let mut replay = if args.check.is_some() {
        Replay::check(&baseline, engine.precision_profile())?
    } else {
        Replay::save(engine.precision_profile())
    };
    ensure!(engine.reserve(512 << 20)?, "insufficient replay workspace");
    let loaded = Instant::now();
    let counts = exercise(&mut engine, &mut replay)?;
    replay.finish()?;
    let action = if let Replay::Save(bytes) = replay {
        File::create_new(args.save.context("missing --save")?)?.write_all(&bytes)?;
        "Saved"
    } else {
        "Matched bit for bit"
    };
    let replay_time = loaded.elapsed();
    drop(engine);
    println!(
        "{action} · {} FP32 logits, {} compact greedy choices, {} draft proposals",
        counts.rows * VOCAB,
        counts.greedy,
        counts.draft
    );
    if counts.draft == 0 {
        println!("No draft head loaded. Draft proposals were not tested.");
    }
    counts.show_timings();
    println!(
        "Replay {:.2}s, total {:.2}s including model load and cleanup",
        replay_time.as_secs_f64(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn exactly_one_action_is_required() {
        let parse = |args: &[&str]| {
            crate::Options::try_parse_from(
                ["precision", "quick"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
        };
        assert!(parse(&[]).is_err());
        assert!(parse(&["--save", "a", "--check", "b"]).is_err());
        assert!(parse(&["--save", "a"]).is_ok());
        assert!(parse(&["--check", "b"]).is_ok());
    }

    fn sample(replay: &mut Replay, score: f32, greedy: u32, draft: &[u32]) -> Result<()> {
        replay.words("logit", [score.to_bits()].into_iter())?;
        replay.words("greedy token", [greedy].into_iter())?;
        replay.words("draft token", draft.iter().copied())?;
        replay.finish()
    }

    #[test]
    fn keeps_replay_baselines_separate() -> Result<()> {
        let Replay::Save(bytes) = Replay::save("fast") else {
            unreachable!()
        };
        Replay::check(&bytes, "fast")?.finish()?;
        assert!(Replay::check(&bytes, "accurate").is_err());
        assert!(Replay::check(&bytes, "fp32").is_err());
        assert!(Replay::check(LEGACY, "fast").is_err());
        assert!(Replay::check(&[MAGIC, b"fast\n"].concat(), "fast").is_err());
        Replay::check(&[MAGIC, b"fast-scaled-q8\n"].concat(), "fast")?.finish()?;
        Replay::check(&[MAGIC, b"accurate\n"].concat(), "accurate")?.finish()?;
        Replay::check(LEGACY, "accurate")?.finish()?;
        Replay::check(LEGACY, "fp32")?.finish()
    }

    #[test]
    fn detects_one_bit_choices_proposals_and_truncated_files() -> Result<()> {
        let mut replay = Replay::save("accurate");
        sample(&mut replay, 0., 2, &[1, 2])?;
        let Replay::Save(mut bytes) = replay else {
            unreachable!()
        };
        let check = |data: &[u8], x, greedy, draft: &[u32]| {
            sample(&mut Replay::check(data, "accurate")?, x, greedy, draft)
        };
        check(&bytes, 0., 2, &[1, 2])?;
        assert!(check(&bytes, -0., 2, &[1, 2]).is_err());
        assert!(check(&bytes, f32::from_bits(1), 2, &[1, 2]).is_err());
        assert!(check(&bytes, 0., 3, &[1, 2]).is_err());
        assert!(check(&bytes, 0., 2, &[1, 3]).is_err());
        assert!(check(&bytes, 0., 2, &[1]).is_err());
        for n in 0..bytes.len() {
            assert!(check(&bytes[..n], 0., 2, &[1, 2]).is_err());
        }
        bytes.push(0);
        assert!(check(&bytes, 0., 2, &[1, 2]).is_err());
        bytes[0] ^= 1;
        assert!(Replay::check(&bytes, "accurate").is_err());
        Ok(())
    }

    #[test]
    fn rejects_invalid_reference_scores() {
        let mut replay = Replay::Save(Vec::new());
        assert!(replay.logits(&[0.]).is_err());
        let mut row = vec![0.; VOCAB];
        row[VOCAB - 1] = f32::NAN;
        assert!(replay.logits(&row).is_err());
    }
}
