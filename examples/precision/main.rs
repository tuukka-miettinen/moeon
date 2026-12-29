//! Compare teacher-forced scores using the same token history in every engine.
mod metrics;
mod quick;
mod reference;

use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};
use metrics::{Mean, Paired, Summary};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufWriter, Read, Write},
    path::{Path, PathBuf},
};

const VOCAB: usize = 262_144;
const ROW_BYTES: usize = VOCAB * size_of::<f32>();
// Applies only to intentional corrections against an unchanged baseline.
const MAX_LOSS_INCREASE: f64 = 0.002;

#[derive(Parser)]
struct Options {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Save or check a short, bit-exact replay for performance changes.
    Quick(quick::Quick),
    /// Save a fixed sequence of next-token scores without sampling or speculation.
    Capture(Capture),
    /// Compare little-endian FP32 logits, one full vocabulary per position.
    Compare(Compare),
    /// Evaluate the stored checkpoint with CPU FP64 arithmetic and OpenBLAS.
    Reference(reference::Reference),
    /// Print BOS and the token IDs of a UTF-8 document, without chat formatting.
    Tokenize { text: PathBuf },
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Mode {
    Prefill,
    Decode,
}

#[derive(Args)]
struct Capture {
    /// Prompt arithmetic for the input or decode prefix. Overrides MOEON_PREFILL.
    #[arg(long, value_name = "fast|accurate")]
    prefill: Option<moeon_core::engine::Prefill>,
    #[arg(long)]
    ids: PathBuf,
    /// Skip these positions. The first score row follows input IDs[from].
    #[arg(long)]
    from: usize,
    /// Number of inputs to process. Leave one extra ID for the last loss term.
    #[arg(long)]
    end: Option<usize>,
    #[arg(long)]
    mode: Mode,
    #[arg(long, default_value_t = 16384)]
    batch: usize,
    #[arg(long, default_value_t = 166)]
    hot: usize,
    #[arg(long)]
    out: PathBuf,
}

fn capture(args: Capture) -> Result<()> {
    use moeon_core::engine::{Config, Engine, Input};
    let tokens = read_ids(&args.ids)?;
    let end = args.end.unwrap_or(tokens.len());
    ensure!(
        args.from < end
            && end <= args.batch
            && matches!(tokens.len().checked_sub(end), Some(0 | 1)),
        "expected 0 <= from < end <= batch and zero or one extra label"
    );
    let ids = &tokens[..end];
    let model = std::env::var("MOEON_MODEL")?;
    let mut dst = BufWriter::new(File::create_new(args.out)?);
    let mut bytes = vec![0; ROW_BYTES];
    let mut emit = |row: &[f32]| -> Result<()> {
        ensure!(row.len() == VOCAB, "unexpected vocabulary");
        for (src, buf) in row.iter().zip(bytes.as_chunks_mut::<4>().0) {
            buf.copy_from_slice(&src.to_le_bytes());
        }
        dst.write_all(&bytes)?;
        Ok(())
    };
    let config = Config {
        batch: args.batch,
        hot: args.hot,
        prefill: args.prefill,
        ..Config::default()
    };
    let mut e = Engine::open(model.as_ref(), config)?;
    eprintln!("Precision profile: {}", e.precision_profile());
    match args.mode {
        Mode::Prefill => e.score_prompt(ids, args.from, emit)?,
        Mode::Decode => {
            let mut state = e.state()?;
            if args.from > 0 {
                e.forward(&mut [Input {
                    state: &mut state,
                    ids: &ids[..args.from],
                    predict: false,
                }])?;
            }
            for id in &ids[args.from..] {
                let result = e.forward(&mut [Input {
                    state: &mut state,
                    ids: std::slice::from_ref(id),
                    predict: true,
                }])?;
                ensure!(result.len() == 1, "expected a single score row");
                emit(&result[0])?;
            }
        }
    }
    dst.flush()?;
    println!("Saved {} rows of {} FP32 logits", end - args.from, VOCAB);
    Ok(())
}

#[derive(Args)]
struct Compare {
    /// Token history, optionally including one extra token as the last label.
    /// Repeat each input option in the same order to pool several texts.
    #[arg(long, required = true)]
    ids: Vec<PathBuf>,
    /// Number of initial input tokens that produced no saved scores.
    #[arg(long, required = true)]
    from: Vec<usize>,
    #[arg(long, required = true)]
    reference: Vec<PathBuf>,
    #[arg(long, required = true)]
    candidate: Vec<PathBuf>,
    /// Scores for paired differences. With --check-accuracy, supply the
    /// unchanged build for every case to enforce the loss limit as well.
    #[arg(long)]
    baseline: Vec<PathBuf>,
    /// Write a CSV with one record per position.
    #[arg(long)]
    rows: Option<PathBuf>,
    /// Fail if more than 1% of candidate choices differ from the reference.
    #[arg(long)]
    check_agreement: bool,
    /// Check one MXFP4 set and mode against FP64 (top-1 >= 99%, mean KL
    /// <= 0.0005). With --baseline also check paired loss <= +0.002 nats/token.
    #[arg(long)]
    check_accuracy: bool,
    /// On separate, frozen validation texts also require the mean paired
    /// loss change per document plus two document SEs to fit the same limit.
    #[arg(long, requires_all = ["check_accuracy", "baseline"])]
    independent: bool,
    /// Fail on any bit difference between candidate and reference, including signed zero.
    #[arg(long)]
    exact: bool,
}

impl Compare {
    fn check(&self, summary: &Summary, changes: &Paired) -> Result<()> {
        ensure!(
            !self.exact || summary.different_scores == 0,
            "logits differ"
        );
        if self.check_agreement || self.check_accuracy {
            ensure!(summary.within_one_percent(), "agreement below 99%");
        }
        if self.check_accuracy {
            ensure!(
                summary.kl.value <= 0.0005,
                "mean KL {} exceeds 0.0005 nats",
                summary.kl.value
            );
            if !self.baseline.is_empty() {
                ensure!(
                    changes.documents.n == self.ids.len() && changes.nll_change.n > 0,
                    "need paired next-token labels for every document"
                );
                ensure!(
                    changes.nll_change.value <= MAX_LOSS_INCREASE,
                    "paired loss increase {} exceeds {MAX_LOSS_INCREASE} nats/token",
                    changes.nll_change.value
                );
                if self.independent {
                    let bound = changes
                        .validation_bound()
                        .context("independent validation needs at least two labeled documents")?;
                    ensure!(
                        bound <= MAX_LOSS_INCREASE,
                        "independent loss bound {bound} exceeds {MAX_LOSS_INCREASE} nats/token"
                    );
                }
            }
        }
        Ok(())
    }
}

fn read_ids(path: &Path) -> Result<Vec<u32>> {
    let ids = fs::read_to_string(path)?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    ensure!(
        !ids.is_empty() && ids.iter().all(|&id| (id as usize) < VOCAB),
        "invalid token IDs"
    );
    Ok(ids)
}

fn read_row(file: &mut impl Read, bytes: &mut [u8], row: &mut [f32]) -> Result<()> {
    ensure!(bytes.len() == size_of_val(row), "wrong row size");
    file.read_exact(bytes)?;
    for (x, &b) in row.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *x = f32::from_le_bytes(b);
    }
    Ok(())
}

fn measurement(x: f64) -> String {
    // A close FP32 replay can have a nonzero KL well below 1e-9.
    if x != 0. && x.abs() < 1e-6 {
        format!("{x:.6e}")
    } else {
        format!("{x:.9}")
    }
}

fn describe(label: &str, m: &Mean) {
    let se = m.se().map_or_else(|| "n/a".to_string(), measurement);
    if m.n == 0 {
        println!("{label} unavailable");
    } else {
        println!("{label} {} (SE {se}, n={})", measurement(m.value), m.n);
    }
}

fn compare(args: Compare) -> Result<()> {
    let n = args.ids.len();
    ensure!(
        n > 0 && args.from.len() == n && args.reference.len() == n && args.candidate.len() == n,
        "supply --ids, --from, --reference and --candidate once per case"
    );
    let paired = !args.baseline.is_empty();
    ensure!(
        !paired || args.baseline.len() == n,
        "supply --baseline for every case or none"
    );
    let mut rows = args
        .rows
        .as_ref()
        .map(File::create_new)
        .transpose()?
        .map(BufWriter::new);
    if let Some(csv) = &mut rows {
        let optional = if paired {
            ",baseline,baseline_kl,baseline_tv,baseline_nll_change"
        } else {
            ""
        };
        writeln!(
            csv,
            "case,context,reference,candidate,kl,tv,nll_change{optional}"
        )?;
    }
    let mut summary = Summary::default();
    let mut other = Summary::default();
    let mut changes = Paired::default();
    let mut histories = HashSet::new();
    let mut baseline = if paired { vec![0.; VOCAB] } else { Vec::new() };
    let mut bytes = vec![0; ROW_BYTES];
    let mut reference = vec![0.; VOCAB];
    let mut candidate = vec![0.; VOCAB];
    for i in 0..n {
        let mut ids = read_ids(&args.ids[i])?;
        let mut a = File::open(&args.reference[i])?;
        let mut b = File::open(&args.candidate[i])?;
        let size = usize::try_from(a.metadata()?.len())?;
        let count = size / ROW_BYTES;
        let start = args.from[i];
        ensure!(
            count > 0 && size.is_multiple_of(ROW_BYTES) && size as u64 == b.metadata()?.len(),
            "case {i} requires two complete score files of equal size"
        );
        let mut comparison = args.baseline.get(i).map(File::open).transpose()?;
        if let Some(file) = &comparison {
            ensure!(
                file.metadata()?.len() == size as u64,
                "case {i} baseline length mismatch"
            );
        }
        let end = start.checked_add(count).context("invalid start")?;
        ensure!(
            matches!(ids.len().checked_sub(end), Some(0 | 1)),
            "case {i} expected {end} input tokens and at most one extra label"
        );
        for context in start + 1..=end {
            read_row(&mut a, &mut bytes, &mut reference)?;
            read_row(&mut b, &mut bytes, &mut candidate)?;
            let next = ids.get(context).copied();
            let p = summary
                .observe(&reference, &candidate, next)
                .with_context(|| format!("case {i}, context {context}"))?;
            let q = if let Some(file) = &mut comparison {
                read_row(file, &mut bytes, &mut baseline)?;
                let q = other
                    .observe(&reference, &baseline, next)
                    .with_context(|| format!("case {i}, context {context}, baseline"))?;
                changes.add(&p, &q);
                Some(q)
            } else {
                None
            };
            if let Some(csv) = &mut rows {
                write!(csv, "{i},{context},{}", p.reference)?;
                for row in std::iter::once(p).chain(q) {
                    let loss = row.nll_change.map(|v| v.to_string()).unwrap_or_default();
                    write!(csv, ",{},{},{},{loss}", row.candidate, row.kl, row.tv)?;
                }
                writeln!(csv)?;
            }
        }
        if args.independent {
            // An optional final label is not part of the input history.
            ids.truncate(end);
            ensure!(histories.insert(ids), "case {i} repeats a validation text");
        }
        if args.check_accuracy && paired {
            changes
                .finish_document()
                .with_context(|| format!("case {i}"))?;
        }
    }
    if let Some(csv) = &mut rows {
        csv.flush()?;
    }
    println!(
        "Top-1 agreement {}/{} ({:.4}%)",
        summary.matches,
        summary.kl.n,
        100. * summary.matches as f64 / summary.kl.n as f64
    );
    describe("KL(reference || candidate) in nats", &summary.kl);
    describe("Total variation", &summary.tv);
    describe(
        "Candidate minus reference NLL in nats/token",
        &summary.nll_change,
    );
    println!("Logits with different bits {}", summary.different_scores);
    if paired {
        let count = changes.kl.n;
        let different = changes.disagreements();
        println!("Baseline vs reference top-1 {}/{count}", other.matches);
        println!("Candidate vs baseline top-1 {}/{count}", count - different);
        println!(
            "Of {different} disagreements, candidate matched the reference {}, baseline {}, neither {}",
            changes.candidate_only, changes.baseline_only, changes.neither
        );
        println!("Paired differences (candidate minus baseline)");
        describe("Change in KL in nats", &changes.kl);
        describe("Change in total variation", &changes.tv);
        describe("Change in NLL in nats/token", &changes.nll_change);
        if args.check_accuracy {
            describe(
                "Mean document change in NLL in nats/token",
                &changes.documents,
            );
            if let Some(bound) = changes.validation_bound() {
                println!(
                    "Document mean plus two SEs {} nats/token",
                    measurement(bound)
                );
            }
            println!("Paired loss limit +{MAX_LOSS_INCREASE} nats/token");
            if !args.independent {
                println!("Independent validation requires a separate run with --independent.");
            }
        }
    } else if args.check_accuracy {
        println!("Top-1 and KL only. Supply --baseline to check paired loss.");
    }
    args.check(&summary, &changes)
}

fn main() -> Result<()> {
    match Options::parse().action {
        Action::Quick(args) => quick::run(args),
        Action::Capture(args) => capture(args),
        Action::Reference(args) => reference::evaluate(args),
        Action::Compare(args) => compare(args),
        Action::Tokenize { text } => {
            use moeon_core::{
                gguf::Weights,
                token::{BOS, Tokenizer},
            };
            let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
            let tok = Tokenizer::from_gguf(&w.meta.tokens)?;
            let mut ids = vec![BOS];
            tok.append(&fs::read_to_string(text)?, &mut ids);
            let mut out = BufWriter::new(std::io::stdout().lock());
            for id in ids {
                writeln!(out, "{id}")?;
            }
            out.flush()?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn command_line_is_consistent() {
        Options::command().debug_assert();
    }

    #[test]
    fn accuracy_checks_both_limits_before_rounding() -> Result<()> {
        let mut args = compare_args(&["--check-accuracy"])?;
        let mut s = Summary::default();
        s.kl.n = 1152;
        s.matches = 1140;
        s.kl.value = 0.0005;
        let changes = Paired::default();
        assert!(args.check(&s, &changes).is_err());
        s.matches += 1;
        args.check(&s, &changes)?;
        s.kl.value = s.kl.value.next_up();
        assert!(args.check(&s, &changes).is_err());

        args.check_accuracy = false;
        args.check_agreement = true;
        args.check(&s, &changes)?;
        s.different_scores = 1;
        args.exact = true;
        assert!(args.check(&s, &changes).is_err());
        Ok(())
    }

    fn compare_args(extra: &[&str]) -> clap::error::Result<Compare> {
        let Action::Compare(args) = Options::try_parse_from(
            [
                "precision",
                "compare",
                "--ids",
                "a",
                "--from",
                "0",
                "--reference",
                "fp64",
                "--candidate",
                "new",
            ]
            .into_iter()
            .chain(extra.iter().copied()),
        )?
        .action
        else {
            unreachable!()
        };
        Ok(args)
    }

    fn add_loss(changes: &mut Paired, loss: f64) {
        let position = |value| metrics::Position {
            reference: 0,
            candidate: 0,
            kl: 0.,
            tv: 0.,
            nll_change: Some(value),
        };
        changes.add(&position(loss), &position(0.));
    }

    #[test]
    fn loss_limit_only_applies_to_paired_corrections() -> Result<()> {
        let args = compare_args(&["--check-accuracy", "--baseline", "old"])?;
        let mut scores = Summary::default();
        scores.observe(&[1., 0.], &[1., 0.], Some(0))?;
        let mut changes = Paired::default();
        assert!(args.check(&scores, &changes).is_err());
        assert!(changes.finish_document().is_err());
        add_loss(&mut changes, MAX_LOSS_INCREASE);
        changes.finish_document()?;
        args.check(&scores, &changes)?;
        let mut over = Paired::default();
        add_loss(&mut over, MAX_LOSS_INCREASE.next_up());
        over.finish_document()?;
        assert!(args.check(&scores, &over).is_err());
        compare_args(&["--baseline", "old"])?.check(&scores, &over)?;
        scores.different_scores = 1;
        assert!(
            compare_args(&["--exact"])?
                .check(&scores, &changes)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn independent_check_uses_whole_documents() -> Result<()> {
        assert!(compare_args(&["--independent", "--check-accuracy"]).is_err());
        assert!(compare_args(&["--independent", "--baseline", "old"]).is_err());
        let mut args = compare_args(&["--independent", "--check-accuracy", "--baseline", "old"])?;
        let mut scores = Summary::default();
        scores.observe(&[1., 0.], &[1., 0.], Some(0))?;
        let mut changes = Paired::default();
        for _ in 0..384 {
            add_loss(&mut changes, 0.);
        }
        changes.finish_document()?;
        assert!(args.check(&scores, &changes).is_err());
        args.ids.push("b".into());
        for _ in 0..384 {
            add_loss(&mut changes, 0.002);
        }
        changes.finish_document()?;
        // The pooled increase is 0.001. Treating 768 correlated positions
        // as independent would hide the uncertainty across the two texts.
        assert!((changes.validation_bound().unwrap() - 0.003).abs() < 1e-14);
        assert!(args.check(&scores, &changes).is_err());
        args.independent = false;
        args.check(&scores, &changes)?;
        args.independent = true;
        let mut stable = Paired::default();
        for _ in 0..2 {
            add_loss(&mut stable, MAX_LOSS_INCREASE);
            stable.finish_document()?;
        }
        args.check(&scores, &stable)
    }

    #[test]
    fn small_measurements_stay_distinct_from_zero() {
        assert_eq!(measurement(0.), "0.000000000");
        assert_eq!(measurement(0.000375), "0.000375000");
        assert_eq!(measurement(1.2e-12), "1.200000e-12");
        assert_eq!(measurement(-2.5e-11), "-2.500000e-11");
    }

    #[test]
    fn score_rows_are_little_endian_and_complete() -> Result<()> {
        let mut input = [0, 0, 128, 63, 0, 0, 0, 128, 1].as_slice();
        let mut row = [0.; 2];
        read_row(&mut input, &mut [0; 8], &mut row)?;
        assert_eq!(row[0], 1.);
        assert_eq!(row[1].to_bits(), (-0.0f32).to_bits());
        assert!(read_row(&mut input, &mut [0; 8], &mut row).is_err());
        Ok(())
    }
}
