use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use moeon_core::gguf::{Kind, Weights};
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about = "moeon • MoE unleashed.")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Measure one routed layer and verify it against CPU computations.
    Bench {
        model: String,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 3)]
        layer: usize,
        #[arg(long, default_value_t = 20)]
        iterations: u32,
    },
    /// List HIP devices. --check runs a small native kernel on device zero.
    Devices {
        #[arg(long)]
        check: bool,
    },
    /// Check the model directory and quantization without allocating VRAM.
    Inspect {
        model: String,
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
}

fn model_path(model: &str, explicit: Option<PathBuf>) -> Result<PathBuf> {
    ensure!(model == "nemochonk", "the supported model is nemochonk");
    explicit
        .or_else(|| std::env::var_os("MOEON_MODEL").map(PathBuf::from))
        .context("set MOEON_MODEL or pass --model-dir pointing to the two GGUF shards")
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Bench {
            model,
            model_dir,
            layer,
            iterations,
        } => moeon_bench::routed(&model_path(&model, model_dir)?, layer, iterations)?,
        Cmd::Devices { check } => {
            println!(
                "CPU: AVX2={} FMA={} F16C={}",
                is_x86_feature_detected!("avx2"),
                is_x86_feature_detected!("fma"),
                is_x86_feature_detected!("f16c")
            );
            for device in moeon_hip::devices()? {
                println!("{device}");
            }
            if check {
                let dev = moeon_hip::Device::open()?;
                dev.check()?;
                println!("gfx1100 kernel and memory round trip passed");
            }
        }
        Cmd::Inspect { model, model_dir } => {
            let w = Weights::open(&model_path(&model, model_dir)?)?;
            let tokenizer = moeon_core::token::Tokenizer::from_gguf(&w.meta.tokens)?;
            let phrase = "fn main() { /* ää 🚀 */ }\n[TOOL_CALLS] 12345";
            let ids = tokenizer.encode(phrase);
            let back: Vec<_> = ids
                .iter()
                .flat_map(|&t| tokenizer.bytes(t).iter().copied())
                .collect();
            ensure!(
                back == phrase.as_bytes() && ids.iter().all(|&x| x >= 1000),
                "tokenizer self-check failed"
            );
            println!("Tekken byte round trip passed");
            let mx = w
                .tensors
                .values()
                .filter(|t| t.kind == Kind::Mx4)
                .map(|t| t.size)
                .sum::<usize>();
            println!(
                "{}\n2 shards, {} tensors, {:.2} GiB total, {:.2} GiB MXFP4\n28 routed layers, 10 of 512 experts per token, {} tokens in vocabulary",
                w.meta
                    .text
                    .get("general.name")
                    .map_or("NemoChonk", String::as_str),
                w.tensors.len(),
                w.bytes() as f64 / 1073741824.,
                mx as f64 / 1073741824.,
                w.meta.tokens.len()
            );
        }
    }
    Ok(())
}
