mod vibe;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use moeon_core::{
    engine::Prefill,
    gguf::{Kind, Weights},
};
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args)]
struct KvOptions {
    /// Host RAM budget in GiB for older live KV pages, shared across slots.
    #[arg(long, default_value_t = 0, value_name = "GIB")]
    kv_spill: usize,
    /// Recent 4096-token blocks kept on the GPU per chat when spilling.
    #[arg(long, default_value_t = 8, value_name = "BLOCKS")]
    kv_window: usize,
}

#[derive(clap::Args)]
struct ServeArgs {
    /// Checkpoint name. Defaults to nemochonk (Uncensored).
    model: Option<String>,
    /// Equivalent to the positional name, e.g. --model nemochonk-original.
    #[arg(long = "model", value_name = "NAME", conflicts_with = "model")]
    selected: Option<String>,
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// BF16 NemoChonk vision projector. Overrides MOEON_MMPROJ.
    #[arg(long, value_name = "FILE")]
    mmproj: Option<PathBuf>,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[arg(long, default_value = "127.0.0.1")]
    host: std::net::IpAddr,
    #[arg(long, default_value_t = 8)]
    slots: usize,
    /// Prefix retention budget in MiB, including shared pages in spill RAM.
    #[arg(long, default_value_t = 1024)]
    cache_mib: usize,
    /// Write observed expert frequencies to a new .eprof file on Ctrl-C.
    #[arg(long)]
    profile_out: Option<PathBuf>,
    #[arg(long, default_value_t = 2048)]
    batch: usize,
    #[arg(long, default_value_t = 65536)]
    context: usize,
    #[arg(long, default_value_t = 144)]
    hot: usize,
    /// Prompt arithmetic. Overrides MOEON_PREFILL (default fast).
    #[arg(long, value_name = "fast|accurate")]
    prefill: Option<Prefill>,
    #[command(flatten)]
    kv: KvOptions,
}

#[derive(Subcommand)]
enum Cmd {
    /// Serve OpenAI-compatible Chat Completions to Pi and Hermes.
    #[command(visible_alias = "start")]
    Serve {
        #[command(flatten)]
        options: ServeArgs,
        /// Append Vibe coding instructions to every NemoChonk system prompt.
        #[arg(long)]
        vibe: bool,
    },
    /// Serve NemoChonk with Vibe coding instructions (about 3,700 extra prompt tokens).
    Vibe(ServeArgs),
    /// Replay fixed model inputs or verify an isolated layer with --layer.
    Bench {
        model: String,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        layer: Option<usize>,
        #[arg(long, default_value_t = 512)]
        prompt: usize,
        #[arg(long, default_value_t = 64)]
        steps: usize,
        #[arg(long, value_delimiter = ',', default_value = "1,2,8")]
        clients: Vec<usize>,
        #[arg(long, default_value_t = 2048)]
        batch: usize,
        #[arg(long, default_value_t = 65536)]
        context: usize,
        #[arg(long, default_value_t = 144)]
        hot: usize,
        /// Prompt arithmetic. Overrides MOEON_PREFILL (default fast).
        #[arg(long, value_name = "fast|accurate", conflicts_with = "layer")]
        prefill: Option<Prefill>,
        #[command(flatten)]
        kv: KvOptions,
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
        /// Also allocate the model and an empty sequence on the GPU.
        #[arg(long)]
        load: bool,
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
}

fn model_path(model: &str, explicit: Option<PathBuf>) -> Result<PathBuf> {
    let (var, folder) = match model {
        "nemochonk" => (
            "MOEON_MODEL",
            "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE",
        ),
        "nemochonk-original" => (
            "MOEON_ORIGINAL_MODEL",
            "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE",
        ),
        _ => anyhow::bail!("expected nemochonk or nemochonk-original, got {model}"),
    };
    let path = explicit
        .or_else(|| std::env::var_os(var).map(PathBuf::from))
        .or_else(|| {
            let home = PathBuf::from(std::env::var_os("HOME")?);
            ["opt/models", "models"]
                .into_iter()
                .map(|p| home.join(p).join(folder))
                .find(|p| p.is_dir())
        })
        .with_context(|| format!("set {var} or pass --model-dir for {model}"))?;
    if model == "nemochonk-original" {
        ensure!(
            Weights::open(&path)?.is_original(),
            "nemochonk-original requires the original Nano 95B A7B Preview MXFP4_MOE checkpoint"
        );
    }
    Ok(path)
}

// Keep the low-level subcommands while allowing a direct server launch.
fn command(mut args: Vec<std::ffi::OsString>) -> Cli {
    if args.len() == 1
        || args
            .get(1)
            .and_then(|a| a.to_str())
            .is_some_and(|s| matches!(s, "--model" | "--vibe") || s.starts_with("--model="))
    {
        args.insert(1, "serve".into());
    }
    Cli::parse_from(args)
}

fn serve(options: ServeArgs, vibe: bool) -> Result<()> {
    let ServeArgs {
        model,
        selected,
        model_dir,
        mmproj,
        host,
        port,
        slots,
        batch,
        context,
        hot,
        prefill,
        kv,
        cache_mib,
        profile_out,
    } = options;
    let model = model.or(selected).unwrap_or_else(|| "nemochonk".into());
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?
        .block_on(moeon_serve::serve(
            model_path(&model, model_dir)?,
            moeon_core::engine::Config {
                batch,
                context,
                hot,
                prefill,
                kv_spill: kv.kv_spill,
                kv_window: kv.kv_window,
                mmproj: mmproj.or_else(|| std::env::var_os("MOEON_MMPROJ").map(PathBuf::from)),
            },
            (host, port).into(),
            slots,
            cache_mib,
            profile_out,
            vibe.then(vibe::load).transpose()?,
        ))
}

fn main() -> Result<()> {
    match command(std::env::args_os().collect()).cmd {
        Cmd::Serve { options, vibe } => serve(options, vibe)?,
        Cmd::Vibe(options) => serve(options, true)?,
        Cmd::Bench {
            model,
            model_dir,
            layer,
            iterations,
            batch,
            context,
            hot,
            prefill,
            kv,
            prompt,
            steps,
            clients,
        } => {
            let dir = model_path(&model, model_dir)?;
            if let Some(layer) = layer {
                moeon_bench::routed(&dir, layer, iterations)?;
            } else {
                moeon_bench::turn::bench(
                    &dir,
                    moeon_core::engine::Config {
                        batch,
                        context,
                        hot,
                        prefill,
                        kv_spill: kv.kv_spill,
                        kv_window: kv.kv_window,
                        mmproj: None,
                    },
                    prompt,
                    steps,
                    &clients,
                )?;
            }
        }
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
        Cmd::Inspect {
            model,
            model_dir,
            load,
        } => {
            let dir = model_path(&model, model_dir)?;
            let w = Weights::open(&dir)?;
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
                "{}\n2 shards, {} tensors, {:.2} GiB mapped, {:.2} GiB MXFP4\n28 routed layers, 10 of 512 experts per token, {} tokens in vocabulary",
                w.meta
                    .text
                    .get("general.name")
                    .map_or("NemoChonk", String::as_str),
                w.tensors.len(),
                w.bytes() as f64 / 1073741824.,
                mx as f64 / 1073741824.,
                w.meta.tokens.len()
            );
            if load {
                drop(w);
                let e = moeon_core::engine::Engine::open(&dir, Default::default())?;
                let state = e.state()?;
                println!(
                    "ready, {} profile, empty state {} bytes",
                    e.precision_profile(),
                    state.bytes()
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_defaults_and_explicit_models() {
        for args in [
            vec!["moeon"],
            vec!["moeon", "serve"],
            vec!["moeon", "start"],
            vec!["moeon", "serve", "nemochonk"],
            vec!["moeon", "serve", "--model", "nemochonk-original"],
            vec!["moeon", "start", "nemochonk-original"],
            vec!["moeon", "--model", "nemochonk-original"],
            vec!["moeon", "--model=nemochonk-original"],
        ] {
            let original = args.last().unwrap().ends_with("nemochonk-original");
            let Cmd::Serve {
                options: ServeArgs {
                    model, selected, ..
                },
                vibe: false,
            } = command(args.into_iter().map(Into::into).collect()).cmd
            else {
                panic!("expected serve");
            };
            assert_eq!(
                model.or(selected).as_deref().unwrap_or("nemochonk"),
                if original {
                    "nemochonk-original"
                } else {
                    "nemochonk"
                }
            );
        }
        assert!(
            Cli::try_parse_from([
                "moeon",
                "serve",
                "nemochonk",
                "--model",
                "nemochonk-original"
            ])
            .is_err()
        );
        assert!(model_path("unknown", Some(".".into())).is_err());
    }

    #[test]
    fn vibe_is_an_opt_in_server_command_for_either_checkpoint() {
        let parse = |args: &[&str]| command(args.iter().map(Into::into).collect()).cmd;
        let Cmd::Vibe(options) = parse(&["moeon", "vibe"]) else {
            panic!("expected vibe");
        };
        assert!(options.model.is_none() && options.selected.is_none());
        let Cmd::Vibe(options) = parse(&[
            "moeon",
            "vibe",
            "--model",
            "nemochonk-original",
            "--port",
            "9090",
        ]) else {
            panic!("expected vibe");
        };
        assert_eq!(options.selected.as_deref(), Some("nemochonk-original"));
        assert_eq!(options.port, 9090);
        for args in [
            vec!["moeon", "--vibe"],
            vec!["moeon", "--model", "nemochonk", "--vibe"],
            vec!["moeon", "serve", "--vibe", "nemochonk-original"],
        ] {
            assert!(matches!(parse(&args), Cmd::Serve { vibe: true, .. }));
        }
        assert!(Cli::try_parse_from(["moeon", "inspect", "nemochonk", "--vibe"]).is_err());
        assert!(
            Cli::try_parse_from([
                "moeon",
                "vibe",
                "nemochonk",
                "--model",
                "nemochonk-original",
            ])
            .is_err()
        );
    }

    #[test]
    fn prompt_arithmetic_only_applies_to_whole_model_runs() {
        let parse =
            |command, mode| Cli::try_parse_from(["moeon", command, "nemochonk", "--prefill", mode]);
        assert!(matches!(
            parse("serve", "accurate").unwrap().cmd,
            Cmd::Serve {
                options: ServeArgs {
                    prefill: Some(Prefill::Accurate),
                    ..
                },
                vibe: false,
            }
        ));
        assert!(matches!(
            parse("bench", "fast").unwrap().cmd,
            Cmd::Bench {
                prefill: Some(Prefill::Fast),
                ..
            }
        ));
        assert!(parse("serve", "fp32").is_err());
        assert!(
            Cli::try_parse_from([
                "moeon",
                "bench",
                "nemochonk",
                "--layer",
                "0",
                "--prefill",
                "fast",
            ])
            .is_err()
        );
    }
}
