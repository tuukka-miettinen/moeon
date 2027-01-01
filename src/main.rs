#[cfg(not(windows))]
mod vibe;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use moeon_core::{
    engine::Prefill,
    flash::{self, Checkpoint, Family},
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
    #[cfg_attr(not(windows), arg(long, default_value_t = 0, value_name = "GIB"))]
    #[cfg_attr(windows, arg(skip))]
    kv_spill: usize,
    /// Recent 4096-token blocks kept on the GPU per chat when spilling.
    #[cfg_attr(not(windows), arg(long, default_value_t = 8, value_name = "BLOCKS"))]
    #[cfg_attr(windows, arg(skip = 8usize))]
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
    /// Disable Qwen4 multi-token prediction.
    #[arg(long)]
    no_mtp: bool,
    /// BF16 vision projector. Qwen4 also recognizes a sibling mmproj-BF16.gguf.
    #[arg(long, value_name = "FILE")]
    mmproj: Option<PathBuf>,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[arg(long, default_value = "127.0.0.1")]
    host: std::net::IpAddr,
    /// Active sequences. Defaults to eight for NemoChonk and one for Qwen4.
    #[arg(long)]
    slots: Option<usize>,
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
    /// Experts per layer in VRAM. NemoChonk defaults to 144. Qwen4 manages this automatically.
    #[arg(long)]
    hot: Option<usize>,
    /// Prompt arithmetic. Overrides MOEON_PREFILL (default fast).
    #[arg(long, value_name = "fast|accurate")]
    prefill: Option<Prefill>,
    #[command(flatten)]
    kv: KvOptions,
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate text with qwen4-35b-a3b.
    Run {
        model: String,
        /// A GGUF file or the directory containing one quant's shards.
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(short, long)]
        prompt: String,
        #[arg(short = 'n', long, default_value_t = 64)]
        max_tokens: usize,
        /// Complete plain text without inserting chat tokens.
        #[arg(long)]
        raw: bool,
        /// Open a thinking turn (high effort for Qwen4).
        #[arg(long, conflicts_with = "raw")]
        think: bool,
        /// Print token IDs to stderr for reproducible comparisons.
        #[arg(long)]
        show_tokens: bool,
        /// Disable Qwen4 multi-token prediction.
        #[arg(long)]
        no_mtp: bool,
    },
    /// Serve OpenAI-compatible Chat Completions to Pi and Hermes.
    #[command(visible_alias = "start")]
    Serve {
        #[command(flatten)]
        options: ServeArgs,
        /// Append Vibe coding instructions to every NemoChonk system prompt.
        #[cfg_attr(not(windows), arg(long))]
        #[cfg_attr(windows, arg(skip))]
        vibe: bool,
    },
    /// Serve NemoChonk with Vibe coding instructions (about 3,700 extra prompt tokens).
    #[cfg(not(windows))]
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
        /// Also load the checkpoint on the GPU.
        #[arg(long)]
        load: bool,
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
}

fn installed_model(folder: &str) -> Option<PathBuf> {
    let variable = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    let home = PathBuf::from(std::env::var_os(variable)?);
    ["opt/models", "models"]
        .into_iter()
        .map(|p| home.join(p).join(folder))
        .find(|p| p.is_dir())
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
        .or_else(|| installed_model(folder))
        .with_context(|| format!("set {var} or pass --model-dir for {model}"))?;
    if model == "nemochonk-original" {
        ensure!(
            Weights::open(&path)?.is_original(),
            "nemochonk-original requires the original Nano 95B A7B Preview MXFP4_MOE checkpoint"
        );
    }
    Ok(path)
}

fn flash_path(family: Family, explicit: Option<PathBuf>) -> Result<PathBuf> {
    // Look only in a known quant directory. Mixing shards from sibling
    // quantizations or a vision projector would invalidate the model.
    let folder = match family {
        Family::Qwen4 => "Qwen4-35B-A3B-GGUF/UD-Q4_K_XL",
    };
    explicit
        .or_else(|| std::env::var_os("MOEON_MODEL").map(PathBuf::from))
        .or_else(|| installed_model(folder))
        .with_context(|| {
            format!(
                "set MOEON_MODEL or pass --model-dir for {} (expected {folder})",
                family.name()
            )
        })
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

fn qwen_projector(model: &std::path::Path) -> Option<PathBuf> {
    let dir = if model.is_file() {
        model.parent()?
    } else {
        model
    };
    let sidecar = dir.join("mmproj-BF16.gguf");
    if sidecar.is_file() {
        return Some(sidecar);
    }
    let parent = dir.parent()?;
    if parent.file_name()? != "Qwen4-35B-A3B-GGUF" {
        return None;
    }
    let shared = parent.join("mmproj-BF16.gguf");
    shared.is_file().then_some(shared)
}

fn serve(options: ServeArgs, vibe: bool) -> Result<()> {
    let ServeArgs {
        model,
        selected,
        model_dir,
        no_mtp,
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
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    if let Some(family) = Family::from_name(&model) {
        ensure!(!vibe, "Vibe requires a NemoChonk checkpoint");
        ensure!(slots.unwrap_or(1) == 1, "Qwen4 supports --slots 1");
        let path = flash_path(family, model_dir)?;
        ensure!(
            hot.is_none()
                && prefill.is_none()
                && profile_out.is_none()
                && kv.kv_spill == 0
                && kv.kv_window == 8
                && batch == 2048,
            "Qwen4 manages expert placement, prefill, KV storage and batching automatically"
        );
        let backend = moeon_serve::flash::Config {
            mtp: !no_mtp,
            cache: cache_mib >= 70,
        };
        let projector = mmproj.or_else(|| qwen_projector(&path));
        return runtime.block_on(moeon_serve::flash::serve(
            path.clone(),
            family,
            (host, port).into(),
            context,
            backend,
            projector,
        ));
    }
    ensure!(!no_mtp, "--no-mtp is only available for Qwen4");
    runtime.block_on(moeon_serve::serve(
        model_path(&model, model_dir)?,
        moeon_core::engine::Config {
            batch,
            context,
            hot: hot.unwrap_or(144),
            prefill,
            kv_spill: kv.kv_spill,
            kv_window: kv.kv_window,
            mmproj: mmproj.or_else(|| std::env::var_os("MOEON_MMPROJ").map(PathBuf::from)),
        },
        (host, port).into(),
        slots.unwrap_or(8),
        cache_mib,
        profile_out,
        #[cfg(not(windows))]
        vibe.then(vibe::load).transpose()?,
        #[cfg(windows)]
        None,
    ))
}

// A token can end halfway through a UTF-8 character. The Windows console
// decodes each write separately. Pipes and files must keep the original bytes.
fn token_output(
    mut out: impl std::io::Write,
    console: bool,
) -> impl FnMut(Option<&[u8]>) -> std::io::Result<()> {
    let mut pending = Vec::new();
    move |token| {
        if console {
            pending.extend_from_slice(token.unwrap_or_default());
            let ready = match std::str::from_utf8(&pending) {
                Err(e) if token.is_some() && e.error_len().is_none() => e.valid_up_to(),
                _ => pending.len(),
            };
            out.write_all(String::from_utf8_lossy(&pending[..ready]).as_bytes())?;
            pending.drain(..ready);
        } else if let Some(bytes) = token {
            out.write_all(bytes)?;
        }
        out.flush()
    }
}

fn main() -> Result<()> {
    match command(std::env::args_os().collect()).cmd {
        Cmd::Run {
            model,
            model_dir,
            prompt,
            max_tokens,
            raw,
            think,
            show_tokens,
            no_mtp,
        } => {
            use std::io::IsTerminal;
            let family = Family::from_name(&model).context("run expects qwen4-35b-a3b")?;
            let cp = Checkpoint::open(&flash_path(family, model_dir)?, family)?;
            let tok = &cp.tokenizer;
            let ids = if raw {
                tok.encode(&prompt)
            } else {
                tok.chat(&[flash::Turn::new("user", prompt.as_str())], think, true)?
            };
            ensure!(
                !ids.is_empty() && ids.len().saturating_add(max_tokens) <= cp.max_context(),
                "empty prompt or context exceeded"
            );
            if show_tokens {
                eprintln!("prompt {ids:?}");
            }
            if max_tokens == 0 {
                return Ok(());
            }
            let mtp = !no_mtp;
            use flash::qwen4::{Options, Selection, Session};
            let mut session = Session::open(&cp, ids.len() + max_tokens, mtp)?;
            let opts = Options {
                selection: if raw {
                    Selection::Raw
                } else {
                    Selection::Greedy
                },
                draft: if mtp { 5 } else { 0 },
                max_tokens,
            };
            let mut generated = Vec::new();
            let mut thinking = think;
            let console = cfg!(windows) && std::io::stdout().is_terminal();
            let mut emit = token_output(std::io::stdout().lock(), console);
            let times = session.generate(
                &ids,
                opts,
                || false,
                |choice| {
                    let id = choice.greedy(if raw {
                        &[]
                    } else {
                        flash::chat_controls(thinking)
                    });
                    generated.push(id);
                    if matches!(id, flash::END | flash::EOS) {
                        return Ok((id, false));
                    }
                    if id == flash::END_THINK {
                        thinking = false;
                    }
                    emit(Some(tok.bytes(id)))?;
                    Ok((id, true))
                },
            )?;
            emit(None)?;
            if show_tokens {
                eprintln!("output {generated:?}");
            }
            let speed = if generated.len() > 1 {
                (generated.len() - 1) as f64 / times.decode.as_secs_f64()
            } else {
                0.
            };
            eprintln!(
                "{} prompt tokens in {:.2}s, {} generated, {speed:.2} decode tok/s",
                ids.len(),
                times.prefill.as_secs_f64(),
                generated.len()
            );
        }
        Cmd::Serve { options, vibe } => serve(options, vibe)?,
        #[cfg(not(windows))]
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
                #[cfg(windows)]
                {
                    dev.check_host_memory()?;
                    println!("GPU reads and writes to pinned host RAM passed");
                }
            }
        }
        Cmd::Inspect {
            model,
            model_dir,
            load,
        } => {
            if let Some(family) = Family::from_name(&model) {
                let checkpoint = Checkpoint::open(&flash_path(family, model_dir)?, family)?;
                println!("{}", checkpoint.summary());
                if load {
                    let session = flash::qwen4::Session::open(&checkpoint, 65536, true)?;
                    println!("ready, {} experts resident", session.resident());
                }
                return Ok(());
            }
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
    fn windows_console_joins_split_characters_and_redirects_preserve_bytes() {
        for console in [false, true] {
            let mut bytes = Vec::new();
            let mut emit = token_output(&mut bytes, console);
            emit(Some(b"a\xf0\x9f")).unwrap();
            emit(Some(b"\x9a")).unwrap();
            emit(Some(b"\x80\xe2")).unwrap();
            emit(None).unwrap();
            drop(emit);
            if console {
                assert_eq!(bytes, "a🚀�".as_bytes());
            } else {
                assert_eq!(bytes, b"a\xf0\x9f\x9a\x80\xe2");
            }
        }
    }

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
    fn qwen4_accepts_direct_server_and_explicit_weights() {
        let Cmd::Serve { options, .. } = command(
            ["moeon", "--model", "qwen4", "--no-mtp"]
                .into_iter()
                .map(Into::into)
                .collect(),
        )
        .cmd
        else {
            panic!("expected direct Qwen4 server")
        };
        assert_eq!(
            options.selected.as_deref().and_then(Family::from_name),
            Some(Family::Qwen4)
        );
        assert!(options.no_mtp);
        let path = PathBuf::from("other/model-00001-of-00002.gguf");
        assert_eq!(flash_path(Family::Qwen4, Some(path.clone())).unwrap(), path);
    }
    #[test]
    fn text_run_and_inspect_options() {
        let run = |options: &[&str]| {
            Cli::try_parse_from(
                ["moeon", "run", "qwen4", "-p", "Hi"]
                    .into_iter()
                    .chain(options.iter().copied()),
            )
        };
        assert!(matches!(
            run(&[]).unwrap().cmd,
            Cmd::Run { max_tokens: 64, .. }
        ));
        assert!(matches!(
            run(&["--think", "--no-mtp"]).unwrap().cmd,
            Cmd::Run {
                think: true,
                no_mtp: true,
                ..
            }
        ));
        assert!(run(&["--think", "--raw"]).is_err());
        assert!(run(&["--hot", "128"]).is_err());
    }
    #[test]
    #[cfg(windows)]
    fn windows_rejects_vibe_and_live_spill_before_model_lookup() {
        assert!(Cli::try_parse_from(["moeon", "vibe"]).is_err());
        assert!(Cli::try_parse_from(["moeon", "serve", "--vibe"]).is_err());
        for cmd in ["serve", "bench"] {
            for flag in ["--kv-spill", "--kv-window"] {
                assert!(Cli::try_parse_from(["moeon", cmd, "nemochonk", flag, "1"]).is_err());
            }
        }
    }

    #[test]
    #[cfg(not(windows))]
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
