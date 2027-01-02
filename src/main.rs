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

const DEFAULT_CACHE_MIB: usize = 1024;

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
    /// Use Radeon dense projections for Qwen or Agnes.
    #[arg(long)]
    gpu: bool,
    /// Use the reference backend for Qwen4 (CPU, or mixed with --gpu).
    #[arg(long)]
    reference: bool,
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
    /// Active sequences. Defaults to eight for NemoChonk and one for Qwen or Agnes.
    #[arg(long)]
    slots: Option<usize>,
    /// Prefix retention budget in MiB, including shared pages in spill RAM.
    #[arg(long, default_value_t = DEFAULT_CACHE_MIB)]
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
    /// Pin the next N experts per layer in RAM for Qwen or Agnes. Requires --gpu and --hot.
    #[arg(long, requires_all = ["gpu","hot"], default_value_t = 0)]
    pin: usize,
    /// Prompt arithmetic. Overrides MOEON_PREFILL (default fast).
    #[arg(long, value_name = "fast|accurate")]
    prefill: Option<Prefill>,
    #[command(flatten)]
    kv: KvOptions,
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate text with qwen3.8fn, agnes-3.1-pro or qwen4-35b-a3b.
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
        /// Offload large dense matrices to a Radeon RX 7900 XTX.
        #[arg(long)]
        gpu: bool,
        /// Use the Qwen4 reference backend (CPU, or mixed with --gpu).
        #[arg(long)]
        reference: bool,
        /// Disable Qwen4 multi-token prediction.
        #[arg(long)]
        no_mtp: bool,
        /// Also keep the first N routed experts per layer on the Radeon.
        #[arg(long, requires = "gpu", default_value_t = 0)]
        hot: usize,
        /// Pin the next N experts per layer in RAM for the Radeon.
        #[arg(long, requires_all = ["gpu","hot"], default_value_t = 0)]
        pin: usize,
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
        /// Load NemoChonk or Qwen4 on the GPU, or test one token for Qwen3.8FN or Agnes.
        #[arg(long)]
        load: bool,
        /// Test Qwen or Agnes dense projections on the Radeon.
        #[arg(long, requires = "load")]
        gpu: bool,
        /// Also keep the first N routed experts per layer on the Radeon.
        #[arg(long, requires = "gpu", default_value_t = 0)]
        hot: usize,
        /// Pin the next N experts per layer in RAM for the Radeon.
        #[arg(long, requires_all = ["gpu","hot"], default_value_t = 0)]
        pin: usize,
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
        Family::AgnesPro => "Agnes-3.1-Pro-GGUF/67G",
        Family::FlashNext => "Qwen3.8-Flash-Next-GGUF/UD-Q3_K_XL",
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

fn flash_backend(
    family: Family,
    gpu: bool,
    reference: bool,
    no_mtp: bool,
    hot: usize,
    pin: usize,
    cache_mib: usize,
) -> Result<moeon_serve::flash::Backend> {
    use moeon_serve::flash::Backend;
    if family == Family::Qwen4 && !reference && hot == 0 && pin == 0 {
        return Ok(Backend::Qwen4 {
            mtp: !no_mtp,
            cache: cache_mib >= 70,
        });
    }
    ensure!(!no_mtp, "--no-mtp requires the Qwen4 HIP backend");
    ensure!(
        !reference || family == Family::Qwen4,
        "--reference is for Qwen4 only"
    );
    ensure!(
        family == Family::FlashNext || cache_mib == DEFAULT_CACHE_MIB,
        "--cache-mib is supported by Qwen3.8FN and native Qwen4"
    );
    Ok(Backend::Reference {
        gpu,
        hot,
        pin,
        cache_mib: if family == Family::FlashNext {
            cache_mib
        } else {
            0
        },
    })
}

fn serve(options: ServeArgs, vibe: bool) -> Result<()> {
    let ServeArgs {
        model,
        selected,
        model_dir,
        gpu,
        reference,
        no_mtp,
        mmproj,
        host,
        port,
        slots,
        batch,
        context,
        hot,
        pin,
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
        ensure!(slots.unwrap_or(1) == 1, "Qwen and Agnes support --slots 1");
        ensure!(
            gpu || hot.unwrap_or(0) == 0,
            "--hot requires --gpu for Qwen or Agnes"
        );
        let backend = flash_backend(
            family,
            gpu,
            reference,
            no_mtp,
            hot.unwrap_or(0),
            pin,
            cache_mib,
        )?;
        let path = flash_path(family, model_dir)?;
        let native = matches!(backend, moeon_serve::flash::Backend::Qwen4 { .. });
        ensure!(
            (native || mmproj.is_none())
                && prefill.is_none()
                && profile_out.is_none()
                && kv.kv_spill == 0
                && kv.kv_window == 8
                && batch == 2048,
            "unsupported server options for this model (only native Qwen4 accepts --mmproj)"
        );
        return runtime.block_on(moeon_serve::flash::serve(
            path.clone(),
            family,
            (host, port).into(),
            context,
            backend,
            mmproj.or_else(|| if native { qwen_projector(&path) } else { None }),
        ));
    }
    ensure!(
        !reference && !no_mtp,
        "--reference and --no-mtp are only available for Qwen4"
    );
    ensure!(pin == 0, "--pin is only available for Qwen or Agnes");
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
            gpu,
            reference,
            no_mtp,
            hot,
            pin,
        } => {
            use std::{io::IsTerminal, time::Instant};
            let family = Family::from_name(&model)
                .context("run expects qwen3.8fn, agnes-3.1-pro or qwen4-35b-a3b")?;
            let backend =
                flash_backend(family, gpu, reference, no_mtp, hot, pin, DEFAULT_CACHE_MIB)?;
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
            let console = cfg!(windows) && std::io::stdout().is_terminal();
            let mut emit = token_output(std::io::stdout().lock(), console);
            if let moeon_serve::flash::Backend::Qwen4 { mtp, .. } = backend {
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
                return Ok(());
            }
            let mut session = cp.session_with_pinned(gpu, hot, pin)?;
            let now = Instant::now();
            let mut scores = Vec::new();
            let mut chunks = ids.chunks(flash::BATCH);
            while let Some(chunk) = chunks.next() {
                scores = session.forward(chunk, chunks.len() == 0)?;
            }
            let prefill = now.elapsed().as_secs_f64();
            let mut generated = Vec::new();
            let mut thinking = think;
            let now = Instant::now();
            for step in 0..max_tokens {
                let id = scores
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| {
                        raw || i < flash::EOS as usize
                            || flash::chat_controls(thinking).contains(&(i as u32))
                    })
                    .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                    .unwrap()
                    .0 as u32;
                generated.push(id);
                if matches!(id, flash::END | flash::EOS) {
                    break;
                }
                if id == flash::END_THINK {
                    thinking = false;
                }
                emit(Some(tok.bytes(id)))?;
                if step + 1 < max_tokens {
                    scores = session.step(id, true)?;
                }
            }
            emit(None)?;
            let decode = now.elapsed().as_secs_f64();
            if show_tokens {
                eprintln!("output {generated:?}");
            }
            eprintln!(
                "{} prompt tokens in {prefill:.2}s, {} generated, {:.2} decode tok/s",
                ids.len(),
                generated.len(),
                (generated.len() - 1) as f64 / decode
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
            gpu,
            hot,
            pin,
        } => {
            if let Some(family) = Family::from_name(&model) {
                let checkpoint = Checkpoint::open(&flash_path(family, model_dir)?, family)?;
                println!("{}", checkpoint.summary());
                if load && family == Family::Qwen4 && !gpu {
                    let session = flash::qwen4::Session::open(&checkpoint, 65536, true)?;
                    println!("ready, {} experts resident", session.resident());
                } else if load {
                    let mut session = checkpoint.session_with_pinned(gpu, hot, pin)?;
                    let scores = session.step(flash::EOS, true)?;
                    println!(
                        "native {} self-test passed, {} finite logits",
                        if gpu { "HIP and CPU" } else { "CPU" },
                        scores.len()
                    );
                }
                return Ok(());
            }
            ensure!(
                hot == 0 && pin == 0,
                "--hot and --pin are available on inspect for Qwen or Agnes"
            );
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
    fn qwen4_defaults_to_hip_and_supports_explicit_reference() {
        use moeon_serve::flash::Backend;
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
        assert!(matches!(
            Cli::try_parse_from(["moeon", "run", "qwen4", "-p", "Hi", "--think", "--no-mtp"])
                .unwrap()
                .cmd,
            Cmd::Run {
                think: true,
                no_mtp: true,
                max_tokens: 64,
                ..
            }
        ));
        assert!(!options.reference);
        let backend = |reference, no_mtp, hot| {
            flash_backend(Family::Qwen4, hot != 0, reference, no_mtp, hot, 0, 1024)
        };
        assert!(matches!(
            backend(false, false, 0),
            Ok(Backend::Qwen4 {
                mtp: true,
                cache: true
            })
        ));
        assert!(matches!(
            backend(false, true, 0),
            Ok(Backend::Qwen4 { mtp: false, .. })
        ));
        assert!(matches!(
            backend(true, false, 0),
            Ok(Backend::Reference { gpu: false, .. })
        ));
        assert!(matches!(
            backend(false, false, 128),
            Ok(Backend::Reference {
                gpu: true,
                hot: 128,
                ..
            })
        ));
        assert!(backend(true, true, 0).is_err());
        assert!(flash_backend(Family::AgnesPro, false, true, false, 0, 0, 1024).is_err());
    }

    #[test]
    fn flash_cache_budget_is_model_specific() {
        use moeon_serve::flash::Backend;
        let backend = |family, budget| flash_backend(family, false, false, false, 0, 0, budget);
        for budget in [0, 128, 1024] {
            assert!(matches!(backend(Family::FlashNext, budget),
                Ok(Backend::Reference {cache_mib, ..}) if cache_mib == budget));
        }
        assert!(matches!(
            backend(Family::Qwen4, 0),
            Ok(Backend::Qwen4 { cache: false, .. })
        ));
        assert!(matches!(
            backend(Family::AgnesPro, 1024),
            Ok(Backend::Reference { cache_mib: 0, .. })
        ));
        assert!(backend(Family::AgnesPro, 128).is_err());
    }

    #[test]
    fn agnes_server_and_explicit_weights() {
        let Cmd::Serve {
            options: s,
            vibe: false,
        } = command(
            [
                "moeon",
                "--model",
                "agnes-3.1-pro",
                "--gpu",
                "--hot",
                "128",
                "--pin",
                "384",
            ]
            .into_iter()
            .map(Into::into)
            .collect(),
        )
        .cmd
        else {
            panic!("expected direct server command");
        };
        assert_eq!(s.selected.as_deref(), Some("agnes-3.1-pro"));
        assert!(s.gpu);
        assert_eq!(s.hot, Some(128));
        assert_eq!(s.pin, 384);
        let path = PathBuf::from("other/model-00001-of-00003.gguf");
        assert_eq!(
            flash_path(Family::AgnesPro, Some(path.clone())).unwrap(),
            path
        );
    }

    #[test]
    fn text_run_and_inspect_options() {
        let run = |options: &[&str]| {
            Cli::try_parse_from(
                ["moeon", "run", "qwen3.8fn", "-p", "Hi"]
                    .into_iter()
                    .chain(options.iter().copied()),
            )
        };
        assert!(matches!(
            run(&[]).unwrap().cmd,
            Cmd::Run {
                gpu: false,
                hot: 0,
                max_tokens: 64,
                ..
            }
        ));
        assert!(matches!(
            run(&["--gpu", "--hot", "128", "--think"]).unwrap().cmd,
            Cmd::Run {
                gpu: true,
                hot: 128,
                think: true,
                ..
            }
        ));
        assert!(run(&["--think", "--raw"]).is_err());
        assert!(run(&["--hot", "128"]).is_err());
        assert!(run(&["--pin", "128"]).is_err());
        assert!(run(&["--gpu", "--pin", "128"]).is_err());
        assert!(matches!(
            run(&["--gpu", "--hot", "144", "--pin", "368"]).unwrap().cmd,
            Cmd::Run {
                gpu: true,
                hot: 144,
                pin: 368,
                ..
            }
        ));
        assert!(Cli::try_parse_from(["moeon", "inspect", "agnes-3.1-pro", "--gpu"]).is_err());
        assert!(
            Cli::try_parse_from([
                "moeon",
                "inspect",
                "agnes-3.1-pro",
                "--load",
                "--gpu",
                "--hot",
                "64"
            ])
            .is_ok()
        );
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
