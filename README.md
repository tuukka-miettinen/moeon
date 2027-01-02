![Moeon](docs/figures/moeon-angular.svg)

**Moeon is an OpenAI-compatible (`/v1/chat/completions`) Rust inference server for coding agents on a single 24 GiB Radeon RX 7900 XTX.** It runs [NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [Qwen4 35B A3B](docs/qwen4.md) with streamed replies, tool calls and screenshots via a vision projector. [Windows 11 support is experimental](#windows-11).

[Latest release](https://github.com/tuukka-miettinen/moeon/releases/latest) · [Changelog](CHANGELOG.md) · [Linux quick start](#quick-start) · [Windows 11](#windows-11) · [Benchmarks](#speed-on-am4) · [Accuracy](#numerical-accuracy) · [24/7 service](#running-247-on-linux) · [Design](docs/design.md)

## Choose a model

Each process serves one checkpoint at `http://127.0.0.1:8080/v1` by default (`moeon` defaults to `moeon serve`). If `MOEON_MODEL` points to another checkpoint, pass `--model-dir` with the directory for the model you want.

| Model and weights | Start the server | API model ID | Hardware / RAM | Active requests |
|---|---|---|---|---:|
| [NemoChonk Uncensored](docs/setup.md#get-the-model) · MXFP4_MOE | `moeon` | `nemochonk` | RX 7900 XTX + 50+ GiB RAM | Up to 8 |
| [Original NemoChonk](docs/setup.md#original-nemochonk) · MXFP4_MOE | `moeon --model nemochonk-original` | `nemochonk` | RX 7900 XTX + 50+ GiB RAM | Up to 8 |
| [Qwen4 35B A3B](docs/qwen4.md#build-and-weights) · UD-Q4_K_XL (experimental) | `moeon --model qwen4` | `qwen4-35b-a3b` | RX 7900 XTX + ~23 GiB RAM (or CPU) | 1 |
| [Qwen3.8 Flash Next](docs/flash.md#run-qwen38) · UD-Q3_K_XL (experimental) | `moeon --model qwen3.8fn` | `qwen3.8fn` | CPU or CPU + RX 7900 XTX | 1 |
| [Agnes 3.1 Pro](docs/flash.md#run-agnes-31-pro) · 67G mixed 3-bit (experimental) | `moeon --model agnes-3.1-pro` | `agnes-3.1-pro` | CPU or CPU + RX 7900 XTX | 1 |

**NemoChonk** runs a 49.7 GiB Uncensored checkpoint by splitting routed experts between VRAM and system RAM. On Linux, the [AM4 launcher](docs/setup.md#start-the-server) enables [lossless packing of expert scales](docs/optimizations.md#placement-and-cpu-work), saving 896 MiB of pinned system RAM on both tested checkpoints. [Pi and Hermes](docs/agents.md) (or any OpenAI-compatible coding agent) can share the server and reuse conversation history up to **1,048,576 tokens** with [KV spill enabled](docs/setup.md#retaining-a-million-token-conversation). Linux users can run `moeon vibe` or `moeon vibe --model nemochonk-original` to add about 3,700 tokens of [Vibe coding instructions](docs/setup.md#vibe-coding-prompt) for every client.

**Qwen4** uses its embedded draft head and can reuse the previous prompt when you continue a conversation. With one client and the tested UD-Q4_K_XL weights, it decoded at a median **236 tok/s** after 5,551 input tokens and **227 tok/s** after 22,196. The [Qwen4 guide](docs/qwen4.md) includes verified weight hashes, BF16 projector setup and [benchmarks against Pyroclast and llama.cpp](docs/qwen4.md#measured-performance).

**Qwen3.8FN and Agnes** serve text only. Build from the current source for these models. Both start on CPU by default. Add `--gpu --hot 128` for [mixed CPU and Radeon inference](docs/flash.md#memory-and-placement). Qwen3.8FN can [reuse the last conversation](docs/flash.md#qwen38fn-prompt-reuse) for faster follow-ups.

Unless noted otherwise, the benchmarks, concurrency, thermal and accuracy sections below cover **NemoChonk on Linux**.

<a id="getting-started-for-ai-agents"></a>

## Quick start

Linux builds from source and downloads model weights separately. For PowerShell (including prebuilt executables when available), see [Windows 11](docs/windows.md). For Qwen4 on Linux, follow the [Qwen4 quick start](docs/qwen4.md#build-and-weights) and run `moeon --model qwen4` directly because Qwen4 manages expert placement and batching automatically.

For NemoChonk on Linux, use x86-64 (AVX2/FMA/F16C), a dedicated 24 GiB RX 7900 XTX (`gfx1100`), **50+ GiB free RAM**, Rust 1.90+, HIP, Clang and LLD. Check [system requirements](docs/setup.md#requirements) and [download and verify the two `MXFP4_MOE` shards](docs/setup.md#get-the-model).

```sh
export MOEON_MODEL="$HOME/models/nemochonk-mxfp4"
cargo build --release --locked
target/release/moeon devices --check
target/release/moeon inspect nemochonk
sh examples/am4-xtx.sh --port 8080
```

For a direct foreground server without the AM4 tuning script, run `target/release/moeon` from the checkout (or `moeon` once installed on your `PATH`; `moeon` is shorthand for `moeon serve`). The [AM4 launcher](docs/setup.md#start-the-server) applies the NemoChonk tuning settings and accepts `--model nemochonk-original`, or `sh examples/am4-xtx.sh vibe` for Vibe with those settings.

Keep the unauthenticated API on `127.0.0.1`. In a second terminal, check that `/health` reports `"status":"ok"` and the chat request returns `4`.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 2+2? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":16}'
```

<a id="optional-multi-token-prediction"></a>

Connect [Pi, Hermes](docs/agents.md#recommended-setup-for-a-247-pi-and-hermes-server) or another OpenAI-compatible client to `http://127.0.0.1:8080/v1` (model `nemochonk`), or run `python3 tools/demo.py`.
- **Full benchmark speed:** Load the [Q8_0 MTP draft head](docs/setup.md#optional-multi-token-prediction) (`MOEON_MTP`) and an optional [local expert profile](docs/performance.md#build-a-local-expert-profile) (`MOEON_EXPERT_PROFILE`).
- **Screenshots:** Pass `--mmproj <file>` at startup for [image input](docs/setup.md#image-input).

## Speed on AM4

<picture>
  <source media="(max-width: 700px)" srcset="docs/figures/performance-mobile.svg">
  <img src="docs/figures/performance.svg" alt="NemoChonk and Qwen4 on the RX 7900 XTX. Median prefill and decode rates, time to first token and total throughput for eight NemoChonk clients.">
</picture>

Hybrid VRAM+RAM MoE serving is heavily constrained by host memory bandwidth and PCIe transfers. Moeon is tuned for modest **AM4 / DDR4-3200** home servers: the [NemoChonk benchmarks](docs/performance.md#throughput-at-the-am4-defaults) ran Uncensored `MXFP4_MOE` with the [Q8_0 draft head](docs/setup.md#optional-multi-token-prediction) and a [local expert profile](docs/performance.md#build-a-local-expert-profile) on a Ryzen 7 5700X, 96 GiB DDR4-3200 and an RX 7900 XTX capped at 283 W. The [standard hotspot targets](#built-in-thermal-management) are **86 °C for large prefills and 90 °C for decode** with the fans running. Rates include cooling pauses and exclude model loading.

**Single-client medians in tok/s** across three rounds of greedy decoding with 4,096 and 16,360 uncached input tokens.

| Workload | 4K prefill | 4K decode | 16K prefill | 16K decode |
|---|---:|---:|---:|---:|
| [Job-log coding replay](docs/performance.md#reproduce-the-128-token-replay), 128-token cap | 5,319 | 180.6 | 5,302 | 183.2 |
| [Record summaries](docs/performance.md#what-the-client-measured), 512-token cap | 5,259 | 166.2 | 5,270 | 160.3 |

The 128-token coding replays measure pure decode throughput under reasoning (spending the 128-token cap before visible output). For record summaries, the median wait for the first token was **0.80 s** at 4K and **3.13 s** at 16K, with the first visible text arriving after **2.19 s** and **5.18 s** respectively.

Median [time to first token](docs/performance.md) was **157 ms** for new short chats and **182 ms** for follow-ups with tool output. [BetterBench](docs/performance.md#betterbench) covers sampled conversations and sustained prefill.

### Engine comparison

**Best tok/s in each column across three rounds.** The single-client columns use the 512-token record summaries. Eight-client throughput includes prefill. Each burst generated 128 tokens per client.

| Engine | 4K prefill | 4K decode | 16K prefill | 16K decode | 8 clients total |
|---|---:|---:|---:|---:|---:|
| Moeon | 5,275 | 168.7 | 5,320 | 160.7 | 320.3 |
| Pyroclast | 4,214 | 131.9 | 4,532 | 126.2 | 179.3 |
| llama.cpp · Vulkan | 1,033 | 44.5 | 1,070 | 46.4 | 53.9 |

Moeon delivered a median **319.0 tok/s** across eight clients and passed **12/12** instruction, retrieval and tool-call checks.

The [earlier Pyroclast and llama.cpp runs](docs/performance.md#engine-comparison-on-am4) used the same hardware, weights, draft head and requests. Chat templates and [cooling settings](docs/performance.md#effect-of-cooling-pauses) differed across engines.

### Sampling with a fixed seed

Set `seed` for repeatable sampling. With one active decoder, [adaptive drafting](docs/performance.md#adaptive-drafting-for-sampled-replies) can verify up to four guesses at a time. Seeded sampling uses GPU-only experts and can be slower than leaving `seed` unset.

## Concurrency and always-on serving

- **No head-of-line blocking:** Long prefills and image encodings yield between layers—short turns reached first text in **210 ms** alongside a 32K prefill and streamed a tool call in **704 ms** during a 16K prefill.
- **Eight shared slots:** Conversations share copy-on-write KV pages, evaluate matching `>= 192`-token extensions once, and scale target-verified [speculative decoding](docs/agents.md#checking-speculative-output) automatically from 1 to 8 active decoders.
- **Fault isolation & memory relief:** Bounded 64-request queue (`HTTP 429`), per-stream 256-event caps so stalled SSE readers never block other clients, 15 s keep-alives, disconnected-socket reaping, and automatic prefix/expert eviction under VRAM pressure.
- **Private observability:** `GET /health` returns `503` if the GPU worker stops; `GET /stats` reports live temperatures, cooling time, cache hits and KV traffic without logging prompts.

## Built-in thermal management

On Linux, the AM4 launcher monitors AMD GPU sensors, fan speed and Ryzen `k10temp`, bounding queued GPU work during large prefills. Inference pauses when any sensor hits its threshold and resumes once **all** sensors cool below resume limits.

| Sensor (AM4 defaults, fans running) | Pause at | Resume below | Hard stop |
|---|---:|---:|---:|
| GPU junction (hotspot), decode & small batches | 90 °C | 89 °C | 95 °C |
| GPU junction, large prefill batches | 86 °C | 85 °C | 95 °C |
| GPU junction, zero-RPM fan startup | 72–74 °C | 71–73 °C | 95 °C |
| GPU memory / GPU edge | 83 / 76 °C | 82 / 75 °C | 95 °C |
| CPU (`k10temp`) | 85 °C | 84 °C | 90 °C |

Reaching a hard stop or stalling in a cooling pause for **30 s** halts the worker. Fan curves and power caps stay under OS/BIOS control. The [AM4 service](#running-247-on-linux) and benchmarks use these defaults; see [thermal management](docs/setup.md#thermal-management) for overrides and `/stats` diagnostics.

<a id="accuracy-first"></a>
<a id="precision-rule"></a>

## Numerical accuracy

Moeon uses [scaled Q8](docs/precision.md#scaled-q8-in-the-default-profile) in layers 0–15 by default. The [four-text evaluation](docs/precision.md#engine-comparison-on-am4) compared each engine with an **FP64 CPU reference** on the same quantized model at **1,536 positions per mode**. Higher top-1 agreement and lower KL divergence in nats indicate a closer match.

| Engine | Prefill top-1 | Prefill KL | Decode top-1 | Decode KL |
|---|---:|---:|---:|---:|
| Moeon | 99.48% | 0.000288 | 99.67% | 0.000227 |
| Pyroclast | 99.41% | 0.000524 | 99.22% | 0.000448 |
| llama.cpp · Vulkan, FP16 KV | 97.98% | 0.001621 | 98.76% | 0.000970 |
| llama.cpp · CPU, FP16 KV | 98.89% | 0.001249 | 98.37% | 0.001249 |
| llama.cpp · CPU, FP32 KV | 98.83% | 0.001513 | 98.18% | 0.001292 |

On a [separate 12-text validation](docs/precision.md#scaled-q8-in-the-default-profile), Moeon matched FP64 on 99.41% of prefill and 99.48% of decode choices (mean KL `0.000221` and `0.000193`), passing the [paired loss check](docs/precision.md#loss-limit-for-numerical-corrections). These metrics measure fidelity to the quantized weights rather than task solve rates.

## Cached edits and long context

Default context is **65,536 tokens** (including reply). On Linux, raise `--context` up to **1,048,576**, [spill older KV blocks to pinned RAM](docs/setup.md#keeping-older-live-kv-pages-in-ram) (`--kv-spill`) and [enlarge the prefix cache](docs/setup.md#retaining-a-million-token-conversation) (`MOEON_CACHE_MIB`) to retain full-window edits.

| Time to first visible text | New prompt | Edited last question | Tokens reused |
|---|---:|---:|---:|
| [16K log, text only](docs/agents.md#client-and-workflow-checks) | 5.02–5.49 s | 274–282 ms | 16,128 |
| [1,048,320-token log, KV spill](docs/performance.md#full-window-retrieval-and-edits) | 9 min 29 s | 615 ms | 1,048,064 |

Restarts, evictions or edits near the start of the prompt require re-reading from the change. In a [mixed-batch test](docs/performance.md#mixed-long-context-edits), appending 4,096 tokens to each of two chats sharing a cached 245,760-token prefix took **2.93 s** with per-conversation attention filtering, down from 11.81 s.

## Running 24/7 on Linux

Bind to `127.0.0.1`, tunnel remotely via `ssh -N -L 8080:127.0.0.1:8080 user@server`, and supervise with `systemd` (`KillSignal=SIGINT` for clean shutdown; `RestartSec=15` to cool after any thermal stop):

```ini
[Service]
User=moeon
SupplementaryGroups=render video
WorkingDirectory=/opt/moeon
Environment=MOEON_MODEL=/srv/models/nemochonk-mxfp4
# Optional weights and placement profile
# Environment=MOEON_MTP=/srv/models/mtp.gguf
# Environment=MOEON_EXPERT_PROFILE=/srv/models/experts.eprof
ExecStart=/bin/sh examples/am4-xtx.sh --port 8080
KillSignal=SIGINT
Restart=on-failure
RestartSec=15
LimitMEMLOCK=infinity

[Install]
WantedBy=multi-user.target
```

## Windows 11

An experimental x64 port runs from PowerShell (from a prebuilt release binary or built from source). The Windows executable has served Qwen4 on CPU under Wine, while **Radeon inference on a physical Windows machine is still unverified**.

Key differences from Linux: no sensor-based thermal pauses or stops (`thermal_monitoring = False`), no AM4 launcher or Vibe prompt, and no live KV spill (`--kv-spill`, `--kv-window`). See the [Windows 11 guide](docs/windows.md) for CPU-only and RX 7900 XTX setup, PowerShell verification, and full limitations.

## Development

Moeon started as an MIT-licensed implementation when [Pyroclast](https://github.com/AlienTekOrigin/Pyroclast) used a non-commercial license and was considering a closed commercial license. Pyroclast has since switched to MIT. Moeon adapts its Pixtral vision preprocessing and [Qwen4 GPU kernels](docs/qwen4.md#implementation) under the [MIT notice](third_party/Pyroclast-LICENSE). Today, this repository stays focused on **AM4/DDR4 and headless, thermally managed 24/7 Linux home servers** on a single RX 7900 XTX.

With inputs, settings and expert placement fixed, speed changes must reproduce every FP32 logit, greedy choice and draft proposal in [each profile’s replay](docs/optimizations.md#between-optimizations). Numerical corrections require [>= 99% top-1 agreement, mean KL <= 0.0005 nats and a paired loss check](docs/precision.md#accuracy-requirements). Validated on `gfx1100` + NemoChonk `MXFP4_MOE`; see the [AM4 handoff](docs/handoff.md) and [system requirements](docs/setup.md#requirements).

## License

[MIT](LICENSE) · [Pyroclast notice](third_party/Pyroclast-LICENSE) · [ggml notice](third_party/ggml-LICENSE) · [NemoChonk model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
