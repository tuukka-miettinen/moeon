![Moeon](docs/figures/moeon-angular.svg)

**Moeon is a Rust inference server for coding agents on a single 24 GiB Radeon RX 7900 XTX.** It runs [NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [Qwen4 35B A3B](docs/qwen4.md). Both support streamed replies, tool calls and screenshots with a vision projector. [v0.4.1](CHANGELOG.md) cuts [time to first token](docs/performance.md#nemochonk-in-v041) for short chats and tool follow-ups on Linux. [Windows 11 support is experimental](#windows-11).

[Linux quick start](#quick-start) · [Windows 11](#windows-11) · [NemoChonk performance](#speed-on-am4) · [Qwen4 performance](docs/qwen4.md#measured-performance) · [Concurrency](#concurrency-and-always-on-serving) · [Thermal management](#built-in-thermal-management) · [Accuracy](#numerical-accuracy) · [Long context](#cached-edits-and-long-context) · [24/7 service](#running-247-on-linux) · [Design](docs/design.md)

## Choose a model

After building Moeon on [Linux](docs/setup.md#build-and-verify) or [Windows](#windows-11) and downloading the weights, run one command. Each process serves one checkpoint at `http://127.0.0.1:8080/v1` by default. If `MOEON_MODEL` points to another checkpoint, pass `--model-dir` with the directory for the model you want.

| Model and weights | Start the server | API model ID | Active requests |
|---|---|---|---:|
| [NemoChonk Uncensored](docs/setup.md#get-the-model) · MXFP4_MOE | `moeon` | `nemochonk` | Up to 8 |
| [Original NemoChonk](docs/setup.md#original-nemochonk) · MXFP4_MOE | `moeon --model nemochonk-original` | `nemochonk` | Up to 8 |
| [Qwen4 35B A3B](docs/qwen4.md#build-and-weights) · UD-Q4_K_XL (experimental) | `moeon --model qwen4` | `qwen4-35b-a3b` | 1 |

**NemoChonk** runs a 49.7 GiB Uncensored checkpoint by splitting routed experts between VRAM and system RAM. On Linux, the [AM4 launcher](docs/setup.md#start-the-server) enables [lossless packing of expert scales](docs/optimizations.md#placement-and-cpu-work), saving 896 MiB of pinned system RAM on both tested checkpoints. [Pi and Hermes](docs/agents.md) can share the server and reuse conversation history up to **1,048,576 tokens** with [KV spill enabled](docs/setup.md#retaining-a-million-token-conversation). Linux users can run `moeon vibe` or `moeon vibe --model nemochonk-original` to add about 3,700 tokens of [Vibe coding instructions](docs/setup.md#vibe-coding-prompt) for every client.

**Qwen4** uses its embedded draft head and can reuse the previous prompt when you continue a conversation. With one client and the tested UD-Q4_K_XL weights, it decoded at a median **236 tok/s** after 5,551 input tokens and **227 tok/s** after 22,196. The [Qwen4 guide](docs/qwen4.md) includes the verified weight hashes, BF16 projector setup and [benchmarks against Pyroclast and llama.cpp](docs/qwen4.md#measured-performance). The sections below cover NemoChonk.

## Speed on AM4

<picture>
  <source media="(max-width: 700px)" srcset="docs/figures/performance-mobile.svg">
  <img src="docs/figures/performance.svg" alt="Moeon v0.4.1 on the RX 7900 XTX. Median prefill and decode rates, time to first token for NemoChonk and Qwen4, and combined throughput for eight NemoChonk clients.">
</picture>

[Moeon v0.4.1](docs/results/am4-v041-defaults.json) ran NemoChonk Uncensored `MXFP4_MOE` with the [Q8_0 draft head](docs/setup.md#optional-multi-token-prediction) and a [local expert profile](docs/performance.md#build-a-local-expert-profile) on a Ryzen 7 5700X, 96 GiB DDR4-3200 and an RX 7900 XTX capped at 283 W. The service and benchmarks share the [AM4 hotspot thresholds](#built-in-thermal-management) of **86 °C for large prefills and 90 °C for decode** with the fans running. Rates include [cooling pauses](docs/performance.md#time-spent-cooling) and exclude model loading.

**Single-client medians in tok/s** across three rounds of greedy decoding with 4,096 and 16,360 uncached input tokens.

| Workload | 4K prefill | 4K decode | 16K prefill | 16K decode |
|---|---:|---:|---:|---:|
| [Job-log coding replay](docs/performance.md#reproduce-the-128-token-replay), 128-token cap | 5,319 | 180.6 | 5,302 | 183.2 |
| [Record summaries](docs/performance.md#what-the-client-measured), 512-token cap | 5,259 | 166.2 | 5,270 | 160.3 |

All six coding replays spent their 128 output tokens on reasoning and returned no visible text. For record summaries, the median wait for the first token was **0.80 s** at 4K and **3.13 s** at 16K. The first visible text arrived after **2.19 s** and **5.18 s** respectively.

In [paired tests against v0.4.0](docs/performance.md#nemochonk-in-v041), median **time to first token** fell from 168 to **157 ms** for new short chats and from 197 to **182 ms** for follow-ups with tool output. All 588 reply pairs matched. The [BetterBench results](docs/performance.md#betterbench) cover sampled conversations and sustained prefill.

### Engine comparison

**Best tok/s in each column across three rounds.** The single-client columns use the 512-token record summaries. Eight-client throughput includes prefill. Each burst generated 128 tokens per client.

| Engine | 4K prefill | 4K decode | 16K prefill | 16K decode | 8 clients total |
|---|---:|---:|---:|---:|---:|
| Moeon v0.4.1 | 5,275 | 168.7 | 5,320 | 160.7 | 320.3 |
| Pyroclast 0.6.3 | 4,214 | 131.9 | 4,532 | 126.2 | 179.3 |
| llama.cpp b13762 Vulkan | 1,033 | 44.5 | 1,070 | 46.4 | 53.9 |

Moeon delivered a median **319.0 tok/s** across eight clients and passed **12/12** instruction, retrieval and tool-call checks.

The [archived Pyroclast and llama.cpp results](docs/results/am4-v010-unpaced.json) used the same hardware, weights, draft head and requests. Pyroclast shared Moeon’s expert profile. The engines differ in chat templates and cooling settings. See the [v0.4.1 results at the AM4 defaults](docs/performance.md#nemochonk-in-v041), [benchmark method](docs/performance.md#engine-comparison-on-am4) and [cooling measurements](docs/performance.md#effect-of-cooling-pauses).

### Sampling with a fixed seed

A client can send a fixed `seed` to make sampling repeatable. When one such request is decoding, [Moeon `fc8281b`](docs/performance.md#adaptive-drafting-for-sampled-replies) uses draft confidence to check up to four guesses at a time. Greedy generation and sampling without a seed are unchanged.

| Single-client coding test | Depth 2, tok/s | Adaptive, tok/s | Gain |
|---|---:|---:|---:|
| Rust and Python, temperatures 0.6–1.3, 160-token cap | 63.9 | 69.4 | **8.5%** |
| Four cached prompts, temperature 0.7 and seed 17, 128-token cap | 135.8 | 155.7 | **14.6%** |

These [decode rates](docs/results/am4-sampled-drafting.json) include cooling. All 18 replies matched the previous build in the first test. The second compared both settings on the new build. Adaptive drafting was faster in 11 of 12 pairs with identical replies. Setting a seed selects GPU-only experts for sampling and can be slower than leaving it unset.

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

Reaching a hard stop or stalling in a cooling pause for **30 s** halts the worker. Fan curves and power caps stay under OS/BIOS control. The [AM4 service](#running-247-on-linux) and benchmarks use the same [thermal defaults](docs/setup.md#thermal-management). Leave `MOEON_JUNCTION_C` and `MOEON_QUIET` unset. With the fans running, `/stats` should report `gpu_pacing.prefill_junction_c = 86` and `gpu_pacing.junction_c = 90`.

<a id="accuracy-first"></a>
<a id="precision-rule"></a>

## Numerical accuracy

Moeon uses [scaled Q8](docs/precision.md#scaled-q8-in-the-default-profile) in layers 0–15 by default. The [four-text evaluation](docs/precision.md#engine-comparison-on-am4) compared each engine with an **FP64 CPU reference** on the same quantized model at **1,536 positions per mode**. Higher top-1 agreement and lower KL divergence in nats indicate a closer match.

| Engine | Prefill top-1 | Prefill KL | Decode top-1 | Decode KL |
|---|---:|---:|---:|---:|
| Moeon | 99.48% | 0.000288 | 99.67% | 0.000227 |
| Pyroclast 0.6.3 | 99.41% | 0.000524 | 99.22% | 0.000448 |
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

<a id="getting-started-for-ai-agents"></a>

## Quick start

These commands are for Linux. For PowerShell, see [Windows 11](#windows-11). For Qwen4 on Linux, follow the [Qwen4 quick start](docs/qwen4.md#build-and-weights). Use the direct `moeon --model qwen4` command because Qwen4 manages expert placement and batching automatically.

For NemoChonk on Linux, use x86-64 (AVX2/FMA/F16C), a dedicated 24 GiB RX 7900 XTX (`gfx1100`), **50+ GiB free RAM**, Rust 1.90+, HIP, Clang and LLD. Check [system requirements](docs/setup.md#requirements) and [download and verify the two `MXFP4_MOE` shards](docs/setup.md#get-the-model).

```sh
export MOEON_MODEL="$HOME/models/nemochonk-mxfp4"
cargo build --release --locked
target/release/moeon devices --check
target/release/moeon inspect nemochonk
sh examples/am4-xtx.sh --port 8080
```

For a direct foreground server, run `target/release/moeon` from the checkout. After installing the binary on your PATH, just run `moeon`. The [AM4 launcher](docs/setup.md#start-the-server) applies the NemoChonk tuning settings and accepts `--model nemochonk-original`. Run `sh examples/am4-xtx.sh vibe` for Vibe with those settings. The NemoChonk benchmarks use Uncensored with the standard prompt.

Keep the unauthenticated API on `127.0.0.1`. Check that `/health` reports `0.4.1` and that the server replies with `4`.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 2+2? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":16}'
```

<a id="optional-multi-token-prediction"></a>

Connect [Pi or Hermes](docs/agents.md#recommended-setup-for-a-247-pi-and-hermes-server) to `http://127.0.0.1:8080/v1` (model `nemochonk`), or run `python3 tools/demo.py`.
- **Full benchmark speed:** Load the [Q8_0 MTP draft head](docs/setup.md#optional-multi-token-prediction) (`MOEON_MTP`) and an optional [local expert profile](docs/performance.md#build-a-local-expert-profile) (`MOEON_EXPERT_PROFILE`).
- To send [screenshots](docs/setup.md#image-input), pass `--mmproj <file>` at startup.

### Running 24/7 on Linux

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

Moeon has an experimental x64 port for Windows 11. **Radeon inference on a physical Windows machine is still unverified.** The performance figures above are from Linux.

To build from source, install Rust 1.90+ for `x86_64-pc-windows-msvc` and Visual Studio Build Tools with **Desktop development with C++** and the Windows SDK. Run the PowerShell commands below from the repository root. Replace the example model paths with your own.

### Radeon RX 7900 XTX

Use an x64 CPU with AVX2, FMA and F16C, a 24 GiB RX 7900 XTX as HIP device 0, the AMD graphics driver and the [Windows HIP SDK 7.x](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.2/install/install.html). Set `HIP_PATH` to the SDK root if the installer left it unset.

```powershell
if (-not $env:HIP_PATH) { $env:HIP_PATH = 'C:\Program Files\AMD\ROCm\7.2' }
Remove-Item Env:MOEON_CPU_ONLY -ErrorAction SilentlyContinue
cargo build --release --locked
.\target\release\moeon.exe devices --check
```

The build finds Clang and LLD under `HIP_PATH` or on `PATH` and embeds the `gfx1100` kernels in the executable. Set `MOEON_CLANG` and `MOEON_LLD` to the full executable paths if needed. At runtime Moeon looks for `amdhip64_7.dll` beside the executable, in the Windows system directory or in `$env:HIP_PATH\bin`. Set `MOEON_HIP` to the full DLL path to override discovery.

Wait for both checks to pass. They run a GPU kernel and test GPU access to small buffers in pinned system RAM. A full model needs much larger allocations. For NemoChonk, put both [MXFP4_MOE shards](docs/setup.md#get-the-model) in one directory, verify the [NemoChonk hashes](docs/nemochonk.sha256) and start with at least **50 GiB of available system RAM**.

```powershell
$env:MOEON_MODEL = 'D:\models\nemochonk-mxfp4'
.\target\release\moeon.exe inspect nemochonk
.\target\release\moeon.exe serve nemochonk --slots 1 --context 8192 --hot 128
```

For Qwen4, follow the [weight instructions](docs/qwen4.md#build-and-weights) and run `.\target\release\moeon.exe serve qwen4 --model-dir 'D:\models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL' --context 8192`. Allow roughly 23 GiB of pinned RAM plus overhead. Close other GPU workloads. Moeon subtracts 2 GiB from the [HIP free VRAM estimate](https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.2/doxygen/html/group___memory.html) for the Windows desktop and driver. Lowering NemoChonk’s `--hot` reduces VRAM use. It still needs the expert weights in system RAM.

### Check the server

Keep the unauthenticated API on loopback. In a second PowerShell window, check for `status = ok`, `thermal_monitoring = False` and a reply of `4`. Stop the server with Ctrl+C.

```powershell
$api = 'http://127.0.0.1:8080'
$health = Invoke-RestMethod "$api/health"
$health
$body = @{
    model = $health.model
    messages = @(@{ role = 'user'; content = 'What is 2+2? Reply with only the number.' })
    reasoning_effort = 'none'
    temperature = 0
    max_tokens = 16
} | ConvertTo-Json -Depth 5
$reply = Invoke-RestMethod -Uri "$api/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body
$reply.choices[0].message.content
```

### Windows differences

- `--model-dir` takes precedence over `MOEON_MODEL` (`MOEON_ORIGINAL_MODEL` for the original NemoChonk). Otherwise Moeon looks for the model’s standard folder under `$env:USERPROFILE\opt\models`, then `$env:USERPROFILE\models`.
- **Moeon cannot read temperatures or fan speed on Windows.** GPU work stays bounded during large prefills. There are no sensor-based pauses or thermal stops. Use the driver and hardware controls for cooling. Leave `MOEON_QUIET`, `MOEON_ADAPTIVE_PACING`, `MOEON_CPU_PACING`, `MOEON_CPU_TARGET_C`, `MOEON_JUNCTION_C` and `MOEON_VRAM_C` unset.
- Windows reports `thermal_monitoring = False` in `/health` and `/stats`. PCIe link speed and process CPU time are also unavailable.
- The Linux AM4 launcher, Vibe prompt and live KV spill (`--kv-spill`, `--kv-window`) are unavailable. NemoChonk still caches prefixes and keeps live KV pages in VRAM.

## Development

Moeon started as an MIT-licensed implementation when [Pyroclast](https://github.com/AlienTekOrigin/Pyroclast) used a non-commercial license and was considering a closed commercial license. Pyroclast has since switched to MIT. Moeon adapts its Pixtral vision preprocessing and [Qwen4 GPU kernels](docs/qwen4.md#implementation) under the [MIT notice](third_party/Pyroclast-LICENSE). Today, this repository stays focused on **AM4/DDR4 and headless, thermally managed 24/7 Linux home servers** on a single RX 7900 XTX.

With inputs, settings and expert placement fixed, speed changes must reproduce every FP32 logit, greedy choice and draft proposal in [each profile’s replay](docs/optimizations.md#between-optimizations). Numerical corrections require [>= 99% top-1 agreement, mean KL <= 0.0005 nats and a paired loss check](docs/precision.md#accuracy-requirements). Validated on `gfx1100` + NemoChonk `MXFP4_MOE`; see the [AM4 handoff](docs/handoff.md) and [system requirements](docs/setup.md#requirements).

## License

[MIT](LICENSE) · [Pyroclast notice](third_party/Pyroclast-LICENSE) · [ggml notice](third_party/ggml-LICENSE) · [NemoChonk model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
