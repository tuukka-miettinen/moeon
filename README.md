![Moeon](docs/figures/moeon-angular.svg)

**Moeon is an always-on Linux inference server in Rust for concurrent coding agents on AMD hardware.** It runs the 49.7 GiB [NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ([Uncensored `MXFP4_MOE` GGUF](docs/setup.md#get-the-model)) checkpoint on a single 24 GiB Radeon RX 7900 XTX (`gfx1100`) by splitting routed experts and older KV pages between VRAM and system RAM. [Pi and Hermes](docs/agents.md) can share one local endpoint, stream replies, execute multi-turn tool calls, send screenshots and reuse cached histories up to **1,048,576 tokens**.

[Speed](#speed-on-am4) · [Concurrency & reliability](#concurrency-and-always-on-serving) · [Thermal protection](#built-in-thermal-management) · [Accuracy](#numerical-accuracy) · [Long context](#cached-edits-and-long-context) · [Quick start](#quick-start) · [24/7 Linux service](#running-247-on-linux) · [Design](docs/design.md) · [v0.1.0 preview](CHANGELOG.md)

- **Fast hybrid MoE execution:** Native `gfx1100` HIP kernels keep 4,872 hot expert pairs in VRAM, overlap cold routes across AVX2 CPU threads and async PCIe streams, and verify speculative tokens losslessly.
- **Responsive multi-agent concurrency:** Eight slots share immutable prefix pages, pack mixed prefill/decode batches, and interleave active streams between layers of long prefills so one large prompt does not freeze other agents.
- **Hardware-aware heat protection:** Monitors GPU hotspot, VRAM, GPU edge and Ryzen `k10temp` sensors—throttling large prefills early, guarding zero-RPM fan startup, pausing/resuming automatically, and stopping on hard thermal limits.
- **FP64-validated accuracy:** Both prefill profiles are checked directly against a 64-bit CPU reference, and every speed optimization must reproduce frozen FP32 logits, greedy tokens and draft proposals bit for bit.
- **Built for unattended Linux operation:** Bounded admission (`HTTP 429`), stalled-stream isolation, disconnected-client reaping, automatic VRAM pressure relief, and zero-prompt `/health` and `/stats` telemetry.

## Speed on AM4

Moeon v0.1.0 (`538b625`), Pyroclast and llama.cpp b13762 ran on a Ryzen 7 5700X, 96 GiB DDR4-3200 and an RX 7900 XTX capped at 283 W. All three used the same Uncensored `MXFP4_MOE` weights and [Q8_0 draft head](docs/setup.md#optional-multi-token-prediction); Moeon and Pyroclast also loaded the same [local expert profile](docs/performance.md#build-a-local-expert-profile). Later `v0.1.0` commits keep the same single-conversation hot path while adding [mixed-batch long-context filtering](#cached-edits-and-long-context) and [opt-in adaptive thermal pacing](#built-in-thermal-management).

**Best tok/s per column across three rounds.** Each configuration started on a fresh server. The 4K and 16K tests used a cold prompt cache and excluded model loading and warmup.

| Engine | 4K prefill | 4K decode | 16K prefill | 16K decode | 8 clients total |
|---|---:|---:|---:|---:|---:|
| Moeon | 5,145 | 157.7 | 5,128 | 156.3 | 303.9 |
| Moeon (increased precision) | 3,125 | 154.0 | 2,798 | 158.4 | 299.4 |
| Pyroclast 0.6.3 | 4,214 | 131.9 | 4,532 | 126.2 | 179.3 |
| llama.cpp Vulkan | 1,033 | 44.5 | 1,070 | 46.4 | 53.9 |

**Medians, latency and API checks from the same runs.** Three-round medians for Moeon were **5,132 / 154.3 tok/s** at 4K (first token in **0.82 s**, first visible text in **2.46 s**), **5,125 / 155.4 tok/s** at 16K (**3.23 s** / **5.27 s**), and **298.1 tok/s** combined across eight simultaneous clients (including prefill). Both Moeon profiles and Pyroclast passed **12/12** format, retrieval and structured tool-call checks; the stock [llama.cpp GGUF template](docs/performance.md#llamacpp-on-vulkan) scored 0/12 because it lacked a tool-definition field and mapped `reasoning_effort: none` to low reasoning.

All engines ran with the case open and no external cooling wrapper; **Moeon managed temperature automatically** (spending 9 ms cooling across the six long prefills in the default profile). The increased-precision run used a lower hotspot threshold after two thermal supervisor interruptions at the default target. Without a draft head or expert profile, text-only Moeon reached medians of **5,347 / 123.2 tok/s** at 4K and **5,196 / 131.0 tok/s** at 16K on the [128-token HTTP replay](docs/performance.md#http-replay-with-the-new-thermal-defaults). See [full medians and latency](docs/performance.md#engine-comparison-on-am4) and [cooling-pause ablation](docs/performance.md#effect-of-cooling-pauses).

## Concurrency and always-on serving

A single GPU serving multiple agents usually stalls whenever one client submits a large file or build log. Moeon pairs one dedicated HIP worker thread with cooperative scheduling and strict resource bounds:

- **Layer-boundary interleaving (no head-of-line blocking):** Long text prefills, long-context index searches and image encodings yield between layers so ongoing replies and short turns keep advancing. In release verification, a short request returned first visible text in **210 ms** alongside a cold 32,768-token prefill, and `tools/demo.py` streamed a tool call in **704 ms** while another client prefilled a 16,360-token log.
- **Eight slots with shared prefixes and batch deduplication:** Conversations share immutable KV pages (copy-on-write on append) and support request `priority` from `-100` to `100`. Simultaneous requests extending the same history evaluate common stretches of at least 192 tokens **once** (`timings.shared_n`).
- **Load-aware speculative decoding:** Source/tool-argument lookup and the optional Q8_0 MTP head are always verified by the target model. Neural draft depth scales automatically with active decode lanes—up to **4 tokens** for one greedy request, **2** for one sampling request, **1** each for two decoders, and zero-PCIe-overhead source lookup only at **3–8 concurrent decoders**. Across [2, 4 and 8-client bursts](docs/agents.md#verify-drafting), all 28 replies matched solo depth-zero outputs.
- **Backpressure and fault isolation:** Admission is capped at **64 in-flight/queued requests** (returning `HTTP 429` when full). Each SSE stream has a bounded 256-event channel so a stalled reader terminates cleanly with an error event instead of blocking other slots, disconnected sockets immediately drop queued or active work, and 15-second SSE keep-alives (`x-accel-buffering: no`) keep SSH tunnels and reverse proxies alive during multi-minute prefills.
- **Dynamic VRAM relief and private telemetry:** Under memory pressure, the engine evicts inactive prefix snapshots or releases resident GPU expert slots rather than failing mid-turn. `GET /health` returns `503` if the GPU worker stops; `GET /stats` exposes live sensor peaks, cooling duration, cache hits and KV spill traffic without ever recording prompt text.

## Built-in thermal management

The AM4 launcher monitors AMD GPU sysfs sensors, fan RPM and the Ryzen `k10temp` sensor. During large prefills, alternating GPU fences bound queued work between temperature checks and start cooling 4 °C below the decode limit. Inference pauses when **any** sensor hits its threshold and resumes only once **every** monitored sensor cools below its resume threshold:

| Sensor (AM4 standard defaults, fans running) | Pause at | Resume below | Hard stop |
|---|---:|---:|---:|
| GPU junction (hotspot), decode & small batches | 90 °C | 89 °C | 95 °C |
| GPU junction, large prefill batches | 86 °C | 85 °C | 95 °C |
| GPU junction, zero-RPM fan startup / no fan reading | 72–74 °C | 71–73 °C | 95 °C |
| GPU memory | 83 °C | 82 °C | 95 °C |
| GPU edge | 76 °C | 75 °C | 95 °C |
| CPU (`k10temp`) | 85 °C | 84 °C | 90 °C |

Any GPU reading of **95 °C**, CPU reading of **90 °C**, or cooling pause stalled for **30 seconds** aborts active requests and stops the worker so hardware never cooks unattended. Fan curves and power limits stay under system control—pair Moeon with an OS/BIOS GPU power cap (283 W in our tests) for continuous operation.

For closed-case 24/7 servers, lower the targets at launch with `MOEON_JUNCTION_C` (`65..90`), `MOEON_CPU_TARGET_C` (`60..85`), or `MOEON_QUIET=1` ([quiet mode](docs/performance.md#quiet-operation)). For sustained long prompts, `MOEON_ADAPTIVE_PACING=1` enables [experimental adaptive pacing](docs/handoff.md#adaptive-thermal-pacing) (extra prefill checkpoints near the hotspot limit and during fan startup; off by default). Check `/stats` for `thermal_pause_s` and response `timings` for per-request cooling milliseconds; see the [thermal settings guide](docs/setup.md#thermal-management).

<a id="accuracy-first"></a>
<a id="precision-rule"></a>

## Numerical accuracy

In a 28-routed-layer MoE model, low-precision accumulation drift can alter tool-call JSON, code edits and multi-turn trajectories. Moeon offers two startup prefill profiles sharing the same weights, 16-bit KV cache and decode kernels:

- **`Moeon` (`--prefill fast`, default):** Applies post-dot-product [scaled Q8](docs/precision.md#scaled-q8-in-the-default-profile) in selected projections of layers 0–15. Recommended for everyday 24/7 serving.
- **`Moeon (increased precision)` (`--prefill accurate`):** Retains extra rounding residuals across layers 0–19 at ~30–45% lower cold-prefill speed and the same decode speed. Useful when high prefix-cache hit rates amortize prompt processing.

The reference below is a 64-bit CPU calculation (**FP64**) on the same quantized model. Each engine saw identical preceding tokens at **1,536 positions per mode** across [four texts](docs/precision.md#engine-comparison-on-am4), with drafting disabled.

- **Top-1 agreement** counts how often the most likely token matched FP64 (higher is better).
- **Mean KL divergence** compares full next-token distributions against FP64 in nats (lower is better; `0` is exact).

| Engine | Prefill top-1 | Prefill KL | Decode top-1 | Decode KL |
|---|---:|---:|---:|---:|
| Moeon | 99.48% | 0.000288 | 99.67% | 0.000227 |
| Moeon (increased precision) | 99.93% | 0.000008 | 100.00% | 0.000057 |
| Pyroclast 0.6.3 | 99.41% | 0.000524 | 99.22% | 0.000448 |
| llama.cpp · Vulkan, FP16 KV | 97.98% | 0.001621 | 98.76% | 0.000970 |
| llama.cpp · CPU, FP16 KV | 98.89% | 0.001249 | 98.37% | 0.001249 |
| llama.cpp · CPU, FP32 KV | 98.83% | 0.001513 | 98.18% | 0.001292 |

Moeon and Pyroclast disagreed on nine prefill choices; FP64 agreed with Moeon five times and Pyroclast four times. Moeon (increased precision) matched all 1,536 decode choices, though full distributions still differed slightly. These scores verify numerical fidelity to the quantized checkpoint rather than downstream benchmark solve rates.

In a [separate 12-text validation of scaled Q8](docs/precision.md#scaled-q8-in-the-default-profile), Moeon matched FP64 on 99.41% of prefill choices and 99.48% of decode choices (mean KL `0.000221` and `0.000193`), passing the [paired loss check](docs/precision.md#loss-limit-for-numerical-corrections) on actual next tokens. Every speed optimization must also reproduce all 12,845,056 FP32 logits, greedy choices and draft proposals **bit for bit** in [each profile's replay fixture](docs/optimizations.md#between-optimizations).

## Cached edits and long context

The default context is **65,536 tokens** per conversation (including the reply). For up to **1,048,576 tokens**, raise `--context` and [spill older sealed KV blocks to page-locked RAM](docs/setup.md#keeping-older-live-kv-pages-in-ram) (`--kv-spill`), keeping compact index keys on the GPU for fast retrieval. To reuse a full-window history after editing the end of a conversation, [raise the prefix cache budget](docs/setup.md#retaining-a-million-token-conversation) (`MOEON_CACHE_MIB`) as well.

| Time to first visible text | New prompt | Edited last question | Tokens reused |
|---|---:|---:|---:|
| [16K log, text only](docs/agents.md#client-and-workflow-checks) | 5.02–5.49 s | 274–282 ms | 16,128 |
| [1,048,320-token log, KV spill](docs/performance.md#full-window-retrieval-and-edits) | 9 min 29 s | 615 ms | 1,048,064 |

The table covers two runs on the synthetic 16K log and one on the million-token log (8 GiB live KV spill, 16 GiB prefix cache, `MOEON_JUNCTION_C=82`). Four concurrent branches on that cached 1M history completed in **3.73 s** total. A server restart, cache eviction or edit near the start of the system prompt requires re-reading from the change forward.

In a [mixed-batch long-context test](docs/performance.md#mixed-long-context-edits), appending 4,096 tokens to each of two chats sharing a cached 245,760-token prefix took **2.93 s** with exact per-conversation attention filtering, down from 11.81 s.

<a id="getting-started-for-ai-agents"></a>

## Quick start

You’ll need Linux x86-64 (AVX2, FMA, F16C), a dedicated 24 GiB RX 7900 XTX (`gfx1100`), at least **50 GiB of available host RAM** (more for `--kv-spill` or vision), Rust 1.90+, HIP, Clang and LLD. Check the [CPU, `/dev/kfd` and sensor requirements](docs/setup.md#requirements), then [download and SHA-256 verify the two Uncensored `MXFP4_MOE` shards](docs/setup.md#get-the-model). Run from the source directory (only the two shards are required for text inference):

```sh
export MOEON_MODEL="$HOME/models/nemochonk-mxfp4"
cargo build --release --locked
target/release/moeon devices --check
target/release/moeon inspect nemochonk
sh examples/am4-xtx.sh --port 8080
```

Keep the unauthenticated API on loopback (`127.0.0.1`). After loading, test from another terminal—expect version `0.1.0` and `4`:

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 2+2? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":16}'
```

<a id="optional-multi-token-prediction"></a>

Connect [Pi or Hermes](docs/agents.md#recommended-setup-for-a-247-pi-and-hermes-server) to `http://127.0.0.1:8080/v1` with model `nemochonk`. On an idle server, `python3 tools/demo.py` runs a 16K log query concurrently with a simulated tool call and verifies prefix reuse on an edited follow-up.

- **Match benchmark decode speeds:** Add the [Q8_0 MTP draft head](docs/setup.md#optional-multi-token-prediction) (`export MOEON_MTP=/path/to/mtp-...-Q8_0.gguf`) for [adaptive speculative decoding](docs/agents.md#checking-speculative-output), and optionally record a [local expert profile](docs/performance.md#build-a-local-expert-profile) (`--profile-out "$HOME/agents.eprof"`, then `export MOEON_EXPERT_PROFILE="$HOME/agents.eprof"`).
- **Higher prefill precision:** Launch with `sh examples/am4-xtx.sh --prefill accurate` ([profile comparison](docs/setup.md#choosing-a-prefill-profile)).
- **Screenshots / vision:** Pass `--mmproj /path/to/mmproj-...-BF16.gguf` ([image input guide](docs/setup.md#image-input)).
- **1M context with RAM spill:** See [live KV spilling](docs/setup.md#keeping-older-live-kv-pages-in-ram) (`--context 1048576 --kv-spill 8 --kv-window 32`).

### Running 24/7 on Linux

To run Moeon as an unattended background service on a headless Linux box, bind to `127.0.0.1`, supervise with `systemd`, and forward ports over SSH from client workstations (`ssh -N -L 8080:127.0.0.1:8080 user@server`). Use `KillSignal=SIGINT` for clean shutdowns and `RestartSec=15` so hardware cools before reloading after any emergency thermal stop:

```ini
# /etc/systemd/system/moeon.service
[Unit]
Description=Moeon local LLM inference server
After=network.target

[Service]
Type=simple
User=moeon
SupplementaryGroups=render video
WorkingDirectory=/opt/moeon
Environment=MOEON_MODEL=/srv/models/nemochonk-mxfp4
# Optional speed & closed-case thermal tuning:
# Environment=MOEON_MTP=/srv/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
# Environment=MOEON_EXPERT_PROFILE=/srv/models/agents.eprof
# Environment=MOEON_JUNCTION_C=82
ExecStart=/bin/sh examples/am4-xtx.sh --port 8080
KillSignal=SIGINT
Restart=on-failure
RestartSec=15
LimitMEMLOCK=infinity

[Install]
WantedBy=multi-user.target
```

**v0.1.0 scope:** GPU kernels target `gfx1100` (RX 7900 XTX) and are validated on NemoChonk Nano 95B A7B Preview Uncensored `MXFP4_MOE`; other GPUs, models and quantizations are untested. The endpoint has no built-in authentication, TLS or multi-tenant isolation. Release checks validate bursts, six-turn coding sessions and synthetic 1M-token retrievals rather than multi-day soak runs.

## Development

With inputs, settings and expert placement fixed, speed changes must reproduce every FP32 logit, greedy choice and draft proposal in [each profile’s replay](docs/optimizations.md#between-optimizations). For both prefill and decode, numerical corrections require [at least 99% top-1 agreement, mean KL at most 0.0005 nats and a paired loss check](docs/precision.md#accuracy-requirements). See the [AM4 handoff](docs/handoff.md) for v0.1.1 experiments and next steps.

## License

[MIT](LICENSE) · [Pyroclast notice](third_party/Pyroclast-LICENSE) · [Separate model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
