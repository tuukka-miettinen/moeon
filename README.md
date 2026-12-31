![Moeon](docs/figures/moeon-angular.svg)

**Moeon is an always-on Linux inference server in Rust for concurrent coding agents on AMD hardware.** It runs the 49.7 GiB [NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ([Uncensored `MXFP4_MOE` GGUF](docs/setup.md#get-the-model)) checkpoint on one 24 GiB Radeon RX 7900 XTX (`gfx1100`) by splitting routed experts and older KV pages between VRAM and system RAM. [Pi and Hermes](docs/agents.md) can share the server, stream replies, call tools, send screenshots and reuse conversation history up to **1,048,576 tokens**.

Run `moeon` to serve the default Uncensored checkpoint or `moeon --model nemochonk-original` to serve the [original NemoChonk](docs/setup.md#original-nemochonk). One process serves one checkpoint. Clients use the OpenAI model ID `nemochonk` for both.

For coding sessions, run **`moeon vibe`** or `moeon vibe --model nemochonk-original`. [Vibe](docs/setup.md#vibe-coding-prompt) adds about 3,700 tokens of instructions on using tools, checking edits and reporting results. It uses the same weights and applies to all clients on that server. Plain `moeon` keeps the standard prompt.

[Speed](#speed-on-am4) · [Concurrency & reliability](#concurrency-and-always-on-serving) · [Thermal protection](#built-in-thermal-management) · [Accuracy](#numerical-accuracy) · [Long context](#cached-edits-and-long-context) · [Quick start](#quick-start) · [24/7 service](#running-247-on-linux) · [Design](docs/design.md) · [v0.1.0 preview](CHANGELOG.md)

## Speed on AM4

Moeon v0.1.0 (`538b625`), Pyroclast and llama.cpp b13762 ran on a Ryzen 7 5700X, 96 GiB DDR4-3200 and an RX 7900 XTX capped at 283 W, using the same Uncensored `MXFP4_MOE` weights and [Q8_0 draft head](docs/setup.md#optional-multi-token-prediction) (plus a shared [expert profile](docs/performance.md#build-a-local-expert-profile) on Moeon and Pyroclast).

**Best tok/s per column across three rounds** on fresh servers with a cold prompt cache (excluding loading and warmup):

| Engine | 4K prefill | 4K decode | 16K prefill | 16K decode | 8 clients total |
|---|---:|---:|---:|---:|---:|
| Moeon | 5,145 | 157.7 | 5,128 | 156.3 | 303.9 |
| Moeon (increased precision) | 3,125 | 154.0 | 2,798 | 158.4 | 299.4 |
| Pyroclast 0.6.3 | 4,214 | 131.9 | 4,532 | 126.2 | 179.3 |
| llama.cpp Vulkan | 1,033 | 44.5 | 1,070 | 46.4 | 53.9 |

Three-round medians for Moeon were **5,132 / 154.3 tok/s** at 4K (first token **0.82 s**), **5,125 / 155.4 tok/s** at 16K (**3.23 s**) and **298.1 tok/s** across eight clients including prefill, passing **12/12** format and tool-call checks. All engines ran without external cooling pauses. **Moeon managed temperature automatically** (the increased-precision run used a lower hotspot target after two interruptions). See [full medians, latency and llama.cpp template notes](docs/performance.md#engine-comparison-on-am4), [cooling-pause ablation](docs/performance.md#effect-of-cooling-pauses) and [text-only speeds without a draft head](docs/performance.md#http-replay-with-the-new-thermal-defaults).

## Concurrency and always-on serving

- **No head-of-line blocking:** Long prefills and image encodings yield between layers—short turns reached first text in **210 ms** alongside a 32K prefill and streamed a tool call in **704 ms** during a 16K prefill.
- **Eight shared slots:** Conversations share copy-on-write KV pages, evaluate matching `>= 192`-token extensions once, and scale target-verified [speculative decoding](docs/agents.md#checking-speculative-output) automatically from 1 to 8 active decoders.
- **Fault isolation & memory relief:** Bounded 64-request queue (`HTTP 429`), per-stream 256-event caps so stalled SSE readers never block other clients, 15 s keep-alives, disconnected-socket reaping, and automatic prefix/expert eviction under VRAM pressure.
- **Private observability:** `GET /health` returns `503` if the GPU worker stops; `GET /stats` reports live temperatures, cooling time, cache hits and KV traffic without logging prompts.

## Built-in thermal management

The AM4 launcher monitors AMD GPU sensors, fan speed and Ryzen `k10temp`, bounding queued GPU work during large prefills. Inference pauses when any sensor hits its threshold and resumes once **all** sensors cool below resume limits:

| Sensor (AM4 defaults, fans running) | Pause at | Resume below | Hard stop |
|---|---:|---:|---:|
| GPU junction (hotspot), decode & small batches | 90 °C | 89 °C | 95 °C |
| GPU junction, large prefill batches | 86 °C | 85 °C | 95 °C |
| GPU junction, zero-RPM fan startup | 72–74 °C | 71–73 °C | 95 °C |
| GPU memory / GPU edge | 83 / 76 °C | 82 / 75 °C | 95 °C |
| CPU (`k10temp`) | 85 °C | 84 °C | 90 °C |

Reaching a hard stop or stalling in a cooling pause for **30 s** halts the worker. Fan curves and power caps stay under OS/BIOS control. For 24/7 servers, tune `MOEON_JUNCTION_C` (`65..90`), `MOEON_CPU_TARGET_C` (`60..85`), `MOEON_QUIET=1` or experimental `MOEON_ADAPTIVE_PACING=1`; see the [thermal guide](docs/setup.md#thermal-management).

<a id="accuracy-first"></a>
<a id="precision-rule"></a>

## Numerical accuracy

Default **Moeon** (`--prefill fast`) applies [scaled Q8](docs/precision.md#scaled-q8-in-the-default-profile) in layers 0–15; **Moeon (increased precision)** (`--prefill accurate`) retains extra prefill residuals across layers 0–19 at ~30–45% lower cold-prefill speed and identical decode speed. Below, each engine is compared against a 64-bit CPU reference (**FP64**) on the same quantized model across **1,536 positions per mode** on [four texts](docs/precision.md#engine-comparison-on-am4) (higher top-1 and lower KL divergence in nats are better):

| Engine | Prefill top-1 | Prefill KL | Decode top-1 | Decode KL |
|---|---:|---:|---:|---:|
| Moeon | 99.48% | 0.000288 | 99.67% | 0.000227 |
| Moeon (increased precision) | 99.93% | 0.000008 | 100.00% | 0.000057 |
| Pyroclast 0.6.3 | 99.41% | 0.000524 | 99.22% | 0.000448 |
| llama.cpp · Vulkan, FP16 KV | 97.98% | 0.001621 | 98.76% | 0.000970 |
| llama.cpp · CPU, FP16 KV | 98.89% | 0.001249 | 98.37% | 0.001249 |
| llama.cpp · CPU, FP32 KV | 98.83% | 0.001513 | 98.18% | 0.001292 |

On a [separate 12-text validation](docs/precision.md#scaled-q8-in-the-default-profile), Moeon matched FP64 on 99.41% of prefill and 99.48% of decode choices (mean KL `0.000221` and `0.000193`), passing the [paired loss check](docs/precision.md#loss-limit-for-numerical-corrections). These metrics measure fidelity to the quantized weights rather than task solve rates.

## Cached edits and long context

Default context is **65,536 tokens** (including reply). Raise `--context` up to **1,048,576**, [spill older KV blocks to pinned RAM](docs/setup.md#keeping-older-live-kv-pages-in-ram) (`--kv-spill`) and [enlarge the prefix cache](docs/setup.md#retaining-a-million-token-conversation) (`MOEON_CACHE_MIB`) to retain full-window edits:

| Time to first visible text | New prompt | Edited last question | Tokens reused |
|---|---:|---:|---:|
| [16K log, text only](docs/agents.md#client-and-workflow-checks) | 5.02–5.49 s | 274–282 ms | 16,128 |
| [1,048,320-token log, KV spill](docs/performance.md#full-window-retrieval-and-edits) | 9 min 29 s | 615 ms | 1,048,064 |

Restarts, evictions or edits near the start of the prompt require re-reading from the change. In a [mixed-batch test](docs/performance.md#mixed-long-context-edits), appending 4,096 tokens to each of two chats sharing a cached 245,760-token prefix took **2.93 s** with per-conversation attention filtering, down from 11.81 s.

<a id="getting-started-for-ai-agents"></a>

## Quick start

Requires Linux x86-64 (AVX2/FMA/F16C), a dedicated 24 GiB RX 7900 XTX (`gfx1100`), **50+ GiB free RAM**, Rust 1.90+, HIP, Clang and LLD. Check [system requirements](docs/setup.md#requirements) and [download/verify the two `MXFP4_MOE` shards](docs/setup.md#get-the-model):

```sh
export MOEON_MODEL="$HOME/models/nemochonk-mxfp4"
cargo build --release --locked
target/release/moeon devices --check
target/release/moeon inspect nemochonk
sh examples/am4-xtx.sh --port 8080
```

For a direct foreground server, run `target/release/moeon` from the checkout. After installing the binary on your PATH, just run `moeon`. The [AM4 launcher](docs/setup.md#start-the-server) applies the benchmark settings and accepts the same `--model` option. Run `sh examples/am4-xtx.sh vibe` for Vibe with those settings. The performance figures above use Uncensored with the standard prompt.

Keep the unauthenticated API on `127.0.0.1`. Verify `/health` (`0.1.0`) and a reply of `4`:

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 2+2? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":16}'
```

<a id="optional-multi-token-prediction"></a>

Connect [Pi or Hermes](docs/agents.md#recommended-setup-for-a-247-pi-and-hermes-server) to `http://127.0.0.1:8080/v1` (model `nemochonk`), or run `python3 tools/demo.py`.
- **Full benchmark speed:** Load the [Q8_0 MTP draft head](docs/setup.md#optional-multi-token-prediction) (`MOEON_MTP`) and an optional [local expert profile](docs/performance.md#build-a-local-expert-profile) (`MOEON_EXPERT_PROFILE`).
- **Options:** `--prefill accurate` for [increased precision](docs/setup.md#choosing-a-prefill-profile); `--mmproj <file>` for [screenshots](docs/setup.md#image-input).

### Running 24/7 on Linux

Bind to `127.0.0.1`, tunnel remotely via `ssh -N -L 8080:127.0.0.1:8080 user@server`, and supervise with `systemd` (`KillSignal=SIGINT` for clean shutdown; `RestartSec=15` to cool after any thermal stop):

```ini
[Service]
User=moeon
SupplementaryGroups=render video
WorkingDirectory=/opt/moeon
Environment=MOEON_MODEL=/srv/models/nemochonk-mxfp4
# Optional: MOEON_MTP=..., MOEON_EXPERT_PROFILE=..., MOEON_JUNCTION_C=82
ExecStart=/bin/sh examples/am4-xtx.sh --port 8080
KillSignal=SIGINT
Restart=on-failure
RestartSec=15
LimitMEMLOCK=infinity

[Install]
WantedBy=multi-user.target
```

## Development

Moeon started as an MIT-licensed implementation when [Pyroclast](https://github.com/AlienTekOrigin/Pyroclast) used a non-commercial license and was considering a closed commercial license. Pyroclast has since switched to MIT, and Moeon adapts its Pixtral vision preprocessing ([notice](third_party/Pyroclast-LICENSE)). Today, this repository stays focused on **AM4/DDR4 and headless, thermally managed 24/7 Linux home servers** on a single RX 7900 XTX.

With inputs, settings and expert placement fixed, speed changes must reproduce every FP32 logit, greedy choice and draft proposal in [each profile’s replay](docs/optimizations.md#between-optimizations). Numerical corrections require [>= 99% top-1 agreement, mean KL <= 0.0005 nats and a paired loss check](docs/precision.md#accuracy-requirements). Validated on `gfx1100` + NemoChonk `MXFP4_MOE`; see the [AM4 handoff](docs/handoff.md) and [v0.1.0 limits](CHANGELOG.md#limits).

## License

[MIT](LICENSE) · [Pyroclast notice](third_party/Pyroclast-LICENSE) · [Separate model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
