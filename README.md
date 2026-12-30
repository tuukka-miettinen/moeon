![Moeon](docs/figures/moeon-angular.svg)

**Moeon is a local Rust inference server for coding agents on AMD hardware.** It runs [NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) on one 24 GiB Radeon RX 7900 XTX by splitting the model between VRAM and system RAM. [Pi and Hermes](docs/agents.md) can share the server, stream replies, call tools, send screenshots and reuse conversation history.

[Quick start](#quick-start) · [Speed](#speed-on-am4) · [Accuracy](#numerical-accuracy) · [Cached edits](#cached-edits-and-long-context) · [Thermal management](#built-in-thermal-management) · [Design](docs/design.md) · [v0.1.0 preview](CHANGELOG.md)

## Speed on AM4

Moeon v0.1.0 (`538b625`), Pyroclast and llama.cpp b13762 ran on a Ryzen 7 5700X, 96 GiB DDR4-3200 and an RX 7900 XTX capped at 283 W. All three used the same Uncensored MXFP4_MOE weights and [Q8_0 draft head](docs/setup.md#optional-multi-token-prediction).

**Best tok/s per column across three rounds.** Each configuration started on a fresh server. The 4K and 16K tests used a cold prompt cache and excluded model loading and warmup.

| Engine | 4K prefill | 4K decode | 16K prefill | 16K decode | 8 clients total |
|---|---:|---:|---:|---:|---:|
| Moeon | 5,145 | 157.7 | 5,128 | 156.3 | 303.9 |
| Moeon (increased precision) | 3,125 | 154.0 | 2,798 | 158.4 | 299.4 |
| Pyroclast 0.6.3 | 4,214 | 131.9 | 4,532 | 126.2 | 179.3 |
| llama.cpp Vulkan | 1,033 | 44.5 | 1,070 | 46.4 | 53.9 |

The eight-client rate includes prompt processing. **Moeon manages temperature automatically.** All engines ran with the case open and no external cooling pauses. The increased-precision run used a lower cooling threshold after two interruptions. See [medians and latency](docs/performance.md#engine-comparison-on-am4), [Moeon with cooling pauses disabled](docs/performance.md#effect-of-cooling-pauses) and [results without a draft head](docs/performance.md#http-replay-with-the-new-thermal-defaults).

<a id="accuracy-first"></a>
<a id="precision-rule"></a>

## Numerical accuracy

**Moeon (increased precision)** reduces rounding error during prefill at the cost of a longer wait for the first token. Both profiles use the same decode kernels. A different prompt state can still change the reply.

The reference is a 64-bit CPU calculation (**FP64**) on the same quantized model. Each engine saw the same preceding tokens at **1,536 positions per mode** across [four texts](docs/precision.md#engine-comparison-on-am4), with drafting disabled. KV refers to the key/value cache.

- **Top-1 agreement** counts how often the most likely token matched FP64. Higher is better.
- **Mean KL divergence** compares all next-token probabilities with FP64, in nats. Lower is better. Zero means the probabilities match.

| Engine | Prefill top-1 | Prefill KL | Decode top-1 | Decode KL |
|---|---:|---:|---:|---:|
| Moeon | 99.48% | 0.000288 | 99.67% | 0.000227 |
| Moeon (increased precision) | 99.93% | 0.000008 | 100.00% | 0.000057 |
| Pyroclast 0.6.3 | 99.41% | 0.000524 | 99.22% | 0.000448 |
| llama.cpp · Vulkan, FP16 KV | 97.98% | 0.001621 | 98.76% | 0.000970 |
| llama.cpp · CPU, FP16 KV | 98.89% | 0.001249 | 98.37% | 0.001249 |
| llama.cpp · CPU, FP32 KV | 98.83% | 0.001513 | 98.18% | 0.001292 |

Moeon and Pyroclast disagreed on nine prefill choices. FP64 agreed with Moeon five times and Pyroclast four times. Moeon (increased precision) matched all 1,536 decode choices, yet the probabilities still differed. These scores cannot predict how many coding tasks the model will solve.

In a [separate 12-text validation of scaled Q8](docs/precision.md#scaled-q8-in-the-default-profile), Moeon matched FP64 on 99.41% of prefill choices and 99.48% of decode choices. Mean KL was 0.000221 and 0.000193 respectively. Both passed the [loss check](docs/precision.md#loss-limit-for-numerical-corrections) on the actual next tokens.

## Cached edits and long context

The default context is **65,536 tokens** including the reply. For up to **1,048,576 tokens**, raise `--context` and [move older KV pages to RAM](docs/setup.md#keeping-older-live-kv-pages-in-ram). To reuse that history after an edit, [increase the prefix cache](docs/setup.md#retaining-a-million-token-conversation) as well.

| Time to first visible text | New prompt | Edited last question | Tokens reused |
|---|---:|---:|---:|
| [16K log, text only](docs/agents.md#client-and-workflow-checks) | 5.02–5.49 s | 274–282 ms | 16,128 |
| [1,048,320-token log, KV spill](docs/performance.md#full-window-retrieval-and-edits) | 9 min 29 s | 615 ms | 1,048,064 |

The table covers two runs on the synthetic 16K log and one on the million-token log. The longer run used a 16 GiB prefix cache. A restart, cache eviction or edit near the beginning can require reading the whole history again.

In a [mixed-batch test](docs/performance.md#mixed-long-context-edits), adding 4,096 tokens to each of two chats sharing a cached 245,760-token prefix took **2.93 s** with per-conversation attention filtering, down from 11.81 s. This measures the batched model pass before generation.

## Built-in thermal management

The AM4 launcher enables automatic CPU and GPU temperature monitoring. Moeon limits queued GPU work during large prefills, pauses inference when a sensor reaches its threshold and resumes once all sensors have cooled. It stops inference if a safety limit is reached. Fan curves and power limits stay under system control.

Check `/stats` for sensor readings, fan speed and time spent cooling. The [thermal settings guide](docs/setup.md#thermal-management) covers thresholds, quiet mode and per-request timing.

For long prompts, `MOEON_ADAPTIVE_PACING=1` enables [experimental adaptive pacing](docs/handoff.md#adaptive-thermal-pacing). Moeon checks more often while the fans start or the hotspot approaches the cooling threshold. This reduced overshoot in a stress test and cost some throughput. It is off by default.

<a id="getting-started-for-ai-agents"></a>

## Quick start

You’ll need Linux x86-64, a dedicated RX 7900 XTX (gfx1100), at least **50 GiB of available host RAM**, Rust 1.90+, HIP, Clang and LLD. Check the [CPU and sensor requirements](docs/setup.md#requirements), then [download and verify the two Uncensored MXFP4_MOE shards](docs/setup.md#get-the-model). Run these commands from the source directory. Only the two shards are required for text inference.

```sh
export MOEON_MODEL="$HOME/models/nemochonk-mxfp4"
cargo build --release --locked
target/release/moeon devices --check
target/release/moeon inspect nemochonk
sh examples/am4-xtx.sh --port 8080
```

Keep the unauthenticated API on loopback. After loading, run this in another terminal. Look for version `0.1.0` and an answer of `4`.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 2+2? Reply with only the number."}],"reasoning_effort":"none","temperature":0,"max_tokens":16}'
```

<a id="optional-multi-token-prediction"></a>

Connect [Pi or Hermes](docs/agents.md#recommended-setup-for-a-247-pi-and-hermes-server) to `http://127.0.0.1:8080/v1` with model `nemochonk`. The [AM4 launcher](docs/setup.md#start-the-server) starts with eight slots. On an idle server, `python3 tools/demo.py` runs the 16K example alongside a simulated tool call.

- For [adaptive drafting](docs/agents.md#checking-speculative-output), add the [Q8_0 draft head](docs/setup.md#optional-multi-token-prediction). The target model verifies proposed tokens.
- To run **Moeon (increased precision)**, use `sh examples/am4-xtx.sh --prefill accurate`. Both [prefill profiles](docs/setup.md#choosing-a-prefill-profile) use the same weights.
- For screenshots, load the [BF16 vision projector](docs/setup.md#image-input).

## Development

With inputs, settings and expert placement fixed, speed changes must reproduce every FP32 logit, greedy choice and draft proposal in [each profile’s replay](docs/optimizations.md#between-optimizations). For both prefill and decode, numerical corrections require [at least 99% top-1 agreement, mean KL at most 0.0005 nats and a paired loss check](docs/precision.md#accuracy-requirements). See the [AM4 handoff](docs/handoff.md) for experiments and next steps.

## License

[MIT](LICENSE) · [Pyroclast notice](third_party/Pyroclast-LICENSE) · [Separate model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
