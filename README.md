![moeon · Ten traces fan out to the selected experts.](docs/figures/moeon-angular.svg)

**Our goal is the highest possible mathematical accuracy at maximum speed.**

[Getting started](#getting-started-for-ai-agents) · [Pi and Hermes](docs/agents.md) · [How it works](docs/design.md) · [Accuracy](#accuracy-first) · [Optimizations](docs/optimizations.md) · [Benchmarks](docs/performance.md) · [MIT](LICENSE)

A Rust inference engine for coding agents, tuned for **AMD Socket AM4, DDR4 and one Radeon RX 7900 XTX**. The first model is [NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). The goal is to keep Pi and Hermes responsive when one agent is reading a long file and another is waiting for a tool.

**0.0.1 · in development.** The full 40-block model runs locally. The real-weight smoke test checks greedy generation, packed sessions, prefix restoration and retrieval beyond 2,048 tokens. [Use Pi or Hermes](docs/agents.md) through a local Chat Completions endpoint.

<a id="precision-rule"></a>

## Accuracy first

**Never trade precision or correctness for speed.** Evaluate the weights stored in the model file as faithfully as possible. Keep one production inference path. Use higher-precision builds for development and verification.

Compare against an [independent FP64 calculation](docs/precision.md#cpu-reference) using the same quantized weights, token histories and scored positions. Apply these limits separately to prefill and decode on each [NemoChonk MXFP4 evaluation set](docs/precision.md#accuracy-requirements). Validate new models and quantizations independently.

| Metric | Required | Aspirational |
| --- | ---: | ---: |
| Top-1 token agreement with FP64 | ≥ 99% | ≥ 99.5% |
| Mean KL divergence from FP64 | ≤ 0.0005 nats | ≤ 0.0001 nats |
| [Paired next-token loss change](docs/precision.md#loss-limit-for-numerical-corrections) for a numerical correction | ≤ +0.002 nats/token | ≤ 0 |
| Numerical changes from speed optimizations | Zero | Zero |

- **Speed changes** must preserve every FP32 logit bit for bit, every greedy choice and every draft proposal. This includes optional settings. Before merging, replay both builds on the same hardware with identical inputs, settings, placement and starting state. Repeat affected end-to-end checks. Reject any speedup that changes the output.
- **Numerical corrections** require independent evidence of better accuracy. Compare loss with the unchanged build on the same labels. The +0.002 limit corresponds to about 0.2% higher perplexity. On separate validation texts, the mean change across documents plus two standard errors must also fit that limit. Freeze the evaluation plan before testing. Measure the cost across context lengths and batch sizes. Never tune for specific prompts, tokens or expected answers.
- **Report the evidence.** Publish reproducible accuracy and performance results with the quantization, settings, sample sizes, uncertainty, regressions and missed thresholds. Use llama.cpp and Pyroclast comparisons to investigate differences. Agreement with another engine alone cannot establish correctness.

For performance work, [save a quick replay](docs/precision.md#quick-check-for-performance-changes) once with the trusted build. Run `cargo run --locked --release --example precision -- quick --check results/quick.bin` after each change. It stops on the first mismatch and prints phase timings only after all checks pass. The [tuning checklist](docs/optimizations.md#between-optimizations) covers focused tests, timing comparisons and the broader checks before merging.

The [standard build](docs/precision.md#accuracy-requirements) met the top-1 and KL limits separately for prefill and decode on six sets of NemoChonk MXFP4 texts. Across the 30 texts, top-1 agreement with FP64 reached **99.81% in decode** and **99.85% in prefill**. Among the individual sets, the lowest agreement was 99.61% and the highest mean KL was 0.0001517 nats. Decode matched **1,535/1,536 (99.93%)** on the four held-out texts and **404/404** choices on a separate 4K replay.

[Next-token loss rose on four held-out texts](docs/precision.md#checking-the-loss-increase). The decode increase was statistically supported across documents. All six sets fit the new mean loss limit and the 12-text follow-up also fits the validation limit. We chose the margin after seeing these data, so this comparison is retrospective. The [speed measurements](docs/performance.md#accuracy-and-speed-on-am4) show the cost in prompt processing.

## Why AM4

The model has 44.62 GiB of expert weights and the GPU has 24 GiB of VRAM. On our [Ryzen 7 5700X](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-5000-series/amd-ryzen-7-5700x.html) system, DDR4 supplies both CPU workers and PCIe transfers to the GPU. The engine keeps frequent experts in VRAM, runs some misses on AVX2 workers and transfers others while the GPU computes. For a CPU miss, skipping inactive columns saves reads from system memory.

The [AM4 performance plan](docs/optimizations.md#performance-plan-for-am4) tracks prompt latency, generation speed, CPU time and cooling under sustained use. The reference machine has eight cores, 96 GiB of DDR4-3200 and an X570 board with a PCIe 4.0 ×16 GPU link. Other AM4 configurations can need different worker counts and CPU shares.

## Model support

| Checkpoint | Status |
| --- | --- |
| NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE | First target. Local generation, tools and prefix reuse work on the RX 7900 XTX. |
| [NemoChonk Nano 95B A7B Preview GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | Planned after MXFP4 optimization. Separate base-model quantization, pending loader and kernel validation. |

## Getting started for AI agents

1. Check for Linux x86-64, a Radeon RX 7900 XTX visible to HIP, and access to `/dev/kfd` and the render node. Check for other GPU jobs. Leave running services alone unless your operator explicitly asks you to stop one.
2. Use Rust 1.90 or later with Cargo, Clang and LLD with AMDGPU support, and a working HIP runtime. Development uses Clang/LLD 21 and ROCm 7.1. Set `MOEON_CLANG`, `MOEON_LLD` and `MOEON_HIP` to the compiler, linker and libamdhip64 shared library paths if auto-detection fails.
3. Set `MOEON_MODEL` to a directory containing just the two GGUF shards of **NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE**. Keep draft models in another directory. Check that the operator has these weights and has reviewed their license. Keep weights and prompts outside Git.
4. Build and verify the host before running a benchmark. The final command starts the [AM4 profile](docs/performance.md#am4-profile) for a dedicated 24 GiB RX 7900 XTX, AVX2, FMA, F16C and k10temp. For other setups use `moeon serve nemochonk --port 8080` with your own limits.

```sh
git clone https://github.com/tuukka-miettinen/moeon.git
cd moeon
cargo build --release --locked
export PATH="$PWD/target/release:$PATH"
export MOEON_MODEL=/path/to/nemochonk
moeon inspect nemochonk
moeon devices --check
RAYON_NUM_THREADS=8 moeon bench nemochonk --layer 3 --iterations 20
cargo run --release --locked --example smoke -- --long
moeon bench nemochonk --prompt 512 --steps 64 --clients 1,2,8
sh examples/am4-xtx.sh --port 8080
```

After the server loads, run these checks from a second shell.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"What is 2+2?"}]}'
python3 tools/agents.py --clients 2
python3 tools/workflow.py --clients 2
```

The [AM4 launcher](examples/am4-xtx.sh) uses up to six CPU workers for small jobs and eight for large groups, bounded by the available cores. It fits a 16K prompt in one batch on the test host. If VRAM is tight, try `MOEON_HOT=160 sh examples/am4-xtx.sh`. The [previous launcher](examples/xtx-avx2.sh) remains available with a 4K batch and eight fixed workers.

The AM4 launcher enables [CPU pacing](docs/performance.md#cpu-pacing-with-the-standard-gpu-settings). It pauses at 85 °C and resumes below 84 °C once the GPU has cooled. To choose a lower target, run `MOEON_CPU_TARGET_C=75 sh examples/am4-xtx.sh`. With CPU monitoring active, a reading of 90 °C stops inference. Check your processor’s temperature limit before running sustained workloads.

The AM4 profile shares [long prompts](docs/performance.md#cpu-experts-above-4k) between the CPU and GPU and adapts the expert cache faster with [six to eight clients](docs/performance.md#expert-placement-with-six-to-eight-clients). CPU and GPU arithmetic differs slightly, so replies can change. Set `MOEON_LONG_PREFILL_CPU_ROWS=0` to keep batches above 4,096 tokens on the GPU or `MOEON_BUSY_CACHE=0` to keep the previous cache policy.

With the server stopped, run `sh examples/am4-xtx.sh bench --prompt 16360 --steps 64 --clients 1,2,8` to [compare worker settings](docs/performance.md#compare-am4-settings-with-fixed-inputs). The JSON report includes CPU time, cooling and expert transfer bytes for prefill and each client count.

The default context limit is 65,536 tokens per session. Set the same value in your client. [Client checks](docs/agents.md#client-and-workflow-checks) cover a real Pi file read, a real Hermes tool call and two simulated edit and retry loops.

The API binds to loopback by default. Keep it private. There is no authentication. Run standalone benchmarks and the server one at a time.

Full-model runs require at least 50 GiB of available host RAM and a free 24 GiB GPU with AMD Linux temperature sensors exposed. The default GPU cache has 4,032 permanent slots, averaging 144 experts per routed layer. A local profile can distribute them unevenly. The server [returns expert memory to long conversations](docs/performance.md#making-room-for-conversation-history) as needed. Reduce `--hot` if the model does not fit at startup. The default GPU hotspot thresholds are 76 °C for large prompts and 79 °C for lighter passes. Until the fan sensor reports rotation, the engine uses [lower thresholds](docs/performance.md#starting-after-an-idle-period). A 90 °C sample stops inference. To let the CPU yield during GPU waits, try [`MOEON_BLOCKING_SYNC=1`](docs/performance.md#letting-the-cpu-sleep-without-extra-gpu-rest-periods). On a Ryzen system with k10temp, [`MOEON_CPU_PACING=1`](docs/performance.md#cpu-pacing-with-the-standard-gpu-settings) enables CPU cooling pauses independently. For a quieter server, set `MOEON_QUIET=1`. This trades speed for longer pauses and leaves the system fan curve alone. Monitor the machine independently during testing.

The development host has a Ryzen 7 5700X and 96 GiB of DDR4-3200. The fast CPU path detects AVX2, FMA and F16C at runtime. Other x86-64 CPUs with those instructions can use the same path. [Try CPU workers](docs/performance.md#keeping-some-routes-on-the-cpu) or [collect a local expert profile](docs/performance.md#build-a-local-expert-profile) to tune weight placement. The native GPU code targets gfx1100 with wave32.

For offline development after fetching the locked dependencies, run `MOEON_CPU_ONLY=1 cargo test --workspace --locked --offline`. Unset `MOEON_CPU_ONLY` before building GPU binaries.

### Optional multi-token prediction

The compatible Q8_0 MTP head can suggest new code when no source text matches. Keep the primary checkpoint selected. Set `MOEON_MTP` to the separate 41-block-layout GGUF containing the prediction layer at block 40. The loader verifies the tokenizer and the contents of both shared vocabulary matrices.

```sh
export MOEON_MTP=/path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
moeon serve nemochonk --hot 144 --batch 2048 --cache-mib 512
```

The draft consumes about 1.68 GiB of extra VRAM plus one extra KV layer. Reduce `--hot` for concurrent long prompts. For coding prompts try a [shorter draft search](docs/performance.md#shorter-draft-searches) with `MOEON_MTP_VOCAB=65536`. Try `MOEON_MTP_ADAPTIVE=1` to [vary draft length with confidence](docs/performance.md#letting-confidence-set-the-draft-length) during a single greedy chat. Unset `MOEON_MTP` to run with source lookup alone. Every emitted token is sampled from the original model.

## Benchmarks

### Standard mode on the RX 7900 XTX

We ran [three rounds over HTTP on `77b46d1`](docs/results/am4-77b46d1.json) on a Ryzen 7 5700X with 96 GiB of DDR4-3200. The [AM4 launcher](examples/am4-xtx.sh) used the Uncensored MXFP4_MOE model, a local expert profile, a Q8_0 MTP head, a 16,384-token batch limit, `--hot 174` and an explicit `MOEON_JUNCTION_C=70` for this test. The CPU pauses at 85 °C and resumes below 84 °C. These medians include cooling.

Two higher GPU targets failed to complete the 16K test. We [tested both builds at 70 °C](docs/performance.md#live-http-results) to compare them under the same cooling policy. The first token can be a reasoning token.

| Fresh input | Prefill | Time to first token | Generation |
| --- | ---: | ---: | ---: |
| 44 tokens | 251 tok/s | 197 ms | 93.7 tok/s |
| 1,058 tokens of code | 1,279 tok/s | 829 ms | One token |
| 4,096 tokens | 1,634 tok/s | 2.532 s | 86.3 tok/s |
| 16,360 tokens | 1,793 tok/s | 9.198 s | 77.2 tok/s |

One client generated **85.5 tok/s** across nine replies, counting tokens and time after the first token of each reply. Eight clients reached a median **188.8 tok/s combined** in three bursts with four seconds between them. Each burst includes prompt processing and cooling.

The numerical correction adds work to large prompts. In a [fixed-token 4K replay](docs/performance.md#accuracy-and-speed-on-am4) at the default 79 °C GPU target, active prefill went from 5,234 to 2,638 tok/s and active generation went from 150.7 to 150.4 tok/s. Including cooling, that same replay delivered 2,218 tok/s prefill and 139.6 tok/s generation. The [ten-minute sustained test](docs/performance.md#continuous-load-with-eight-clients) used the earlier `dcca809` build.

[An earlier run of Pyroclast 0.6.3 on the same AM4 host at an 84 °C target](docs/performance.md#pyroclast-063-on-am4) reached 4,204 tok/s at 4K prefill, 4,516 tok/s at 16K and 133.9 tok/s across the nine single-client replies with eight slots. The engines generated different replies and paced cooling differently. The [earlier 0.6.21 figures](docs/performance.md#comparing-the-previous-engine) came from a locally tuned fork.

Two simulated agents completed 12 turns in a median of 3.04 seconds and four completed 24 turns in 4.80 seconds. All 126 workflow turns, 18 file rewrites and the [Pi and Hermes checks](docs/agents.md#client-and-workflow-checks) passed.

For full-file changes, [the edit benchmark](docs/performance.md#rewriting-a-file-through-a-tool) checks the exact proposed file, including whitespace. Run `python3 tools/edits.py` to compare source lookup on and off without writing files.

For agents that switch between conversations, try `MOEON_HOST_CACHE_MIB=2048` with at least 2 GiB of extra host memory available. This optional [second prefix cache](docs/performance.md#switching-between-conversations) stores older checkpoints in RAM. Measure reuse with `python3 tools/rotate.py`.

Run `python3 tools/replay.py --cases short code clients --clients 2` against the local server to measure streamed latency, combined throughput, CPU time and expert transfer bytes. The [HTTP benchmark guide](docs/performance.md#repeatable-http-measurements) also covers 4K and 16K inputs. To compare generated messages across builds at three nonzero temperatures, use [the seeded sampling test](docs/performance.md#comparing-seeded-replies-between-builds).

`moeon bench nemochonk` measures prompt processing followed by fixed code continuations. Each step computes full logits and an argmax. Feeding known continuation tokens makes comparisons repeatable. Use the smoke test for actual generated answers. [Initial measurements](docs/results/initial-replay.json) include one cold prompt followed by one, two and eight clients sharing the prompt state.

[![Three measured sets of ten activated experts in block 3](docs/figures/routing.svg)](docs/results/first-layer.json)

Each panel plots a [recorded route](docs/results/first-layer.json) in rows of 32. Each orange square is one selected expert. Run `python3 tools/routing_art.py` to regenerate the SVG.

The loader reads 1,048 tensors, including 44.62 GiB of routed experts in a 49.72 GiB checkpoint. It preserves the stored MXFP4 experts, Q8_0 dense matrices and floating-point routing weights.

On block 3 the test projects three token embeddings, selects ten experts per input and compares the weighted GPU result with the CPU reference. Relative L2 error stayed below 0.000002. GPU matrix execution with those experts already in VRAM took 105–107 µs per input across 20 iterations. The test excludes transfers, attention, the rest of the model and sampling. It cannot predict tokens per second.

## License

[MIT](LICENSE) for moeon. Model weights and their licenses are separate.
