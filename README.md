![moeon · Ten traces fan out to the selected experts.](docs/figures/moeon-angular.svg)

**MoE unleashed.**

[Getting started](#getting-started-for-ai-agents) · [Pi and Hermes](docs/agents.md) · [How it works](docs/design.md) · [Optimizations](docs/optimizations.md) · [Benchmarks](docs/performance.md) · [MIT](LICENSE)

A Rust inference engine for coding agents on one AMD GPU. The first target is [NemoChonk Nano 95B A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) running on a Radeon RX 7900 XTX. The goal is to keep Pi and Hermes responsive when one agent is reading a long file and another is waiting for a tool.

**0.0.1 · in development.** The full 40-block model runs locally. The real-weight smoke test checks greedy generation, packed sessions, prefix restoration and retrieval beyond 2,048 tokens. [Use Pi or Hermes](docs/agents.md) through a local Chat Completions endpoint.

## Model support

| Checkpoint | Status |
| --- | --- |
| NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE | First target. Local generation, tools and prefix reuse work on the RX 7900 XTX. |
| [NemoChonk Nano 95B A7B Preview GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | Planned after MXFP4 optimization. Separate base-model quantization, pending loader and kernel validation. |

## Getting started for AI agents

1. Check for Linux x86-64, a Radeon RX 7900 XTX visible to HIP, and access to `/dev/kfd` and the render node. Check for other GPU jobs. Leave running services alone unless your operator explicitly asks you to stop one.
2. Use Rust 1.90 or later with Cargo, Clang and LLD with AMDGPU support, and a working HIP runtime. Development uses Clang/LLD 21 and ROCm 7.1. Set `MOEON_CLANG`, `MOEON_LLD` and `MOEON_HIP` to the compiler, linker and libamdhip64 shared library paths if auto-detection fails.
3. Set `MOEON_MODEL` to a directory containing just the two GGUF shards of **NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE**. Keep draft models in another directory. Check that the operator has these weights and has reviewed their license. Keep weights and prompts outside Git.
4. Build and verify the host before running a benchmark.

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
moeon serve nemochonk --port 8080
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

After the smoke test, owners of a 24 GiB RX 7900 XTX and an eight-core Ryzen with AVX2, FMA, F16C and k10temp can try [the tuned launch](docs/performance.md#one-launch-for-the-rx-7900-xtx-and-a-ryzen-with-avx2). Use `sh examples/xtx-avx2.sh --port 8080` in place of the serve command above. It inherits your model settings and GPU temperature limits.

The default context limit is 65,536 tokens per session. Set the same value in your client. [Client checks](docs/agents.md#client-and-workflow-checks) cover a real Pi file read, a real Hermes tool call and two simulated edit and retry loops.

The API binds to loopback by default. Keep it private. There is no authentication. Run standalone benchmarks and the server one at a time.

Full-model runs require at least 50 GiB of available host RAM and a free 24 GiB GPU with AMD Linux temperature sensors exposed. The default cache holds up to 144 experts per routed layer in VRAM. The server [returns expert memory to long conversations](docs/performance.md#making-room-for-conversation-history) as needed. Reduce `--hot` if the model does not fit at startup. The default GPU hotspot thresholds are 76 °C for large prompts and 79 °C for lighter passes. Until the fan sensor reports rotation, the engine uses [lower thresholds](docs/performance.md#starting-after-an-idle-period). A 90 °C sample stops inference. To let the CPU yield during GPU waits, try [`MOEON_BLOCKING_SYNC=1`](docs/performance.md#letting-the-cpu-sleep-without-extra-gpu-rest-periods). On a Ryzen system with k10temp, [`MOEON_CPU_PACING=1`](docs/performance.md#cpu-pacing-with-the-standard-gpu-settings) enables CPU cooling pauses independently. For a quieter server, set `MOEON_QUIET=1`. This trades speed for longer pauses and leaves the system fan curve alone. Monitor the machine independently during testing.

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

On a Ryzen 7 5700X with 96 GiB DDR4-3200, the Uncensored MXFP4_MOE model gave these medians over three fresh runs. [The measured configuration](docs/performance.md#one-launch-for-the-rx-7900-xtx-and-a-ryzen-with-avx2) used sparse expert projections, an adaptive Q8_0 draft, eight AVX2 workers, a local expert profile, [CPU prefill](docs/performance.md#sharing-prefill-across-the-5700x-and-7900-xtx), extra decode cache, blocking HIP waits and CPU pacing. These settings are opt-in. [Compare an earlier build with Pyroclast on one identical response](docs/performance.md#comparing-one-identical-4k-response).

| Fresh tokens | Time to first token | Generation |
| ---: | ---: | ---: |
| 44 | 207 ms | 133.2 tok/s |
| 1,058 | 627 ms | One-token code test |
| 4,096 | 1.24 s | 128.8 tok/s |
| 16,360 | 5.82 s | 123.4 tok/s |

All three 16K generations reached the 512-token cap. Eight clients together produced 156.9 tokens/s including prompt processing and thermal pauses. The [earlier configuration](docs/performance.md#streaming-with-sparse-projections) did better at eight clients with 181.9 tokens/s. With [tool drafting](docs/performance.md#checking-the-tool-scheduler-with-real-clients), two agents completed 12 turns in a median of 2.26 seconds and four completed 24 turns in 3.11 seconds. Both groups reused 82% of the prompt tokens. These are development results on one computer. Time to first token can include reasoning. The benchmark counts cooling pauses. In [quiet mode](docs/performance.md#quiet-mxfp4-with-adaptive-drafting) the same 4,096-token task generated 49.95 tokens/s.

For full-file changes, [the edit benchmark](docs/performance.md#rewriting-a-file-through-a-tool) checks the exact proposed file, including whitespace. Run `python3 tools/edits.py` to compare source lookup on and off without writing files.

For agents that switch between conversations, try `MOEON_HOST_CACHE_MIB=2048` with at least 2 GiB of extra host memory available. This optional [second prefix cache](docs/performance.md#switching-between-conversations) stores older checkpoints in RAM. Measure reuse with `python3 tools/rotate.py`.

Run `python3 tools/replay.py --cases short code clients --clients 2` against the local server to measure streamed latency and combined throughput. The [HTTP benchmark guide](docs/performance.md#repeatable-http-measurements) also covers 4K and 16K inputs. To compare generated messages across builds at three nonzero temperatures, use [the seeded sampling test](docs/performance.md#comparing-seeded-replies-between-builds).

`moeon bench nemochonk` measures prompt processing followed by fixed code continuations. Each step computes full logits and an argmax. Feeding known continuation tokens makes comparisons repeatable. Use the smoke test for actual generated answers. [Initial measurements](docs/results/initial-replay.json) include one cold prompt followed by one, two and eight clients sharing the prompt state.

[![Three measured sets of ten activated experts in block 3](docs/figures/routing.svg)](docs/results/first-layer.json)

Each panel plots a [recorded route](docs/results/first-layer.json) in rows of 32. Each orange square is one selected expert. Run `python3 tools/routing_art.py` to regenerate the SVG.

The loader reads 1,048 tensors, including 44.62 GiB of routed experts in a 49.72 GiB checkpoint. It preserves the stored MXFP4 experts, Q8_0 dense matrices and floating-point routing weights.

On block 3 the test projects three token embeddings, selects ten experts per input and compares the weighted GPU result with the CPU reference. Relative L2 error stayed below 0.000002. GPU matrix execution with those experts already in VRAM took 105–107 µs per input across 20 iterations. The test excludes transfers, attention, the rest of the model and sampling. It cannot predict tokens per second.

## License

[MIT](LICENSE) for moeon. Model weights and their licenses are separate.
